"""Read-only service layer for the Alice terminal UI.

The TUI must be a *view and control surface*, never a second runtime.  This
module therefore exposes only the narrow capabilities a terminal frontend
needs, with hard safety boundaries at every entry point:

* **One project root.**  Every path is resolved beneath an explicit project
  root (default: the repository root).  Absolute paths outside it, ``..``
  traversal, symlink escapes, and caller-supplied path fragments are rejected
  with :class:`UnsafePathError`.  No function accepts a shell command.
* **No secrets on screen.**  Config snapshots are redacted by key and by
  pattern (``api_key``, ``token``, ``secret``, URL credentials, ``sk-...``).
  ``config.json`` (local secrets override) is never loaded by this module.
* **Read-only memory.**  SQLite databases are opened with ``mode=ro`` and
  ``PRAGMA query_only``; only ``SELECT`` queries (plus that read-only pragma)
  are issued.  Missing databases are reported, never created.
* **Terminal-safe text.**  Memory bodies, debug events, log lines, config
  values, and character metadata are passed through
  :func:`sanitize_terminal_text` before display: ANSI/OSC/DCS/CSI sequences,
  C1 controls, bidi overrides, and control bytes are removed so recorded or
  user-supplied text cannot move the cursor, retitle the window, or write to
  the clipboard (OSC 52).
* **Bounded output.**  Character profiles, memory bodies, debug events, and
  log lines are clipped before they reach the frontend.  Tail reads walk
  backwards in fixed-size chunks instead of loading whole logs/JSONL files.
  Long-lived ``inner_stream.txt`` content is intentionally not exposed here.
* **Runtime only through cli.py.**  :class:`RuntimeSupervisor` builds a fixed
  argv from :class:`RuntimeLaunchOptions` (no free-form extra arguments, no
  ``shell=True``), redirects stdout/stderr to a file under ``logs/``, and
  shuts down with ``terminate()`` → ``wait()`` → ``kill()``.  The child gets
  ``stdin=DEVNULL``; modes that need interactive stdin (``text``) must pass a
  file through ``input_file``.  Input is sent through the existing local JSONL
  ``[debug_input]`` inbox protocol.

Recommended wiring for ``kokoro/tui/app.py``::

    from kokoro.tui.services import RuntimeLaunchOptions, TuiServices, start_runtime

    hub = TuiServices.create()
    hub.characters.list()                 # ids, names, short descriptions
    hub.characters.config("lerwa")        # redacted per-character config
    hub.config.snapshot()                 # redacted merged config view
    hub.memory.search("lerwa", "红石")    # read-only memory search
    hub.debug_runs.list_runs()            # debug_runs/ + test_runs/ summaries
    hub.debug_runs.read_events(run_id, stream="thinking", limit=80)
    hub.logs.tail(log_name, limit=200)    # redacted log tail
    hub.tools.catalog()                   # manifest catalog, no execution

    hub.runtime.preflight()               # validate argv/paths without spawning
    hub.runtime.start(RuntimeLaunchOptions(character="lerwa"))
    hub.runtime.send("...")               # local debug_input, not QQ/web
    hub.runtime.stop()

    # Or, without the hub (caller owns shutdown):
    supervisor = start_runtime(RuntimeLaunchOptions(character="lerwa"))

Every call is safe to run from a UI thread for small limits; large requests
should happen on a worker thread.  The front end is responsible for polling
:meth:`RuntimeSupervisor.status` and refreshing views.

Deliberately absent: arbitrary subprocess execution, arbitrary file reads or
writes, memory mutation, config writes to secret-bearing files, outbound QQ or
web sends, and any access to ``characters/*/inner_stream.txt``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import tomllib
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]

__all__ = [
    "CharacterService",
    "CharacterSummary",
    "ConfigService",
    "ConfigSnapshot",
    "DebugInputChannel",
    "DebugRunInfo",
    "DebugRunService",
    "LogInfo",
    "LogService",
    "MemoryService",
    "MemoryUnavailable",
    "PROJECT_ROOT",
    "REDACTED",
    "RuntimeBusyError",
    "RuntimeLaunchOptions",
    "RuntimeStatus",
    "RuntimeSupervisor",
    "ToolCatalogService",
    "ToolInfo",
    "TuiServiceError",
    "TuiServices",
    "UnsafeConfigError",
    "UnsafePathError",
    "character_config",
    "config_snapshot",
    "debug_runs",
    "ensure_within_root",
    "is_secret_key",
    "list_characters",
    "log_names",
    "memory_search",
    "project_root",
    "redact",
    "redact_text",
    "sanitize_terminal_text",
    "start_runtime",
    "tool_catalog",
]

REDACTED = "***redacted***"
MAX_PREVIEW_CHARS = 280
MAX_RECORD_CHARS = 4000
MAX_EVENT_TEXT_CHARS = 2000
MAX_LOG_LINE_CHARS = 1000
MAX_DEBUG_INPUT_CHARS = 8000
MAX_DEBUG_ID_CHARS = 64
MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_JSON_METADATA_BYTES = 1 * 1024 * 1024
MAX_TAIL_BYTES = 4 * 1024 * 1024
_TAIL_CHUNK_BYTES = 64 * 1024
_MEMORY_BODY_PREVIEW_CHARS = 4001
_MEMORY_JSON_PREVIEW_CHARS = 16000

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_LOG_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.log$")
_SAFE_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,80}$")
_TOML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.IGNORECASE)

# Terminal control sequences are removed from everything the TUI displays.
# Order matters: OSC/DCS bodies are consumed before their ESC terminator is
# treated as a generic two-byte escape, otherwise payload text would leak.
_TERMINAL_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\|$)", re.DOTALL)
_TERMINAL_DCS_RE = re.compile(r"\x1b[P^_X][^\x1b]*(?:\x1b\\|$)", re.DOTALL)
_TERMINAL_C1_OSC_RE = re.compile(r"\x9d[^\x07\x9c]*(?:\x07|\x9c|$)", re.DOTALL)
_TERMINAL_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_TERMINAL_CSI_OPEN_RE = re.compile(r"\x1b\[[0-?]*[ -/]*")
_TERMINAL_ESC_RE = re.compile(r"\x1b(?:[ -/]*[0-~]|$)", re.DOTALL)
_TERMINAL_C1_CSI_RE = re.compile(r"\x9b[0-?]*[ -/]*[@-~]?")
_TERMINAL_C1_RE = re.compile(r"[\x80-\x9f]")
_TERMINAL_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_TERMINAL_BIDI_RE = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")

_SECRET_KEY_RE = re.compile(
    r"(?:^|[_-])(?:api[_-]?key|secret|token|password|passwd|credential|cookie|"
    r"private[_-]?key|access[_-]?key|authorization|bearer)(?:$|[_-])",
    re.IGNORECASE,
)

_NON_SECRET_KEY_HINTS = frozenset(
    {
        "max_tokens",
        "max_output_tokens",
        "token_usage",
        "token_count",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
    }
)

_CREDENTIAL_TEXT_PATTERNS = (
    (
        re.compile(
            r"(?i)\b(authorization\s*[:=]\s*)(?:bearer|basic|token)\s+[^\s,;]+"
        ),
        r"\1" + REDACTED,
    ),
    (
        re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}"),
        r"\1 " + REDACTED,
    ),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|secret|token|password|passwd|authorization|bearer)"
            r"(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
        ),
        r"\1\2" + REDACTED,
    ),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "sk-" + REDACTED),
    (re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1" + REDACTED + "@"),
)

_DEBUG_STREAMS: dict[str, str] = {
    "lifecycle": "lifecycle_trace.jsonl",
    "all": "all/events.jsonl",
    "thinking": "thinking/events.jsonl",
    "thoughts": "thinking/thoughts.jsonl",
    "prompts": "thinking/prompts.jsonl",
    "memory": "memory/events.jsonl",
    "context": "context/events.jsonl",
    "tools": "tools/events.jsonl",
    "inputs": "inputs/events.jsonl",
    "errors": "errors/events.jsonl",
}

_DEBUG_RUN_KINDS = ("debug_runs", "test_runs")
_RUNTIME_OUTPUT_MODES = ("full", "text", "life-debug")


class TuiServiceError(Exception):
    """Base class for service-layer failures safe to show in the TUI."""


class UnsafePathError(TuiServiceError, ValueError):
    """A caller tried to reach outside the project root."""


class UnsafeConfigError(TuiServiceError, ValueError):
    """A config write was rejected by the allowlist/validation rules."""


class MemoryUnavailable(TuiServiceError, FileNotFoundError):
    """The character has no readable memory database."""


class RuntimeBusyError(TuiServiceError, RuntimeError):
    """The runtime is already running or not running when required."""


# ---------------------------------------------------------------------------
# Path, text, and redaction helpers
# ---------------------------------------------------------------------------


def project_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the single root every other path must stay beneath."""

    return Path(root).resolve() if root is not None else PROJECT_ROOT


def ensure_within_root(
    root: str | os.PathLike[str] | None,
    path: str | os.PathLike[str],
    *,
    must_exist: bool = False,
) -> Path:
    """Resolve ``path`` under ``root`` or raise :class:`UnsafePathError`.

    Relative paths are joined to the root.  Absolute paths are accepted only
    when they already live inside the root.  Symlinks are resolved first, so a
    link that points outside is rejected as well.
    """

    base = project_root(root)
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
    if resolved != base and base not in resolved.parents:
        raise UnsafePathError(f"path escapes project root: {path!s}")
    if must_exist and not resolved.exists():
        raise TuiServiceError(f"path does not exist: {path!s}")
    return resolved


def _relative_posix(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError as exc:  # pragma: no cover - guarded by ensure_within_root
        raise UnsafePathError("path escapes project root") from exc


def _safe_id(value: object, *, label: str = "id") -> str:
    text = str(value or "").strip()
    if not _SAFE_ID_RE.fullmatch(text):
        raise UnsafePathError(f"invalid {label}: expected [A-Za-z0-9][A-Za-z0-9_-]{{0,63}}")
    return text


def _safe_run_id(value: object) -> str:
    text = str(value or "").strip()
    if not _SAFE_RUN_ID_RE.fullmatch(text):
        raise UnsafePathError("invalid debug run id")
    return text


def _safe_log_name(value: object) -> str:
    text = str(value or "").strip()
    if not _SAFE_LOG_NAME_RE.fullmatch(text):
        raise UnsafePathError("invalid log file name")
    return text


def _safe_record_id(value: object) -> str:
    text = str(value or "").strip()
    if not _SAFE_RECORD_ID_RE.fullmatch(text):
        raise UnsafePathError("invalid memory record id")
    return text


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def sanitize_terminal_text(text: object) -> str:
    """Strip terminal control sequences from untrusted text.

    Handles ESC-based OSC/CSI/DCS/PM/APC/SOS sequences (including an
    unterminated OSC, which would otherwise leave its payload on screen),
    C1 control sequences, stray control bytes, and bidi override characters.
    Newlines and tabs are preserved so log views still split normally.
    """

    value = str(text if text is not None else "")
    if not value:
        return ""
    value = _TERMINAL_OSC_RE.sub("", value)
    value = _TERMINAL_DCS_RE.sub("", value)
    value = _TERMINAL_C1_OSC_RE.sub("", value)
    value = _TERMINAL_CSI_RE.sub("", value)
    value = _TERMINAL_CSI_OPEN_RE.sub("", value)
    value = _TERMINAL_ESC_RE.sub("", value)
    value = _TERMINAL_C1_CSI_RE.sub("", value)
    value = _TERMINAL_C1_RE.sub("", value)
    value = _TERMINAL_CONTROL_RE.sub("", value)
    value = _TERMINAL_BIDI_RE.sub("", value)
    return value


def _clip(text: object, limit: int) -> str:
    value = sanitize_terminal_text(text)
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def is_secret_key(key: object) -> bool:
    """Return True when a config key name conventionally carries a secret."""

    name = str(key or "")
    if name.lower() in _NON_SECRET_KEY_HINTS:
        return False
    return bool(_SECRET_KEY_RE.search(name))


def redact_text(text: object) -> str:
    """Redact credential-looking substrings while preserving readable logs."""

    value = sanitize_terminal_text(text)
    for pattern, replacement in _CREDENTIAL_TEXT_PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def redact(value: Any, *, _depth: int = 0) -> Any:
    """Recursively redact values under secret-looking mapping keys.

    Empty secret values stay empty: redacting them would not add safety and
    makes it harder to tell "missing" from "configured".
    """

    if _depth > 12:
        return "…"
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            name = sanitize_terminal_text(key) or "key"
            if is_secret_key(name) and item not in (None, "", [], {}):
                result[name] = REDACTED
            else:
                result[name] = redact(item, _depth=_depth + 1)
        return result
    if isinstance(value, (list, tuple, set)):
        return [redact(item, _depth=_depth + 1) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def _sanitize_payload(value: Any, *, max_chars: int = MAX_EVENT_TEXT_CHARS, _depth: int = 0) -> Any:
    """Redact and clip an event payload before it reaches the UI."""

    if _depth > 12:
        return "…"
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            name = sanitize_terminal_text(key) or "key"
            if is_secret_key(name) and item not in (None, "", [], {}):
                result[name] = REDACTED
            else:
                result[name] = _sanitize_payload(item, max_chars=max_chars, _depth=_depth + 1)
        return result
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        sanitized = [
            _sanitize_payload(item, max_chars=max_chars, _depth=_depth + 1)
            for item in items[:200]
        ]
        if len(items) > 200:
            sanitized.append(f"… ({len(items) - 200} more)")
        return sanitized
    if isinstance(value, str):
        return _clip(redact_text(value), max_chars)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return _clip(redact_text(str(value)), max_chars)


def _read_limited_bytes(path: Path, limit: int) -> bytes:
    """Read a small metadata/config file without trusting its on-disk size."""

    with path.open("rb") as file:
        raw = file.read(max(1, int(limit)) + 1)
    if len(raw) > limit:
        raise TuiServiceError(f"file is too large to inspect safely: {path.name}")
    return raw


def _read_json_limited(path: Path, *, limit: int = MAX_JSON_METADATA_BYTES) -> Any:
    raw = _read_limited_bytes(path, limit)
    if raw[:3] == b"\xef\xbb\xbf":
        raw = raw[3:]
    return json.loads(raw.decode("utf-8"))


def _read_toml(path: Path) -> dict:
    raw = _read_limited_bytes(path, MAX_CONFIG_BYTES)
    if raw[:3] == b"\xef\xbb\xbf":
        raw = raw[3:]
    data = tomllib.loads(raw.decode("utf-8"))
    return data if isinstance(data, dict) else {}


def _merge_override(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _merge_override(result[key], value)
        else:
            result[key] = value
    return result


def _load_merged_toml(root: Path) -> dict:
    """Load merged ``config/*.toml`` (or legacy ``config.toml``), no JSON."""

    config_dir = ensure_within_root(root, root / "config")
    if config_dir.is_dir():
        paths = []
        for candidate in sorted(config_dir.glob("*.toml")):
            try:
                path = ensure_within_root(root, candidate)
            except UnsafePathError:
                continue
            if path.is_file():
                paths.append(path)
        if paths:
            merged: dict = {}
            for path in paths:
                try:
                    merged = _merge_override(merged, _read_toml(path))
                except Exception:
                    continue
            return merged
    legacy = root / "config.toml"
    if legacy.is_file():
        try:
            return _read_toml(ensure_within_root(root, legacy))
        except Exception:
            return {}
    return {}


def _tail_lines(path: Path, limit: int, *, max_bytes: int = MAX_TAIL_BYTES) -> list[str]:
    """Read at most ``limit`` trailing lines from a potentially huge file.

    Reads backwards in fixed-size chunks and stops as soon as enough newlines
    are buffered, so a 10 GB log costs a few chunk reads rather than a full
    load.  ``max_bytes`` is a hard bound for pathological single-line files.
    """

    limit = max(1, int(limit))
    max_bytes = max(1, int(max_bytes))
    try:
        if not path.is_file():
            return []
        size = path.stat().st_size
    except OSError as exc:
        raise TuiServiceError(f"cannot inspect file: {path.name}") from exc
    if size <= 0:
        return []
    floor = max(0, size - max_bytes)
    position = size
    data = b""
    try:
        with path.open("rb") as file:
            while position > floor:
                read_size = min(_TAIL_CHUNK_BYTES, position - floor)
                position -= read_size
                file.seek(position)
                data = file.read(read_size) + data
                if data.count(b"\n") > limit:
                    break
    except OSError as exc:
        raise TuiServiceError(f"cannot read file: {path.name}") from exc
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if position > 0 and lines:
        lines = lines[1:]
    return lines[-limit:]


def _read_jsonl_tail(path: Path, limit: int) -> list[dict]:
    records: list[dict] = []
    for line in _tail_lines(path, limit):
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError, RecursionError):
            payload = {"type": "unparsed_line", "text": raw}
        if not isinstance(payload, dict):
            payload = {"type": "unparsed_line", "text": str(payload)}
        records.append(payload)
    return records


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": _now_iso(), **payload}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        file.flush()


# ---------------------------------------------------------------------------
# Config and characters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigSnapshot:
    values: dict[str, Any]
    files: tuple[str, ...]
    local_json_present: bool
    errors: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "values": self.values,
            "files": list(self.files),
            "local_json_present": self.local_json_present,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class CharacterSummary:
    id: str
    name: str
    description: str
    has_config: bool
    has_memory: bool
    has_portrait: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "has_config": self.has_config,
            "has_memory": self.has_memory,
            "has_portrait": self.has_portrait,
        }


def _is_link_path(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        return bool(is_junction()) if callable(is_junction) else False
    except OSError:
        return False


def _refuse_symlink(path: Path, label: str) -> None:
    """Reject symlinked/junction targets before resolving them."""

    if _is_link_path(path):
        raise UnsafeConfigError(f"refusing to write through symlinked {label}")


class ConfigService:
    """Redacted config view plus a narrow, validated override writer."""

    WRITABLE_FILES = ("99_tui_overrides.toml",)

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = project_root(root)
        self._raw_config_dir = self.root / "config"
        self.config_dir = ensure_within_root(self.root, self._raw_config_dir)

    def _paths(self) -> list[Path]:
        if self.config_dir.is_dir():
            paths = []
            for candidate in sorted(self.config_dir.glob("*.toml")):
                try:
                    path = ensure_within_root(self.root, candidate)
                except UnsafePathError:
                    continue
                if path.is_file():
                    paths.append(path)
            if paths:
                return paths
        legacy = self.root / "config.toml"
        if legacy.is_file():
            try:
                return [ensure_within_root(self.root, legacy)]
            except UnsafePathError:
                return []
        return []

    def snapshot(self) -> ConfigSnapshot:
        merged: dict = {}
        files: list[str] = []
        errors: list[str] = []
        for path in self._paths():
            files.append(_clip(path.name, 120))
            try:
                merged = _merge_override(merged, _read_toml(path))
            except Exception:
                errors.append(_clip(path.name, 120))
        return ConfigSnapshot(
            values=redact(merged),
            files=tuple(files),
            local_json_present=(self.root / "config.json").is_file(),
            errors=tuple(errors),
        )

    def write_overrides(
        self,
        values: Mapping[str, Any],
        *,
        merge: bool = True,
        filename: str = "99_tui_overrides.toml",
    ) -> Path:
        """Merge validated, non-secret overrides atomically.

        Only :attr:`WRITABLE_FILES` may be written, and writes are merge-only:
        existing keys survive unless explicitly replaced.  Secret-looking keys
        are rejected outright, and symlinked config directories or targets are
        refused so the TUI can never be tricked into rewriting a file outside
        the project config directory.
        """

        if filename not in self.WRITABLE_FILES:
            raise UnsafeConfigError("config write target is not allowlisted")
        if not isinstance(values, Mapping):
            raise UnsafeConfigError("override values must be a mapping")
        if not merge:
            raise UnsafeConfigError(
                "config overrides are merge-only; replacement writes are not supported"
            )
        validated = _validate_overrides(values)
        _refuse_symlink(self._raw_config_dir, "config directory")
        raw_target = self._raw_config_dir / filename
        _refuse_symlink(raw_target, "override file")
        target = ensure_within_root(self.root, raw_target)
        if target.exists():
            if target.is_dir():
                raise UnsafeConfigError(f"override target is a directory: {filename}")
            try:
                existing = _read_toml(target)
            except Exception as exc:
                raise UnsafeConfigError(
                    f"existing override file is not valid TOML: {filename}"
                ) from exc
            validated = _validate_overrides(_merge_override(existing, validated))
        try:
            _atomic_write_text(target, _render_toml(validated))
        except OSError as exc:
            raise TuiServiceError(f"failed to write config overrides: {filename}") from exc
        return target

    def read_overrides(self, *, filename: str = "99_tui_overrides.toml") -> dict:
        if filename not in self.WRITABLE_FILES:
            raise UnsafeConfigError("config read target is not allowlisted")
        target = ensure_within_root(self.root, self.config_dir / filename)
        if not target.is_file():
            return {}
        try:
            return redact(_read_toml(target))
        except Exception as exc:
            raise TuiServiceError(f"override file is not valid TOML: {filename}") from exc


class CharacterService:
    """List characters and read redacted per-character config."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = project_root(root)
        self.characters_dir = ensure_within_root(self.root, self.root / "characters")

    def _character_dir(self, character_id: object) -> Path:
        char_id = _safe_id(character_id, label="character id")
        directory = ensure_within_root(self.root, self.characters_dir / char_id)
        if not directory.is_dir():
            raise TuiServiceError(f"character not found: {char_id}")
        return directory

    def list(self) -> list[CharacterSummary]:
        if not self.characters_dir.is_dir():
            return []
        summaries: list[CharacterSummary] = []
        for entry in sorted(self.characters_dir.iterdir(), key=lambda item: item.name):
            if not entry.is_dir() or not _SAFE_ID_RE.fullmatch(entry.name):
                continue
            try:
                directory = ensure_within_root(self.root, entry)
                profile = ensure_within_root(self.root, directory / f"{entry.name}.json")
            except UnsafePathError:
                continue
            if not profile.is_file():
                continue
            try:
                data = _read_json_limited(profile)
            except Exception:
                continue
            if not isinstance(data, dict) or not data.get("name"):
                continue
            summaries.append(
                CharacterSummary(
                    id=entry.name,
                    name=_clip(data.get("name"), 80),
                    description=_clip(data.get("description", ""), 120),
                    has_config=(directory / "config.toml").is_file(),
                    has_memory=(directory / "memory" / "store.sqlite").is_file(),
                    has_portrait=(directory / "portrait").is_dir(),
                )
            )
        return summaries

    def config(self, character_id: object) -> dict:
        directory = self._character_dir(character_id)
        try:
            path = ensure_within_root(self.root, directory / "config.toml")
        except UnsafePathError:
            raise TuiServiceError(f"character config is not safe to read: {directory.name}") from None
        if not path.is_file():
            return {}
        try:
            return redact(_read_toml(path))
        except Exception as exc:
            raise TuiServiceError(f"character config is not valid TOML: {directory.name}") from exc

    def exists(self, character_id: object) -> bool:
        try:
            self._character_dir(character_id)
        except TuiServiceError:
            return False
        return True


def _validate_overrides(values: Mapping[str, Any], *, depth: int = 0) -> dict:
    if depth > 3:
        raise UnsafeConfigError("config nesting is too deep")
    result: dict[str, Any] = {}
    for key, value in values.items():
        name = str(key)
        if not _TOML_KEY_RE.fullmatch(name):
            raise UnsafeConfigError(f"invalid config key: {name!r}")
        if is_secret_key(name):
            raise UnsafeConfigError(f"refusing to write secret-looking key: {name}")
        if isinstance(value, Mapping):
            result[name] = _validate_overrides(value, depth=depth + 1)
        else:
            result[name] = _validate_toml_value(value)
    return result


def _validate_toml_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise UnsafeConfigError("non-finite float is not valid TOML")
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            if isinstance(item, (Mapping, list, tuple)):
                raise UnsafeConfigError("nested arrays/objects are not supported in overrides")
            result.append(_validate_toml_value(item))
        return result
    raise UnsafeConfigError(f"unsupported config value type: {type(value).__name__}")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise UnsafeConfigError(f"unsupported config value type: {type(value).__name__}")


def _render_toml(values: Mapping[str, Any]) -> str:
    lines: list[str] = []

    def render_table(path: tuple[str, ...], table: Mapping[str, Any]) -> None:
        scalars: list[tuple[str, Any]] = []
        sections: list[tuple[str, Mapping[str, Any]]] = []
        for key, value in table.items():
            if isinstance(value, Mapping):
                sections.append((str(key), value))
            else:
                scalars.append((str(key), value))
        if scalars:
            if path:
                if lines:
                    lines.append("")
                lines.append("[" + ".".join(path) + "]")
            for key, value in scalars:
                lines.append(f"{key} = {_toml_value(value)}")
        for key, value in sections:
            render_table((*path, key), value)

    render_table((), values)
    return "\n".join(lines) + ("\n" if lines else "")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Read-only memory inspection
# ---------------------------------------------------------------------------


_MEMORY_PREVIEW_SELECT = (
    "select id, record_form, "
    "substr(coalesce(content, ''), 1, ?) as content, "
    "length(coalesce(content, '')) as content_chars, "
    "substr(coalesce(summary, ''), 1, 201) as summary, "
    "created_at, updated_at, importance, emotional_impact, access_count, index_status, "
    "substr(coalesce(keywords_json, ''), 1, 16000) as keywords_json, "
    "substr(coalesce(tags_json, ''), 1, 16000) as tags_json "
)


class MemoryService:
    """Read-only inspection/search over ``characters/<id>/memory/store.sqlite``."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = project_root(root)

    def db_path(self, character_id: object) -> Path:
        char_id = _safe_id(character_id, label="character id")
        path = ensure_within_root(
            self.root,
            self.root / "characters" / char_id / "memory" / "store.sqlite",
        )
        return path

    def available(self, character_id: object) -> bool:
        try:
            return self.db_path(character_id).is_file()
        except TuiServiceError:
            return False

    @contextmanager
    def _connect(self, character_id: object) -> Iterator[sqlite3.Connection]:
        path = self.db_path(character_id)
        if not path.is_file():
            raise MemoryUnavailable(f"memory database not found for character: {character_id}")
        uri = path.as_uri() + "?mode=ro"
        try:
            connection = sqlite3.connect(uri, uri=True, timeout=3.0)
        except sqlite3.Error as exc:
            raise TuiServiceError("memory database is not readable") from exc
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA query_only = ON")
            yield connection
        except sqlite3.Error as exc:
            raise TuiServiceError("memory database read failed") from exc
        finally:
            connection.close()

    def list_records(
        self,
        character_id: object,
        *,
        limit: int = 50,
        offset: int = 0,
        record_form: str | None = None,
    ) -> list[dict[str, Any]]:
        char_id = _safe_id(character_id, label="character id")
        limit = max(1, min(200, int(limit)))
        offset = max(0, int(offset))
        sql = (
            _MEMORY_PREVIEW_SELECT
            + "from memory_records where character_id = ? and deleted_at = ''"
        )
        params: list[Any] = [_MEMORY_BODY_PREVIEW_CHARS, char_id]
        if record_form:
            form = str(record_form).strip()
            if not _SAFE_ID_RE.fullmatch(form):
                raise TuiServiceError("invalid record_form filter")
            sql += " and record_form = ?"
            params.append(form)
        sql += " order by created_at desc limit ? offset ?"
        params.extend([limit, offset])
        with self._connect(char_id) as connection:
            rows = connection.execute(sql, params).fetchall()
        return [self._preview(row) for row in rows]

    def search(self, character_id: object, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        char_id = _safe_id(character_id, label="character id")
        text = str(query or "").strip()
        if not text:
            raise ValueError("memory search query must not be empty")
        text = _clip(text, 200)
        terms = [term for term in re.split(r"\s+", text) if term][:8]
        if not terms:
            raise ValueError("memory search query has no visible text")
        limit = max(1, min(100, int(limit)))
        clauses: list[str] = []
        params: list[Any] = [_MEMORY_BODY_PREVIEW_CHARS, char_id]
        for term in terms:
            pattern = f"%{_escape_like(term)}%"
            clauses.append(
                "(content like ? escape '\\' or summary like ? escape '\\' "
                "or keywords_json like ? escape '\\' or tags_json like ? escape '\\')"
            )
            params.extend([pattern] * 4)
        sql = (
            _MEMORY_PREVIEW_SELECT
            + "from memory_records where character_id = ? and deleted_at = '' and ("
            + " or ".join(clauses)
            + ") order by created_at desc limit ?"
        )
        params.append(min(200, limit * 5))
        lowered_terms = [term.lower() for term in terms]
        with self._connect(char_id) as connection:
            rows = connection.execute(sql, params).fetchall()
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            preview = self._preview(row)
            haystack = " ".join(
                [
                    row["content"] or "",
                    row["summary"] or "",
                    " ".join(preview["keywords"]),
                    " ".join(preview["tags"]),
                ]
            ).lower()
            hits = sum(1 for term in lowered_terms if term and term in haystack)
            score = float(hits) + 0.2 * float(row["importance"] or 0.0)
            if hits:
                preview["score"] = round(score, 4)
                scored.append((score, preview))
        scored.sort(key=lambda item: item[1]["created_at"], reverse=True)
        scored.sort(key=lambda item: item[0], reverse=True)
        return [preview for _score, preview in scored[:limit]]

    def get_record(self, character_id: object, record_id: object) -> dict[str, Any]:
        char_id = _safe_id(character_id, label="character id")
        record = _safe_record_id(record_id)
        record_sql = (
            "select id, record_form, "
            "substr(coalesce(content, ''), 1, ?) as content, "
            "length(coalesce(content, '')) as content_chars, "
            "substr(coalesce(summary, ''), 1, 501) as summary, "
            "created_at, updated_at, importance, emotional_impact, access_count, index_status, "
            "substr(coalesce(keywords_json, ''), 1, ?) as keywords_json, "
            "substr(coalesce(tags_json, ''), 1, ?) as tags_json, "
            "substr(coalesce(metadata_json, ''), 1, ?) as metadata_json, "
            "substr(coalesce(evidence_json, ''), 1, ?) as evidence_json "
            "from memory_records where id = ? and character_id = ? and deleted_at = ''"
        )
        with self._connect(char_id) as connection:
            row = connection.execute(
                record_sql,
                (
                    MAX_RECORD_CHARS + 1,
                    _MEMORY_JSON_PREVIEW_CHARS,
                    _MEMORY_JSON_PREVIEW_CHARS,
                    _MEMORY_JSON_PREVIEW_CHARS,
                    _MEMORY_JSON_PREVIEW_CHARS,
                    record,
                    char_id,
                ),
            ).fetchone()
        if row is None:
            raise TuiServiceError(f"memory record not found: {record}")
        content = row["content"] or ""
        summary = row["summary"] or ""
        content_chars = int(row["content_chars"] or 0)
        metadata = _decode_json_object(row["metadata_json"])
        evidence = _decode_json_list(row["evidence_json"])
        return {
            "id": _clip(row["id"], 80),
            "record_form": _clip(row["record_form"], 64),
            "content": _clip(content, MAX_RECORD_CHARS),
            "content_chars": content_chars,
            "content_truncated": content_chars > MAX_RECORD_CHARS,
            "summary": _clip(summary, 500),
            "created_at": _clip(row["created_at"] or "", 64),
            "updated_at": _clip(row["updated_at"] or "", 64),
            "importance": float(row["importance"] or 0.0),
            "emotional_impact": float(row["emotional_impact"] or 0.0),
            "access_count": float(row["access_count"] or 0.0),
            "index_status": _clip(row["index_status"] or "", 64),
            "keywords": _clip_list(_decode_json_list(row["keywords_json"]), 40),
            "tags": _clip_list(_decode_json_list(row["tags_json"]), 40),
            "metadata": _sanitize_payload(metadata, max_chars=500),
            "evidence": _sanitize_payload(evidence, max_chars=500),
            "evidence_count": len(evidence),
        }

    def stats(self, character_id: object) -> dict[str, Any]:
        char_id = _safe_id(character_id, label="character id")
        path = self.db_path(char_id)
        if not path.is_file():
            return {
                "available": False,
                "character_id": char_id,
                "total": 0,
                "active": 0,
                "deleted": 0,
                "links": 0,
                "forms": {},
                "latest_created_at": "",
            }
        with self._connect(char_id) as connection:
            row = connection.execute(
                "select count(*) as total, "
                "sum(case when deleted_at = '' then 1 else 0 end) as active, "
                "sum(case when deleted_at != '' then 1 else 0 end) as deleted, "
                "max(created_at) as latest_created_at "
                "from memory_records where character_id = ?",
                (char_id,),
            ).fetchone()
            forms = {
                _clip(item["record_form"] or "", 64): int(item["count"])
                for item in connection.execute(
                    "select record_form, count(*) as count from memory_records "
                    "where character_id = ? and deleted_at = '' group by record_form",
                    (char_id,),
                ).fetchall()
            }
            links = connection.execute(
                "select count(*) as count from memory_links where character_id = ?",
                (char_id,),
            ).fetchone()
        return {
            "available": True,
            "character_id": char_id,
            "total": int(row["total"] or 0),
            "active": int(row["active"] or 0),
            "deleted": int(row["deleted"] or 0),
            "links": int(links["count"] or 0) if links else 0,
            "forms": forms,
            "latest_created_at": _clip(row["latest_created_at"] or "", 64),
        }

    def _preview(self, row: sqlite3.Row) -> dict[str, Any]:
        content = row["content"] or ""
        content_chars = int(row["content_chars"] or 0)
        return {
            "id": _clip(row["id"], 80),
            "record_form": _clip(row["record_form"], 64),
            "content_preview": _clip(content, MAX_PREVIEW_CHARS),
            "content_chars": content_chars,
            "content_truncated": content_chars > MAX_PREVIEW_CHARS,
            "summary": _clip(row["summary"] or "", 200),
            "created_at": _clip(row["created_at"] or "", 64),
            "updated_at": _clip(row["updated_at"] or "", 64),
            "importance": float(row["importance"] or 0.0),
            "emotional_impact": float(row["emotional_impact"] or 0.0),
            "access_count": float(row["access_count"] or 0.0),
            "index_status": _clip(row["index_status"] or "", 64),
            "keywords": _clip_list(_decode_json_list(row["keywords_json"]), 12),
            "tags": _clip_list(_decode_json_list(row["tags_json"]), 12),
        }


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _decode_json_list(raw: object) -> list[Any]:
    if not raw:
        return []
    try:
        data = json.loads(str(raw))
    except (TypeError, ValueError, RecursionError):
        return []
    return data if isinstance(data, list) else []


def _decode_json_object(raw: object) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        data = json.loads(str(raw))
    except (TypeError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _clip_list(values: Sequence[Any], limit: int) -> list[str]:
    result: list[str] = []
    for value in values:
        text = _clip(value, 60)
        if text and text not in result:
            result.append(text)
        if len(result) >= limit:
            break
    return result


# ---------------------------------------------------------------------------
# Debug runs, logs, and debug_input channel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DebugRunInfo:
    run_id: str
    kind: str
    relative_path: str
    created_at: str
    character: str
    output_mode: str
    modified_at: str
    argv: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "kind": self.kind,
            "relative_path": self.relative_path,
            "created_at": self.created_at,
            "character": self.character,
            "output_mode": self.output_mode,
            "modified_at": self.modified_at,
            "argv": list(self.argv),
        }


class DebugRunService:
    """Read split debug-run logs without leaving ``debug_runs/``/``test_runs/``."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = project_root(root)

    def _kind_dir(self, kind: str) -> Path:
        if kind not in _DEBUG_RUN_KINDS:
            raise TuiServiceError("invalid debug run kind")
        return ensure_within_root(self.root, self.root / kind)

    def _run_dir(self, run_id: object, *, kind: str | None = None) -> tuple[str, Path]:
        safe_run = _safe_run_id(run_id)
        candidates = [kind] if kind else list(_DEBUG_RUN_KINDS)
        for candidate in candidates:
            directory = ensure_within_root(self.root, self._kind_dir(candidate) / safe_run)
            if directory.is_dir():
                return candidate, directory
        raise TuiServiceError(f"debug run not found: {safe_run}")

    def list_runs(self, *, kind: str | None = None, limit: int = 50) -> list[DebugRunInfo]:
        limit = max(1, min(500, int(limit)))
        kinds = [kind] if kind else list(_DEBUG_RUN_KINDS)
        runs: list[DebugRunInfo] = []
        for current_kind in kinds:
            base = self._kind_dir(current_kind)
            if not base.is_dir():
                continue
            for entry in base.iterdir():
                if not entry.is_dir() or not _SAFE_RUN_ID_RE.fullmatch(entry.name):
                    continue
                try:
                    directory = ensure_within_root(self.root, entry)
                except UnsafePathError:
                    continue
                meta = self._run_metadata(directory)
                try:
                    stat = directory.stat()
                except OSError:
                    continue
                created = str(meta.get("created_at") or "")
                if not created:
                    created = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).astimezone().isoformat()
                argv = meta.get("argv") if isinstance(meta.get("argv"), list) else []
                runs.append(
                    DebugRunInfo(
                        run_id=directory.name,
                        kind=current_kind,
                        relative_path=_relative_posix(self.root, directory),
                        created_at=_clip(created, 64),
                        character=_clip(meta.get("character", ""), 80),
                        output_mode=_clip(meta.get("output_mode", ""), 40),
                        modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).astimezone().isoformat(),
                        argv=tuple(_clip(item, 160) for item in argv[:40]),
                    )
                )
        runs.sort(key=lambda item: item.modified_at, reverse=True)
        return runs[:limit]

    def read_events(
        self,
        run_id: object,
        *,
        stream: str = "all",
        limit: int = 100,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        _kind, directory = self._run_dir(run_id, kind=kind)
        path = self._stream_path(directory, stream)
        if not path.is_file():
            return []
        return [_sanitize_payload(record) for record in _read_jsonl_tail(path, max(1, min(1000, int(limit))))]

    def streams(self, run_id: object, *, kind: str | None = None) -> list[dict[str, Any]]:
        _kind, directory = self._run_dir(run_id, kind=kind)
        result = []
        for name in _DEBUG_STREAMS:
            try:
                path = self._stream_path(directory, name)
            except UnsafePathError:
                path = directory / _DEBUG_STREAMS[name]
            result.append(
                {
                    "stream": name,
                    "exists": path.is_file(),
                    "bytes": path.stat().st_size if path.is_file() else 0,
                }
            )
        return result

    def summary(self, run_id: object, *, kind: str | None = None) -> dict[str, Any]:
        current_kind, directory = self._run_dir(run_id, kind=kind)
        streams: dict[str, dict[str, Any]] = {}
        for name in _DEBUG_STREAMS:
            try:
                path = self._stream_path(directory, name)
            except UnsafePathError:
                path = directory / _DEBUG_STREAMS[name]
            if not path.is_file():
                streams[name] = {"exists": False, "bytes": 0, "lines": 0, "truncated": False, "last_ts": ""}
                continue
            count = _count_lines(path, max_bytes=8_000_000)
            last = _read_jsonl_tail(path, 1)
            streams[name] = {
                "exists": True,
                "bytes": path.stat().st_size,
                "lines": count["lines"],
                "truncated": count["truncated"],
                "last_ts": _clip(last[0].get("ts", ""), 64) if last else "",
            }
        return {
            "run_id": str(run_id),
            "kind": current_kind,
            "relative_path": _relative_posix(self.root, directory),
            "metadata": _sanitize_payload(self._run_metadata(directory), max_chars=500),
            "streams": streams,
        }

    def _run_metadata(self, directory: Path) -> dict:
        try:
            path = ensure_within_root(self.root, directory / "run.json")
        except UnsafePathError:
            return {}
        if not path.is_file():
            return {}
        try:
            data = _read_json_limited(path)
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _stream_path(self, directory: Path, stream: str) -> Path:
        name = str(stream or "all").strip()
        if name.startswith("tool:"):
            tool = _safe_id(name.split(":", 1)[1], label="tool name")
            return ensure_within_root(self.root, directory / "tools" / tool / "events.jsonl")
        relative = _DEBUG_STREAMS.get(name)
        if relative is None:
            raise TuiServiceError(f"unknown debug stream: {name}")
        return ensure_within_root(self.root, directory / relative)


def _count_lines(path: Path, *, max_bytes: int) -> dict[str, Any]:
    try:
        size = path.stat().st_size
        remaining = max(1, int(max_bytes))
        lines = 0
        with path.open("rb") as file:
            while remaining > 0:
                chunk = file.read(min(65536, remaining))
                if not chunk:
                    break
                lines += chunk.count(b"\n")
                remaining -= len(chunk)
    except OSError as exc:
        raise TuiServiceError(f"cannot read debug stream: {path.name}") from exc
    return {"lines": lines, "truncated": size > max_bytes}


@dataclass(frozen=True)
class LogInfo:
    name: str
    size: int
    modified_at: str

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "size": self.size, "modified_at": self.modified_at}


class LogService:
    """List and tail ``logs/*.log`` with credential redaction."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = project_root(root)
        self.logs_dir = ensure_within_root(self.root, self.root / "logs")

    def list_logs(self, *, limit: int = 50) -> list[LogInfo]:
        limit = max(1, min(500, int(limit)))
        if not self.logs_dir.is_dir():
            return []
        infos: list[LogInfo] = []
        for entry in self.logs_dir.iterdir():
            if not entry.is_file() or not _SAFE_LOG_NAME_RE.fullmatch(entry.name):
                continue
            try:
                path = ensure_within_root(self.root, entry)
                stat = path.stat()
            except (UnsafePathError, OSError):
                continue
            infos.append(
                LogInfo(
                    name=entry.name,
                    size=stat.st_size,
                    modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).astimezone().isoformat(),
                )
            )
        infos.sort(key=lambda item: item.modified_at, reverse=True)
        return infos[:limit]

    def tail_lines(self, name: object, *, limit: int = 200) -> list[str]:
        safe_name = _safe_log_name(name)
        path = ensure_within_root(self.root, self.logs_dir / safe_name)
        if not path.is_file():
            raise TuiServiceError(f"log file not found: {safe_name}")
        return [
            _clip(redact_text(line), MAX_LOG_LINE_CHARS)
            for line in _tail_lines(path, max(1, min(2000, int(limit))))
        ]

    def tail(self, name: object, *, limit: int = 200) -> str:
        return "\n".join(self.tail_lines(name, limit=limit))


class DebugInputChannel:
    """The existing local JSONL ``[debug_input]`` inbox/outbox protocol.

    Sending here writes to the runtime's local inbox file.  It is not a QQ,
    web, or shell channel; modes and commands are allowlisted.

    ``speech`` mode simulates one refined STT utterance: the record is written
    to the same inbox and the runtime feeds it through its existing speech
    input path, so it enters the life stream with speech event semantics and
    reaches the normal inline reply turn.  This channel never opens a
    microphone, calls a model, or sends anything off the machine.
    """

    ALLOWED_MODES = ("turn", "event", "speech")
    ALLOWED_COMMANDS = ("cancel", "state")

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = project_root(root)
        source = config if config is not None else _load_merged_toml(self.root)
        section = source.get("debug_input", {}) if isinstance(source, Mapping) else {}
        if not isinstance(section, Mapping):
            section = {}
        inbox_value = str(section.get("inbox") or "data/debug/inbox.jsonl")
        outbox_value = str(section.get("outbox") or "data/debug/outbox.jsonl")
        self.inbox = ensure_within_root(self.root, inbox_value)
        self.outbox = ensure_within_root(self.root, outbox_value)

    @property
    def paths(self) -> dict[str, str]:
        return {
            "inbox": _clip(self.inbox.relative_to(self.root).as_posix(), 200),
            "outbox": _clip(self.outbox.relative_to(self.root).as_posix(), 200),
        }

    def send_text(
        self,
        text: str,
        *,
        mode: str = "turn",
        interrupt: bool = False,
        debug_id: str | None = None,
    ) -> dict[str, Any]:
        value = str(text or "").strip()
        if not value:
            raise ValueError("debug input text must not be empty")
        value = _clip(value, MAX_DEBUG_INPUT_CHARS)
        if not value:
            raise ValueError("debug input text has no visible content")
        mode_value = str(mode or "turn").strip().lower()
        if mode_value not in self.ALLOWED_MODES:
            raise TuiServiceError(f"unsupported debug input mode: {mode_value}")
        identifier = _debug_id(debug_id)
        payload = {
            "mode": mode_value,
            "text": value,
            "debug_id": identifier,
            "interrupt": bool(interrupt),
        }
        _append_jsonl(self.inbox, payload)
        return {"ts": _now_iso(), **payload}

    def send_speech(
        self,
        text: str,
        *,
        interrupt: bool = True,
        debug_id: str | None = None,
    ) -> dict[str, Any]:
        """Queue one simulated STT utterance on the local inbox.

        The runtime treats ``speech`` like a refined STT segment: the text is
        published as user speech and the runtime's existing immediate reply
        turn handles it.  Nothing here records audio, calls an LLM, or reaches
        a network service.
        """

        return self.send_text(
            text,
            mode="speech",
            interrupt=interrupt,
            debug_id=debug_id,
        )

    def send_command(self, command: str) -> dict[str, Any]:
        value = str(command or "").strip().lower()
        if value not in self.ALLOWED_COMMANDS:
            raise TuiServiceError(f"unsupported debug command: {value}")
        identifier = _debug_id(None)
        payload = {"mode": "command", "text": value, "debug_id": identifier}
        _append_jsonl(self.inbox, payload)
        return {"ts": _now_iso(), **payload}

    def read_inbox(self, *, limit: int = 200) -> list[dict[str, Any]]:
        return [
            _sanitize_payload(record)
            for record in _read_jsonl_tail(self.inbox, max(1, min(1000, int(limit))))
        ]

    def read_outbox(self, *, limit: int = 200) -> list[dict[str, Any]]:
        return [
            _sanitize_payload(record)
            for record in _read_jsonl_tail(self.outbox, max(1, min(1000, int(limit))))
        ]


def _debug_id(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return uuid.uuid4().hex[:12]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", text):
        raise TuiServiceError("invalid debug_id")
    return text[:MAX_DEBUG_ID_CHARS]


# ---------------------------------------------------------------------------
# Tool catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolInfo:
    id: str
    name: str
    description: str
    actions: tuple[str, ...]
    needs_prepare_llm: bool
    needs_after_llm: bool
    default_enabled: bool
    module: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "actions": list(self.actions),
            "needs_prepare_llm": self.needs_prepare_llm,
            "needs_after_llm": self.needs_after_llm,
            "default_enabled": self.default_enabled,
            "module": self.module,
        }


class ToolCatalogService:
    """Read ``kokoro/action/tools/*/manifest.toml`` without executing tools."""

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        manifest_dir: str | os.PathLike[str] | None = None,
        default_enabled_actions: Iterable[str] | None = None,
    ) -> None:
        self.root = project_root(root)
        self.manifest_dir = (
            ensure_within_root(self.root, manifest_dir)
            if manifest_dir is not None
            else ensure_within_root(self.root, self.root / "kokoro" / "action" / "tools")
        )
        self._default_enabled = (
            frozenset(default_enabled_actions)
            if default_enabled_actions is not None
            else None
        )

    def catalog(self) -> list[ToolInfo]:
        if not self.manifest_dir.is_dir():
            return []
        defaults = self._defaults()
        tools: list[ToolInfo] = []
        for module_dir in sorted(self.manifest_dir.iterdir(), key=lambda item: item.name):
            if not module_dir.is_dir():
                continue
            manifest = module_dir / "manifest.toml"
            if not manifest.is_file():
                continue
            try:
                manifest = ensure_within_root(self.root, manifest)
                data = _read_toml(manifest)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            actions = data.get("actions", [])
            if isinstance(actions, str):
                actions = [actions]
            action_names = tuple(
                str(action)
                for action in actions
                if _SAFE_ID_RE.fullmatch(str(action))
            )
            tool_id = str(data.get("id") or data.get("name") or module_dir.name)
            if not _SAFE_ID_RE.fullmatch(tool_id):
                tool_id = _clip(module_dir.name, 64)
            tools.append(
                ToolInfo(
                    id=tool_id,
                    name=_clip(data.get("name", tool_id), 80),
                    description=_clip(data.get("description", ""), 240),
                    actions=action_names,
                    needs_prepare_llm=bool(data.get("needs_prepare_llm", False)),
                    needs_after_llm=bool(data.get("needs_after_llm", False)),
                    default_enabled=any(action in defaults for action in action_names),
                    module=_clip(module_dir.name, 64),
                )
            )
        return tools

    def _defaults(self) -> frozenset[str]:
        if self._default_enabled is not None:
            return self._default_enabled
        try:
            from kokoro.action.tools import DEFAULT_ENABLED_TOOL_ACTIONS

            self._default_enabled = frozenset(DEFAULT_ENABLED_TOOL_ACTIONS)
        except Exception:
            self._default_enabled = frozenset()
        return self._default_enabled


# ---------------------------------------------------------------------------
# Runtime supervisor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeLaunchOptions:
    """Structured CLI options.  No free-form argv is accepted."""

    character: str = "alice"
    output_mode: str = "full"
    no_stt: bool = True
    no_tts: bool = True
    no_portrait: bool = True
    no_screen_watch: bool = True
    debug_input: bool = True
    no_tools: bool = False
    debug_run: bool = False
    debug_run_dir: str = ""
    out_dir: str = ""
    input_file: str = ""
    qq: bool = False
    ticks: int | None = None
    duration_seconds: float | None = None


@dataclass(frozen=True)
class RuntimeStatus:
    running: bool
    pid: int | None
    returncode: int | None
    character: str
    output_mode: str
    log_path: str
    log_open: bool
    started_at: str
    ended_at: str
    argv: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "pid": self.pid,
            "returncode": self.returncode,
            "character": self.character,
            "output_mode": self.output_mode,
            "log_path": self.log_path,
            "log_open": self.log_open,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "argv": list(self.argv),
        }


class RuntimeSupervisor:
    """Own one ``python cli.py`` child process for the TUI.

    No shell, no arbitrary argv: :meth:`build_argv` derives the command from
    :class:`RuntimeLaunchOptions`.  stdout/stderr go to a file under ``logs/``.
    """

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        log_dir: str | os.PathLike[str] | None = None,
        python_executable: str | None = None,
        popen_factory: Any = None,
    ) -> None:
        self.root = project_root(root)
        self.cli_path = self.root / "cli.py"
        self.log_dir = (
            ensure_within_root(self.root, log_dir)
            if log_dir is not None
            else self.root / "logs"
        )
        self.python_executable = python_executable or sys.executable
        if not _PYTHON_EXE_RE.fullmatch(Path(self.python_executable).name):
            raise TuiServiceError("python_executable must be a Python interpreter")
        self._popen_factory = popen_factory or subprocess.Popen
        self._process: Any | None = None
        self._log_handle: Any | None = None
        self._log_path: Path | None = None
        self._options: RuntimeLaunchOptions | None = None
        self._argv: tuple[str, ...] = ()
        self._started_at = ""
        self._ended_at = ""
        self._debug_channel: DebugInputChannel | None = None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def build_argv(self, options: RuntimeLaunchOptions | None = None) -> list[str]:
        opts = options or RuntimeLaunchOptions()
        if opts.output_mode not in _RUNTIME_OUTPUT_MODES:
            raise TuiServiceError(f"unsupported runtime output mode: {opts.output_mode}")
        character = _safe_id(opts.character, label="character id")
        if not self.cli_path.is_file():
            raise TuiServiceError(f"cli.py not found under project root: {self.cli_path}")
        if opts.output_mode == "text":
            if not opts.input_file:
                raise TuiServiceError(
                    "text output mode needs input_file when launched with stdin closed; "
                    "use full or life-debug mode for a live runtime"
                )
        elif opts.input_file:
            raise TuiServiceError("input_file is only valid for text output mode")
        argv = [
            str(self.python_executable),
            str(self.cli_path),
            "--output-mode",
            opts.output_mode,
            "-c",
            character,
        ]
        if opts.no_stt:
            argv.append("--no-stt")
        if opts.no_tts:
            argv.append("--no-tts")
        if opts.no_portrait:
            argv.append("--no-portrait")
        if opts.no_screen_watch:
            argv.append("--no-screen-watch")
        argv.append("--debug-input" if opts.debug_input else "--no-debug-input")
        if opts.no_tools:
            argv.append("--no-tools")
        if opts.qq:
            argv.append("--qq")
        if opts.debug_run:
            argv.append("--debug-run")
        if opts.debug_run_dir:
            if not opts.debug_run:
                raise TuiServiceError("debug_run_dir requires debug_run")
            argv.extend(["--debug-run-dir", str(ensure_within_root(self.root, opts.debug_run_dir))])
        if opts.out_dir:
            if opts.output_mode != "life-debug":
                raise TuiServiceError("out_dir is only valid for life-debug mode")
            argv.extend(["--out-dir", str(ensure_within_root(self.root, opts.out_dir))])
        if opts.input_file:
            input_path = ensure_within_root(self.root, opts.input_file)
            if not input_path.is_file():
                raise TuiServiceError(f"input_file not found: {input_path.name}")
            argv.extend(["--input-file", str(input_path)])
        if opts.ticks is not None:
            if opts.output_mode != "life-debug":
                raise TuiServiceError("ticks is only valid for life-debug mode")
            try:
                ticks = int(opts.ticks)
            except (TypeError, ValueError) as exc:
                raise TuiServiceError("ticks must be an integer") from exc
            if ticks < 0 or ticks > 1_000_000:
                raise TuiServiceError("ticks is out of range")
            argv.extend(["--ticks", str(ticks)])
        if opts.duration_seconds is not None:
            if opts.output_mode != "life-debug":
                raise TuiServiceError("duration_seconds is only valid for life-debug mode")
            try:
                duration = float(opts.duration_seconds)
            except (TypeError, ValueError) as exc:
                raise TuiServiceError("duration_seconds must be a number") from exc
            if not math.isfinite(duration) or duration < 0 or duration > 86_400:
                raise TuiServiceError("duration_seconds must be a finite value in 0..86400")
            argv.extend(["--duration-seconds", str(duration)])
        return argv

    def preflight(self, options: RuntimeLaunchOptions | None = None) -> dict[str, Any]:
        """Validate a launch without spawning anything.

        The TUI can call this before showing a start button, and tests use it
        to confirm configuration errors are reported clearly instead of
        surfacing as a traceback or a silently dead child.
        """

        issues: list[str] = []
        argv: list[str] = []
        try:
            argv = self.build_argv(options)
        except TuiServiceError as exc:
            issues.append(str(exc))
        executable = Path(self.python_executable)
        if not executable.is_file() and shutil.which(self.python_executable) is None:
            issues.append(f"python executable not found: {self.python_executable}")
        if self.log_dir.exists():
            log_dir_ok = self.log_dir.is_dir() and os.access(self.log_dir, os.W_OK)
        else:
            log_dir_ok = self.log_dir.parent.is_dir() and os.access(self.log_dir.parent, os.W_OK)
        if not log_dir_ok:
            issues.append(f"runtime log directory is not writable: {self.log_dir}")
        return {
            "ok": not issues,
            "issues": issues,
            "argv": argv,
            "python_executable": self.python_executable,
            "cli_path": str(self.cli_path),
            "log_dir": _relative_posix(self.root, self.log_dir),
            "log_dir_writable": log_dir_ok,
        }

    def start(self, options: RuntimeLaunchOptions | None = None) -> RuntimeStatus:
        if self.is_running:
            raise RuntimeBusyError("runtime is already running")
        opts = options or RuntimeLaunchOptions()
        if opts.debug_input:
            self._channel()
        argv = self.build_argv(opts)
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise TuiServiceError(
                f"cannot create runtime log directory: {self.log_dir}"
            ) from exc
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self._close_log()
        log_path = ensure_within_root(
            self.root,
            self.log_dir / f"tui-runtime-{opts.character}-{stamp}.log",
        )
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            handle = log_path.open("ab")
        except OSError as exc:
            raise TuiServiceError(f"cannot open runtime log: {log_path.name}") from exc
        try:
            process = self._popen_factory(
                argv,
                cwd=str(self.root),
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=env,
            )
        except (OSError, ValueError) as exc:
            handle.close()
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise TuiServiceError(f"failed to start runtime: {exc}") from exc
        except BaseException:
            handle.close()
            raise
        self._process = process
        self._log_handle = handle
        self._log_path = log_path
        self._options = opts
        self._argv = tuple(argv)
        self._started_at = _now_iso()
        self._ended_at = ""
        return self.status()

    def status(self) -> RuntimeStatus:
        self._refresh()
        return RuntimeStatus(
            running=self.is_running,
            pid=getattr(self._process, "pid", None) if self._process is not None else None,
            returncode=getattr(self._process, "returncode", None) if self._process is not None else None,
            character=_clip(self._options.character, 64) if self._options else "",
            output_mode=self._options.output_mode if self._options else "",
            log_path=_clip(_relative_posix(self.root, self._log_path), 200) if self._log_path else "",
            log_open=self._log_handle is not None,
            started_at=self._started_at,
            ended_at=self._ended_at,
            argv=tuple(_clip(item, 300) for item in self._argv),
        )

    def stop(self, *, timeout: float = 5.0, kill_timeout: float = 2.0) -> RuntimeStatus:
        process = self._process
        if process is None:
            return self.status()
        if process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass
            try:
                process.wait(timeout=max(0.1, float(timeout)))
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except Exception:
                    pass
                try:
                    process.wait(timeout=max(0.1, float(kill_timeout)))
                except subprocess.TimeoutExpired:
                    return self.status()
        self._refresh()
        return self.status()

    def send(
        self,
        text: str,
        *,
        mode: str = "turn",
        interrupt: bool = False,
    ) -> dict[str, Any]:
        if not self.is_running:
            raise RuntimeBusyError("runtime is not running")
        if self._options is not None and not self._options.debug_input:
            raise RuntimeBusyError("runtime was started with debug input disabled")
        return self._channel().send_text(text, mode=mode, interrupt=interrupt)

    def send_speech(
        self,
        text: str,
        *,
        interrupt: bool = True,
    ) -> dict[str, Any]:
        if not self.is_running:
            raise RuntimeBusyError("runtime is not running")
        if self._options is not None and not self._options.debug_input:
            raise RuntimeBusyError("runtime was started with debug input disabled")
        return self._channel().send_speech(text, interrupt=interrupt)

    def send_command(self, command: str) -> dict[str, Any]:
        if not self.is_running:
            raise RuntimeBusyError("runtime is not running")
        if self._options is not None and not self._options.debug_input:
            raise RuntimeBusyError("runtime was started with debug input disabled")
        return self._channel().send_command(command)

    def log_tail(self, *, limit: int = 200) -> str:
        if self._log_path is None or not self._log_path.is_file():
            return ""
        return "\n".join(
            _clip(redact_text(line), MAX_LOG_LINE_CHARS)
            for line in _tail_lines(self._log_path, max(1, min(2000, int(limit))))
        )

    def wait(self, timeout: float | None = None) -> int | None:
        if self._process is None:
            return None
        code = self._process.wait(timeout=timeout)
        self._refresh()
        return code

    def __enter__(self) -> "RuntimeSupervisor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _channel(self) -> DebugInputChannel:
        if self._debug_channel is None:
            self._debug_channel = DebugInputChannel(self.root)
        return self._debug_channel

    def _refresh(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is not None and self._log_handle is not None:
            if not self._ended_at:
                self._ended_at = _now_iso()
            self._close_log()

    def _close_log(self) -> None:
        handle = self._log_handle
        self._log_handle = None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Hub and module-level convenience functions
# ---------------------------------------------------------------------------


@dataclass
class TuiServices:
    """Aggregate of the read-only services a TUI frontend needs."""

    root: Path
    config: ConfigService
    characters: CharacterService
    memory: MemoryService
    debug_runs: DebugRunService
    logs: LogService
    tools: ToolCatalogService
    debug_input: DebugInputChannel
    runtime: RuntimeSupervisor

    @classmethod
    def create(
        cls,
        root: str | os.PathLike[str] | None = None,
        *,
        config: Mapping[str, Any] | None = None,
        default_enabled_actions: Iterable[str] | None = None,
    ) -> "TuiServices":
        base = project_root(root)
        return cls(
            root=base,
            config=ConfigService(base),
            characters=CharacterService(base),
            memory=MemoryService(base),
            debug_runs=DebugRunService(base),
            logs=LogService(base),
            tools=ToolCatalogService(base, default_enabled_actions=default_enabled_actions),
            debug_input=DebugInputChannel(base, config=config),
            runtime=RuntimeSupervisor(base),
        )


def list_characters(root: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    return [item.as_dict() for item in CharacterService(root).list()]


def start_runtime(
    options: RuntimeLaunchOptions | None = None,
    *,
    root: str | os.PathLike[str] | None = None,
    popen_factory: Any = None,
) -> RuntimeSupervisor:
    """Start the supervised ``cli.py`` runtime and return its supervisor.

    This is the supported launcher for callers that do not need the whole
    :class:`TuiServices` hub.  The caller owns shutdown (``supervisor.stop()``
    or use the supervisor as a context manager).
    """

    supervisor = RuntimeSupervisor(root, popen_factory=popen_factory)
    supervisor.start(options)
    return supervisor


def character_config(character_id: object, root: str | os.PathLike[str] | None = None) -> dict:
    return CharacterService(root).config(character_id)


def config_snapshot(root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    return ConfigService(root).snapshot().as_dict()


def memory_search(
    character_id: object,
    query: str,
    *,
    root: str | os.PathLike[str] | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    return MemoryService(root).search(character_id, query, limit=limit)


def debug_runs(root: str | os.PathLike[str] | None = None, *, limit: int = 50) -> list[dict[str, Any]]:
    return [item.as_dict() for item in DebugRunService(root).list_runs(limit=limit)]


def log_names(root: str | os.PathLike[str] | None = None, *, limit: int = 50) -> list[dict[str, Any]]:
    return [item.as_dict() for item in LogService(root).list_logs(limit=limit)]


def tool_catalog(root: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    return [item.as_dict() for item in ToolCatalogService(root).catalog()]
