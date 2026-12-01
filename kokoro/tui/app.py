"""Standard-library terminal UI for Alice.

This module is the presentation layer only.  It never imports a GUI toolkit,
never executes a shell command, and never sends QQ/web messages.  Service
operations are delegated to the service layer:

* Preferred backend: :mod:`kokoro.tui.services` (``TuiServices.create()``).
* Test/alternate backend: any object exposing ``snapshot(...)`` or the
  ``get_dashboard`` / ``get_characters`` / ... getter family.  Optional
  actions are ``start_runtime(...)``, ``stop_runtime()`` and ``close()``;
  optional control methods are ``send_turn``, ``send_event``,
  ``send_speech`` / ``send_text(mode="speech")``, ``send_command``,
  ``read_outbox`` and ``write_config_override``.

Debug input is only sent to a running child process owned by the TUI.  Config
changes are limited to a non-secret dotted-key whitelist, previewed and
confirmed by the user, and written through the service layer's allowlisted
``ConfigService.write_overrides`` (``config/99_tui_overrides.toml``).

``:speech <text>`` (Chinese alias ``:说``) simulates one STT transcript: it is
confirmed by the user, then handed to the running child through
``send_speech`` (or ``send_text(mode="speech")``) so the existing speech input
path and inline reply channel handle it.  The TUI never opens a microphone,
never synthesizes audio, and never calls an external service itself; the
child's configured services may act on the character's own decision.

Rendering uses ANSI escapes and box-drawing tables only when the terminal is
interactive and large enough.  Otherwise the same pages degrade to plain
ASCII text.  Pages never print API keys or complete character private prompts;
config values are redacted defensively even though the service layer already
redacts them.

Entrypoint contract (kept intentionally small)::

    from kokoro.tui.app import run_tui
    run_tui(args)          # args is the shared argparse namespace from cli.py

``run_tui`` is only a frontend hook.  It does not add another CLI entrypoint;
``cli.py`` remains the sole process entry.  The TUI starts a runtime only when
the user explicitly confirms it, through the fixed-argv
``RuntimeLaunchOptions`` path in ``kokoro.tui.services``.

The default landing page is ``characters``: it doubles as a startup wizard that
shows the selected character, how to move the selection, how to start, and what
starting means (character state/memory writes plus configured external
services).  ``Enter`` on the character list selects the highlighted character
and opens the start confirmation; only ``y`` actually starts it, and a
successful start switches to the runtime page.  Cancelling keeps the character
page.  Plain (line-mode) callers get the same guidance and ``:characters`` /
``:select`` / ``:start`` commands.
"""

from __future__ import annotations

import datetime as _datetime
import importlib
import inspect
import json
import os
import re
import shutil
import sys
import time
import tomllib
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, TextIO


VERSION = "1.0"
DEFAULT_WIDTH = 100
DEFAULT_HEIGHT = 30
MIN_WIDTH = 72
MIN_HEIGHT = 18
ALT_SCREEN_ENTER = "\x1b[?1049h\x1b[?25l"
ALT_SCREEN_LEAVE = "\x1b[?25h\x1b[?1049l"
CLEAR_SCREEN = "\x1b[H\x1b[2J"
CLEAR_TO_END = "\x1b[J"

PAGE_KEYS: tuple[str, ...] = (
    "dashboard",
    "characters",
    "runtime",
    "config",
    "memory",
    "events",
    "tools",
    "help",
)
PAGE_LABELS = {
    "dashboard": "仪表盘",
    "characters": "角色",
    "runtime": "运行时",
    "config": "配置",
    "memory": "记忆",
    "events": "事件/日志",
    "tools": "工具",
    "help": "帮助",
}
PAGE_INDEX = {key: index + 1 for index, key in enumerate(PAGE_KEYS)}
DEFAULT_PAGE = "characters"

KEY_PAGE_MAP = {
    "1": "dashboard",
    "2": "characters",
    "3": "runtime",
    "4": "config",
    "5": "memory",
    "6": "events",
    "7": "tools",
    "8": "help",
    "d": "dashboard",
    "c": "characters",
    "v": "runtime",
    "g": "config",
    "m": "memory",
    "e": "events",
    "o": "tools",
    "h": "help",
    "?": "help",
}
COMMAND_PAGE_MAP = {
    "dashboard": "dashboard",
    "dash": "dashboard",
    "home": "dashboard",
    "characters": "characters",
    "character": "characters",
    "chars": "characters",
    "runtime": "runtime",
    "life": "runtime",
    "status": "runtime",
    "config": "config",
    "configuration": "config",
    "settings": "config",
    "memory": "memory",
    "memories": "memory",
    "mem": "memory",
    "events": "events",
    "event": "events",
    "logs": "events",
    "log": "events",
    "tools": "tools",
    "tool": "tools",
    "help": "help",
    "?": "help",
    "h": "help",
    "1": "dashboard",
    "2": "characters",
    "3": "runtime",
    "4": "config",
    "5": "memory",
    "6": "events",
    "7": "tools",
    "8": "help",
}

_PAGE_GETTERS: dict[str, tuple[str, ...]] = {
    "dashboard": ("get_dashboard", "dashboard", "get_status", "status"),
    "characters": ("get_characters", "list_characters", "characters", "characters_list"),
    "runtime": ("get_runtime", "runtime_status", "get_runtime_status", "runtime", "life_status"),
    "config": ("get_config", "config_view", "config_snapshot", "config"),
    "memory": ("get_memory", "list_memories", "memory_items", "memory", "search_memory"),
    "events": ("get_events", "list_events", "events"),
    "logs": ("get_logs", "list_logs", "logs"),
    "tools": ("get_tools", "list_tools", "tool_status", "tools"),
    "health": ("get_health", "health_status", "health"),
}

_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ANSI_KEY_RE = re.compile(r"\x1b(?:\[[0-9;?]*[A-Za-z~]|O[A-Za-z])")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SECRET_TEXT_PATTERNS = (
    (re.compile(r"(?i)(?<![A-Za-z0-9])bearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer ***"),
    (
        re.compile(
            r"(?i)(?<![A-Za-z0-9])(api[_-]?key|secret|password|passwd|authorization|bearer)"
            r"(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
        ),
        r"\1\2***",
    ),
    (
        re.compile(
            r"(?i)(?<![A-Za-z0-9])(token)(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
        ),
        r"\1\2***",
    ),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"), "sk-***"),
    (re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1***@"),
)
_REDACTED = "***"

CONFIG_OVERRIDE_FILE = "config/99_tui_overrides.toml"
STARTUP_WARNING = (
    "LifeRuntime 子进程启动后会读取本地配置，可能连接已配置的外部服务（LLM/TTS/QQ/直播等）"
    "并写入角色记忆；TUI 自身不代为发送 QQ/网络消息。"
)
DEBUG_INPUT_WARNING = (
    "调试输入进入本地 debug_input 队列，可能触发角色动作、工具调用或外部服务；"
    "TUI 不直接发送 QQ/网络消息。"
)
SPEECH_INPUT_WARNING = (
    "这段文本会按语音识别（STT）转写进入 LifeRuntime，并触发现有语音实时回复通道；"
    "回什么由角色自行决定，行动可能使用配置的外部服务（LLM/TTS 等）。"
    "TUI 不接麦克风、不播放语音、不直接发送 QQ/网络消息。"
)

# Only these dotted keys may be written from the TUI.  Deliberately excludes
# everything secret-bearing and every path/URL/endpoint setting.
_SETTABLE_CONFIG: dict[str, str] = {
    "user_name": "string",
    "llm_model": "string",
    "dialogue_model": "string",
    "tts_backend": "string",
    "tts_volume": "number",
    "memory_backend": "string",
    "scene.multi_enabled": "bool",
    "scene.live_enabled": "bool",
    "scene.page_scene_enabled": "bool",
    "dialogue.enabled": "bool",
    "dialogue.log_decisions": "bool",
    "dialogue.max_recent_messages": "integer",
    "dialogue.max_delay_seconds": "number",
    "memory_events.enabled": "bool",
    "memory_events.eval_interval": "integer",
    "inner_stream.reset_on_start": "bool",
    "inner_stream.max_chars": "integer",
    "tool_calling.enabled": "bool",
    "tool_calling.tools": "string array",
    "tool_calling.max_iterations": "integer",
    "tool_calling.tool_timeout": "number",
    "debug_input.enabled": "bool",
    "debug_input.default_mode": "string",
    "debug_input.poll_seconds": "number",
    "life_runtime.enabled": "bool",
    "life_runtime.pool_max_events": "integer",
    "life_runtime.tick_max_tokens": "integer",
    "life_runtime.idle_tick_seconds": "number",
    "life_runtime.min_tick_seconds": "number",
    "life_runtime.max_tick_seconds": "number",
    "aec.enabled": "bool",
    "aec.delay_ms": "integer",
    "aec.ns_level": "integer",
}
_SETTABLE_KEY_PARTS = frozenset(
    {
        "path",
        "paths",
        "dir",
        "dirs",
        "directory",
        "file",
        "files",
        "url",
        "uri",
        "endpoint",
        "endpoints",
        "inbox",
        "outbox",
        "host",
        "port",
        "key",
        "keys",
        "token",
        "tokens",
        "secret",
        "password",
        "passwd",
        "credential",
        "cookie",
        "authorization",
    }
)
_SENSITIVE_VALUE_MARKERS = (
    "config.json",
    ".env",
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "bearer ",
)
_MAX_SETTING_TEXT = 2000
_MAX_SETTING_STRING = 512
_MAX_SETTING_ITEMS = 64


# ---------------------------------------------------------------------------
# Text, width, and table helpers
# ---------------------------------------------------------------------------


def strip_ansi(text: object) -> str:
    """Remove ANSI escape sequences so backend text cannot control the screen."""

    value = _ANSI_OSC_RE.sub("", str(text if text is not None else ""))
    value = _ANSI_ESCAPE_RE.sub("", value)
    return _CONTROL_RE.sub("", value)


def _char_width(char: str) -> int:
    if not char:
        return 0
    if unicodedata.combining(char):
        return 0
    if unicodedata.east_asian_width(char) in ("W", "F"):
        return 2
    return 1


def display_width(text: object) -> int:
    """Visible cell width, accounting for CJK wide characters and escapes."""

    return sum(_char_width(char) for char in strip_ansi(text))


def truncate_display(text: object, width: int, suffix: str = "...") -> str:
    """Trim text to ``width`` terminal cells without splitting wide characters."""

    value = strip_ansi(text)
    if width <= 0:
        return ""
    if display_width(value) <= width:
        return value
    if width <= len(suffix):
        return suffix[:width]
    target = width - len(suffix)
    result: list[str] = []
    used = 0
    for char in value:
        char_width = _char_width(char)
        if used + char_width > target:
            break
        result.append(char)
        used += char_width
    return "".join(result) + suffix


def pad_display(text: object, width: int, align: str = "left") -> str:
    value = truncate_display(text, width)
    gap = max(0, width - display_width(value))
    if align == "right":
        return " " * gap + value
    if align == "center":
        left = gap // 2
        return " " * left + value + " " * (gap - left)
    return value + " " * gap


def one_line(text: object, *, limit: int | None = None, redact: bool = True) -> str:
    value = strip_ansi(text).replace("\r", " ").replace("\n", " ")
    value = " ".join(value.split())
    if redact:
        value = redact_text(value)
    if limit is not None:
        value = truncate_display(value, limit)
    return value


def clean_multiline(text: object) -> str:
    value = strip_ansi(text).replace("\r\n", "\n").replace("\r", "\n")
    return _CONTROL_RE.sub("", value)


def wrap_display(text: object, width: int, *, max_lines: int = 0) -> list[str]:
    """Wrap text by terminal cell width; works for Chinese text without spaces."""

    width = max(1, int(width))
    value = clean_multiline(text)
    lines: list[str] = []
    current: list[str] = []
    current_width = 0
    for char in value:
        if char == "\n":
            lines.append("".join(current).rstrip())
            current = []
            current_width = 0
            continue
        char_width = _char_width(char)
        if current and current_width + char_width > width:
            lines.append("".join(current).rstrip())
            current = []
            current_width = 0
        current.append(char)
        current_width += char_width
    if current or not lines:
        lines.append("".join(current).rstrip())
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = truncate_display(lines[-1] + "...", width)
    return lines


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def is_secret_key(key: object) -> bool:
    """Conservative secret-key detector used as a final UI-side guard."""

    text = str(key or "")
    if not text:
        return False
    normalized = re.sub(r"[^a-z0-9]", "", text.lower())
    if not normalized:
        return False
    if normalized in {
        "key",
        "token",
        "secret",
        "password",
        "passwd",
        "credential",
        "authorization",
        "cookie",
    }:
        return True
    if normalized.endswith(
        ("key", "token", "secret", "password", "passwd", "credential", "cookie")
    ):
        return True
    if any(
        part in normalized
        for part in (
            "apikey",
            "secret",
            "password",
            "passwd",
            "credential",
            "authorization",
            "privatekey",
            "accesskey",
            "refreshtoken",
            "accesstoken",
            "authtoken",
        )
    ):
        return True
    return False


def redact_text(text: object) -> str:
    value = strip_ansi(text)
    for pattern, replacement in _SECRET_TEXT_PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def _redact_url(value: str) -> str:
    if "://" not in value:
        return value
    try:
        from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

        parts = urlsplit(value)
        if not parts.scheme or not parts.netloc:
            return value
        netloc = parts.netloc
        if "@" in netloc:
            host = parts.hostname or ""
            port = f":{parts.port}" if parts.port else ""
            netloc = f"***@{host}{port}"
        query = urlencode(
            [
                (key, _REDACTED if is_secret_key(key) else item)
                for key, item in parse_qsl(parts.query, keep_blank_values=True)
            ],
            doseq=True,
            safe="*",
        )
        return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
    except Exception:
        return value


def redact_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 10:
        return "…"
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if is_secret_key(name):
                result[name] = _REDACTED if item not in (None, "", [], {}) else ""
            else:
                result[name] = redact_value(item, depth=depth + 1)
        return result
    if isinstance(value, (list, tuple, set)):
        return [redact_value(item, depth=depth + 1) for item in value]
    if isinstance(value, str):
        return _redact_url(redact_text(value))
    return value


# ---------------------------------------------------------------------------
# Writable config settings (whitelist + TOML literal validation)
# ---------------------------------------------------------------------------


def _dotted_parts(dotted: str) -> list[str]:
    return str(dotted or "").split(".")


def _setting_key_problem(dotted: str) -> str:
    text = str(dotted or "").strip()
    if not text:
        return "用法: :set <dotted> <TOML字面量>（例如 :set tts_volume 0.8）"
    if _CONTROL_RE.search(text) or any(char in text for char in "\r\n"):
        return "拒绝控制字符或换行。"
    parts = _dotted_parts(text)
    if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", part) for part in parts):
        return f"无效配置键: {one_line(text, limit=60)}"
    if any(is_secret_key(part) or part.lower() in _SETTABLE_KEY_PARTS for part in parts):
        return "拒绝敏感配置键（密钥/路径/URL/端点类请直接编辑本地配置）。"
    if text not in _SETTABLE_CONFIG:
        return f"{one_line(text, limit=60)} 不在可写白名单（:help 查看可写键）。"
    return ""


def _parse_toml_literal(text: str) -> tuple[Any, str]:
    raw = str(text or "")
    if any(char in raw for char in "\r\n") or _CONTROL_RE.search(raw):
        return None, "拒绝控制字符或换行。"
    raw = raw.strip()
    if not raw:
        return None, "缺少 TOML 字面量（字符串请加引号）。"
    if len(raw) > _MAX_SETTING_TEXT:
        return None, "取值过长。"
    try:
        parsed = tomllib.loads("value = " + raw)
    except Exception:
        return None, "无法解析为 TOML 字面量（字符串请加引号）。"
    if set(parsed) != {"value"}:
        return None, "只允许单个 TOML 字面量。"
    return parsed["value"], ""


def _sensitive_value_problem(value: Any) -> str:
    if isinstance(value, str):
        if _CONTROL_RE.search(value) or any(char in value for char in "\r\n"):
            return "拒绝控制字符或换行。"
        lowered = value.lower()
        if any(marker in lowered for marker in _SENSITIVE_VALUE_MARKERS):
            return "拒绝包含敏感信息的取值。"
        if "://" in value:
            return "拒绝 URL 取值（请直接编辑本地配置）。"
        if re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith(("/", "\\")):
            return "拒绝绝对路径取值。"
        if ".." in re.split(r"[\\/]", value):
            return "拒绝包含 .. 的路径取值。"
        if "\\" in value:
            return "拒绝路径取值。"
        if len(value) > _MAX_SETTING_STRING:
            return "字符串过长。"
        return ""
    if isinstance(value, (list, tuple)):
        if len(value) > _MAX_SETTING_ITEMS:
            return "数组过长。"
        for item in value:
            problem = _sensitive_value_problem(item)
            if problem:
                return problem
        return ""
    if isinstance(value, Mapping):
        return "不支持嵌套对象取值。"
    return ""


def _setting_type_problem(kind: str, value: Any) -> str:
    if kind == "bool":
        return "" if isinstance(value, bool) else "需要 TOML 布尔值 true/false。"
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return ""
        return "需要整数。"
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "需要数字。"
        if value != value or value in (float("inf"), float("-inf")):
            return "数字必须有限。"
        return ""
    if kind == "string":
        return "" if isinstance(value, str) else "需要带引号的字符串。"
    if kind == "string array":
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return ""
        return '需要字符串数组，例如 ["a", "b"]。'
    return "未知取值类型。"


def _setting_update(dotted: str, raw_text: str) -> tuple[dict[str, Any] | None, Any, str]:
    """Validate one ``:set`` request and return nested override data."""

    problem = _setting_key_problem(dotted)
    if problem:
        return None, None, problem
    value, problem = _parse_toml_literal(raw_text)
    if problem:
        return None, None, problem
    kind = _SETTABLE_CONFIG[str(dotted).strip()]
    problem = _setting_type_problem(kind, value)
    if problem:
        return None, None, problem
    problem = _sensitive_value_problem(value)
    if problem:
        return None, None, problem
    nested: Any = value
    for part in reversed(_dotted_parts(str(dotted).strip())):
        nested = {part: nested}
    return nested, value, ""


def _nested_lookup(values: Mapping[str, Any], dotted: str) -> Any:
    current: Any = values
    for part in _dotted_parts(dotted):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _toml_display(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_display(item) for item in value) + "]"
    return _format_value(value, 80)


# ---------------------------------------------------------------------------
# Terminal capabilities and key input
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TerminalCapabilities:
    interactive: bool
    ansi: bool
    unicode: bool
    width: int
    height: int
    reason: str = ""


def _stream_isatty(stream: object) -> bool:
    try:
        return bool(getattr(stream, "isatty", lambda: False)())
    except Exception:
        return False


def _terminal_size(environ: Mapping[str, str] | None = None) -> tuple[int, int]:
    env = environ if environ is not None else os.environ
    try:
        columns = int(env.get("COLUMNS", "") or 0)
        lines = int(env.get("LINES", "") or 0)
        if columns > 0 and lines > 0:
            return columns, lines
    except (TypeError, ValueError):
        pass
    try:
        size = shutil.get_terminal_size(fallback=(DEFAULT_WIDTH, DEFAULT_HEIGHT))
        return int(size.columns), int(size.lines)
    except Exception:
        return DEFAULT_WIDTH, DEFAULT_HEIGHT


def _enable_windows_vt(stream: object) -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt

        fileno = getattr(stream, "fileno", None)
        if not callable(fileno):
            return False
        handle = msvcrt.get_osfhandle(int(fileno()))
        kernel32 = ctypes.windll.kernel32
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        enable_vt = 0x0004
        return bool(kernel32.SetConsoleMode(handle, mode.value | enable_vt))
    except Exception:
        return False


def _supports_ansi(stream: object, environ: Mapping[str, str]) -> bool:
    if environ.get("NO_COLOR"):
        return False
    if os.name != "nt":
        return True
    term = str(environ.get("TERM") or "").lower()
    if term and term != "dumb":
        return True
    if environ.get("WT_SESSION") or environ.get("ANSICON") or environ.get("ConEmuANSI"):
        return True
    return _enable_windows_vt(stream)


def detect_capabilities(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    force_plain: bool = False,
) -> TerminalCapabilities:
    """Decide whether the fancy ANSI layout is safe to use."""

    env = environ if environ is not None else os.environ
    input_stream = stdin if stdin is not None else sys.stdin
    output_stream = stdout if stdout is not None else sys.stdout
    width, height = _terminal_size(env)
    encoding = str(getattr(output_stream, "encoding", "") or "").lower()
    unicode_ok = not encoding or "utf" in encoding or "65001" in encoding
    if force_plain:
        return TerminalCapabilities(False, False, unicode_ok, width, height, "forced plain mode")
    if not _stream_isatty(input_stream) or not _stream_isatty(output_stream):
        return TerminalCapabilities(False, False, unicode_ok, width, height, "not an interactive terminal")
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        return TerminalCapabilities(
            False,
            False,
            unicode_ok,
            width,
            height,
            f"terminal too small (need {MIN_WIDTH}x{MIN_HEIGHT})",
        )
    if str(env.get("TERM") or "").lower() == "dumb":
        return TerminalCapabilities(False, False, unicode_ok, width, height, "TERM=dumb")
    if not _supports_ansi(output_stream, env):
        return TerminalCapabilities(False, False, unicode_ok, width, height, "ANSI unavailable")
    return TerminalCapabilities(True, True, unicode_ok, width, height, "")


def _ensure_utf8(stream: TextIO) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if not callable(reconfigure):
        return
    try:
        reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class _WindowsKeyReader:
    def __enter__(self) -> "_WindowsKeyReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read_key(self, timeout: float | None = None) -> str | None:
        try:
            import msvcrt
        except Exception:
            return "CTRL_C"
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            try:
                pressed = msvcrt.kbhit()
            except Exception:
                return "CTRL_C"
            if pressed:
                try:
                    char = msvcrt.getwch()
                except Exception:
                    return "CTRL_C"
                if char in ("\x00", "\xe0"):
                    code = msvcrt.getwch()
                    return {
                        "H": "UP",
                        "P": "DOWN",
                        "K": "LEFT",
                        "M": "RIGHT",
                        "G": "HOME",
                        "O": "END",
                        "I": "PGUP",
                        "Q": "PGDN",
                        "S": "DELETE",
                    }.get(code)
                if char == "\r":
                    return "ENTER"
                if char in ("\x08", "\x7f"):
                    return "BACKSPACE"
                if char == "\x1b":
                    return "ESC"
                if char == "\x03":
                    return "CTRL_C"
                if char == "\t":
                    return "TAB"
                return char
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(0.02)


def _decode_escape_sequence(sequence: str) -> str | None:
    if sequence in ("\x1b[A", "\x1bOA"):
        return "UP"
    if sequence in ("\x1b[B", "\x1bOB"):
        return "DOWN"
    if sequence in ("\x1b[C", "\x1bOC"):
        return "RIGHT"
    if sequence in ("\x1b[D", "\x1bOD"):
        return "LEFT"
    if sequence in ("\x1b[H", "\x1bOH", "\x1b[1~", "\x1b[7~"):
        return "HOME"
    if sequence in ("\x1b[F", "\x1bOF", "\x1b[4~", "\x1b[8~"):
        return "END"
    if sequence in ("\x1b[5~",):
        return "PGUP"
    if sequence in ("\x1b[6~",):
        return "PGDN"
    if sequence in ("\x1b[3~",):
        return "DELETE"
    if sequence == "\x1b":
        return "ESC"
    return None


def _stream_text_keys(text: str) -> list[str]:
    """Split decoded terminal input into one key token per entry."""

    if not text:
        return []
    keys: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\x1b":
            match = _ANSI_KEY_RE.match(text, index)
            if match:
                decoded = _decode_escape_sequence(match.group(0))
                if decoded:
                    keys.append(decoded)
                index = match.end()
                continue
            keys.append("ESC")
            index += 1
            continue
        if char in ("\r", "\n"):
            keys.append("ENTER")
        elif char in ("\x08", "\x7f"):
            keys.append("BACKSPACE")
        elif char == "\x03":
            keys.append("CTRL_C")
        elif char == "\t":
            keys.append("TAB")
        elif char.isprintable():
            keys.append(char)
        index += 1
    return keys


class _PosixKeyReader:
    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self._fd = -1
        self._old_attrs: Any = None
        self._pending: list[str] = []

    def __enter__(self) -> "_PosixKeyReader":
        import termios
        import tty

        self._fd = int(self.stream.fileno())
        self._old_attrs = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._fd < 0 or self._old_attrs is None:
            return
        try:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
        except Exception:
            pass

    def read_key(self, timeout: float | None = None) -> str | None:
        import select

        if self._pending:
            return self._pending.pop(0)
        try:
            ready, _, _ = select.select([self._fd], [], [], timeout)
        except Exception:
            return "CTRL_C"
        if not ready:
            return None
        try:
            data = os.read(self._fd, 16)
        except OSError:
            return "CTRL_C"
        if not data:
            return "CTRL_C"
        text = data.decode("utf-8", errors="replace")
        if text == "\x1b":
            try:
                more, _, _ = select.select([self._fd], [], [], 0.03)
                if more:
                    data += os.read(self._fd, 16)
                    text = data.decode("utf-8", errors="replace")
            except Exception:
                pass
        keys = _stream_text_keys(text)
        if not keys:
            return None
        self._pending.extend(keys[1:])
        return keys[0]


def create_key_reader(stream: TextIO):
    """Return a context manager exposing ``read_key(timeout)``."""

    if os.name == "nt":
        return _WindowsKeyReader()
    return _PosixKeyReader(stream)


# ---------------------------------------------------------------------------
# Backend availability and real service adapter
# ---------------------------------------------------------------------------


def _object_to_dict(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        try:
            return as_dict()
        except Exception:
            pass
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (list, tuple)):
        return [_object_to_dict(item) for item in value]
    try:
        return dict(vars(value))
    except Exception:
        return str(value)


def _safe_error(exc: BaseException) -> str:
    return one_line(f"{type(exc).__name__}: {exc}", limit=240)


def _first(data: Mapping[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        if key in data:
            value = data[key]
            if value not in (None, ""):
                return value
    return default


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _items(data: Any, *keys: str) -> list[Any]:
    if isinstance(data, Mapping):
        for key in keys:
            value = data.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        for key in ("items", "results", "data"):
            value = data.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        return []
    if isinstance(data, (list, tuple)):
        return list(data)
    return []


def _format_time(value: Any) -> str:
    if value in (None, ""):
        return ""
    if isinstance(value, (int, float)):
        number = float(value)
        if number > 10_000_000_000:
            number /= 1000.0
        try:
            return _datetime.datetime.fromtimestamp(number).strftime("%m-%d %H:%M:%S")
        except (OSError, OverflowError, ValueError):
            return str(value)
    text = one_line(value)
    if len(text) >= 19 and text[10:11] in ("T", " "):
        return text[5:19].replace("T", " ")
    return truncate_display(text, 19)


def _format_value(value: Any, limit: int = 90) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (Mapping, list, tuple, set)):
        safe = redact_value(value)
        try:
            text = json.dumps(safe, ensure_ascii=False, default=str, separators=(",", ":"))
        except Exception:
            text = str(safe)
    else:
        text = redact_value(value)
    return truncate_display(one_line(text), limit)


def _count_value(value: Any) -> Any:
    """Collapse collections to their size so summaries never dump their contents."""

    if isinstance(value, (Mapping, list, tuple, set)):
        return len(value)
    return value


def _normalize_event_level(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in ("", "all", "*"):
        return ""
    if text in ("warn", "warning"):
        return "warning"
    if text in ("err", "error", "failed", "failure"):
        return "error"
    if text in ("info", "information"):
        return "info"
    return text


def _fit_widths(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    total_width: int,
    *,
    min_column: int = 3,
) -> list[int]:
    count = len(headers)
    if count == 0:
        return []
    natural: list[int] = []
    for index in range(count):
        values = [display_width(headers[index])]
        values.extend(display_width(row[index]) for row in rows if index < len(row))
        natural.append(max(min_column, min(60, max(values))))
    overhead = count * 3 + 1
    available = max(count * 1, int(total_width) - overhead)
    widths = natural[:]
    while sum(widths) > available:
        widest = max(range(count), key=lambda item: widths[item])
        if widths[widest] <= min_column:
            break
        widths[widest] -= 1
    return widths


def render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    width: int,
    *,
    ansi: bool = False,
    unicode: bool = True,
    highlight: int = -1,
) -> list[str]:
    """Render a compact table that fits ``width`` terminal cells."""

    if not headers:
        return []
    normalized = [
        [one_line(cell) for cell in row]
        for row in rows
    ]
    widths = _fit_widths(headers, normalized, width)
    if not widths:
        return []
    if sum(widths) + len(widths) * 3 + 1 > width:
        # Extremely narrow terminals: fall back to pipe-separated lines.
        return [
            truncate_display(" | ".join(one_line(cell) for cell in row), width)
            for row in [list(headers), *normalized]
        ]
    horizontal = "─" if unicode else "-"
    vertical = "│" if unicode else "|"
    if unicode:
        top = "┌" + "┬".join(horizontal * item for item in widths) + "┐"
        middle = "├" + "┼".join(horizontal * item for item in widths) + "┤"
        bottom = "└" + "┴".join(horizontal * item for item in widths) + "┘"
    else:
        top = "+" + "+".join(horizontal * item for item in widths) + "+"
        middle = top
        bottom = top

    def row_line(cells: Sequence[Any]) -> str:
        values = [
            pad_display(cells[index] if index < len(cells) else "", widths[index])
            for index in range(len(widths))
        ]
        return vertical + vertical.join(f" {value} " for value in values) + vertical

    lines = [paint(top, color="gray", enabled=ansi)]
    header_line = row_line(list(headers))
    lines.append(paint(header_line, bold=True, color="cyan", enabled=ansi))
    lines.append(paint(middle, color="gray", enabled=ansi))
    for index, row in enumerate(normalized):
        line = row_line(row)
        if index == highlight:
            line = paint(line, inverse=True, enabled=ansi)
        lines.append(line)
    lines.append(paint(bottom, color="gray", enabled=ansi))
    return lines


def paint(
    text: str,
    *,
    color: str | None = None,
    bold: bool = False,
    dim: bool = False,
    inverse: bool = False,
    enabled: bool = False,
) -> str:
    if not enabled:
        return text
    codes: list[str] = []
    if bold:
        codes.append("1")
    if dim:
        codes.append("2")
    if inverse:
        codes.append("7")
    palette = {
        "red": "31",
        "green": "32",
        "yellow": "33",
        "blue": "34",
        "magenta": "35",
        "cyan": "36",
        "gray": "90",
        "white": "97",
    }
    if color in palette:
        codes.append(palette[color])
    if not codes:
        return text
    return "\x1b[" + ";".join(codes) + "m" + text + "\x1b[0m"


class UnavailableBackend:
    """Placeholder used when ``kokoro.tui.services`` cannot be imported."""

    def __init__(self, message: str) -> None:
        self.message = redact_text(message)[:300]

    def snapshot(self, **_context: Any) -> dict[str, Any]:
        return {"health": {"ok": False, "message": self.message}}

    def get_health(self) -> dict[str, Any]:
        return {"ok": False, "message": self.message}

    def close(self) -> None:
        return None


def _looks_like_services_hub(value: Any) -> bool:
    config = getattr(value, "config", None)
    characters = getattr(value, "characters", None)
    return (
        callable(getattr(config, "snapshot", None))
        and callable(getattr(characters, "list", None))
        and hasattr(value, "runtime")
    )


class ServicesBackend:
    """Adapter from the real :class:`TuiServices` hub to the TUI protocol.

    The adapter performs composition and small queries.  Memory stays read-only;
    no QQ/web message is sent directly; character prompt fields are never
    exposed.  Config writes go only through
    :meth:`ConfigService.write_overrides` with app-validated, non-secret
    dotted keys, and debug input only reaches the TUI-owned child process.
    """

    def __init__(self, hub: Any, *, stop_on_close: bool = True) -> None:
        self.hub = hub
        self.stop_on_close = stop_on_close
        self._started_runtime = False
        self._closed = False
        self._enabled_actions: set[str] = set()
        self._enabled_actions_known = False
        self._load_enabled_actions()

    # -- small helpers -----------------------------------------------------

    def _load_enabled_actions(self) -> None:
        try:
            snapshot = self.hub.config.snapshot()
            data = _object_to_dict(snapshot)
            values = data.get("values", data) if isinstance(data, Mapping) else {}
            section = values.get("tool_calling", {}) if isinstance(values, Mapping) else {}
            actions = section.get("tools") if isinstance(section, Mapping) else None
            if isinstance(actions, (list, tuple, set)):
                self._enabled_actions = {str(item) for item in actions}
                self._enabled_actions_known = True
            else:
                self._enabled_actions = set()
                self._enabled_actions_known = False
        except Exception:
            self._enabled_actions = set()
            self._enabled_actions_known = False

    def _runtime_status(self) -> dict[str, Any]:
        try:
            status = getattr(self.hub.runtime, "status", None)
            value = status() if callable(status) else status
            return _mapping(_object_to_dict(value))
        except Exception as exc:
            return {"error": _safe_error(exc)}

    def _character_items(self) -> tuple[list[dict[str, Any]], str]:
        try:
            return [_mapping(_object_to_dict(item)) for item in self.hub.characters.list()], ""
        except Exception as exc:
            return [], _safe_error(exc)

    def _config_snapshot(self) -> dict[str, Any]:
        try:
            return _mapping(_object_to_dict(self.hub.config.snapshot()))
        except Exception as exc:
            return {"error": _safe_error(exc)}

    def _memory_snapshot(self, character_id: str, query: str, limit: int) -> dict[str, Any]:
        result: dict[str, Any] = {"query": query, "items": [], "stats": {}}
        try:
            stats = _object_to_dict(self.hub.memory.stats(character_id))
            result["stats"] = _mapping(stats)
        except Exception as exc:
            result["error"] = _safe_error(exc)
        try:
            if query:
                items = self.hub.memory.search(character_id, query, limit=max(1, min(100, limit)))
            else:
                items = self.hub.memory.list_records(character_id, limit=max(1, min(200, limit)))
            result["items"] = [_mapping(_object_to_dict(item)) for item in items]
        except Exception as exc:
            result["error"] = _safe_error(exc)
        return result

    def _run_items(self) -> tuple[list[dict[str, Any]], str]:
        try:
            return [
                _mapping(_object_to_dict(item))
                for item in self.hub.debug_runs.list_runs(limit=40)
            ], ""
        except Exception as exc:
            return [], _safe_error(exc)

    def _events_snapshot(self, run_id: str, stream: str, limit: int) -> dict[str, Any]:
        runs, error = self._run_items()
        chosen = run_id
        if not chosen and runs:
            chosen = str(runs[0].get("run_id") or "")
        result: dict[str, Any] = {
            "runs": runs,
            "run_id": chosen,
            "stream": stream or "all",
            "events": [],
        }
        if error:
            result["error"] = error
            return result
        if not chosen:
            result["error"] = "没有可用的 debug run。"
            return result
        try:
            events = self.hub.debug_runs.read_events(
                chosen,
                stream=stream or "all",
                limit=max(1, min(200, limit)),
            )
            result["events"] = [_mapping(_object_to_dict(item)) for item in events]
        except Exception as exc:
            result["error"] = _safe_error(exc)
        try:
            result["streams"] = [
                _mapping(_object_to_dict(item))
                for item in self.hub.debug_runs.streams(chosen)
            ]
        except Exception:
            result["streams"] = []
        return result

    def _logs_snapshot(self, log_name: str, limit: int) -> dict[str, Any]:
        result: dict[str, Any] = {"logs": [], "name": log_name, "lines": []}
        try:
            logs = [_mapping(_object_to_dict(item)) for item in self.hub.logs.list_logs(limit=50)]
            result["logs"] = logs
            chosen = log_name or (str(logs[0].get("name") or "") if logs else "")
            result["name"] = chosen
            if chosen:
                result["lines"] = list(
                    self.hub.logs.tail_lines(chosen, limit=max(1, min(200, limit)))
                )
        except Exception as exc:
            result["error"] = _safe_error(exc)
        return result

    def _tools_snapshot(self, limit: int) -> dict[str, Any]:
        try:
            items = [_mapping(_object_to_dict(item)) for item in self.hub.tools.catalog()]
        except Exception as exc:
            return {"items": [], "error": _safe_error(exc)}
        for item in items:
            actions = item.get("actions")
            if not self._enabled_actions_known:
                item["enabled"] = None
            elif isinstance(actions, (list, tuple, set)):
                item["enabled"] = any(str(action) in self._enabled_actions for action in actions)
            else:
                item["enabled"] = False
        return {"items": items[: max(1, min(100, limit))]}

    def _dashboard_snapshot(self, character_id: str) -> dict[str, Any]:
        characters, characters_error = self._character_items()
        runtime = self._runtime_status()
        memory: dict[str, Any] = {}
        memory_error = ""
        try:
            memory = _mapping(_object_to_dict(self.hub.memory.stats(character_id)))
        except Exception as exc:
            memory_error = _safe_error(exc)
        config = self._config_snapshot()
        tools = self._tools_snapshot(200)
        logs = []
        logs_error = ""
        try:
            logs = list(self.hub.logs.list_logs(limit=20))
        except Exception as exc:
            logs_error = _safe_error(exc)
        runs, runs_error = self._run_items()
        return {
            "character": character_id,
            "characters": len(characters),
            "characters_error": characters_error,
            "runtime": runtime,
            "memory": memory,
            "memory_error": memory_error,
            "config": config,
            "tools": len(tools.get("items", [])),
            "tools_error": tools.get("error", ""),
            "logs": len(logs),
            "logs_error": logs_error,
            "debug_runs": len(runs),
            "debug_runs_error": runs_error,
            "latest_run": runs[0] if runs else {},
        }

    # -- protocol ----------------------------------------------------------

    def snapshot(
        self,
        *,
        page: str = "dashboard",
        character_id: str = "alice",
        query: str = "",
        level: str = "",
        run_id: str = "",
        stream: str = "all",
        log_name: str = "",
        limit: int = 100,
        **_context: Any,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {}
        errors: list[str] = []
        try:
            if page == "dashboard":
                data["dashboard"] = self._dashboard_snapshot(character_id)
            elif page == "characters":
                items, error = self._character_items()
                data["characters"] = {"items": items, "error": error}
                if error:
                    errors.append(error)
            elif page == "runtime":
                data["runtime"] = {"status": self._runtime_status()}
                if data["runtime"]["status"].get("error"):
                    errors.append(str(data["runtime"]["status"]["error"]))
            elif page == "config":
                config = self._config_snapshot()
                data["config"] = config
                if config.get("error"):
                    errors.append(str(config["error"]))
            elif page == "memory":
                memory = self._memory_snapshot(character_id, query, limit)
                data["memory"] = memory
                if memory.get("error"):
                    errors.append(str(memory["error"]))
            elif page == "events":
                events = self._events_snapshot(run_id, stream, limit)
                data["events"] = events
                if events.get("error"):
                    errors.append(str(events["error"]))
            elif page == "logs":
                logs = self._logs_snapshot(log_name, limit)
                data["logs"] = logs
                if logs.get("error"):
                    errors.append(str(logs["error"]))
            elif page == "tools":
                tools = self._tools_snapshot(limit)
                data["tools"] = tools
                if tools.get("error"):
                    errors.append(str(tools["error"]))
        except Exception as exc:
            errors.append(_safe_error(exc))
        data["health"] = {
            "ok": not errors,
            "backend": "kokoro.tui.services",
            "errors": errors,
        }
        return data

    def runtime_status(self) -> dict[str, Any]:
        return self._runtime_status()

    def config_snapshot(self) -> dict[str, Any]:
        return self._config_snapshot()

    def send_turn(self, text: str = "", **_context: Any) -> dict[str, Any]:
        return _mapping(_object_to_dict(self.hub.runtime.send(str(text), mode="turn")))

    def send_event(self, text: str = "", **_context: Any) -> dict[str, Any]:
        return _mapping(_object_to_dict(self.hub.runtime.send(str(text), mode="event")))

    def send_speech(self, text: str = "", **_context: Any) -> dict[str, Any]:
        """Hand one simulated STT transcript to the runtime's speech path."""

        runtime = self.hub.runtime
        method = getattr(runtime, "send_speech", None)
        if callable(method):
            return _mapping(_object_to_dict(method(str(text))))
        method = getattr(runtime, "send_text", None)
        if callable(method):
            return _mapping(_object_to_dict(method(str(text), mode="speech")))
        return _mapping(_object_to_dict(runtime.send(str(text), mode="speech")))

    def send_text(self, text: str = "", *, mode: str = "turn", **_context: Any) -> dict[str, Any]:
        return _mapping(_object_to_dict(self.hub.runtime.send(str(text), mode=str(mode or "turn"))))

    def send_command(self, command: str = "", **_context: Any) -> dict[str, Any]:
        return _mapping(_object_to_dict(self.hub.runtime.send_command(str(command))))

    def read_outbox(self, *, limit: int = 50, **_context: Any) -> list[dict[str, Any]]:
        return [
            _mapping(_object_to_dict(item))
            for item in self.hub.debug_input.read_outbox(limit=max(1, min(200, int(limit))))
        ]

    def write_config_override(self, values: Mapping[str, Any] | None = None) -> dict[str, Any]:
        target = self.hub.config.write_overrides(dict(values or {}))
        self._load_enabled_actions()
        try:
            path = str(target.relative_to(self.hub.root).as_posix())
        except Exception:
            path = CONFIG_OVERRIDE_FILE
        return {"path": path, "values": redact_value(dict(values or {}))}

    def start_runtime(self, character_id: str = "") -> dict[str, Any]:
        from kokoro.tui.services import RuntimeLaunchOptions

        options = RuntimeLaunchOptions(character=character_id or "alice")
        status = self.hub.runtime.start(options)
        self._started_runtime = True
        return _mapping(_object_to_dict(status))

    def stop_runtime(self) -> dict[str, Any]:
        status = self.hub.runtime.stop()
        self._started_runtime = False
        return _mapping(_object_to_dict(status))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.stop_on_close and self._started_runtime:
            try:
                self.hub.runtime.stop()
            except Exception:
                pass


def _call_factory(factory: Any, args: Any) -> Any:
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory()
    parameters = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]
    has_varargs = any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    )
    if has_varargs or parameters:
        return factory(args)
    return factory()


def _call_with_supported_kwargs(function: Any, kwargs: Mapping[str, Any]) -> Any:
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function()
    parameters = signature.parameters
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return function(**dict(kwargs))
    accepted = {
        name
        for name, parameter in parameters.items()
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return function(**{name: value for name, value in kwargs.items() if name in accepted})


def _load_generic_backend(args: Any) -> Any:
    try:
        module = importlib.import_module("kokoro.tui.backend")
    except Exception as exc:
        return None
    for name in ("create_backend", "build_backend", "make_backend", "get_backend"):
        factory = getattr(module, name, None)
        if callable(factory):
            try:
                return _call_factory(factory, args)
            except Exception as exc:
                return UnavailableBackend(f"backend factory failed: {_safe_error(exc)}")
    for name in ("TuiBackend", "Backend", "BackendService"):
        factory = getattr(module, name, None)
        if isinstance(factory, type):
            try:
                return _call_factory(factory, args)
            except Exception as exc:
                return UnavailableBackend(f"backend init failed: {_safe_error(exc)}")
    candidate = getattr(module, "backend", None)
    if candidate is not None:
        return candidate
    if any(callable(getattr(module, name, None)) for name in ("snapshot", "get_dashboard")):
        return module
    return None


def load_backend(args: Any = None) -> Any:
    """Create the preferred service hub, falling back to a generic backend."""

    root = _arg(args, "tui_root", None) or _arg(args, "root", None)
    try:
        from kokoro.tui.services import TuiServices

        create_kwargs: dict[str, Any] = {"default_enabled_actions": ()}
        if root is not None:
            create_kwargs["root"] = root
        hub = _call_with_supported_kwargs(TuiServices.create, create_kwargs)
        return ServicesBackend(hub)
    except Exception as exc:
        service_error = _safe_error(exc)
    generic = _load_generic_backend(args)
    if generic is not None:
        return generic
    return UnavailableBackend(
        "TUI service layer unavailable: "
        + service_error
        + " (expected kokoro.tui.services.TuiServices)"
    )


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------


def _arg(args: Any, name: str, default: Any = None) -> Any:
    if args is None:
        return default
    if isinstance(args, Mapping):
        return args.get(name, default)
    return getattr(args, name, default)


def _is_dangerous_command(command: str) -> bool:
    text = str(command or "").strip().lower()
    if text.startswith("!"):
        return True
    blocked = {
        "!",
        "shell",
        "sh",
        "bash",
        "cmd",
        "powershell",
        "pwsh",
        "exec",
        "execute",
        "system",
        "send",
        "say",
        "qq",
        "curl",
        "wget",
    }
    return text in blocked


class TuiApp:
    """Interactive page renderer and command dispatcher."""

    def __init__(
        self,
        *,
        backend: Any = None,
        character_id: str = "alice",
        initial_page: str = DEFAULT_PAGE,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        capabilities: TerminalCapabilities | None = None,
        refresh_seconds: float = 4.0,
        key_reader: Any = None,
        clock: Any = None,
    ) -> None:
        self.backend = backend if backend is not None else UnavailableBackend("no backend configured")
        if _looks_like_services_hub(self.backend):
            self.backend = ServicesBackend(self.backend)
        self.stdin = stdin if stdin is not None else sys.stdin
        self.stdout = stdout if stdout is not None else sys.stdout
        self.capabilities = capabilities or TerminalCapabilities(
            False, False, True, DEFAULT_WIDTH, DEFAULT_HEIGHT, "plain"
        )
        self.character_id = str(character_id or "alice")
        if initial_page == "logs":
            self.page = "events"
            self.log_mode = "logs"
        else:
            self.page = initial_page if initial_page in PAGE_KEYS else DEFAULT_PAGE
            self.log_mode = "events"
        self.refresh_seconds = max(1.0, float(refresh_seconds or 4.0))
        self._key_reader = key_reader
        self._clock = clock or time.monotonic
        self._snapshot: dict[str, Any] = {}
        self._health: dict[str, Any] = {}
        self._last_error = ""
        self._notice = ""
        self._pending_confirm = ""
        self._pending_debug: dict[str, Any] | None = None
        self._pending_set: dict[str, Any] | None = None
        self._outbox_records: list[dict[str, Any]] = []
        self._outbox_shown = False
        self._scroll = 0
        self._selected = 0
        self._character_items: list[dict[str, Any]] = []
        self._cursor_follows_selection = True
        self._running = True
        self._command_buffer: str | None = None
        self._command_prefix = ":"
        self._memory_query = ""
        self._event_level = ""
        self._run_id = ""
        self._stream = "all"
        self._log_name = ""
        self._closed = False

    # -- lifecycle and refresh --------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self.backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _health_message(self) -> str:
        message = _first(self._health, "message", "detail", "error")
        if message:
            return one_line(redact_text(message), limit=140)
        errors = self._health.get("errors") if isinstance(self._health, Mapping) else None
        if isinstance(errors, (list, tuple)) and errors:
            return one_line(redact_text(errors[0]), limit=140)
        if isinstance(self.backend, UnavailableBackend):
            return one_line(self.backend.message, limit=140)
        return ""

    def _backend_state(self) -> str:
        if isinstance(self.backend, UnavailableBackend):
            return "不可用"
        if not self._has_backend_method(
            "snapshot",
            "get_dashboard",
            "get_characters",
            "get_runtime",
            "get_config",
            "get_memory",
        ):
            return "未连接"
        if self._health and self._health.get("ok") is False:
            return "异常"
        if self._health and self._health.get("ok") is True:
            return "正常"
        return "异常" if self._last_error else "正常"

    def _has_backend_method(self, *names: str) -> bool:
        return any(callable(getattr(self.backend, name, None)) for name in names)

    def _filter_kwargs(self, function: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        try:
            signature = inspect.signature(function)
        except (TypeError, ValueError):
            return dict(kwargs)
        parameters = signature.parameters
        if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
            return dict(kwargs)
        accepted = {
            name
            for name, parameter in parameters.items()
            if parameter.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        return {name: value for name, value in kwargs.items() if name in accepted}

    def _call_backend(self, *names: str, default: Any = None, **kwargs: Any) -> Any:
        for name in names:
            function = getattr(self.backend, name, None)
            if not callable(function):
                continue
            try:
                return function(**self._filter_kwargs(function, kwargs))
            except Exception as exc:
                self._last_error = one_line(
                    redact_text(f"{name}: {_safe_error(exc)}"), limit=240
                )
                return default
        return default

    def _backend_context(self) -> dict[str, Any]:
        return {
            "page": "logs" if self.page == "events" and self.log_mode == "logs" else self.page,
            "character_id": self.character_id,
            "query": self._memory_query,
            "level": self._event_level,
            "run_id": self._run_id,
            "stream": self._stream,
            "log_name": self._log_name,
            "limit": 100,
        }

    def _page_value(self, page: str) -> Any:
        if page in self._snapshot:
            return self._snapshot[page]
        names = _PAGE_GETTERS.get(page, ())
        if not names:
            return None
        sentinel = object()
        value = self._call_backend(*names, default=sentinel, **self._backend_context())
        if value is sentinel:
            for name in names:
                attribute = getattr(self.backend, name, None)
                if attribute is not None and not callable(attribute):
                    value = attribute
                    break
            else:
                return None
        self._snapshot[page] = value
        return value

    # -- character selection (landing wizard) -----------------------------

    def _load_characters(self) -> list[dict[str, Any]]:
        """Refresh the character cursor list from the characters page data."""

        data = self._page_value("characters")
        if data is None:
            return self._character_items
        items: list[dict[str, Any]] = []
        for item in _items(data, "characters", "items", "results"):
            entry = _mapping(item)
            items.append(entry if entry else {"id": one_line(item, limit=40)})
        self._character_items = items
        return items

    def _sync_character_cursor(self) -> None:
        items = self._character_items
        if not items:
            self._selected = 0
            return
        if self._cursor_follows_selection:
            for index, item in enumerate(items):
                if str(_first(item, "id", "character_id", "name") or "") == self.character_id:
                    self._selected = index
                    return
        self._selected = max(0, min(len(items) - 1, self._selected))

    def _selected_character(self) -> dict[str, Any] | None:
        items = self._character_items
        if not items:
            return None
        return items[max(0, min(len(items) - 1, self._selected))]

    def _character_label(self, item: Mapping[str, Any] | None) -> str:
        if not item:
            return self.character_id
        character = one_line(redact_text(_first(item, "id", "character_id", "name")), limit=40)
        name = one_line(redact_text(_first(item, "name", "display_name")), limit=40)
        if character and name and name != character:
            return f"{character}（{name}）"
        return character or name or self.character_id

    def _move_character(self, delta: int) -> None:
        items = self._load_characters()
        maximum = max(0, len(items) - 1)
        self._selected = max(0, min(maximum, self._selected + delta))
        self._cursor_follows_selection = False
        if items:
            self._notice = (
                f"高亮 {self._selected + 1}/{len(items)}: "
                f"{self._character_label(self._selected_character())}；"
                "Enter 选择并弹出启动确认，S 直接启动"
            )

    def _activate_visible_character(self) -> None:
        """Enter on the list: select the highlighted character, then ask to start."""

        items = self._load_characters()
        if not items:
            self._notice = (
                "没有可选角色；请确认 characters/<角色>/<角色>.json 存在后按 r 刷新，"
                "或检查 kokoro.tui.services 是否可用。"
            )
            return
        item = self._selected_character()
        value = _first(item or {}, "id", "character_id", "name")
        if not str(value or "").strip():
            self._notice = "高亮角色缺少 id；请用 :select <角色id> 选择。"
            return
        self.select_character(str(value))
        self.request_action("start")

    def _start_failure_text(self, detail: str) -> str:
        """Turn a start failure into a next step a human can act on."""

        text = one_line(redact_text(detail), limit=160)
        lowered = text.lower()
        if "already running" in lowered or "busy" in lowered:
            step = "运行时已在运行：先按 x 或输入 :stop 停止，再启动其他角色。"
        elif "cli.py not found" in lowered:
            step = "找不到 cli.py：请从 Alice 项目根目录运行 python cli.py --tui。"
        elif "character not found" in lowered:
            step = "角色目录不存在：回到角色页（2）选择列表中的角色，或检查 characters/<id>/。"
        elif "log" in lowered or "permission" in lowered or "writable" in lowered:
            step = "无法写入 logs/：检查目录权限和磁盘空间，然后按 S 重试。"
        elif "not found" in lowered or "python executable" in lowered:
            step = "Python 解释器不可用：检查虚拟环境后重新运行 python cli.py --tui。"
        else:
            step = "请检查 config/ 与 logs/ 后按 S 重试；详细日志在 logs/tui-runtime-*.log。"
        return f"启动失败（角色 {self.character_id}）。下一步：{step} 详情：{text}"

    def _health_value(self) -> None:
        if isinstance(self._health, dict) and self._health:
            return
        value = self._call_backend(
            *_PAGE_GETTERS["health"],
            default=None,
            **self._backend_context(),
        )
        if isinstance(value, Mapping):
            self._health = dict(value)
        elif value is not None:
            self._health = {"ok": bool(value)}

    def refresh(self) -> None:
        self._last_error = ""
        context = self._backend_context()
        raw = self._call_backend(
            "snapshot",
            "get_snapshot",
            "state_snapshot",
            default=None,
            **context,
        )
        if isinstance(raw, Mapping):
            data = dict(raw)
            had_pages = isinstance(data.get("pages"), Mapping)
            nested = data.get("pages")
            if had_pages:
                data.update(nested)
                data.pop("pages", None)
            page_value = data.get(context["page"])
            page_shaped = context["page"] in data and not isinstance(
                page_value, (str, int, float, bool, type(None))
            )
            if had_pages or page_shaped:
                self._snapshot = data
            else:
                self._snapshot = {context["page"]: data}
                health = data.get("health")
                if isinstance(health, Mapping):
                    self._snapshot["health"] = health
        elif raw is not None:
            self._snapshot = {context["page"]: raw}
        else:
            self._snapshot = {}
        health = self._snapshot.get("health")
        self._health = dict(health) if isinstance(health, Mapping) else {}
        self._health_value()
        self._page_value(context["page"])
        if self.page == "events" and self.log_mode == "logs":
            self._page_value("logs")
        if self.page == "characters" or not self._character_items:
            self._load_characters()
        self._sync_character_cursor()

    # -- runtime / debug_input helpers ------------------------------------

    def _runtime_status_now(self) -> dict[str, Any]:
        sentinel = object()
        raw = self._call_backend(
            "runtime_status",
            "get_runtime_status",
            "get_runtime",
            default=sentinel,
        )
        data: Any = raw if raw is not sentinel and raw is not None else None
        if data is None:
            snapshot = self._call_backend(
                "snapshot",
                default=None,
                page="runtime",
                character_id=self.character_id,
                query="",
                level="",
                run_id="",
                stream="all",
                log_name="",
                limit=20,
            )
            if isinstance(snapshot, Mapping):
                data = snapshot.get("runtime", snapshot)
        mapping = _mapping(_object_to_dict(data))
        status = mapping.get("status")
        if isinstance(status, Mapping):
            return dict(status)
        nested = mapping.get("runtime")
        if isinstance(nested, Mapping):
            return dict(nested)
        return mapping

    @staticmethod
    def _status_running(status: Mapping[str, Any]) -> bool:
        state = str(status.get("state") or status.get("status") or "").strip().lower()
        return bool(status.get("running")) or state in ("running", "started", "on", "active")

    def _runtime_gate(self) -> dict[str, Any] | None:
        """Return the running child status, or block with a notice."""

        status = self._runtime_status_now()
        if not self._status_running(status):
            self._notice = "本 TUI 管理的 LifeRuntime 子进程未运行；请先 :start（需确认）。"
            return None
        running_character = str(status.get("character") or "").strip()
        if running_character and running_character != self.character_id:
            self._notice = (
                f"运行角色 {running_character} 与所选角色 {self.character_id} 不一致；"
                f"请先 :stop，再 :select {running_character} 或重新启动。"
            )
            return None
        return status

    def _config_values_now(self) -> dict[str, Any]:
        sentinel = object()
        data = self._call_backend(
            "config_snapshot", "get_config", "config_view", default=sentinel
        )
        if data is sentinel or data is None:
            data = self._call_backend(
                "snapshot",
                default=None,
                page="config",
                character_id=self.character_id,
                query="",
                level="",
                run_id="",
                stream="all",
                log_name="",
                limit=20,
            )
        if data is None:
            data = self._page_value("config")
        mapping = _mapping(_object_to_dict(data))
        values = mapping.get("values")
        if isinstance(values, Mapping):
            return dict(values)
        return mapping

    def _current_setting(self, dotted: str) -> Any:
        return _nested_lookup(self._config_values_now(), dotted)

    def _request_config_set(self, argument: str) -> None:
        parts = str(argument or "").split(None, 1)
        if len(parts) < 2:
            self._notice = "用法: :set <dotted> <TOML字面量>（:help 查看白名单）"
            return
        dotted = parts[0].strip()
        nested, value, problem = _setting_update(dotted, parts[1])
        if problem or nested is None:
            self._notice = f"拒绝写入: {problem}"
            return
        old_value = self._current_setting(dotted)
        old_text = "（未设置）" if old_value is None else _toml_display(old_value)
        new_text = _toml_display(value)
        self._pending_set = {
            "dotted": dotted,
            "value": value,
            "nested": nested,
            "old": old_text,
            "new": new_text,
        }
        self._pending_debug = None
        self._pending_confirm = "set"
        self.page = "config"
        self.log_mode = "events"
        self._scroll = 0
        self._snapshot = {}
        self.refresh()
        self._notice = (
            f"待确认: {dotted}: {old_text} → {new_text}；只写 {CONFIG_OVERRIDE_FILE}，"
            "需重启 LifeRuntime 生效。按 y 确认，其他取消。"
        )

    def _commit_pending_setting(self) -> None:
        payload = self._pending_set
        self._pending_set = None
        if not payload:
            self._notice = "没有待写入的配置覆盖。"
            return
        dotted = str(payload.get("dotted") or "")
        self._last_error = ""
        sentinel = object()
        result = self._call_backend(
            "write_config_override",
            "write_overrides",
            "set_config",
            default=sentinel,
            values=payload.get("nested") or {},
        )
        if self._last_error:
            self._notice = f"写入配置失败: {self._last_error}"
            return
        if result is sentinel:
            self._notice = "后端未提供配置覆盖写入接口；未写入任何文件。"
            return
        path = CONFIG_OVERRIDE_FILE
        if isinstance(result, Mapping):
            path = str(result.get("path") or path)
        self._snapshot = {}
        self.refresh()
        self._notice = (
            f"已写入 {path}: {dotted} = {payload.get('new')}（原 {payload.get('old')}）；"
            "需重启 LifeRuntime 生效。"
        )

    def _request_debug_input(self, mode: str, text: str) -> None:
        mode = str(mode or "turn").strip().lower()
        value = strip_ansi(text or "").strip()
        if not value:
            usage = "用法: :说 <文本>（同 :speech <文本>）" if mode == "speech" else f"用法: :{mode} <文本>"
            self._notice = usage
            return
        if self._runtime_gate() is None:
            return
        self._pending_debug = {"mode": mode, "text": value}
        self._pending_set = None
        self._pending_confirm = "debug"
        if mode == "speech":
            self._notice = (
                f"确认按语音识别转写递交「{one_line(value, limit=24)}」？"
                "详见下方提示，y/N"
            )
        else:
            self._notice = f"确认递交 {mode} 调试输入？{DEBUG_INPUT_WARNING} y/N"

    def _commit_pending_debug_input(self) -> None:
        payload = self._pending_debug
        self._pending_debug = None
        if not payload:
            self._notice = "没有待递交的调试输入。"
            return
        mode = str(payload.get("mode") or "turn")
        if self._runtime_gate() is None:
            return
        if mode == "speech":
            method_names = ("send_speech", "send_text")
        elif mode == "turn":
            method_names = ("send_turn",)
        else:
            method_names = ("send_event",)
        method_names = (*method_names, "send_debug_input", "send")
        self._last_error = ""
        sentinel = object()
        result = self._call_backend(
            *method_names,
            default=sentinel,
            text=str(payload.get("text") or ""),
            mode=mode,
        )
        if self._last_error:
            self._notice = f"递交调试输入失败: {self._last_error}"
            return
        if result is sentinel:
            self._notice = "后端未提供调试输入接口；未发送。"
            return
        mapping = _mapping(_object_to_dict(result))
        debug_id = str(mapping.get("debug_id") or "")
        suffix = f"（debug_id {debug_id}）" if debug_id else ""
        if mode == "speech":
            self._notice = (
                f"已按语音识别转写递交{suffix}；已进入现有语音实时回复通道，"
                "回什么由角色自行决定，可能使用配置的外部服务。"
            )
        else:
            self._notice = (
                f"已递交 {mode} 调试输入{suffix}；后续动作由运行时决定，可能触发工具或外部服务。"
            )
        self.refresh()

    def _send_control_command(self, command: str) -> None:
        if self._runtime_gate() is None:
            return
        self._last_error = ""
        sentinel = object()
        result = self._call_backend(
            "send_command",
            "send_debug_command",
            default=sentinel,
            command=command,
        )
        if self._last_error:
            self._notice = f"发送控制命令失败: {self._last_error}"
            return
        if result is sentinel:
            self._notice = "后端未提供调试控制命令接口；未发送。"
            return
        mapping = _mapping(_object_to_dict(result))
        debug_id = str(mapping.get("debug_id") or "")
        suffix = f"（debug_id {debug_id}）" if debug_id else ""
        self._notice = f"已发送控制命令 {command}{suffix}；结果会写入 debug_input outbox。"
        self.refresh()

    def _show_outbox(self, argument: str) -> None:
        if self._runtime_gate() is None:
            return
        limit = 20
        raw_limit = str(argument or "").strip()
        if raw_limit:
            try:
                limit = max(1, min(200, int(raw_limit)))
            except ValueError:
                self._notice = "用法: :outbox [1-200]"
                return
        self._last_error = ""
        sentinel = object()
        result = self._call_backend(
            "read_outbox",
            "debug_outbox",
            "outbox",
            default=sentinel,
            limit=limit,
        )
        if self._last_error:
            self._notice = f"读取 outbox 失败: {self._last_error}"
            return
        if result is sentinel:
            self._notice = "后端未提供 outbox 读取接口。"
            return
        records = _items(result, "items", "records", "events")
        self._outbox_records = [_mapping(_object_to_dict(item)) for item in records]
        self._outbox_shown = True
        self.page = "runtime"
        self.log_mode = "events"
        self._scroll = 0
        self.refresh()
        self._notice = f"outbox 最近 {len(self._outbox_records)} 条（上限 {limit}）；显示在运行时页。"

    # -- page and command state -------------------------------------------

    def set_page(self, page: str, *, refresh: bool = True) -> None:
        key = str(page or "").strip().lower()
        if key == "logs":
            self.log_mode = "logs"
            key = "events"
        elif key == "events":
            self.log_mode = "events"
        if key not in PAGE_KEYS:
            self._notice = f"未知页面: {one_line(page, limit=40)}"
            return
        self.page = key
        self._scroll = 0
        self._selected = 0
        self._cursor_follows_selection = True
        self._notice = ""
        if refresh:
            self.refresh()

    def select_character(self, character_id: str) -> None:
        value = str(character_id or "").strip()
        if not value:
            self._notice = "用法: :select <角色 id>"
            return
        self.character_id = value
        self._cursor_follows_selection = True
        self._selected = 0
        self._snapshot = {}
        self.refresh()
        notice = (
            f"已选择角色: {value}；Enter 可弹出启动确认，S 或 :start 直接启动，"
            "2 回到角色页。"
        )
        status = self._runtime_status_now()
        if self._status_running(status):
            running_character = str(status.get("character") or "").strip()
            if running_character and running_character != value:
                notice += (
                    f"；运行中的子进程仍是 {running_character}，控制命令已禁用，"
                    ":stop 后重新启动才会切换。"
                )
        self._notice = notice

    def request_action(self, action: str) -> None:
        if action == "start":
            status = self._runtime_status_now()
            if self._status_running(status):
                running_character = str(status.get("character") or "未知")
                self._notice = (
                    f"LifeRuntime 已在运行（角色 {running_character}）；"
                    "如需更换角色，请先按 x 或输入 :stop 停止，再按 S / :start。"
                )
                return
            self._pending_confirm = "start"
            self._pending_set = None
            self._pending_debug = None
            self._notice = (
                f"确认启动角色 {self.character_id} 的 LifeRuntime？"
                "启动后会在后台运行 cli.py，读写该角色的状态与记忆，"
                "并连接 config/ 中已配置的外部服务（LLM/TTS/QQ/直播等）。"
                "按 y 确认，其他键取消；不会自动启动。"
            )
        elif action == "stop":
            self._pending_confirm = "stop"
            self._notice = "确认停止 LifeRuntime？y/N"
        else:
            self._notice = f"未知操作: {action}"

    def _action_label(self, action: str) -> str:
        return {
            "start": "启动 LifeRuntime",
            "stop": "停止 LifeRuntime",
            "debug": "递交调试输入",
            "set": "写入配置覆盖",
        }.get(action, "执行操作")

    def _perform_action(self, action: str) -> None:
        if action == "set":
            self._commit_pending_setting()
            return
        if action == "debug":
            self._commit_pending_debug_input()
            return
        if action == "start":
            self._start_runtime()
            return
        if action == "stop":
            method_names = ("stop_runtime", "stop_life", "stop")
        else:
            self._notice = f"未知操作: {action}"
            return
        if not self._has_backend_method(*method_names):
            self._notice = "后端未提供停止接口；请检查 kokoro.tui.services 后重启 cli.py --tui。"
            return
        self._last_error = ""
        result = self._call_backend(
            *method_names,
            default=None,
            character_id=self.character_id,
        )
        if self._last_error:
            self._notice = (
                f"停止失败：{self._last_error} 下一步：按 x 或 :stop 重试；"
                "必要时退出 TUI 并手动结束残留的 cli.py 进程。"
            )
            return
        summary = self._result_summary(result)
        self._notice = (
            "已停止 LifeRuntime"
            + (f": {summary}" if summary else "")
            + "；按 S 或 :start 可重新启动。"
        )
        self.refresh()

    def _start_runtime(self) -> None:
        """Start the TUI-owned child, then open the runtime page."""

        method_names = ("start_runtime", "start_life", "start")
        if not self._has_backend_method(*method_names):
            self._notice = "后端未提供启动接口；请检查 kokoro.tui.services 后重启 cli.py --tui。"
            return
        character = self.character_id
        self._last_error = ""
        result = self._call_backend(*method_names, default=None, character_id=character)
        if self._last_error:
            self._notice = self._start_failure_text(self._last_error)
            return
        data = _mapping(_object_to_dict(result))
        if data.get("ok") is False or data.get("running") is False or data.get("error"):
            detail = _first(data, "error", "message", "detail") or "后端返回未运行状态"
            self._notice = self._start_failure_text(str(detail))
            return
        running_character = str(data.get("character") or character)
        pid = data.get("pid")
        suffix = f"，PID {pid}" if pid not in (None, "") else ""
        self.page = "runtime"
        self.log_mode = "events"
        self._scroll = 0
        self._snapshot = {}
        self.refresh()
        self._notice = (
            f"已启动角色 {running_character} 的 LifeRuntime{suffix}；已切换到运行时页。"
            "x 或 :stop 停止；:outbox 查看回执；子进程日志在 logs/tui-runtime-*.log。"
        )

    def _result_summary(self, result: Any) -> str:
        data = _object_to_dict(result)
        if isinstance(data, Mapping):
            message = _first(data, "message", "detail")
            if message not in (None, ""):
                return one_line(redact_text(message), limit=100)
            if "running" in data:
                return "运行中" if data.get("running") else "已停止"
            value = _first(data, "status", "state", "returncode", "pid")
            if value not in (None, ""):
                return one_line(redact_text(value), limit=100)
            return ""
        if isinstance(data, bool):
            return "成功" if data else "失败"
        if data is None:
            return ""
        return one_line(redact_text(data), limit=100)

    def execute_command(self, line: str) -> None:
        text = str(line or "").strip()
        if self._pending_confirm:
            action = self._pending_confirm
            self._pending_confirm = ""
            if text.lower() in ("y", "yes", "是", "确认"):
                self._perform_action(action)
            else:
                self._pending_set = None
                self._pending_debug = None
                if action == "start":
                    self._notice = self._cancel_start_text()
                else:
                    self._notice = "已取消。"
            return
        if text.startswith("/"):
            self._memory_query = text[1:].strip()
            self.page = "memory"
            self.log_mode = "events"
            self._scroll = 0
            self._notice = ""
            self.refresh()
            return
        if text.startswith(":"):
            text = text[1:].strip()
        if not text:
            return
        if text.startswith("!"):
            self._notice = "安全边界：TUI 不执行 shell 或任意命令。"
            return
        parts = text.split(None, 1)
        command = parts[0].strip().lower()
        argument = parts[1].strip() if len(parts) > 1 else ""
        if _is_dangerous_command(command):
            self._notice = "安全边界：TUI 不执行外部命令，也不发送 QQ/网络消息。"
            return
        if command == "turn":
            self._request_debug_input("turn", argument)
            return
        if command == "event" and argument:
            self._request_debug_input("event", argument)
            return
        if command in ("speech", "说"):
            self._request_debug_input("speech", argument)
            return
        if command in ("cancel", "state"):
            self._send_control_command(command)
            return
        if command == "outbox":
            self._show_outbox(argument)
            return
        if command in ("set", "setting"):
            self._request_config_set(argument)
            return
        if command in ("q", "quit", "exit", "退出"):
            self._running = False
            return
        if command in ("refresh", "reload", "r"):
            self._notice = "已刷新。"
            self.refresh()
            return
        if command in ("j", "down", "+"):
            self._scroll += 1
            return
        if command in ("k", "up", "-"):
            self._scroll = max(0, self._scroll - 1)
            return
        if command in ("pgdn", "pagedown", "more"):
            self._scroll += 10
            return
        if command in ("pgup", "pageup", "less"):
            self._scroll = max(0, self._scroll - 10)
            return
        if command in ("home", "top"):
            self._scroll = 0
            return
        if command in ("end", "bottom"):
            self._scroll = 10**9
            return
        if command in ("select", "character"):
            self.select_character(argument)
            return
        if command in ("start", "s"):
            self.request_action("start")
            return
        if command in ("stop", "kill", "x"):
            self.request_action("stop")
            return
        if command in ("query", "search"):
            self._memory_query = argument
            self.page = "memory"
            self._scroll = 0
            self.refresh()
            return
        if command in ("run", "debug-run", "debug_run"):
            self._run_id = argument
            self.page = "events"
            self.log_mode = "events"
            self._scroll = 0
            self.refresh()
            return
        if command in ("stream",):
            self._stream = argument or "all"
            self.page = "events"
            self.log_mode = "events"
            self._scroll = 0
            self.refresh()
            return
        if command in ("log",):
            self._log_name = argument
            self.page = "events"
            self.log_mode = "logs"
            self._scroll = 0
            self.refresh()
            return
        if command in ("filter", "level"):
            self._event_level = _normalize_event_level(argument)
            self.page = "events"
            self.log_mode = "events"
            self._scroll = 0
            self.refresh()
            return
        if command in ("page", "goto"):
            self.set_page(argument)
            return
        page = COMMAND_PAGE_MAP.get(command)
        if page:
            if command in ("logs", "log"):
                self.log_mode = "logs"
            elif command in ("events", "event"):
                self.log_mode = "events"
            self.page = page
            self._scroll = 0
            self._selected = 0
            self._notice = ""
            if page == "memory":
                self._memory_query = argument
            if page == "events":
                if argument.lower() in ("logs", "log"):
                    self.log_mode = "logs"
                else:
                    self._event_level = _normalize_event_level(argument)
            self.refresh()
            if page == "characters" and argument:
                self.select_character(argument)
            return
        self._notice = f"未知命令: {one_line(command, limit=40)}（输入 :help 查看命令）"

    def _move(self, delta: int) -> None:
        if self.page == "characters":
            self._move_character(delta)
            return
        self._scroll = max(0, self._scroll + delta)

    def _toggle_logs(self) -> None:
        if self.page == "events":
            self.log_mode = "logs" if self.log_mode == "events" else "events"
        else:
            self.page = "events"
            self.log_mode = "logs"
        self._scroll = 0
        self.refresh()

    def _cycle_level(self) -> None:
        levels = ("", "info", "warning", "error")
        try:
            index = levels.index(self._event_level)
        except ValueError:
            index = 0
        self._event_level = levels[(index + 1) % len(levels)]
        self.page = "events"
        self.log_mode = "events"
        self._scroll = 0
        self._notice = f"事件过滤: {self._event_level or '全部'}"
        self.refresh()

    def _cancel_start_text(self) -> str:
        page_label = PAGE_LABELS.get(self.page, self.page)
        return (
            f"已取消启动，未启动任何进程；仍在{page_label}页，"
            "Enter 重新选择或按 S / :start 再次启动。"
        )

    def handle_key(self, key: str) -> None:
        if not key:
            return
        if self._pending_confirm:
            action = self._pending_confirm
            self._pending_confirm = ""
            if key.lower() in ("y", "是"):
                self._perform_action(action)
            else:
                self._pending_set = None
                self._pending_debug = None
                if action == "start":
                    self._notice = self._cancel_start_text()
                else:
                    self._notice = "已取消。"
            return
        lower = key.lower()
        self._notice = ""
        if key in KEY_PAGE_MAP:
            self.set_page(KEY_PAGE_MAP[key])
            return
        if lower in KEY_PAGE_MAP and key not in ("j", "k"):
            self.set_page(KEY_PAGE_MAP[lower])
            return
        if key in ("q", "Q"):
            self._running = False
            return
        if key in ("r", "R"):
            self._notice = "已刷新。"
            self.refresh()
            return
        if key in ("j", "DOWN"):
            self._move(1)
            return
        if key in ("k", "UP"):
            self._move(-1)
            return
        if key in ("PGDN", "PAGEDOWN"):
            if self.page == "characters":
                self._move(10)
            else:
                self._scroll += 10
            return
        if key in ("PGUP", "PAGEUP"):
            if self.page == "characters":
                self._move(-10)
            else:
                self._scroll = max(0, self._scroll - 10)
            return
        if key == "HOME":
            if self.page == "characters":
                self._selected = 0
                self._cursor_follows_selection = False
            else:
                self._scroll = 0
            return
        if key == "END":
            if self.page == "characters":
                items = self._load_characters()
                self._selected = max(0, len(items) - 1)
                self._cursor_follows_selection = False
            else:
                self._scroll = 10**9
            return
        if key in ("l", "L"):
            self._toggle_logs()
            return
        if key in ("f", "F"):
            self._cycle_level()
            return
        if key in ("s", "S") and self.page in ("runtime", "characters", "dashboard"):
            self.request_action("start")
            return
        if key in ("x", "X") and self.page in ("runtime", "characters", "dashboard"):
            self.request_action("stop")
            return
        if key == "TAB":
            index = PAGE_KEYS.index(self.page)
            self.set_page(PAGE_KEYS[(index + 1) % len(PAGE_KEYS)])
            return
        if key == "LEFT":
            index = PAGE_KEYS.index(self.page)
            self.set_page(PAGE_KEYS[(index - 1) % len(PAGE_KEYS)])
            return
        if key == "RIGHT":
            index = PAGE_KEYS.index(self.page)
            self.set_page(PAGE_KEYS[(index + 1) % len(PAGE_KEYS)])
            return
        if key in ("ENTER", "\r", "\n") and self.page == "characters":
            self._activate_visible_character()
            return
        if key in ("ESC",):
            self._notice = ""
            self._pending_confirm = ""
            self._pending_set = None
            self._pending_debug = None
            return

    # -- rendering ---------------------------------------------------------

    def _rule(self, width: int, *, ansi: bool, unicode: bool) -> str:
        char = "─" if unicode else "-"
        return paint(char * max(0, width), color="gray", enabled=ansi)

    def _section(self, title: str, width: int, *, ansi: bool, unicode: bool) -> str:
        char = "─" if unicode else "-"
        label = f" {title} "
        remaining = max(0, width - display_width(label))
        return paint(label + char * remaining, bold=True, color="cyan", enabled=ansi)

    def _header_lines(self, width: int, ansi: bool) -> list[str]:
        status = self._backend_state()
        now = _datetime.datetime.now().strftime("%H:%M:%S")
        line = (
            f"Alice TUI {VERSION}  |  页面 {PAGE_LABELS.get(self.page, self.page)}"
            f"  |  角色 {self.character_id}  |  后端 {status}  |  {now}"
        )
        line = truncate_display(line, width)
        result = [paint(line, bold=True, color="cyan", enabled=ansi)]
        second = self._notice or self._last_error or self._health_message()
        if second:
            health_bad = isinstance(self._health, Mapping) and self._health.get("ok") is False
            tone = "red" if self._last_error or health_bad else "yellow"
            result.append(paint(truncate_display(one_line(second, limit=width), width), color=tone, enabled=ansi))
        else:
            result.append("")
        return result

    def _nav_line(self, width: int, ansi: bool) -> str:
        parts: list[str] = []
        for key in PAGE_KEYS:
            label = f"{PAGE_INDEX[key]}:{PAGE_LABELS[key]}"
            if key == self.page:
                label = f"[{label}]"
            parts.append(label)
        text = "  ".join(parts)
        return paint(truncate_display(text, width), color="gray", enabled=ansi)

    def _footer_lines(self, width: int, ansi: bool) -> list[str]:
        if self._command_buffer is not None:
            line = f"{self._command_prefix} {self._command_buffer}_"
            return [paint(truncate_display(line, width), color="yellow", enabled=ansi)]
        if self._pending_confirm:
            pending_mode = str((self._pending_debug or {}).get("mode") or "")
            if self._pending_confirm == "start":
                prompt = (
                    f"确认启动角色 {self.character_id}？按 y 确认，其他键取消"
                    "（取消后留在当前页，不会启动）。"
                )
            elif self._pending_confirm == "debug" and pending_mode == "speech":
                recorded = str((self._pending_debug or {}).get("text") or "")
                prompt = (
                    f"确认按语音识别转写递交「{one_line(recorded, limit=24)}」？"
                    f"{SPEECH_INPUT_WARNING} 按 y 确认，其他键取消。"
                )
                return [
                    paint(truncate_display(line, width), bold=True, color="yellow", enabled=ansi)
                    for line in wrap_display(prompt, width, max_lines=4)
                ]
            else:
                prompt = f"确认{self._action_label(self._pending_confirm)}？按 y 确认，其他键取消。"
            return [paint(truncate_display(prompt, width), bold=True, color="yellow", enabled=ansi)]
        hint = "1-8 页面  j/k 滚动  r 刷新  : 命令  q 退出"
        if self.page == "events":
            hint += "  l 日志/事件  f 过滤"
        elif self.page == "runtime":
            hint += "  s 启动  x 停止  :turn/:event/:speech(:说)/:cancel/:state/:outbox"
        elif self.page == "config":
            hint += "  :set <dotted> <TOML>"
        elif self.page == "characters":
            hint = (
                "j/k 移动  Enter 选择并确认启动  S 启动  x 停止  "
                ":select <id>  :speech <文本>（:说）模拟语音输入"
            )
        elif self.page == "dashboard":
            hint += "  2 启动向导"
        result = [paint(truncate_display(hint, width), color="gray", enabled=ansi)]
        status = self._notice or self._last_error
        if status:
            tone = "red" if self._last_error else "yellow"
            for line in wrap_display(one_line(status, limit=width * 2), width, max_lines=2):
                result.append(paint(line, color=tone, enabled=ansi))
        return result

    def render_screen(self, *, plain: bool = False) -> str:
        caps = self.capabilities
        width = max(20, int(caps.width or DEFAULT_WIDTH))
        if plain:
            width = max(20, min(width, 120))
        height = max(8, int(caps.height or DEFAULT_HEIGHT))
        ansi = bool(caps.ansi and not plain)
        unicode_ok = bool(caps.unicode and not plain)
        header = self._header_lines(width, ansi)
        nav = self._nav_line(width, ansi)
        body = self._render_body(width, ansi, unicode_ok)
        footer = self._footer_lines(width, ansi)
        reserved = len(header) + 1 + 1 + 1 + len(footer)
        body_height = min(max(len(body), 3), 48) if plain else max(3, height - reserved)
        max_scroll = max(0, len(body) - body_height)
        self._scroll = max(0, min(self._scroll, max_scroll))
        visible = body[self._scroll : self._scroll + body_height]
        lines = list(header)
        lines.append(nav)
        lines.append(self._rule(width, ansi=ansi, unicode=unicode_ok))
        lines.extend(visible)
        lines.extend([""] * max(0, body_height - len(visible)))
        lines.append(self._rule(width, ansi=ansi, unicode=unicode_ok))
        lines.extend(footer)
        if plain:
            return "\n".join(truncate_display(line, width) for line in lines) + "\n"
        fitted = [
            line if display_width(line) <= width else truncate_display(line, width)
            for line in lines
        ]
        return "\n".join(fitted) + "\n"

    def _render_body(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        if self.page == "dashboard":
            return self._render_dashboard(width, ansi, unicode_ok)
        if self.page == "characters":
            return self._render_characters(width, ansi, unicode_ok)
        if self.page == "runtime":
            return self._render_runtime(width, ansi, unicode_ok)
        if self.page == "config":
            return self._render_config(width, ansi, unicode_ok)
        if self.page == "memory":
            return self._render_memory(width, ansi, unicode_ok)
        if self.page == "events":
            return self._render_events(width, ansi, unicode_ok)
        if self.page == "tools":
            return self._render_tools(width, ansi, unicode_ok)
        return self._render_help(width, ansi, unicode_ok)

    def _empty_page(self, title: str, width: int, ansi: bool, unicode_ok: bool, message: str) -> list[str]:
        return [
            self._section(title, width, ansi=ansi, unicode=unicode_ok),
            "",
            truncate_display(message, width),
            "",
            "输入 r 刷新，或检查 kokoro.tui.services 是否可用。",
        ]

    def _render_dashboard(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        data = self._page_value("dashboard")
        mapping = _mapping(data)
        if not mapping:
            return self._empty_page("仪表盘", width, ansi, unicode_ok, "尚无仪表盘数据。")
        runtime = _mapping(mapping.get("runtime"))
        memory = _mapping(mapping.get("memory"))
        config = _mapping(mapping.get("config"))
        latest_run = _mapping(mapping.get("latest_run"))
        runtime_state = "运行中" if self._status_running(runtime) else "未运行"
        rows = [
            ["角色", self.character_id],
            ["运行角色", _format_value(runtime.get("character"))],
            ["后端", self._backend_state()],
            ["LifeRuntime", runtime_state],
            ["PID", _format_value(runtime.get("pid"))],
            ["输出模式", _format_value(runtime.get("output_mode"))],
            ["角色数", _format_value(_count_value(mapping.get("characters")))],
            ["记忆总数", _format_value(memory.get("total"))],
            ["记忆可用", _format_value(memory.get("available"))],
            ["配置文件", _format_value(_count_value(config.get("files")))],
            ["工具数", _format_value(_count_value(mapping.get("tools")))],
            ["日志文件", _format_value(_count_value(mapping.get("logs")))],
            ["Debug runs", _format_value(_count_value(mapping.get("debug_runs")))],
            ["最新 run", _format_value(latest_run.get("run_id"))],
        ]
        lines = [self._section("仪表盘", width, ansi=ansi, unicode=unicode_ok)]
        lines.extend(render_table(["项目", "值"], rows, width, ansi=ansi, unicode=unicode_ok))
        errors = []
        for key in ("characters_error", "tools_error", "logs_error", "debug_runs_error", "memory_error"):
            if mapping.get(key):
                errors.append(str(mapping[key]))
        if memory.get("error"):
            errors.append(str(memory["error"]))
        if config.get("error"):
            errors.append(str(config["error"]))
        if errors:
            lines.append("")
            detail = one_line(redact_text(errors[0]), limit=max(10, width - 18))
            lines.append(paint(truncate_display("部分数据不可用: " + detail, width), color="red", enabled=ansi))
        lines.append("")
        lines.append(
            f"启动向导: 当前角色 {self.character_id}；按 2 进入角色页，"
            "Enter 选中并弹出启动确认，S / :start 直接启动。"
        )
        lines.append("提示: :select <id> 选择角色；:start / :stop 控制 LifeRuntime。")
        lines.append(":turn/:event 递交调试输入（需确认，可能触发外部动作）；:outbox 查看回执。")
        lines.extend(wrap_display(
            ":speech <文本>（中文别名 :说）模拟一段语音识别转写，进入现有语音实时回复通道；"
            "需确认，回什么由角色自行决定。",
            width,
        ))
        return lines

    def _onboarding_lines(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        items = self._character_items
        current = self._selected_character()
        if current:
            selected_text = (
                f"{self._character_label(current)}  第 {self._selected + 1}/{len(items)} 个"
            )
        elif items:
            selected_text = f"{self.character_id}（不在当前角色列表）"
        else:
            selected_text = f"{self.character_id}（角色列表为空）"
        lines = [self._section("启动向导", width, ansi=ansi, unicode=unicode_ok)]
        lines.extend(wrap_display(f"当前选中角色: {selected_text}", width))
        steps = (
            "选角色: j/k 或 ↑/↓ 移动高亮；Enter 选中并弹出启动确认；也可 :select <角色id>",
            "启动: 确认时按 y；或按 S / 输入 :start 启动当前角色（不确认不会启动），成功后自动进入运行时页",
            "说明: 后台运行 cli.py 子进程，读写 characters/<角色>/ 下的角色状态与记忆，"
            "并连接 config/ 中已配置的外部服务（LLM/TTS/QQ/直播等）；"
            "不会自动启动，按 x / :stop 停止。",
            "语音模拟: 运行时启动后可用 :speech <文本>（中文别名 :说）；文本按 STT 识别转写进入 LifeRuntime "
            "现有语音实时回复通道，回什么由角色自行决定，行动可能使用配置的外部服务；发送前需确认。",
        )
        for step in steps:
            lines.extend(wrap_display(step, width))
        return lines

    def _render_characters(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        data = self._page_value("characters")
        mapping = _mapping(data)
        items = self._load_characters()
        lines = self._onboarding_lines(width, ansi, unicode_ok)
        lines.append("")
        lines.append(self._section("角色列表", width, ansi=ansi, unicode=unicode_ok))
        if not items:
            message = "没有角色数据。"
            if mapping.get("error"):
                message = one_line(redact_text(mapping["error"]), limit=width)
            lines.extend(wrap_display(message, width))
            lines.append("")
            lines.append(
                "请确认 characters/<角色>/<角色>.json 存在后按 r 刷新，或检查 kokoro.tui.services。"
            )
            return lines
        marker = "▶" if unicode_ok else ">"
        rows: list[list[str]] = []
        for index, entry in enumerate(items):
            description = one_line(
                redact_text(_first(entry, "description", "summary", "greeting")),
                limit=56,
            )
            flags = []
            if entry.get("has_config"):
                flags.append("config")
            if entry.get("has_memory"):
                flags.append("memory")
            if entry.get("has_portrait"):
                flags.append("portrait")
            rows.append([
                marker if index == self._selected else "",
                one_line(_first(entry, "id", "character_id", "name"), limit=24),
                one_line(_first(entry, "name", "display_name", "id"), limit=24),
                truncate_display(description, 56),
                " ".join(flags) or "—",
            ])
        table = render_table(
            ["选中", "ID", "名称", "公开摘要", "资源"],
            rows,
            width,
            ansi=ansi,
            unicode=unicode_ok,
            highlight=self._selected,
        )
        lines.extend(table)
        lines.append("")
        lines.append("仅显示公开摘要与资源标记；角色私有提示词不在此页渲染。")
        lines.append("j/k 移动，Enter 选中并弹出启动确认，S / :start 启动，x / :stop 停止。")
        lines.extend(wrap_display(
            "运行时启动后可在本页或运行时页输入 :speech <文本>（中文别名 :说）模拟语音识别转写；"
            "不接麦克风，发送前需确认。",
            width,
        ))
        return lines

    def _render_runtime(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        data = self._page_value("runtime")
        mapping = _mapping(data)
        raw_status = mapping.get("status", mapping.get("runtime", mapping))
        status = {"state": raw_status} if isinstance(raw_status, str) else _mapping(raw_status)
        if not status and not self._outbox_shown:
            return self._empty_page("运行时", width, ansi, unicode_ok, "尚无运行时状态。")
        state_text = str(status.get("state") or status.get("status") or "")
        running = self._status_running(status)
        running_character = str(status.get("character") or "").strip()
        rows = [
            ["状态", "运行中" if running else (state_text or "未运行")],
            ["所选角色", self.character_id],
            ["运行角色", running_character or "—"],
            ["PID", _format_value(status.get("pid"))],
            ["返回码", _format_value(status.get("returncode"))],
            ["输出模式", _format_value(status.get("output_mode"))],
            ["启动时间", _format_value(_format_time(status.get("started_at")))],
            ["结束时间", _format_value(_format_time(status.get("ended_at")))],
            ["日志路径", _format_value(status.get("log_path"), 80)],
        ]
        lines = [self._section("运行时", width, ansi=ansi, unicode=unicode_ok)]
        lines.extend(render_table(["项目", "值"], rows, width, ansi=ansi, unicode=unicode_ok))
        if running and running_character and running_character != self.character_id:
            lines.append("")
            lines.append(paint(
                truncate_display(
                    f"注意: 运行角色 {running_character} 与所选角色 {self.character_id} 不一致；"
                    "控制命令已禁用，先 :stop 再切换。",
                    width,
                ),
                color="yellow",
                enabled=ansi,
            ))
        error = mapping.get("error") or status.get("error")
        if error:
            lines.append("")
            lines.append(paint(truncate_display("错误: " + one_line(redact_text(error), limit=width - 6), width), color="red", enabled=ansi))
        lines.append("")
        lines.append("s 启动（需确认）  x 停止（需确认）  :runtime 查看状态")
        lines.append("调试输入: :turn <文本>  :event <文本>  :cancel  :state  :outbox [N]（需子进程运行）")
        lines.extend(wrap_display(
            "语音模拟: :speech <文本>（中文别名 :说）按 STT 识别转写进入现有语音实时回复通道；"
            "先确认，回什么由角色自行决定，可能使用配置的外部服务；不接麦克风。",
            width,
        ))
        lines.append("启动固定使用 cli.py 与 RuntimeLaunchOptions；子进程可能连接已配置外部服务并写入角色记忆。")
        if self._outbox_shown:
            lines.extend(self._render_outbox(width, ansi, unicode_ok))
        return lines

    def _render_outbox(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        lines = ["", self._section("debug_input outbox", width, ansi=ansi, unicode=unicode_ok)]
        if not self._outbox_records:
            lines.append("outbox 暂无可读回执。")
            return lines
        rows: list[list[str]] = []
        for record in self._outbox_records[-50:]:
            ts = _format_time(_first(record, "ts", "timestamp", "time"))
            mode = _format_value(_first(record, "mode", "type", "command"), 12)
            text = _first(record, "text", "message", "detail", "event")
            rows.append([
                ts,
                mode,
                truncate_display(one_line(redact_text(text), limit=70), 70),
            ])
        lines.extend(render_table(["时间", "模式", "内容"], rows, width, ansi=ansi, unicode=unicode_ok))
        lines.append("outbox 为运行时回执，只读展示；TUI 不修改它。")
        return lines

    def _render_config(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        data = self._page_value("config")
        mapping = _mapping(data)
        lines = [self._section("配置", width, ansi=ansi, unicode=unicode_ok)]
        if self._pending_set:
            pending = self._pending_set
            lines.append(paint(
                truncate_display(f"待确认写入 {CONFIG_OVERRIDE_FILE}", width),
                bold=True,
                color="yellow",
                enabled=ansi,
            ))
            lines.append(truncate_display(
                f"  {pending.get('dotted')}: {pending.get('old')} → {pending.get('new')}",
                width,
            ))
            lines.append("  需重启 LifeRuntime 生效；按 y 确认，其他输入取消。")
            lines.append("")
        if not mapping:
            lines.append("尚无配置快照。输入 r 刷新，或检查 kokoro.tui.services 是否可用。")
            lines.append("")
            lines.append(":set <dotted> <TOML字面量> 只写 config/99_tui_overrides.toml；需重启生效。")
            return lines
        values = mapping.get("values")
        if not isinstance(values, Mapping):
            values = mapping
        files = mapping.get("files")
        local_json = mapping.get("local_json_present")
        if mapping.get("error"):
            detail = one_line(redact_text(mapping["error"]), limit=max(10, width - 6))
            lines.append(paint(truncate_display("错误: " + detail, width), color="red", enabled=ansi))
            lines.append("")
        meta = []
        if isinstance(files, (list, tuple)):
            meta.append(f"文件 {len(files)}")
        if local_json is not None:
            meta.append("config.json " + ("存在（未读取）" if local_json else "不存在"))
        if mapping.get("errors"):
            meta.append("错误 " + _format_value(mapping.get("errors"), 40))
        if meta:
            lines.append(truncate_display(" | ".join(meta), width))
            lines.append("")
        if not isinstance(values, Mapping) or not values:
            lines.append("没有可显示的配置项。")
        else:
            for section_name in sorted(values, key=lambda item: str(item)):
                section_value = values[section_name]
                name = one_line(section_name, limit=40)
                secret_section = is_secret_key(name)
                lines.append(self._section(str(name), width, ansi=ansi, unicode=unicode_ok))
                if secret_section and not isinstance(section_value, Mapping):
                    lines.append("  ***")
                elif isinstance(section_value, Mapping):
                    for key_name in sorted(section_value, key=lambda item: str(item)):
                        secret = secret_section or is_secret_key(key_name)
                        if secret:
                            display = "***"
                        else:
                            display = _format_value(section_value[key_name], 88)
                        label = f"  {truncate_display(str(key_name), 34)} = "
                        lines.append(truncate_display(label + display, width))
                else:
                    lines.append(truncate_display("  " + _format_value(section_value, 120), width))
                lines.append("")
        lines.append(":set <dotted> <TOML字面量> 只写 config/99_tui_overrides.toml；需重启 LifeRuntime 生效。")
        lines.extend(wrap_display("可写键: " + ", ".join(sorted(_SETTABLE_CONFIG)), width))
        return lines

    def _render_memory(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        data = self._page_value("memory")
        mapping = _mapping(data)
        items = _items(data, "memories", "memory", "items", "results")
        stats = _mapping(mapping.get("stats"))
        query = str(mapping.get("query") or self._memory_query or "")
        lines = [self._section("记忆", width, ansi=ansi, unicode=unicode_ok)]
        header = f"角色 {self.character_id}  |  查询 {query or '（全部）'}"
        if stats:
            header += f"  |  总数 {stats.get('total', 0)}  活跃 {stats.get('active', 0)}  链接 {stats.get('links', 0)}"
        lines.append(truncate_display(header, width))
        lines.append("")
        if mapping.get("error"):
            lines.append(paint(truncate_display("错误: " + one_line(redact_text(mapping["error"]), limit=width - 6), width), color="red", enabled=ansi))
            lines.append("")
        if not items:
            lines.append("没有记忆记录（或记忆数据库不可用）。")
            lines.append("使用 :memory <关键词> 搜索；记忆仅以只读方式打开。")
            return lines
        rows: list[list[str]] = []
        for item in items:
            entry = _mapping(item)
            if entry:
                created = _format_time(_first(entry, "created_at", "updated_at"))
                form = _format_value(_first(entry, "record_form", "form"), 10)
                text = _first(entry, "summary", "content_preview", "content", "memory")
                preview = truncate_display(one_line(redact_text(text), limit=78), 78)
                rows.append([created, form, preview])
            else:
                rows.append(["", "", truncate_display(one_line(item), 78)])
        lines.extend(render_table(["时间", "形式", "摘要"], rows, width, ansi=ansi, unicode=unicode_ok))
        lines.append("")
        lines.append("仅显示摘要；完整记忆留在记忆库中。只读打开，不修改记忆。")
        lines.append(":memory <关键词> 搜索，:memory 清空查询。")
        return lines

    def _event_severity(self, event: Mapping[str, Any]) -> str:
        value = str(_first(event, "level", "severity", "status") or "").lower()
        if value:
            if "err" in value or "fail" in value or "exception" in value:
                return "error"
            if "warn" in value:
                return "warning"
            return value
        name = str(_first(event, "event", "type", "name") or "").lower()
        if "error" in name or "failed" in name:
            return "error"
        if "warn" in name:
            return "warning"
        return "info"

    def _render_events(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        if self.log_mode == "logs":
            return self._render_logs(width, ansi, unicode_ok)
        data = self._page_value("events")
        mapping = _mapping(data)
        events = _items(data, "events", "items", "results")
        run_id = str(mapping.get("run_id") or self._run_id or "")
        stream = str(mapping.get("stream") or self._stream or "all")
        lines = [self._section("事件", width, ansi=ansi, unicode=unicode_ok)]
        header = f"run {run_id or '（最新）'}  |  stream {stream}  |  过滤 {self._event_level or '全部'}"
        lines.append(truncate_display(header, width))
        runs = mapping.get("runs")
        if isinstance(runs, (list, tuple)) and runs:
            recent_ids = [
                str(item.get("run_id"))
                for item in runs[:3]
                if isinstance(item, Mapping) and item.get("run_id")
            ]
            suffix = f"；最近: {', '.join(recent_ids)}" if recent_ids else ""
            lines.append(truncate_display(f"可用 run: {len(runs)} 个；:run <id> 选择{suffix}", width))
        lines.append("")
        if mapping.get("error"):
            lines.append(paint(truncate_display("错误: " + one_line(redact_text(mapping["error"]), limit=width - 6), width), color="red", enabled=ansi))
            lines.append("")
        filtered = []
        for event in events:
            entry = _mapping(event)
            level = self._event_severity(entry)
            if self._event_level and level != self._event_level:
                continue
            filtered.append(entry)
        if not filtered:
            lines.append("没有匹配的事件。")
            lines.append("使用 :stream <name> 切换 stream；:filter <level> 设置级别。")
            return lines
        rows: list[list[str]] = []
        for entry in filtered:
            ts = _format_time(_first(entry, "ts", "timestamp", "time", "monotonic"))
            level = self._event_severity(entry)
            name = _first(entry, "event", "type", "name", "subject_event")
            detail = _first(entry, "message", "detail", "summary", "text", "reason")
            rows.append([
                ts,
                level,
                truncate_display(one_line(name, limit=30), 30),
                truncate_display(one_line(redact_text(detail), limit=60), 60),
            ])
        lines.extend(render_table(["时间", "级别", "事件", "摘要"], rows, width, ansi=ansi, unicode=unicode_ok))
        lines.append("")
        lines.append("l 切换日志视图；f 循环过滤；:run / :stream 选择 debug run 与流。")
        return lines

    def _render_logs(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        data = self._page_value("logs")
        mapping = _mapping(data)
        name = str(mapping.get("name") or self._log_name or "")
        log_lines = _items(data, "lines", "logs", "items")
        lines = [self._section("日志", width, ansi=ansi, unicode=unicode_ok)]
        lines.append(truncate_display(f"日志 {name or '（最新）'}  |  行数 {len(log_lines)}", width))
        available = mapping.get("logs")
        if isinstance(available, (list, tuple)) and available:
            names = [
                str(item.get("name"))
                for item in available[:4]
                if isinstance(item, Mapping) and item.get("name")
            ]
            if names:
                lines.append(truncate_display("可用日志: " + ", ".join(names), width))
        lines.append("")
        if mapping.get("error"):
            lines.append(paint(truncate_display("错误: " + one_line(redact_text(mapping["error"]), limit=width - 6), width), color="red", enabled=ansi))
            lines.append("")
        if not log_lines:
            lines.append("没有可显示的日志行。")
            lines.append("使用 :log <name> 选择 logs/ 下的日志文件。")
            return lines
        rows = []
        for index, line in enumerate(log_lines):
            if isinstance(line, Mapping):
                text = _first(line, "message", "text", "line", "event", "detail")
                timestamp = _format_time(_first(line, "ts", "timestamp", "time"))
            else:
                text = line
                timestamp = ""
            rows.append([
                str(index + 1),
                timestamp,
                truncate_display(one_line(redact_text(text), limit=100), 100),
            ])
        lines.extend(render_table(["#", "时间", "内容"], rows, width, ansi=ansi, unicode=unicode_ok))
        lines.append("")
        lines.append("l 返回事件视图；:log <name> 选择日志。")
        return lines

    def _render_tools(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        data = self._page_value("tools")
        mapping = _mapping(data)
        items = _items(data, "tools", "items", "results")
        lines = [self._section("工具", width, ansi=ansi, unicode=unicode_ok)]
        if mapping.get("error"):
            lines.append(paint(truncate_display("错误: " + one_line(redact_text(mapping["error"]), limit=width - 6), width), color="red", enabled=ansi))
            lines.append("")
        if not items:
            lines.append("没有工具清单。")
            lines.append("TUI 只展示 manifest 目录中的工具，不直接执行工具。")
            return lines
        rows = []
        for item in items:
            entry = _mapping(item)
            if entry:
                actions = entry.get("actions")
                if isinstance(actions, (list, tuple)):
                    actions_text = ", ".join(str(action) for action in actions[:5])
                    if len(actions) > 5:
                        actions_text += ", …"
                else:
                    actions_text = _format_value(actions)
                enabled = entry.get("enabled") if "enabled" in entry else None
                default_enabled = entry.get("default_enabled")
                if enabled is True:
                    status = "已启用"
                elif enabled is False:
                    status = "未启用"
                elif default_enabled is True:
                    status = "默认启用"
                else:
                    status = "未知"
                rows.append([
                    _format_value(_first(entry, "name", "id"), 20),
                    truncate_display(actions_text or "—", 26),
                    status,
                    truncate_display(one_line(redact_text(_first(entry, "description", "summary")), limit=50), 50),
                ])
            else:
                rows.append([truncate_display(one_line(item), 20), "", "", ""])
        lines.extend(render_table(["工具", "动作", "状态", "说明"], rows, width, ansi=ansi, unicode=unicode_ok))
        lines.append("")
        lines.append("状态来自 config 的 tool_calling.tools；配置缺失时显示“未知”或 manifest 默认。")
        lines.append("工具仅展示状态；TUI 不执行工具，也不发送 QQ/网络消息。")
        return lines

    def _render_help(self, width: int, ansi: bool, unicode_ok: bool) -> list[str]:
        lines = [self._section("帮助", width, ansi=ansi, unicode=unicode_ok)]
        content = [
            "页面: 1 仪表盘  2 角色  3 运行时  4 配置  5 记忆  6 事件/日志  7 工具  8 帮助",
            "键盘: j/k 或 ↑/↓ 滚动，PgUp/PgDn 翻页，Home/End 首尾，Tab 切换页面，r 刷新，q 退出",
            "启动向导: 默认首页是角色页（2）。j/k 选角色，Enter 选中并弹出启动确认；y 确认启动并跳到运行时页，其他键取消并留在角色页。",
            "          也可按 S / :start 启动当前角色，x / :stop 停止；不确认不会启动。启动会写入角色状态/记忆并连接 config/ 中已配置的外部服务。",
            "角色页: j/k 移动高亮，Enter 选中并确认启动，S 启动，x 停止；也可用 :select <id>；运行时启动后可用 :speech <文本>（:说）",
            "事件页: l 切换日志，f 循环过滤；:run <id> 选择 debug run，:stream <name> 选择流",
            "日志页: :log <name> 选择 logs/ 下日志；:events 返回事件",
            "运行时: s 启动（需确认），x 停止（需确认）；启动固定走 cli.py",
            "",
            "页面/浏览: :dashboard :characters :runtime :config :memory [关键词] :events [级别]",
            "          :logs :tools :help :select <角色> :start :stop :refresh :quit",
            "          :run <id> :stream <name> :log <name> :query <关键词> :filter <级别>",
            "          :j :k :pgdn :pgup :home :end（纯文本模式下滚动长页面）",
            "",
            "运行时控制（需本 TUI 启动的 LifeRuntime 子进程在运行，且运行角色与所选角色一致）:",
            "  :turn <文本>   递交 turn 调试输入（先确认；可能触发角色动作/工具/外部服务）",
            "  :event <文本>  递交 event 调试输入（先确认；可能触发外部动作）",
            "  :speech <文本> 模拟一段 STT 语音识别转写（中文别名 :说 <文本>）；先确认；",
            "                 文本按既有语音输入语义进入 LifeRuntime 并触发现有语音实时回复通道，",
            "                 回什么由角色自行决定，行动可能使用配置的外部服务（LLM/TTS 等）；",
            "                 TUI 不接麦克风、不播放语音、不直接调用外部服务。",
            "  :cancel        发送 cancel 命令，请求中止当前动作",
            "  :state         发送 state 命令，请求运行时状态回执",
            "  :outbox [N]    查看 debug_input outbox 最近 N 条回执（默认 20）",
            "",
            "配置覆盖（白名单；先显示变更并确认；只写 config/99_tui_overrides.toml，需重启生效）:",
            "  :set <dotted> <TOML字面量>",
            '  示例: :set tts_volume 0.8   :set scene.live_enabled false   :set tool_calling.tools ["search_memory"]',
            "  拒绝敏感键、URL、绝对路径、包含 .. 的路径和控制字符；可写键见配置页。",
            "",
            "安全边界:",
            "  - 不执行 shell 或任意命令；所有服务调用来自 kokoro.tui.services。",
            "  - TUI 自身不发送 QQ/网络/语音消息；但启动的 LifeRuntime 子进程会读取本地配置，",
            "    可能连接已配置的外部服务（LLM/TTS/QQ/直播等）并写入角色记忆。",
            "  - 调试输入可能触发外部动作；发送前需确认。",
            "  - 配置页隐藏 API key / token / 密码；角色页不显示完整私有提示词；记忆只读。",
            "  - 配置写入仅限白名单覆盖文件，不含密钥或路径；写入需确认，重启生效。",
            "",
            f"后端: {self._backend_state()}",
            "协议: 首选 TuiServices.create()；也支持 snapshot(...) 或 get_* 方法。",
        ]
        for line in content:
            if not line:
                lines.append("")
                continue
            lines.extend(wrap_display(line, width))
        return lines

    # -- interaction loops -------------------------------------------------

    def _read_command_line(self, reader: Any, prefix: str = ":", initial: str = "") -> str | None:
        self._command_prefix = prefix
        self._command_buffer = initial
        try:
            while True:
                self.draw()
                key = reader.read_key(None)
                if key is None:
                    continue
                if key == "ENTER":
                    return self._command_buffer
                if key in ("ESC", "CTRL_C"):
                    return None
                if key == "BACKSPACE":
                    self._command_buffer = self._command_buffer[:-1]
                elif key == "TAB":
                    self._command_buffer += "    "
                elif len(key) == 1 and key.isprintable():
                    self._command_buffer += key
        finally:
            self._command_buffer = None
            self._command_prefix = ":"

    def draw(self) -> None:
        try:
            self.stdout.write(CLEAR_SCREEN)
            self.stdout.write(self.render_screen())
            self.stdout.write(CLEAR_TO_END)
            self.stdout.flush()
        except (BrokenPipeError, OSError):
            self._running = False

    def run(self) -> int:
        if not self.capabilities.interactive:
            return self.run_plain()
        reader = self._key_reader or create_key_reader(self.stdin)
        entered = False
        try:
            reader.__enter__()
            entered = True
        except Exception as exc:
            self._notice = f"无法进入交互键盘模式: {_safe_error(exc)}"
            return self.run_plain()
        try:
            self.stdout.write(ALT_SCREEN_ENTER)
            self.stdout.flush()
            self.refresh()
            self._notice = (
                "启动向导：j/k 选角色，Enter 选中并弹出启动确认，y 启动并跳到运行时页；"
                "S / :start 也可启动，不会自动启动。运行时启动后用 :speech <文本>（:说）模拟语音输入。"
            )
            self.draw()
            last_refresh = self._clock()
            while self._running:
                key = reader.read_key(self.refresh_seconds)
                if not self._running:
                    break
                if key is None:
                    if self._clock() - last_refresh >= self.refresh_seconds:
                        self.refresh()
                        last_refresh = self._clock()
                        self.draw()
                    continue
                if key == "CTRL_C":
                    self._running = False
                    break
                if key in (":", "/"):
                    initial = "memory " if key == "/" else ""
                    line = self._read_command_line(reader, prefix=key, initial=initial)
                    if line is not None:
                        self.execute_command(line)
                    if self._running:
                        self.draw()
                    continue
                self.handle_key(key)
                if self._running:
                    self.draw()
        except (KeyboardInterrupt, EOFError):
            self._running = False
        finally:
            try:
                self.stdout.write(ALT_SCREEN_LEAVE)
                self.stdout.flush()
            except Exception:
                pass
            if entered:
                try:
                    reader.__exit__(None, None, None)
                except Exception:
                    pass
        return 0

    def run_plain(self) -> int:
        self.refresh()
        items = self._character_items
        position = f"（第 {self._selected + 1}/{len(items)} 个）" if items else ""
        self.stdout.write(
            f"启动向导: 当前角色 {self.character_id}{position}；"
            "2 或 :characters 打开角色页，:select <角色id> 选角色，"
            ":start 启动（需 y 确认），:stop 停止，:help 查看全部命令。\n"
        )
        self.stdout.write("提示: " + STARTUP_WARNING + "\n")
        self.stdout.write(
            "调试输入需 LifeRuntime 子进程运行且发送前确认；:set 仅写白名单覆盖文件，重启生效。\n"
        )
        self.stdout.write(
            "语音模拟: :speech <文本>（中文别名 :说）按 STT 识别转写进入 LifeRuntime 语音实时回复；"
            "需确认，回什么由角色自行决定，可能使用配置的外部服务。\n"
        )
        self.stdout.flush()
        while self._running:
            try:
                self.stdout.write(self.render_screen(plain=True))
                self.stdout.flush()
                prompt = "确认 [y/N]: " if self._pending_confirm else "tui> "
                self.stdout.write(prompt)
                self.stdout.flush()
                line = self.stdin.readline()
            except (KeyboardInterrupt, EOFError, OSError, ValueError, UnicodeError):
                break
            if line == "":
                break
            self.execute_command(line)
        return 0


# ---------------------------------------------------------------------------
# Public startup hook
# ---------------------------------------------------------------------------


def run_tui(
    args: Any = None,
    *,
    backend: Any = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    capabilities: TerminalCapabilities | None = None,
    key_reader: Any = None,
) -> int:
    """Launch the TUI for the shared CLI namespace.

    ``args`` is the namespace produced by ``cli.py``.  ``backend`` and the
    stream/key-reader parameters exist for tests; normal callers pass only
    ``args``.  Returns ``0`` on exit.  No exception from a service call is
    allowed to escape and kill the terminal; failures become page notices.
    """

    input_stream = stdin if stdin is not None else sys.stdin
    output_stream = stdout if stdout is not None else sys.stdout
    _ensure_utf8(output_stream)
    force_plain = bool(
        _arg(args, "tui_plain", False)
        or _arg(args, "plain", False)
        or _arg(args, "no_color", False)
    )
    caps = capabilities or detect_capabilities(
        input_stream,
        output_stream,
        force_plain=force_plain,
    )
    character = str(_arg(args, "character", "") or "alice")
    initial_page = str(
        _arg(args, "tui_page", "")
        or _arg(args, "page", "")
        or DEFAULT_PAGE
    ).strip().lower()
    if initial_page not in PAGE_KEYS and initial_page != "logs":
        initial_page = DEFAULT_PAGE
    refresh_seconds = _arg(args, "tui_refresh_seconds", 4.0)
    try:
        refresh_seconds = float(refresh_seconds)
    except (TypeError, ValueError):
        refresh_seconds = 4.0
    hub = backend if backend is not None else load_backend(args)
    app = TuiApp(
        backend=hub,
        character_id=character,
        initial_page=initial_page,
        stdin=input_stream,
        stdout=output_stream,
        capabilities=caps,
        refresh_seconds=refresh_seconds,
        key_reader=key_reader,
    )
    try:
        return app.run()
    finally:
        app.close()
