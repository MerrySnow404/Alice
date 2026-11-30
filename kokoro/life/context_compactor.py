"""LLM-driven context compaction for dense runtime continuity."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from kokoro.core import input_events
from kokoro.core import lifecycle_debug
from kokoro.prompt import PromptContext, PromptManager
from kokoro.prompt.contracts import LIFE_CONTEXT_COMPACT_SCENE


LlmCall = Callable[[list[dict], dict], str]
REALTIME_DIGEST_MARKER = "[uncompressed live tail]"
_INPUT_EVENT_BLOCK = re.compile(r"<input_event\b.*?</input_event>", re.DOTALL)


@dataclass(frozen=True)
class CompactOutcome:
    """Result of one threshold-aware compaction decision."""

    digest: str
    deferred: bool = False
    compacted: bool = False
    reason: str = ""
    live_chars: int = 0
    live_events: int = 0
    waited_seconds: float = 0.0
    realtime_chars: int = 0


@dataclass
class ContextCompactor:
    character_id: str
    root: Path
    llm_call: LlmCall | None = None
    max_chars: int = 8000
    prompt_manager: PromptManager | None = None
    # Small-batch compaction thresholds. Zero disables the trigger, so a
    # compactor without thresholds keeps compacting on every request.
    compact_min_chars: int = 0
    compact_min_events: int = 0
    compact_max_wait_seconds: float = 0.0
    compact_realtime_max_chars: int = 1200
    compact_retry_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.path = self.root / "characters" / self.character_id / "context"
        self.path.mkdir(parents=True, exist_ok=True)
        if self.prompt_manager is None:
            self.prompt_manager = PromptManager()
        self._live_lock = threading.RLock()
        self._compact_lock = threading.RLock()
        self._pending_since: float | None = None
        self._next_attempt_at = 0.0

    def append_live(self, text: str) -> None:
        text = str(text or "").strip()
        if not text:
            return
        with self._live_lock:
            _append(self.path / "live_timeline.txt", text)
            if self._pending_since is None:
                self._pending_since = time.monotonic()
        lifecycle_debug.log("life.context.live_append", character_id=self.character_id, chars=len(text))

    def append_event(self, event: input_events.InputEvent, text: str) -> None:
        if event.metadata.get("suppress_feedback"):
            lifecycle_debug.log("life.context.event_suppressed", character_id=self.character_id, event=event)
            return
        self.append_live(text)
        if event.type == "action_result":
            self.append_tool_result(text)

    def append_tool_result(self, text: str) -> None:
        text = str(text or "").strip()
        if not text:
            return
        path = self.path / "tool_results_digest.txt"
        with self._live_lock:
            existing = _read(path)
            merged = _clean_digest("\n".join(part for part in (existing, text) if part))[-self.max_chars :].strip()
            path.write_text(merged + "\n", encoding="utf-8")
            if self._pending_since is None:
                self._pending_since = time.monotonic()
        lifecycle_debug.log("life.context.tool_result_append", character_id=self.character_id, chars=len(text))

    def record_pending_threads(self, text: str) -> None:
        text = _clean_digest(text)
        if not text or _is_empty_marker(text):
            return
        with self._live_lock:
            (self.path / "pending_threads.txt").write_text(text[-self.max_chars :].strip() + "\n", encoding="utf-8")
        lifecycle_debug.log("life.context.pending_threads_write", character_id=self.character_id, chars=len(text))

    def clear_pending_threads(self) -> None:
        with self._live_lock:
            (self.path / "pending_threads.txt").write_text("", encoding="utf-8")
        lifecycle_debug.log("life.context.pending_threads_clear", character_id=self.character_id)

    def clear_tool_results(self) -> None:
        with self._live_lock:
            (self.path / "tool_results_digest.txt").write_text("", encoding="utf-8")
        lifecycle_debug.log("life.context.tool_results_clear", character_id=self.character_id)

    def compact_once(self, *, time_context: str, inner_stream: str) -> str:
        """Forces one compaction, ignoring thresholds. Kept for direct callers."""
        with self._compact_lock:
            digest, committed, _remaining = self._run_compaction(
                time_context=time_context,
                inner_stream=inner_stream,
            )
            self._note_attempt(committed=committed)
            return digest

    def maybe_compact_once(
        self,
        *,
        time_context: str,
        inner_stream: str,
        covered_text: str = "",
        force: bool = False,
    ) -> CompactOutcome:
        """Compacts only when the small-batch threshold or max wait is reached.

        While the batch is still small the uncompressed material stays in the
        live timeline and the caller gets a bounded tail of it appended to the
        previous digest, so the model keeps seeing recent material without a
        needless compaction call.
        """
        with self._compact_lock:
            with self._live_lock:
                live_full = _read(self.path / "live_timeline.txt")
                previous = _read(self.path / "recent_digest.txt")
            live_chars = len(live_full.strip())
            live_events = _count_live_events(live_full)
            waited = self._pending_wait_seconds(has_material=bool(live_chars))
            if not live_chars:
                return CompactOutcome(digest=previous, reason="no_pending_material")
            reason = "" if force else self._defer_reason(
                live_chars=live_chars,
                live_events=live_events,
                waited_seconds=waited,
            )
            if not reason:
                digest, committed, _remaining = self._run_compaction(
                    time_context=time_context,
                    inner_stream=inner_stream,
                )
                self._note_attempt(committed=committed)
                if committed:
                    return CompactOutcome(
                        digest=digest,
                        compacted=True,
                        reason="compacted",
                        live_chars=live_chars,
                        live_events=live_events,
                        waited_seconds=waited,
                    )
                reason = "compaction_failed"
            realtime = _realtime_tail(
                live_full,
                self.compact_realtime_max_chars,
                covered_text=covered_text,
            )
            digest = _deferred_digest(previous, realtime, max_chars=self.max_chars)
            lifecycle_debug.log(
                "life.context.compact_deferred",
                character_id=self.character_id,
                reason=reason,
                live_chars=live_chars,
                live_events=live_events,
                waited_seconds=round(waited, 3),
                realtime_chars=len(realtime),
                threshold_chars=self.compact_min_chars,
                threshold_events=self.compact_min_events,
                max_wait_seconds=self.compact_max_wait_seconds,
            )
            return CompactOutcome(
                digest=digest,
                deferred=True,
                reason=reason,
                live_chars=live_chars,
                live_events=live_events,
                waited_seconds=waited,
                realtime_chars=len(realtime),
            )

    def _defer_reason(self, *, live_chars: int, live_events: int, waited_seconds: float) -> str:
        thresholds_configured = (
            self.compact_min_chars > 0
            or self.compact_min_events > 0
            or self.compact_max_wait_seconds > 0
        )
        if not thresholds_configured:
            return ""
        due = (
            (self.compact_min_chars > 0 and live_chars >= self.compact_min_chars)
            or (self.compact_min_events > 0 and live_events >= self.compact_min_events)
            or (self.compact_max_wait_seconds > 0 and waited_seconds >= self.compact_max_wait_seconds)
        )
        if not due:
            return "below_threshold"
        if self.compact_retry_seconds > 0 and time.monotonic() < self._next_attempt_at:
            return "retry_backoff"
        return ""

    def _pending_wait_seconds(self, *, has_material: bool) -> float:
        with self._live_lock:
            if not has_material:
                self._pending_since = None
                return 0.0
            now = time.monotonic()
            if self._pending_since is None:
                self._pending_since = now
            return max(0.0, now - self._pending_since)

    def _note_attempt(self, *, committed: bool) -> None:
        with self._live_lock:
            if committed:
                self._pending_since = None
                self._next_attempt_at = 0.0
            elif self.compact_retry_seconds > 0:
                self._next_attempt_at = time.monotonic() + self.compact_retry_seconds

    def _run_compaction(self, *, time_context: str, inner_stream: str) -> tuple[str, bool, int]:
        live_path = self.path / "live_timeline.txt"
        digest_path = self.path / "recent_digest.txt"
        with self._live_lock:
            live_full = _read(live_path)
            pending = _read(self.path / "pending_threads.txt")[-self.max_chars :]
            tool_results = _read(self.path / "tool_results_digest.txt")[-self.max_chars :]
            previous = _read(digest_path)[-self.max_chars :]
        # Consume the oldest material first so a backlog larger than max_chars
        # drains in order instead of being dropped behind a moving window.
        live = _oldest_chunk(live_full, self.max_chars)
        backlog_chars = max(0, len(live_full) - len(live))
        if not live.strip():
            return previous, False, 0
        lifecycle_debug.log(
            "life.context.compact_before",
            character_id=self.character_id,
            time_context=time_context,
            inner_stream=inner_stream,
            previous_digest=previous,
            pending_threads=pending,
            tool_results_digest=tool_results,
            live_events=live,
            live_backlog_chars=backlog_chars,
        )
        implementation = "fallback"
        if self.llm_call is None:
            digest = _fallback_compact(
                previous=previous,
                live=live,
                time_context=time_context,
                pending_threads=pending,
                tool_results=tool_results,
            )
        else:
            implementation = "llm"
            try:
                messages = self.prompt_manager.render(
                    LIFE_CONTEXT_COMPACT_SCENE,
                    PromptContext(
                        scene=LIFE_CONTEXT_COMPACT_SCENE,
                        character_id=self.character_id,
                        values={
                            "time_context": time_context or "(none)",
                            "inner_stream": inner_stream or "(empty)",
                            "previous_digest": previous or "(none)",
                            "pending_threads": pending or "(none)",
                            "tool_results_digest": tool_results or "(none)",
                            "live_events": live or "(none)",
                        },
                    ),
                )
                digest = self.llm_call(messages, {"function": "life_context_compact", "max_tokens": 512})
            except Exception as exc:
                lifecycle_debug.log(
                    "life.context.compact_failed",
                    character_id=self.character_id,
                    error=str(exc),
                    live_chars=len(live),
                )
                return previous, False, len(live_full)
        digest = _clean_digest(digest)[-self.max_chars :].strip()
        if not digest:
            lifecycle_debug.log(
                "life.context.compact_empty_output",
                character_id=self.character_id,
                implementation=implementation,
                live_chars=len(live),
            )
            return previous, False, len(live_full)
        with self._live_lock:
            latest_digest = _read(digest_path)[-self.max_chars :]
            if latest_digest != previous:
                newer = _clean_digest(latest_digest)[-self.max_chars :].strip()
                lifecycle_debug.log(
                    "life.context.compact_commit_skipped",
                    character_id=self.character_id,
                    reason="newer_digest_committed",
                    live_chars=len(live),
                )
                return newer or digest, False, len(_read(live_path))
            digest_path.write_text(digest + "\n", encoding="utf-8")
            current = _read(live_path)
            remaining = _strip_consumed(current, live)
            live_path.write_text(remaining, encoding="utf-8")
        if remaining == current and current.strip():
            lifecycle_debug.log(
                "life.context.compact_live_reconcile_fallback",
                character_id=self.character_id,
                live_chars=len(current),
            )
        self._append_compaction_audit(
            implementation=implementation,
            previous=previous,
            live=live,
            pending=pending,
            tool_results=tool_results,
            time_context=time_context,
            inner_stream=inner_stream,
            digest=digest,
            backlog_chars=backlog_chars,
        )
        lifecycle_debug.log(
            "life.context.compact_done",
            character_id=self.character_id,
            chars=len(digest),
            digest=digest,
            live_remaining_chars=len(remaining),
        )
        return digest, True, len(remaining)

    def recent_digest(self) -> str:
        with self._live_lock:
            return _read(self.path / "recent_digest.txt")

    def pending_threads(self) -> str:
        with self._live_lock:
            return _read(self.path / "pending_threads.txt")

    def tool_results_digest(self) -> str:
        with self._live_lock:
            return _read(self.path / "tool_results_digest.txt")

    def _append_compaction_audit(
        self,
        *,
        implementation: str,
        previous: str,
        live: str,
        pending: str,
        tool_results: str,
        time_context: str,
        inner_stream: str,
        digest: str,
        backlog_chars: int = 0,
    ) -> None:
        record = {
            "type": "context_compaction",
            "character_id": self.character_id,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "implementation": implementation,
            "max_chars": self.max_chars,
            "thresholds": {
                "min_chars": self.compact_min_chars,
                "min_events": self.compact_min_events,
                "max_wait_seconds": self.compact_max_wait_seconds,
            },
            "input_chars": {
                "previous_digest": len(previous or ""),
                "live_events": len(live or ""),
                "live_backlog": int(backlog_chars or 0),
                "pending_threads": len(pending or ""),
                "tool_results_digest": len(tool_results or ""),
                "time_context": len(time_context or ""),
                "inner_stream": len(inner_stream or ""),
            },
            "output_chars": {
                "recent_digest": len(digest or ""),
            },
            "paths": {
                "live_timeline": str(self.path / "live_timeline.txt"),
                "recent_digest": str(self.path / "recent_digest.txt"),
                "pending_threads": str(self.path / "pending_threads.txt"),
                "tool_results_digest": str(self.path / "tool_results_digest.txt"),
            },
        }
        _append_jsonl(self.path / "compaction_audit.jsonl", record)
        lifecycle_debug.log("life.context.compact_audit", character_id=self.character_id, record=record)


def _append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(text.strip() + "\n")


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _read(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _oldest_chunk(live: str, max_chars: int) -> str:
    """Returns the oldest slice of the live timeline to compact next.

    A backlog larger than max_chars is drained in order: the head is compacted
    now, the rest stays in the live timeline for the following compactions.
    """
    limit = max(1, int(max_chars or 1))
    if len(live) <= limit:
        return live
    head = live[:limit]
    cut = head.rfind("\n")
    if cut > 0:
        head = head[: cut + 1]
    return head


def _strip_consumed(current: str, consumed: str) -> str:
    """Removes exactly the compacted snapshot, keeping backlog and new appends."""
    if not consumed:
        return current
    if current.startswith(consumed):
        return current[len(consumed) :]
    return current


def _count_live_events(live: str) -> int:
    """Counts pending input events; falls back to lines for plain text."""
    text = str(live or "")
    blocks = _INPUT_EVENT_BLOCK.findall(text)
    if blocks:
        return len(blocks)
    return sum(1 for line in text.splitlines() if line.strip())


def _realtime_tail(live: str, max_chars: int, *, covered_text: str = "") -> str:
    """Returns a bounded tail of uncompressed material for a deferred tick.

    Material that the current tick already carries in its event batch is left
    out, so the digest does not repeat the same input event text twice.
    """
    limit = int(max_chars or 0)
    text = str(live or "")
    if limit <= 0 or not text.strip():
        return ""
    tail = text[-limit:]
    covered = _normalize_overlap(covered_text)
    if not covered:
        return tail.strip()
    blocks = _INPUT_EVENT_BLOCK.findall(tail)
    if blocks:
        trimmed = tail
        for block in reversed(blocks):
            if _normalize_overlap(block) not in covered:
                break
            index = trimmed.rfind(block)
            trimmed = trimmed[:index] if index > 0 else ""
        return trimmed.strip()
    lines = tail.splitlines()
    while lines and lines[-1].strip() and _normalize_overlap(lines[-1]) in covered:
        lines.pop()
    return "\n".join(lines).strip()


def _normalize_overlap(text: str) -> str:
    """Normalizes event text for overlap checks across resampled age attributes."""
    without_age = re.sub(r'\s*age="[^"]*"', "", str(text or ""))
    return re.sub(r"\s+", " ", without_age).strip()


def _deferred_digest(previous: str, realtime: str, *, max_chars: int) -> str:
    """Combines the committed digest with the still-uncompressed live tail."""
    previous = str(previous or "").strip()
    realtime = str(realtime or "").strip()
    if not realtime:
        return previous
    if realtime in previous:
        return previous
    combined = (
        f"{previous}\n{REALTIME_DIGEST_MARKER}\n{realtime}".strip()
        if previous
        else f"{REALTIME_DIGEST_MARKER}\n{realtime}"
    )
    limit = max(200, int(max_chars or 0))
    if len(combined) > limit:
        combined = combined[-limit:].strip()
    return combined


def _fallback_compact(
    *,
    previous: str,
    live: str,
    time_context: str,
    pending_threads: str = "",
    tool_results: str = "",
) -> str:
    text = "\n".join(
        part
        for part in (
            previous.strip(),
            "[time]\n" + time_context.strip(),
            "[pending]\n" + pending_threads.strip() if pending_threads.strip() else "",
            "[tool_results]\n" + tool_results.strip() if tool_results.strip() else "",
            live.strip(),
        )
        if part
    )
    return text[-6000:]


def _clean_digest(text: str) -> str:
    cleaned = re.sub(r"```(?:text|txt|markdown|plaintext)?\s*\n?(.*?)```", r"\1", str(text or ""), flags=re.DOTALL)
    cleaned = re.sub(r"^(?:text|txt|markdown|plaintext)\s*\n+", "", cleaned.strip(), flags=re.IGNORECASE)
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^\*\*(.*?)\*\*\s*:?", r"\1:", line)
        line = line.replace("**", "").strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _is_empty_marker(text: str) -> bool:
    compact = re.sub(r"\s+", "", str(text or "")).lower()
    return compact in {"(empty)", "empty", "none", "null", "n/a", "无", "空", "暂无", "没有"}
