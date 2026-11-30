"""Raw event digestion into the model-maintained experience workspace."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from kokoro.memory.models import now_iso
from kokoro.prompt.templates import load_template


LlmCall = Callable[[list[dict], dict], str]


@dataclass
class MemoryExperienceResult:
    updated: bool = False
    event_count: int = 0
    notes: str = ""


@dataclass
class MemoryExperiencePendingStats:
    """Cheap cursor-relative view used to schedule maintenance."""

    event_count: int = 0
    oldest_timestamp: str = ""
    oldest_age_seconds: float | None = None


class MemoryExperienceWorker:
    """Turns raw experience events into a compact workspace.

    Code only moves bytes, cursors, and JSON. What the workspace means is left
    to the prompt so the memory layer stays aligned with the character rather
    than a fixed classifier.
    """

    def __init__(
        self,
        *,
        memory_system: object,
        llm_call: LlmCall | None = None,
        batch_size: int = 8,
        max_chars: int = 2500,
    ) -> None:
        self.memory_system = memory_system
        self.character_id = str(getattr(memory_system, "character_id", "") or "")
        self.root = Path(getattr(memory_system, "root", Path.cwd()))
        self.llm_call = llm_call
        self.batch_size = max(1, int(batch_size))
        self.max_chars = max(1000, int(max_chars))
        self.path = self.root / "characters" / self.character_id / "memory"
        self.path.mkdir(parents=True, exist_ok=True)
        self.cursor_path = self.path / "workspace" / "experience_cursor.json"
        self.cursor_path.parent.mkdir(parents=True, exist_ok=True)

    def run_once(self) -> MemoryExperienceResult:
        events = self._next_events()
        if not events:
            return MemoryExperienceResult(notes="no new raw events")
        updated = self._update_workspace(events)
        if not updated:
            return MemoryExperienceResult(
                updated=False,
                event_count=len(events),
                notes="workspace update failed",
            )
        self._advance_cursor(events)
        return MemoryExperienceResult(updated=True, event_count=len(events), notes="workspace updated")

    def _next_events(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        total_chars = 0
        for event in self._pending_events():
            result.append(event)
            total_chars += len(str(event.get("content") or ""))
            if len(result) >= self.batch_size or total_chars >= self.max_chars:
                break
        return result

    def pending_stats(self, *, scan_limit: int = 64) -> MemoryExperiencePendingStats:
        """Count pending experience events without consuming the cursor.

        ``scan_limit`` bounds the scan for scheduling checks. The oldest
        pending event is always the first one, so its age remains accurate.
        """
        limit = max(1, int(scan_limit or 1))
        count = 0
        oldest_timestamp = ""
        for event in self._pending_events():
            if not oldest_timestamp:
                oldest_timestamp = str(event.get("timestamp") or "")
            count += 1
            if count >= limit:
                break
        return MemoryExperiencePendingStats(
            event_count=count,
            oldest_timestamp=oldest_timestamp,
            oldest_age_seconds=_age_seconds(oldest_timestamp),
        )

    def _pending_events(self) -> Iterator[dict[str, Any]]:
        event_log = getattr(self.memory_system, "event_log", None)
        event_path = Path(getattr(event_log, "path", self.path / "events"))
        cursor = self._read_cursor()
        for file_path in sorted(event_path.glob("*.jsonl")):
            if file_path.name < cursor.get("file", ""):
                continue
            try:
                lines = file_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            start_line = int(cursor.get("line", 0) or 0) if file_path.name == cursor.get("file") else 0
            for index, line in enumerate(lines[start_line:], start=start_line + 1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(event.get("memory_policy") or "experience") != "experience":
                    continue
                content = str(event.get("content") or "").strip()
                if not content:
                    continue
                event["_cursor_file"] = file_path.name
                event["_cursor_line"] = index
                yield event

    def _update_workspace(self, events: list[dict[str, Any]]) -> bool:
        workspace = getattr(self.memory_system, "workspace", None)
        if workspace is None:
            return False
        previous = workspace.read()
        if self.llm_call is None:
            digest = "\n".join(_event_line(event) for event in events)[-5000:]
            workspace.write(
                {
                    "current_experience": previous.current_experience,
                    "open_threads": previous.open_threads,
                    "recent_raw_digest": digest,
                    "notes": "experience workspace updated without llm",
                }
            )
            return True
        system = load_template("memory/life/experience_system.md")
        user_template = load_template("memory/life/experience_user.md")
        if not system or not user_template:
            return False
        user = (
            user_template.replace("{{ workspace_text }}", previous.as_context())
            .replace("{{ events_json }}", json.dumps([_event_for_prompt(event) for event in events], ensure_ascii=False, indent=2))
        )
        try:
            raw = self.llm_call(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                {"function": "memory_experience_workspace", "max_tokens": 300, "timeout": 45},
            )
            data = _extract_json(raw)
        except Exception:
            data = None
        if not isinstance(data, dict):
            return False
        if not any(key in data for key in ("current_experience", "open_threads", "recent_raw_digest")):
            workspace.write(
                {
                    "current_experience": previous.current_experience,
                    "open_threads": previous.open_threads,
                    "recent_raw_digest": _fallback_event_digest(events),
                    "notes": "experience workspace kept continuity; model returned non-workspace JSON",
                }
            )
            return True
        workspace.write(data)
        return True

    def _read_cursor(self) -> dict[str, Any]:
        try:
            data = json.loads(self.cursor_path.read_text(encoding="utf-8"))
        except Exception:
            return {"file": "", "line": 0}
        return data if isinstance(data, dict) else {"file": "", "line": 0}

    def _advance_cursor(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        last = events[-1]
        self.cursor_path.write_text(
            json.dumps(
                {
                    "file": str(last.get("_cursor_file") or ""),
                    "line": int(last.get("_cursor_line") or 0),
                    "updated_at": now_iso(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


def _event_for_prompt(event: dict[str, Any]) -> dict[str, Any]:
    content = str(event.get("content") or "")
    if len(content) > 600:
        content = content[:600].rstrip() + "\n..."
    return {
        "event_id": event.get("event_id"),
        "timestamp": event.get("timestamp"),
        "source": event.get("source"),
        "type": event.get("type"),
        "tool_name": event.get("tool_name"),
        "memory_policy": event.get("memory_policy"),
        "content": content,
    }


def _event_line(event: dict[str, Any]) -> str:
    return f"- {event.get('event_id', '')} [{event.get('timestamp', '')}] {event.get('source', '')}/{event.get('type', '')}: {event.get('content', '')}"


def _extract_json(text: str):
    raw = re.sub(r"```(?:json)?\s*\n?(.*?)```", r"\1", str(text or ""), flags=re.DOTALL).strip()
    try:
        return json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None


def _fallback_event_digest(events: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for event in events[-4:]:
        source = str(event.get("source") or "").strip()
        event_type = str(event.get("type") or "").strip()
        event_id = str(event.get("event_id") or "").strip()
        content = _strip_transport_noise(str(event.get("content") or ""))
        if not content:
            continue
        prefix = f"- {event_id} " if event_id else ""
        parts.append(f"{prefix}{source}/{event_type}: {content}")
    return "\n".join(parts)[-1200:]


def _strip_transport_noise(text: str) -> str:
    cleaned = str(text or "")
    cleaned = re.sub(r"<input_event\b.*?</input_event>", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\[web_search_result\].*", "外部材料返回了搜索结果，需要先消化其对注意力的影响。", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"\b(?:action_id|source|metadata|schema|boundary|candidate_count|query):.*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:260]


def _parse_time(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _age_seconds(value: object) -> float | None:
    parsed = _parse_time(value)
    if parsed is None:
        return None
    return max(0.0, (datetime.now(parsed.tzinfo) - parsed).total_seconds())
