"""Inner narrative stream for self-expression.

The stream is intentionally plain text.  Runtime code may read, write, and
inject it, but must not parse it into rules or scores.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

from kokoro.core import input_events
from kokoro.core import lifecycle_debug

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CHARACTERS_DIR = str(_PROJECT_ROOT / "characters")
_LOGS_DIR = str(_PROJECT_ROOT / "logs")


class InnerStream:
    """A character's current inner continuity, maintained by an LLM."""

    def __init__(
        self,
        character_id: str,
        character_data: dict | None = None,
        *,
        reset_on_start: bool = False,
    ):
        self.character_id = character_id
        self.character_data = character_data or {}
        self._path = os.path.join(_CHARACTERS_DIR, character_id, "inner_stream.txt")
        lifecycle_debug.log(
            "inner_stream.init",
            character_id=character_id,
            path=self._path,
            reset_on_start=reset_on_start,
            has_character_data=bool(character_data),
        )
        self.text: str = ""
        self._last_event_digest: str = ""
        if reset_on_start:
            self.text = ""
            self._save()
        else:
            self._load()

    def get_context(self) -> str:
        if not self.text.strip():
            return ""
        return "【内在叙事流】\n" + self.text.strip()

    def apply_patch(self, raw_patch: object, *, max_chars: int | None = None) -> dict:
        """Apply an LLM-produced patch without parsing stream semantics."""
        from kokoro.core import config as cfg
        from kokoro.life.stream_patch import InnerStreamPatch, apply_inner_stream_patch

        before = self.text
        debug = {
            "before": before,
            "after": before,
            "applied": False,
            "error": "",
            "reason": "",
        }
        try:
            patch = InnerStreamPatch.from_raw(raw_patch)
            limit = int(max_chars or cfg.inner_stream_config().get("max_chars", 1200) or 1200)
            result = apply_inner_stream_patch(before, patch, max_chars=limit)
            debug["reason"] = result.reason
            if result.applied:
                self.text = result.text
                self._save()
                debug["after"] = self.text
                debug["applied"] = True
            lifecycle_debug.log(
                "inner_stream.patch",
                character_id=self.character_id,
                applied=debug["applied"],
                reason=debug["reason"],
                before=before,
                after=debug["after"],
                patch=raw_patch,
            )
        except Exception as exc:
            debug["error"] = str(exc)
            lifecycle_debug.log(
                "inner_stream.patch.error",
                character_id=self.character_id,
                error=str(exc),
                patch=raw_patch,
            )
        return debug

    def evaluate(
        self,
        *,
        user_text: str,
        assistant_text: str,
        character_name: str,
        user_name: str,
        summary: str = "",
        recent_history: str = "",
        cognition_context: str = "",
        emotion_context: str = "",
        memory_context: str = "",
        scene_context: str = "",
    ) -> dict:
        """Rewrite the stream after a meaningful turn.

        This returns debug data for tests/tools.  Failures are non-fatal.
        """
        from kokoro.core import config as cfg
        from kokoro.core import prompts
        from kokoro.core import token_usage

        debug = {
            "system_prompt": "",
            "user_prompt": "",
            "raw_response": "",
            "before": self.text,
            "after": self.text,
            "saved": False,
            "error": "",
        }

        section = cfg.inner_stream_config()
        if not section.get("enabled", True):
            lifecycle_debug.log("inner_stream.evaluate.disabled", character_id=self.character_id)
            return debug

        system_prompt = prompts.format_prompt(
            "inner_stream.evaluate_system",
            name=character_name,
        )
        profile = _compact_profile(self.character_data)
        user_prompt = prompts.format_prompt(
            "inner_stream.evaluate_user",
            name=character_name,
            user_name=user_name,
            current=self.text.strip() or "（空）",
            profile=profile or "（无）",
            summary=summary or "（无）",
            recent_history=recent_history or "（无）",
            cognition_context=cognition_context or "（无）",
            emotion_context=emotion_context or "（无）",
            memory_context=memory_context or "（无）",
            scene_context=scene_context or "（无）",
            user_text=user_text or "（无）",
            assistant_text=assistant_text or "（无）",
        )
        debug["system_prompt"] = system_prompt
        debug["user_prompt"] = user_prompt

        model = str(section.get("model") or "").strip() or cfg.llm_model()
        max_tokens = int(section.get("max_tokens", 350) or 350)
        try:
            from kokoro.core import deepseek_api

            lifecycle_debug.log(
                "inner_stream.evaluate.llm.start",
                character_id=self.character_id,
                model=model,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                before=self.text,
            )
            result = deepseek_api.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model,
                temperature=0.5,
                max_tokens=max_tokens,
                function="inner_stream_evaluate",
            )
            text = result["content"]

            debug["raw_response"] = text
            lifecycle_debug.log(
                "inner_stream.evaluate.llm.result",
                character_id=self.character_id,
                raw_response=text,
            )
            cleaned = _clean_stream_text(text, max_chars=int(section.get("max_chars", 1200) or 1200))
            if cleaned and _looks_complete(cleaned):
                self.text = cleaned
                self._save()
                debug["after"] = self.text
                debug["saved"] = True
            lifecycle_debug.log(
                "inner_stream.evaluate.done",
                character_id=self.character_id,
                saved=debug["saved"],
                error=debug["error"],
                after=debug["after"],
            )
        except Exception as exc:
            debug["error"] = str(exc)
            logger.debug("inner stream evaluation failed: %s", exc)
            lifecycle_debug.log(
                "inner_stream.evaluate.error",
                character_id=self.character_id,
                error=str(exc),
            )
        return debug

    def evaluate_events(
        self,
        *,
        events: list[input_events.InputEvent],
        character_name: str,
        user_name: str,
        summary: str = "",
        recent_history: str = "",
        cognition_context: str = "",
        emotion_context: str = "",
        memory_context: str = "",
        scene_context: str = "",
        activity_context: str = "",
        trigger_reason: str = "",
    ) -> dict:
        """Rewrite the stream from a batch of unified runtime events."""
        from kokoro.core import config as cfg
        from kokoro.core import prompts
        from kokoro.core import token_usage

        debug = {
            "system_prompt": "",
            "user_prompt": "",
            "raw_response": "",
            "before": self.text,
            "after": self.text,
            "saved": False,
            "error": "",
            "skipped": "",
        }

        section = cfg.inner_stream_config()
        if not section.get("enabled", True) or not events:
            lifecycle_debug.log(
                "inner_stream.events.disabled_or_empty",
                character_id=self.character_id,
                enabled=section.get("enabled", True),
                event_count=len(events or []),
            )
            return debug

        # Skip guard: if all meaningful events are identical to the previous batch
        # and the stream already has content, don't waste an LLM call.
        has_meaningful = any(
            (
                event.type == "time_tick"
                and bool((event.metadata or {}).get("time_signal"))
            )
            or (
                event.type != "time_tick"
                and _event_type_has_content(event)
            )
            for event in events
        )
        if not has_meaningful and self.text.strip():
            debug["skipped"] = "all events are ambient ticks, skipping"
            lifecycle_debug.log(
                "inner_stream.events.skip",
                character_id=self.character_id,
                skipped=debug["skipped"],
                events=events,
                trigger_reason=trigger_reason,
            )
            return debug
        digest = _events_digest(events)
        if digest == self._last_event_digest and self.text.strip():
            debug["skipped"] = "events unchanged since last update, skipping"
            lifecycle_debug.log(
                "inner_stream.events.skip",
                character_id=self.character_id,
                skipped=debug["skipped"],
                digest=digest,
                events=events,
                trigger_reason=trigger_reason,
            )
            return debug
        self._last_event_digest = digest

        system_prompt = prompts.format_prompt(
            "inner_stream.events_system",
            name=character_name,
            inner_continuity_skill=prompts.skill("inner_continuity"),
            social_presence_skill=prompts.skill("social_presence"),
            memory_cognition_skill=prompts.skill("memory_cognition"),
        )
        profile = _compact_profile(self.character_data)
        user_prompt = prompts.format_prompt(
            "inner_stream.events_user",
            name=character_name,
            current=self.text.strip() or "（空）",
            profile=profile or "（无）",
            summary=summary or "（无）",
            recent_history=recent_history or "（无）",
            cognition_context=cognition_context or "（无）",
            emotion_context=emotion_context or "（无）",
            memory_context=memory_context or "（无）",
            scene_context=scene_context or "（无）",
            activity_context=activity_context or "（无）",
            events=input_events.format_events_for_prompt(
                events,
                max_chars=_event_prompt_max_chars(section, events, trigger_reason),
            ) or "（无）",
            trigger_reason=trigger_reason or "事件短窗口合并",
        )
        debug["system_prompt"] = system_prompt
        debug["user_prompt"] = user_prompt

        model = str(section.get("model") or "").strip() or cfg.llm_model()
        max_tokens = int(section.get("max_tokens", 350) or 350)
        try:
            from kokoro.core import deepseek_api

            lifecycle_debug.log(
                "inner_stream.events.llm.start",
                character_id=self.character_id,
                model=model,
                max_tokens=max_tokens,
                trigger_reason=trigger_reason,
                events=events,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                before=self.text,
            )
            result = deepseek_api.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model,
                temperature=0.5,
                max_tokens=max_tokens,
                function="inner_stream_events",
            )
            text = result["content"]

            debug["raw_response"] = text
            lifecycle_debug.log(
                "inner_stream.events.llm.result",
                character_id=self.character_id,
                trigger_reason=trigger_reason,
                raw_response=text,
            )
            cleaned = _clean_stream_text(text, max_chars=int(section.get("max_chars", 1200) or 1200))
            if cleaned and _looks_complete(cleaned):
                self.text = cleaned
                self._save()
                debug["after"] = self.text
                debug["saved"] = True
            lifecycle_debug.log(
                "inner_stream.events.done",
                character_id=self.character_id,
                trigger_reason=trigger_reason,
                saved=debug["saved"],
                error=debug["error"],
                before=debug["before"],
                after=debug["after"],
            )
            _log_inner_stream_update(
                self.character_id,
                enabled=bool(section.get("log_updates", True)),
                trigger_reason=trigger_reason,
                events=events,
                before=debug["before"],
                after=debug["after"],
                raw=text,
                saved=debug["saved"],
                error=debug["error"],
            )
        except Exception as exc:
            debug["error"] = str(exc)
            logger.debug("inner stream event evaluation failed: %s", exc)
            lifecycle_debug.log(
                "inner_stream.events.error",
                character_id=self.character_id,
                trigger_reason=trigger_reason,
                events=events,
                error=str(exc),
                raw_response=debug["raw_response"],
            )
            _log_inner_stream_update(
                self.character_id,
                enabled=bool(section.get("log_updates", True)),
                trigger_reason=trigger_reason,
                events=events,
                before=debug["before"],
                after=debug["after"],
                raw=debug["raw_response"],
                saved=debug["saved"],
                error=debug["error"],
            )
        return debug

    def _load(self) -> None:
        if not os.path.exists(self._path):
            self.text = ""
            lifecycle_debug.log("inner_stream.load.missing", character_id=self.character_id, path=self._path)
            return
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                self.text = _clean_stream_text(f.read(), max_chars=1600)
            lifecycle_debug.log(
                "inner_stream.load.done",
                character_id=self.character_id,
                path=self._path,
                text=self.text,
            )
        except Exception as exc:
            logger.warning("failed to load inner stream: %s", exc)
            self.text = ""
            lifecycle_debug.log(
                "inner_stream.load.error",
                character_id=self.character_id,
                path=self._path,
                error=str(exc),
            )

    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            with open(self._path, "w", encoding="utf-8") as f:
                f.write(self.text.strip() + "\n")
            lifecycle_debug.log(
                "inner_stream.save.done",
                character_id=self.character_id,
                path=self._path,
                text=self.text,
            )
        except Exception as exc:
            logger.warning("failed to save inner stream: %s", exc)
            lifecycle_debug.log(
                "inner_stream.save.error",
                character_id=self.character_id,
                path=self._path,
                error=str(exc),
            )


def _clean_stream_text(text: str, *, max_chars: int) -> str:
    text = re.sub(r"```(?:text|markdown)?\s*\n?(.*?)```", r"\1", str(text), flags=re.DOTALL)
    text = text.strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:max(200, max_chars)].strip()


def _looks_complete(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 40:
        return False
    if stripped.endswith(("这", "那", "但", "而", "因为", "所以", "如果", "不是", "可以", "一个")):
        return False
    return True


def _compact_profile(data: dict) -> str:
    parts: list[str] = []
    for key in ("name", "description", "personality", "background", "relationship"):
        value = str(data.get(key, "") or "").strip()
        if value:
            parts.append(f"{key}: {value[:500]}")
    return "\n\n".join(parts)


def _event_prompt_max_chars(section: dict, events: list[input_events.InputEvent], trigger_reason: str) -> int:
    default_max = int(section.get("event_prompt_max_chars", 3200) or 3200)
    tick_max = int(section.get("tick_prompt_max_chars", 1200) or 1200)
    is_tick_only = bool(events) and all(event.type == "time_tick" for event in events)
    if is_tick_only or "心跳" in str(trigger_reason or ""):
        return max(200, tick_max)
    return max(200, default_max)


def _log_inner_stream_update(
    character_id: str,
    *,
    enabled: bool,
    trigger_reason: str,
    events: list[input_events.InputEvent],
    before: str,
    after: str,
    raw: str,
    saved: bool,
    error: str = "",
) -> None:
    if not enabled:
        return
    try:
        os.makedirs(_LOGS_DIR, exist_ok=True)
        day = datetime.now().strftime("%Y%m%d")
        path = os.path.join(_LOGS_DIR, f"inner_stream-{character_id}-{day}.log")
        event_summary = input_events.format_events_for_prompt(events, max_chars=1200)
        timestamp = datetime.now().isoformat(timespec="seconds")
        with open(path, "a", encoding="utf-8") as file:
            file.write(f"\n===== {timestamp} trigger={trigger_reason} saved={saved} =====\n")
            if error:
                file.write(f"error: {error}\n")
            file.write("[events]\n")
            file.write((event_summary or "（无）") + "\n")
            file.write("[before]\n")
            file.write((before or "（空）").strip() + "\n")
            file.write("[after]\n")
            file.write((after or "（空）").strip() + "\n")
            if raw and raw.strip() != (after or "").strip():
                file.write("[raw]\n")
                file.write(raw.strip() + "\n")
    except Exception as exc:
        logger.debug("failed to write inner stream log: %s", exc)


def _event_type_has_content(event: input_events.InputEvent) -> bool:
    """Check if an event type carries meaningful new information."""
    if event.type in ("time_tick", "chat_environment"):
        return False  # heartbeats and QQ polling snapshots are never meaningful on their own
    if event.type == "text":
        content = str(event.content or "").strip()
        return bool(content) and content != "（无）"
    if event.type == "self_action":
        return True
    if event.type == "context_cache":
        return bool(event.content and "无" not in str(event.content))
    return True  # other types like vision/image/search/memory are content


def _events_digest(events: list[input_events.InputEvent]) -> str:
    """A lightweight digest to detect repeated event batches."""
    parts: list[str] = []
    for event in events[-8:]:
        if event.type == "time_tick":
            if (event.metadata or {}).get("time_signal"):
                elapsed = int(float((event.metadata or {}).get("elapsed_seconds") or 0.0))
                parts.append(f"time_tick:{elapsed}")
            continue
        content = str(event.content or "")[:120]
        meta = str(event.metadata.get("action") or event.metadata.get("source") or "")[:40]
        parts.append(f"{event.type}:{event.source}:{meta}:{content}")
    return "|".join(parts)
