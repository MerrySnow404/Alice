"""Facade that wires event log, store, consolidator, recall, and vector index."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from kokoro.memory.consolidator import MemoryConsolidator
from kokoro.memory.event_log import MemoryEventLog
from kokoro.memory.experience import MemoryExperienceWorker
from kokoro.memory.index import MemoryIndex
from kokoro.memory.lifecycle import MemoryLifecycleWorker
from kokoro.memory.models import MemoryEventDraft, MemoryRecordDraft
from kokoro.memory.recall import MemoryRecall
from kokoro.memory.store import MemoryStore
from kokoro.memory.workspace import MemoryWorkspace
from kokoro.memory.working_context import MemoryWorkingContext


_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


class MemorySystem:
    def __init__(
        self,
        *,
        character_id: str,
        root: Path | None = None,
        vector_backend: object | None = None,
        llm_call=None,
        maintenance_min_pending_events: int = 8,
        maintenance_max_wait_seconds: float = 120.0,
        maintenance_max_batches: int = 3,
    ) -> None:
        self.character_id = character_id
        self.root = Path(root or _ROOT)
        self.vector_backend = vector_backend
        self.maintenance_min_pending_events = max(1, int(maintenance_min_pending_events or 1))
        self.maintenance_max_wait_seconds = max(0.0, float(maintenance_max_wait_seconds or 0.0))
        self.maintenance_max_batches = max(1, int(maintenance_max_batches or 1))
        self.event_log = MemoryEventLog(character_id=character_id, root=self.root)
        self.store = MemoryStore(character_id=character_id, root=self.root)
        self.workspace = MemoryWorkspace(character_id=character_id, root=self.root)
        self.working_context = MemoryWorkingContext(character_id=character_id, root=self.root)
        self.index = MemoryIndex(character_id=character_id, vector_backend=vector_backend)
        self.consolidator = MemoryConsolidator(character_id=character_id, llm_call=llm_call)
        self.experience = MemoryExperienceWorker(memory_system=self, llm_call=llm_call)
        self.lifecycle = MemoryLifecycleWorker(memory_system=self, llm_call=llm_call)
        self.auto_wake_lifecycle = True
        self.inline_maintenance_enabled = True
        self.recall = MemoryRecall(
            character_id=character_id,
            store=self.store,
            index=self.index,
            working_context=self.working_context,
        )
        self._lifecycle_stop = threading.Event()
        self._lifecycle_wake = threading.Event()
        self._lifecycle_thread: threading.Thread | None = None
        self._lifecycle_lock = threading.Lock()
        self.last_experience_result: dict[str, object] = {}

    @property
    def ready(self) -> bool:
        return True

    def append_event(self, event: MemoryEventDraft) -> str:
        event_id = self.event_log.append(event)
        if self.auto_wake_lifecycle:
            self.wake_lifecycle_worker()
        return event_id

    def append_input_event(self, event: object) -> str:
        event_id = self.event_log.append_input_event(event)
        self.wake_lifecycle_worker()
        return event_id

    def remember(
        self,
        content: str,
        *,
        inner_stream: str = "",
        recent_context: str = "",
        event_batch: str = "",
        importance: str | float = "medium",
        source_event_ids: list[str] | None = None,
    ):
        draft = self.consolidator.prepare_write(
            content=content,
            inner_stream=inner_stream,
            recent_context=recent_context,
            event_batch=event_batch,
            importance=importance,
            source_event_ids=source_event_ids or [],
        )
        if draft is None:
            return None
        record, merged = self.store.write_or_merge(draft)
        self.index.sync_record(content=record.content, summary=record.summary, tags=record.tags)
        self.working_context.append_recent_memory(record.summary or record.content, source="merged" if merged else "written")
        return record

    def write_draft(self, draft: MemoryRecordDraft):
        write_key = str(getattr(draft, "write_key", "") or "").strip()
        if write_key:
            existing = self.store.record_for_write_key(write_key)
            if existing is not None:
                return existing
        record, merged = self.store.write_or_merge(draft, write_key=write_key)
        self.index.sync_record(content=record.content, summary=record.summary, tags=record.tags)
        self.working_context.append_recent_memory(record.summary or record.content, source="merged" if merged else "written")
        return record

    def default_context(self, **kwargs) -> str:
        if "recent_memory_digest" not in kwargs:
            kwargs["recent_memory_digest"] = self.working_context.read_recent_memory_digest()
        recall_context = self.recall.default_context(**kwargs)
        workspace_context = self.workspace.as_context(max_chars=2400)
        if not workspace_context:
            return recall_context
        return f"{recall_context}\n\n【经验工作区：记忆材料，不是当前现场】\n{workspace_context}".strip()

    def deep_recall(self, query: str, *, limit: int = 8) -> str:
        return self.recall.deep_recall(query, limit=limit)

    def recent_events_text(self, *, limit: int = 20, max_chars: int = 3000) -> str:
        events = self.event_log.recent_events(limit=limit)
        lines = []
        for event in events:
            content = str(event.get("content") or "").strip()
            if content:
                lines.append(f"- [{event.get('timestamp', '')}] {event.get('source', '')}: {content}")
        return "\n".join(lines)[-max_chars:]

    def recent_memory_digest(self, *, max_chars: int = 2400) -> str:
        return self.working_context.read_recent_memory_digest(max_chars=max_chars)

    def sediment_once(self):
        """Manually run one experience batch and one lifecycle decision."""
        self.experience.run_once()
        return self.lifecycle.run_once()

    def maintenance_once(self, *, max_batches: int | None = None, force: bool = False):
        """Run one bounded memory maintenance pass.

        Periodic callers leave ``force`` false. Work starts only when at least
        ``maintenance_min_pending_events`` experience events are pending, when
        the oldest pending event has waited ``maintenance_max_wait_seconds``,
        or when a lifecycle journal/workspace change still needs attention.
        Small batches therefore wait briefly but are never stranded.

        ``force=True`` is the manual/debug semantic: it bypasses both the
        accumulation and max-wait gates and drains pending experience batches
        up to ``max_batches``. A forced pass still never skips cursors or drops
        failed work; experience and lifecycle cursors advance only after their
        own successful writes, so the next forced or periodic pass retries the
        same material.
        """
        batches = max(1, int(max_batches if max_batches is not None else self.maintenance_max_batches))
        decisions = []
        with self._lifecycle_lock:
            if not force and not self._maintenance_due():
                return decisions
            experience_updated = False
            for _ in range(batches):
                if self.experience.pending_stats(scan_limit=1).event_count <= 0:
                    break
                experience_result = self.experience.run_once()
                self.last_experience_result = {
                    "updated": bool(getattr(experience_result, "updated", False)),
                    "event_count": int(getattr(experience_result, "event_count", 0) or 0),
                    "notes": str(getattr(experience_result, "notes", "") or ""),
                }
                if not experience_result.updated:
                    break
                experience_updated = True
            if not experience_updated and not self.lifecycle.has_pending_work():
                return decisions
            decisions.append(self.lifecycle.run_once())
        return decisions

    def _maintenance_due(self) -> bool:
        if self.lifecycle.has_pending_work():
            return True
        stats = self.experience.pending_stats(scan_limit=self.maintenance_min_pending_events)
        if stats.event_count <= 0:
            return False
        if stats.event_count >= self.maintenance_min_pending_events:
            return True
        if self.maintenance_max_wait_seconds <= 0:
            return False
        if stats.oldest_age_seconds is None:
            return True
        return stats.oldest_age_seconds >= self.maintenance_max_wait_seconds

    def set_lifecycle_llm(self, llm_call) -> None:
        self.experience.llm_call = llm_call
        self.lifecycle.llm_call = llm_call
        if getattr(self.consolidator, "llm_call", None) is None:
            self.consolidator.llm_call = llm_call

    def set_lifecycle_runtime_mode(self, *, auto_wake: bool | None = None, inline: bool | None = None) -> None:
        if auto_wake is not None:
            self.auto_wake_lifecycle = bool(auto_wake)
        if inline is not None:
            self.inline_maintenance_enabled = bool(inline)

    def start_lifecycle_worker(
        self,
        *,
        interval_seconds: float = 30.0,
        max_batches_per_wake: int = 3,
    ) -> None:
        if self._lifecycle_thread and self._lifecycle_thread.is_alive():
            return
        self._lifecycle_stop.clear()
        self._lifecycle_wake.clear()
        interval = max(1.0, float(interval_seconds or 30.0))
        max_batches = max(1, int(max_batches_per_wake or 1))
        self._lifecycle_thread = threading.Thread(
            target=self._run_lifecycle_worker,
            kwargs={"interval_seconds": interval, "max_batches_per_wake": max_batches},
            daemon=True,
            name=f"memory-lifecycle-{self.character_id}",
        )
        self._lifecycle_thread.start()

    def stop_lifecycle_worker(self, *, wait: bool = True, timeout: float = 3.0) -> None:
        self._lifecycle_stop.set()
        self._lifecycle_wake.set()
        thread = self._lifecycle_thread
        if wait and thread and thread.is_alive():
            thread.join(timeout=max(0.0, float(timeout)))

    def wake_lifecycle_worker(self) -> None:
        self._lifecycle_wake.set()

    def _run_lifecycle_worker(self, *, interval_seconds: float, max_batches_per_wake: int) -> None:
        wait_seconds = max(1.0, float(interval_seconds or 1.0))
        if self.maintenance_max_wait_seconds > 0:
            wait_seconds = min(wait_seconds, max(1.0, self.maintenance_max_wait_seconds))
        while not self._lifecycle_stop.is_set():
            self._lifecycle_wake.wait(timeout=wait_seconds)
            self._lifecycle_wake.clear()
            if self._lifecycle_stop.is_set():
                break
            try:
                self.maintenance_once(max_batches=max_batches_per_wake)
            except Exception as exc:
                logger.warning("memory lifecycle worker failed: %s", exc)
