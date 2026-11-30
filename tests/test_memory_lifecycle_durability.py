from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from kokoro.memory import create_memory_system
from kokoro.memory.lifecycle import _hash_text
from kokoro.memory.models import MemoryEventDraft


def _decision_json(
    *contents: str,
    archive: list[dict[str, str]] | None = None,
) -> str:
    return json.dumps(
        {
            "remember": [
                {
                    "record_form": "open_thread",
                    "content": content,
                    "summary": content[:24],
                    "importance": "medium",
                    "keywords": [f"topic{index}"],
                    "tags": ["regression"],
                    "source_event_ids": [f"evt_{index}"],
                }
                for index, content in enumerate(contents)
            ],
            "archive": list(archive or []),
            "notes": "durability regression decision",
        },
        ensure_ascii=False,
    )


class MemoryLifecycleDurabilityTests(unittest.TestCase):
    def test_failed_decision_keeps_cursor_and_retries(self) -> None:
        responses = [
            "this is not json",
            _decision_json("雪吱把红石农场的漏斗收集顺序记成之后要验证的线索。"),
        ]
        calls: list[int] = []

        def llm_call(messages, options):
            calls.append(1)
            return responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(character_id="xuezhi", root=tmp, llm_call=llm_call)
            system.workspace.write({"current_experience": "正在整理今天的研究线索。"})
            worker = system.lifecycle

            failed = worker.run_once()

            self.assertFalse(failed.ok)
            self.assertEqual(failed.notes, "parse failed")
            self.assertFalse(worker.cursor_path.exists())
            self.assertFalse(worker.pending_path.exists())
            self.assertEqual(system.store.recent(limit=10), [])

            recovered = worker.run_once()

            self.assertTrue(recovered.ok)
            self.assertEqual(len(recovered.remember), 1)
            self.assertEqual(len(system.store.recent(limit=10)), 1)
            self.assertEqual(len(calls), 2)
            cursor = json.loads(worker.cursor_path.read_text(encoding="utf-8"))
            self.assertEqual(cursor["workspace_hash"], _hash_text(worker._workspace_text()))
            self.assertFalse(worker.pending_path.exists())

            unchanged = worker.run_once()
            self.assertTrue(unchanged.ok)
            self.assertEqual(unchanged.notes, "workspace unchanged")
            self.assertEqual(len(calls), 2)

    def test_experience_failure_keeps_cursor_and_retries(self) -> None:
        def failing_llm(messages, options):
            raise RuntimeError("provider unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(character_id="xuezhi", root=tmp, llm_call=failing_llm)
            system.append_event(
                MemoryEventDraft(
                    character_id="xuezhi",
                    content="雪吱注意到漏斗矿车的装卸节奏还需要再观察一次。",
                    source="debug_text",
                )
            )
            worker = system.experience

            failed = worker.run_once()

            self.assertFalse(failed.updated)
            self.assertEqual(failed.event_count, 1)
            self.assertEqual(failed.notes, "workspace update failed")
            self.assertFalse(worker.cursor_path.exists())

            worker.llm_call = lambda messages, options: json.dumps(
                {
                    "current_experience": "雪吱把漏斗矿车的装卸节奏留成下一次观察线索。",
                    "open_threads": "",
                    "recent_raw_digest": "",
                },
                ensure_ascii=False,
            )
            recovered = worker.run_once()

            self.assertTrue(recovered.updated)
            self.assertEqual(recovered.event_count, 1)
            cursor = json.loads(worker.cursor_path.read_text(encoding="utf-8"))
            self.assertEqual(cursor["line"], 1)
            self.assertIn("漏斗矿车", system.workspace.read().current_experience)

    def test_store_commit_without_checkpoint_replays_once(self) -> None:
        responses = [_decision_json("雪吱把漏斗矿车的装卸节奏留成下一次验证目标。")]

        def llm_call(messages, options):
            return responses[-1]

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(character_id="xuezhi", root=tmp, llm_call=llm_call)
            system.workspace.write({"current_experience": "准备沉淀一条验证线索。"})
            worker = system.lifecycle
            update_pending = worker._update_pending
            state = {"fail": True}

            def flaky_checkpoint(pending, **changes):
                if state["fail"] and changes.get("applied_remember"):
                    state["fail"] = False
                    raise OSError("journal device unavailable")
                return update_pending(pending, **changes)

            worker._update_pending = flaky_checkpoint
            with self.assertRaises(OSError):
                worker.run_once()

            self.assertEqual(len(system.store.recent(limit=10)), 1)
            self.assertFalse(worker.cursor_path.exists())
            self.assertTrue(worker.pending_path.exists())
            pending = json.loads(worker.pending_path.read_text(encoding="utf-8"))
            write_key = pending["decision"]["remember"][0]["write_key"]
            self.assertTrue(write_key)
            self.assertIsNotNone(system.store.record_for_write_key(write_key))

            fresh = create_memory_system(character_id="xuezhi", root=tmp, llm_call=llm_call)
            recovered = fresh.lifecycle.run_once()

            self.assertTrue(recovered.ok)
            self.assertEqual(len(fresh.store.recent(limit=10)), 1)
            self.assertTrue(fresh.lifecycle.cursor_path.exists())
            self.assertFalse(fresh.lifecycle.pending_path.exists())

    def test_partial_write_retry_does_not_duplicate_records(self) -> None:
        responses = [
            _decision_json(
                "雪吱发现漏斗矿车和水流收集在装卸节奏上各有取舍。",
                "真冬提到想写民国初期背景的都市异能小说。",
            )
        ]
        calls: list[int] = []

        def llm_call(messages, options):
            calls.append(1)
            return responses[-1]

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(character_id="xuezhi", root=tmp, llm_call=llm_call)
            system.workspace.write({"current_experience": "正在消化两条不同的线索。"})
            worker = system.lifecycle
            write_draft = system.write_draft
            state = {"fail": True}

            def flaky_write(draft):
                if state["fail"] and "真冬" in draft.content:
                    raise RuntimeError("store unavailable")
                return write_draft(draft)

            system.write_draft = flaky_write
            with self.assertRaises(RuntimeError):
                worker.run_once()

            self.assertEqual(len(system.store.recent(limit=10)), 1)
            self.assertFalse(worker.cursor_path.exists())
            self.assertTrue(worker.pending_path.exists())

            state["fail"] = False
            recovered = worker.run_once()

            self.assertTrue(recovered.ok)
            self.assertEqual(len(system.store.recent(limit=10)), 2)
            self.assertIn("漏斗矿车", system.deep_recall("漏斗矿车 水流"))
            self.assertEqual(len(calls), 1)
            self.assertTrue(worker.cursor_path.exists())
            self.assertFalse(worker.pending_path.exists())

    def test_archive_failure_retry_writes_archive_once_without_duplicate_records(self) -> None:
        responses = [
            _decision_json(
                "雪吱决定以后先验证漏斗矿车的装卸节奏。",
                archive=[{"event_id": "evt_old_wait", "reason": "只是空等待"}],
            )
        ]

        def llm_call(messages, options):
            return responses[-1]

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(character_id="xuezhi", root=tmp, llm_call=llm_call)
            system.workspace.write({"current_experience": "一条线索和一条空等待。"})
            worker = system.lifecycle
            append_archive = worker._append_archive
            state = {"fail": True}

            def flaky_archive(items, *, truncate_to=None):
                if state["fail"]:
                    state["fail"] = False
                    raise OSError("archive device unavailable")
                return append_archive(items, truncate_to=truncate_to)

            worker._append_archive = flaky_archive
            with self.assertRaises(OSError):
                worker.run_once()

            self.assertEqual(len(system.store.recent(limit=10)), 1)
            self.assertFalse(worker.cursor_path.exists())
            self.assertTrue(worker.pending_path.exists())

            recovered = worker.run_once()

            self.assertTrue(recovered.ok)
            self.assertEqual(len(system.store.recent(limit=10)), 1)
            archive_lines = worker.archive_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(archive_lines), 1)
            self.assertIn("evt_old_wait", archive_lines[0])
            self.assertTrue(worker.cursor_path.exists())
            self.assertFalse(worker.pending_path.exists())

    def test_cursor_write_failure_retry_does_not_repeat_side_effects(self) -> None:
        responses = [
            _decision_json(
                "雪吱把漏斗矿车的装卸节奏列为下一次验证目标。",
                archive=[{"event_id": "evt_old_wait", "reason": "只是空等待"}],
            )
        ]

        def llm_call(messages, options):
            return responses[-1]

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(character_id="xuezhi", root=tmp, llm_call=llm_call)
            system.workspace.write({"current_experience": "一条线索和一条空等待。"})
            worker = system.lifecycle
            advance_cursor = worker._advance_cursor
            state = {"fail": True}

            def flaky_cursor(workspace_hash):
                if state["fail"]:
                    state["fail"] = False
                    raise OSError("cursor device unavailable")
                return advance_cursor(workspace_hash)

            worker._advance_cursor = flaky_cursor
            with self.assertRaises(OSError):
                worker.run_once()

            self.assertEqual(len(system.store.recent(limit=10)), 1)
            self.assertEqual(len(worker.archive_path.read_text(encoding="utf-8").splitlines()), 1)
            self.assertFalse(worker.cursor_path.exists())
            self.assertTrue(worker.pending_path.exists())

            recovered = worker.run_once()

            self.assertTrue(recovered.ok)
            self.assertEqual(len(system.store.recent(limit=10)), 1)
            self.assertEqual(len(worker.archive_path.read_text(encoding="utf-8").splitlines()), 1)
            self.assertTrue(worker.cursor_path.exists())
            self.assertFalse(worker.pending_path.exists())

    def test_corrupt_journal_is_discarded_and_decision_rebuilt(self) -> None:
        responses = [_decision_json("雪吱把这次线索写成可继续追的开放线程。")]
        calls: list[int] = []

        def llm_call(messages, options):
            calls.append(1)
            return responses[-1]

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(character_id="xuezhi", root=tmp, llm_call=llm_call)
            system.workspace.write({"current_experience": "重新整理线索。"})
            worker = system.lifecycle
            worker.pending_path.parent.mkdir(parents=True, exist_ok=True)
            worker.pending_path.write_text("{not valid json", encoding="utf-8")

            decision = worker.run_once()

            self.assertTrue(decision.ok)
            self.assertEqual(len(decision.remember), 1)
            self.assertEqual(len(calls), 1)
            self.assertFalse(worker.pending_path.exists())
            self.assertTrue(worker.cursor_path.exists())

    def test_periodic_maintenance_waits_for_accumulation(self) -> None:
        calls: list[str] = []

        def llm_call(messages, options):
            function = str(options.get("function") or "")
            calls.append(function)
            if function == "memory_experience_workspace":
                return json.dumps(
                    {
                        "current_experience": "雪吱把积累的几条线索放在一起看。",
                        "open_threads": "",
                        "recent_raw_digest": "",
                    },
                    ensure_ascii=False,
                )
            return _decision_json("雪吱把积累后的线索沉淀成开放线程。")

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(
                character_id="xuezhi",
                root=tmp,
                llm_call=llm_call,
                maintenance_min_pending_events=4,
                maintenance_max_wait_seconds=3600.0,
            )
            for index in range(3):
                system.append_event(
                    MemoryEventDraft(
                        character_id="xuezhi",
                        content=f"雪吱记下第 {index + 1} 条待整理线索。",
                        source="debug_text",
                    )
                )

            self.assertEqual(system.maintenance_once(), [])
            self.assertEqual(calls, [])
            self.assertFalse(system.experience.cursor_path.exists())

            system.append_event(
                MemoryEventDraft(
                    character_id="xuezhi",
                    content="雪吱记下第 4 条待整理线索。",
                    source="debug_text",
                )
            )
            decisions = system.maintenance_once()

            self.assertEqual(len(decisions), 1)
            self.assertEqual(calls, ["memory_experience_workspace", "memory_lifecycle"])
            self.assertTrue(system.experience.cursor_path.exists())

    def test_small_pending_batch_runs_after_max_wait(self) -> None:
        calls: list[str] = []

        def llm_call(messages, options):
            function = str(options.get("function") or "")
            calls.append(function)
            if function == "memory_experience_workspace":
                return json.dumps(
                    {
                        "current_experience": "雪吱把单独一条旧线索接回当前研究。",
                        "open_threads": "",
                        "recent_raw_digest": "",
                    },
                    ensure_ascii=False,
                )
            return _decision_json("雪吱把这条小批次线索沉淀下来。")

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(
                character_id="xuezhi",
                root=tmp,
                llm_call=llm_call,
                maintenance_min_pending_events=8,
                maintenance_max_wait_seconds=1.0,
            )
            old_timestamp = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat(timespec="seconds")
            system.append_event(
                MemoryEventDraft(
                    character_id="xuezhi",
                    content="雪吱留下一条等待超过最大等待时间的线索。",
                    source="debug_text",
                    timestamp=old_timestamp,
                )
            )

            decisions = system.maintenance_once()

            self.assertEqual(len(decisions), 1)
            self.assertEqual(calls, ["memory_experience_workspace", "memory_lifecycle"])
            self.assertTrue(system.experience.cursor_path.exists())

    def test_forced_maintenance_bypasses_threshold_and_retries_failure(self) -> None:
        calls: list[str] = []
        state = {"fail": True}

        def llm_call(messages, options):
            function = str(options.get("function") or "")
            calls.append(function)
            if function == "memory_experience_workspace":
                if state["fail"]:
                    raise RuntimeError("provider unavailable")
                return json.dumps(
                    {
                        "current_experience": "雪吱把重试后的线索接上。",
                        "open_threads": "",
                        "recent_raw_digest": "",
                    },
                    ensure_ascii=False,
                )
            return _decision_json("雪吱把重试成功的线索沉淀下来。")

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(
                character_id="xuezhi",
                root=tmp,
                llm_call=llm_call,
                maintenance_min_pending_events=8,
                maintenance_max_wait_seconds=3600.0,
            )
            system.append_event(
                MemoryEventDraft(
                    character_id="xuezhi",
                    content="雪吱留下一条必须重试的线索。",
                    source="debug_text",
                )
            )

            self.assertEqual(system.maintenance_once(force=True), [])
            self.assertEqual(calls, ["memory_experience_workspace"])
            self.assertFalse(system.experience.cursor_path.exists())
            self.assertFalse(system.last_experience_result["updated"])
            self.assertEqual(system.experience.pending_stats(scan_limit=8).event_count, 1)

            state["fail"] = False
            decisions = system.maintenance_once(force=True)

            self.assertEqual(len(decisions), 1)
            self.assertEqual(
                calls,
                [
                    "memory_experience_workspace",
                    "memory_experience_workspace",
                    "memory_lifecycle",
                ],
            )
            self.assertTrue(system.experience.cursor_path.exists())
            self.assertEqual(system.experience.pending_stats(scan_limit=8).event_count, 0)

    def test_stale_backlog_drains_from_cursor_without_tail_skip(self) -> None:
        seen_events: list[str] = []

        def llm_call(messages, options):
            function = str(options.get("function") or "")
            if function == "memory_experience_workspace":
                seen_events.append(str(messages[-1]["content"]))
                return json.dumps(
                    {
                        "current_experience": "雪吱从旧积压里按顺序吸收线索。",
                        "open_threads": "",
                        "recent_raw_digest": "",
                    },
                    ensure_ascii=False,
                )
            return _decision_json("雪吱把旧积压中的线索沉淀下来。")

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(
                character_id="xuezhi",
                root=tmp,
                llm_call=llm_call,
                maintenance_min_pending_events=1,
                maintenance_max_wait_seconds=0.0,
            )
            system.experience.batch_size = 1
            old_timestamp = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(timespec="seconds")
            system.append_event(
                MemoryEventDraft(
                    character_id="xuezhi",
                    content="第一条旧积压线索。",
                    source="debug_text",
                    timestamp=old_timestamp,
                )
            )
            system.append_event(
                MemoryEventDraft(
                    character_id="xuezhi",
                    content="第二条旧积压线索。",
                    source="debug_text",
                    timestamp=old_timestamp,
                )
            )

            system.maintenance_once(force=True, max_batches=1)

            self.assertIn("第一条旧积压线索", seen_events[0])
            self.assertNotIn("第二条旧积压线索", seen_events[0])
            cursor = json.loads(system.experience.cursor_path.read_text(encoding="utf-8"))
            self.assertEqual(cursor["line"], 1)

            system.maintenance_once(force=True, max_batches=1)

            self.assertIn("第二条旧积压线索", seen_events[1])
            cursor = json.loads(system.experience.cursor_path.read_text(encoding="utf-8"))
            self.assertEqual(cursor["line"], 2)

    def test_forced_maintenance_drains_batches_with_single_lifecycle_round(self) -> None:
        calls: list[str] = []
        batches = {"count": 0}

        def llm_call(messages, options):
            function = str(options.get("function") or "")
            calls.append(function)
            if function == "memory_experience_workspace":
                batches["count"] += 1
                return json.dumps(
                    {
                        "current_experience": f"雪吱整理到第 {batches['count']} 批线索。",
                        "open_threads": "",
                        "recent_raw_digest": "",
                    },
                    ensure_ascii=False,
                )
            return _decision_json("雪吱把多批线索一起沉淀。")

        with tempfile.TemporaryDirectory() as tmp:
            system = create_memory_system(
                character_id="xuezhi",
                root=tmp,
                llm_call=llm_call,
                maintenance_min_pending_events=8,
                maintenance_max_wait_seconds=3600.0,
                maintenance_max_batches=3,
            )
            system.experience.batch_size = 2
            for index in range(6):
                system.append_event(
                    MemoryEventDraft(
                        character_id="xuezhi",
                        content=f"雪吱记下可合并的第 {index + 1} 条线索。",
                        source="debug_text",
                    )
                )

            decisions = system.maintenance_once(force=True)

            self.assertEqual(len(decisions), 1)
            self.assertEqual(
                calls,
                [
                    "memory_experience_workspace",
                    "memory_experience_workspace",
                    "memory_experience_workspace",
                    "memory_lifecycle",
                ],
            )
            self.assertEqual(batches["count"], 3)
            self.assertEqual(system.experience.pending_stats(scan_limit=8).event_count, 0)


if __name__ == "__main__":
    unittest.main()
