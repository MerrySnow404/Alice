from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from kokoro.life.context_compactor import ContextCompactor


def _compactor(tmp: str, *, max_chars: int = 2000) -> ContextCompactor:
    return ContextCompactor(character_id="test_role", root=Path(tmp), llm_call=None, max_chars=max_chars)


class ContextCompactorDurabilityTests(unittest.TestCase):
    def test_compaction_preserves_events_appended_during_llm_call(self) -> None:
        started = threading.Event()
        release = threading.Event()

        with tempfile.TemporaryDirectory() as tmp:
            compactor = _compactor(tmp, max_chars=200)

            def llm_call(messages, options):
                started.set()
                self.assertTrue(release.wait(timeout=5.0))
                return "digest of the compacted events"

            compactor.llm_call = llm_call
            compactor.append_live("first event " + ("x" * 400))
            result: dict[str, str] = {}

            def compact():
                result["digest"] = compactor.compact_once(
                    time_context="Runtime elapsed: 10s",
                    inner_stream="I am thinking.",
                )

            thread = threading.Thread(target=compact)
            thread.start()
            self.assertTrue(started.wait(timeout=5.0))
            compactor.append_live("event appended while compaction was running")
            release.set()
            thread.join(timeout=5.0)

            self.assertFalse(thread.is_alive())
            live = (compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            self.assertEqual(result["digest"], "digest of the compacted events")
            self.assertIn("event appended while compaction was running", live)
            self.assertNotIn("first event", live)
            self.assertEqual(compactor.recent_digest().strip(), "digest of the compacted events")

    def test_llm_failure_keeps_live_input_and_previous_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compactor = _compactor(tmp)
            (compactor.path / "recent_digest.txt").write_text("previous digest\n", encoding="utf-8")

            def llm_call(messages, options):
                raise RuntimeError("provider unavailable")

            compactor.llm_call = llm_call
            compactor.append_live("event that must survive a failed compaction")

            digest = compactor.compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertEqual(digest, "previous digest\n")
            self.assertEqual(
                (compactor.path / "live_timeline.txt").read_text(encoding="utf-8").strip(),
                "event that must survive a failed compaction",
            )
            self.assertEqual(compactor.recent_digest().strip(), "previous digest")

    def test_empty_llm_output_keeps_live_input_and_previous_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compactor = _compactor(tmp)
            (compactor.path / "recent_digest.txt").write_text("previous digest\n", encoding="utf-8")
            compactor.llm_call = lambda messages, options: "   \n"

            compactor.append_live("event that must survive an empty model reply")

            digest = compactor.compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertEqual(digest, "previous digest\n")
            self.assertEqual(
                (compactor.path / "live_timeline.txt").read_text(encoding="utf-8").strip(),
                "event that must survive an empty model reply",
            )
            self.assertEqual(compactor.recent_digest().strip(), "previous digest")

    def test_concurrent_compaction_serializes_snapshot_commits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compactor = _compactor(tmp)
            barrier = threading.Barrier(2, timeout=0.5)
            calls: list[int] = []
            calls_lock = threading.Lock()

            def llm_call(messages, options):
                with calls_lock:
                    calls.append(1)
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    pass
                return "digest from concurrent compaction"

            compactor.llm_call = llm_call
            compactor.append_live("event before concurrent compaction")
            results: list[str] = []

            def compact() -> None:
                results.append(compactor.compact_once(time_context="Runtime elapsed: 10s", inner_stream=""))

            threads = [threading.Thread(target=compact) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5.0)
                self.assertFalse(thread.is_alive())

            self.assertEqual(len(calls), 1)
            self.assertEqual(len(results), 2)
            self.assertTrue(all(item.strip() == "digest from concurrent compaction" for item in results))
            live = (compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            self.assertEqual(live.strip(), "")

    def test_stale_compaction_snapshot_cannot_overwrite_newer_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            older = _compactor(tmp)
            newer = _compactor(tmp)
            older_started = threading.Event()
            newer_started = threading.Event()
            release_older = threading.Event()
            release_newer = threading.Event()
            older_result: list[str] = []

            def older_llm(messages, options):
                older_started.set()
                release_older.wait(timeout=5.0)
                return "older snapshot digest"

            def newer_llm(messages, options):
                newer_started.set()
                release_newer.wait(timeout=5.0)
                return "newer snapshot digest"

            older.llm_call = older_llm
            newer.llm_call = newer_llm
            older.append_live("first event")

            def compact_older() -> None:
                older_result.append(older.compact_once(time_context="Runtime elapsed: 10s", inner_stream=""))

            older_thread = threading.Thread(target=compact_older)
            older_thread.start()
            self.assertTrue(older_started.wait(timeout=5.0))

            older.append_live("second event")
            newer_thread = threading.Thread(
                target=lambda: newer.compact_once(time_context="Runtime elapsed: 10s", inner_stream="")
            )
            newer_thread.start()
            self.assertTrue(newer_started.wait(timeout=5.0))
            release_newer.set()
            newer_thread.join(timeout=5.0)
            self.assertFalse(newer_thread.is_alive())

            release_older.set()
            older_thread.join(timeout=5.0)
            self.assertFalse(older_thread.is_alive())

            self.assertEqual(older.recent_digest().strip(), "newer snapshot digest")
            self.assertEqual(older_result[0].strip(), "newer snapshot digest")
            live = (older.path / "live_timeline.txt").read_text(encoding="utf-8")
            self.assertNotIn("first event", live)
            self.assertNotIn("second event", live)

    def test_concurrent_tool_result_appends_keep_every_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compactor = _compactor(tmp, max_chars=100000)
            writers = 4
            per_writer = 10

            def write(index: int) -> None:
                for item in range(per_writer):
                    compactor.append_tool_result(f"tool-{index}-{item}")

            threads = [threading.Thread(target=write, args=(index,)) for index in range(writers)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5.0)
                self.assertFalse(thread.is_alive())

            digest = compactor.tool_results_digest()
            for index in range(writers):
                for item in range(per_writer):
                    self.assertIn(f"tool-{index}-{item}", digest)


if __name__ == "__main__":
    unittest.main()
