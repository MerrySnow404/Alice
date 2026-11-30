from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from kokoro.life.context_compactor import REALTIME_DIGEST_MARKER, ContextCompactor


def _compactor(tmp: str, *, max_chars: int = 2000) -> ContextCompactor:
    return ContextCompactor(character_id="test_role", root=Path(tmp), llm_call=None, max_chars=max_chars)


def _threshold_compactor(tmp: str, *, llm_call=None, **kwargs) -> ContextCompactor:
    settings = {
        "compact_min_chars": 500,
        "compact_min_events": 8,
        "compact_max_wait_seconds": 600.0,
        "compact_realtime_max_chars": 200,
    }
    settings.update(kwargs)
    return ContextCompactor(
        character_id="test_role",
        root=Path(tmp),
        llm_call=llm_call,
        max_chars=int(settings.pop("max_chars", 2000)),
        **settings,
    )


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

class ContextCompactionThresholdTests(unittest.TestCase):
    def test_below_threshold_defers_and_keeps_bounded_realtime_material(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[dict] = []

            def llm_call(messages, options):
                calls.append(dict(options or {}))
                return "compacted digest"

            compactor = _threshold_compactor(tmp, llm_call=llm_call)
            (compactor.path / "recent_digest.txt").write_text("previous digest\n", encoding="utf-8")

            compactor.append_live("small event one")
            outcome = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertTrue(outcome.deferred)
            self.assertFalse(outcome.compacted)
            self.assertEqual(outcome.reason, "below_threshold")
            self.assertEqual(calls, [])
            self.assertIn("previous digest", outcome.digest)
            self.assertIn("small event one", outcome.digest)
            self.assertIn(REALTIME_DIGEST_MARKER, outcome.digest)
            self.assertEqual(outcome.digest.count("small event one"), 1)
            live = (compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            self.assertIn("small event one", live)
            self.assertEqual(compactor.recent_digest().strip(), "previous digest")

    def test_deferred_realtime_material_stays_bounded_by_max_chars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compactor = _threshold_compactor(
                tmp,
                max_chars=300,
                compact_min_chars=5000,
                compact_min_events=50,
                compact_realtime_max_chars=120,
            )
            (compactor.path / "recent_digest.txt").write_text("d" * 250 + "\n", encoding="utf-8")
            compactor.append_live("head_" + ("x" * 900) + "_tail")

            outcome = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertTrue(outcome.deferred)
            self.assertLessEqual(len(outcome.digest), 300)
            self.assertIn("_tail", outcome.digest)
            self.assertNotIn("head_", outcome.digest)

    def test_threshold_chars_triggers_compaction_and_clears_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            attempts: list[dict] = []

            def llm_call(messages, options):
                attempts.append(dict(options or {}))
                return "compacted digest"

            compactor = _threshold_compactor(
                tmp,
                llm_call=llm_call,
                compact_min_chars=50,
                compact_min_events=100,
            )
            compactor.append_live("x" * 80)

            outcome = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertTrue(outcome.compacted)
            self.assertFalse(outcome.deferred)
            self.assertEqual(outcome.digest.strip(), "compacted digest")
            self.assertEqual(len(attempts), 1)
            live = (compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            self.assertEqual(live.strip(), "")

    def test_threshold_events_triggers_compaction_for_small_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            attempts: list[dict] = []

            def llm_call(messages, options):
                attempts.append(dict(options or {}))
                return "compacted digest"

            compactor = _threshold_compactor(
                tmp,
                llm_call=llm_call,
                compact_min_chars=10000,
                compact_min_events=3,
            )
            for index in range(2):
                compactor.append_live(f"tiny-{index}")
            deferred = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")
            self.assertEqual(deferred.reason, "below_threshold")

            compactor.append_live("tiny-2")
            outcome = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertTrue(outcome.compacted)
            self.assertEqual(len(attempts), 1)

    def test_event_threshold_counts_input_blocks_not_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            attempts: list[dict] = []

            def llm_call(messages, options):
                attempts.append(dict(options or {}))
                return "compacted digest"

            compactor = _threshold_compactor(
                tmp,
                llm_call=llm_call,
                compact_min_chars=10000,
                compact_min_events=2,
            )
            block = (
                '<input_event seq="{seq}" type="text" source="debug" timestamp="t" age="0s">\n'
                "content {seq}\n"
                "</input_event>"
            )
            compactor.append_live(block.format(seq=1))
            first = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertTrue(first.deferred)
            self.assertEqual(first.live_events, 1)
            self.assertEqual(attempts, [])

            compactor.append_live(block.format(seq=2))
            second = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertTrue(second.compacted)
            self.assertEqual(second.live_events, 2)
            self.assertEqual(len(attempts), 1)

    def test_deferred_tail_drops_input_event_blocks_already_in_batch(self) -> None:
        block = (
            '<input_event seq="{seq}" type="text" source="debug" timestamp="t" age="{age}">\n'
            "content {seq}\n"
            "</input_event>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            compactor = _threshold_compactor(tmp, compact_min_events=50, compact_realtime_max_chars=4000)
            compactor.append_live(block.format(seq=1, age="0s"))
            compactor.append_live(block.format(seq=2, age="0s"))

            outcome = compactor.maybe_compact_once(
                time_context="Runtime elapsed: 10s",
                inner_stream="",
                covered_text=block.format(seq=2, age="3s"),
            )

            self.assertTrue(outcome.deferred)
            self.assertIn("content 1", outcome.digest)
            self.assertNotIn("content 2", outcome.digest)

    def test_max_wait_forces_compaction_for_small_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            attempts: list[dict] = []

            def llm_call(messages, options):
                attempts.append(dict(options or {}))
                return "compacted digest"

            compactor = _threshold_compactor(
                tmp,
                llm_call=llm_call,
                compact_min_chars=10000,
                compact_min_events=1000,
                compact_max_wait_seconds=0.05,
            )
            compactor.append_live("tiny event")

            first = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")
            self.assertTrue(first.deferred)
            self.assertIn("tiny event", first.digest)

            time.sleep(0.08)
            second = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertTrue(second.compacted)
            self.assertEqual(len(attempts), 1)
            self.assertEqual(second.digest.strip(), "compacted digest")

    def test_deferred_tail_skips_material_already_in_event_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compactor = _threshold_compactor(tmp, compact_realtime_max_chars=500)
            compactor.append_live("older uncompacted line")
            compactor.append_live("newest line already in the batch")

            outcome = compactor.maybe_compact_once(
                time_context="Runtime elapsed: 10s",
                inner_stream="",
                covered_text="[debug] newest line already in the batch\n",
            )

            self.assertTrue(outcome.deferred)
            self.assertIn("older uncompacted line", outcome.digest)
            self.assertNotIn("newest line already in the batch", outcome.digest)

    def test_concurrent_appends_stay_visible_while_compaction_is_deferred(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            compactor = _threshold_compactor(
                tmp,
                compact_min_chars=5000,
                compact_min_events=50,
                compact_realtime_max_chars=5000,
            )
            writers = 3
            per_writer = 5

            def write(index: int) -> None:
                for item in range(per_writer):
                    compactor.append_live(f"event-{index}-{item}")

            threads = [threading.Thread(target=write, args=(index,)) for index in range(writers)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5.0)
                self.assertFalse(thread.is_alive())

            outcome = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertTrue(outcome.deferred)
            live = (compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            for index in range(writers):
                for item in range(per_writer):
                    line = f"event-{index}-{item}"
                    self.assertEqual(outcome.digest.count(line), 1)
                    self.assertIn(line, live)

    def test_failed_compaction_keeps_material_and_backs_off_before_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            attempts: list[int] = []

            def llm_call(messages, options):
                attempts.append(1)
                raise RuntimeError("provider unavailable")

            compactor = _threshold_compactor(
                tmp,
                llm_call=llm_call,
                compact_min_chars=10,
                compact_retry_seconds=60.0,
                compact_realtime_max_chars=500,
            )
            (compactor.path / "recent_digest.txt").write_text("previous digest\n", encoding="utf-8")
            compactor.append_live("event that must survive a failed compaction")

            failed = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")
            retried = compactor.maybe_compact_once(time_context="Runtime elapsed: 12s", inner_stream="")

            self.assertFalse(failed.compacted)
            self.assertEqual(failed.reason, "compaction_failed")
            self.assertIn("event that must survive a failed compaction", failed.digest)
            self.assertTrue(retried.deferred)
            self.assertEqual(retried.reason, "retry_backoff")
            self.assertEqual(len(attempts), 1)
            live = (compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            self.assertIn("event that must survive a failed compaction", live)
            self.assertEqual(compactor.recent_digest().strip(), "previous digest")

    def test_backlog_larger_than_max_chars_is_drained_in_order_without_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seen: list[str] = []

            def llm_call(messages, options):
                seen.append("\n".join(str(message.get("content", "")) for message in messages))
                return f"digest-{len(seen)}"

            compactor = _threshold_compactor(
                tmp,
                llm_call=llm_call,
                max_chars=100,
                compact_min_chars=1,
                compact_realtime_max_chars=200,
            )
            lines = [f"line-{index}-" + ("x" * 20) for index in range(6)]
            for line in lines:
                compactor.append_live(line)

            for _ in range(10):
                outcome = compactor.maybe_compact_once(time_context="Runtime elapsed: 10s", inner_stream="")
                if not (compactor.path / "live_timeline.txt").read_text(encoding="utf-8").strip():
                    break
                self.assertTrue(outcome.compacted or outcome.deferred)

            live = (compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            self.assertEqual(live.strip(), "")
            self.assertGreaterEqual(len(seen), 2)
            self.assertIn("line-0-", seen[0])
            self.assertNotIn("line-5-", seen[0])
            self.assertIn("line-5-", seen[-1])
            joined = "\n".join(seen)
            for index in range(6):
                self.assertEqual(joined.count(f"line-{index}-"), 1)

    def test_forced_compact_once_ignores_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            attempts: list[dict] = []

            def llm_call(messages, options):
                attempts.append(dict(options or {}))
                return "forced digest"

            compactor = _threshold_compactor(
                tmp,
                llm_call=llm_call,
                compact_min_chars=10000,
                compact_min_events=1000,
                compact_max_wait_seconds=10000.0,
            )
            compactor.append_live("tiny forced event")

            digest = compactor.compact_once(time_context="Runtime elapsed: 10s", inner_stream="")

            self.assertEqual(digest.strip(), "forced digest")
            self.assertEqual(len(attempts), 1)
            live = (compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            self.assertEqual(live.strip(), "")


if __name__ == "__main__":
    unittest.main()
