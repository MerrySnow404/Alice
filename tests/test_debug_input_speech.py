"""Debug input speech mode: publish STT-shaped event and reuse the inline reply path."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from kokoro.action.tools.debug_input import runtime as debug_input_runtime
from kokoro.core import input_events


class _FakeLifeRuntime:
    def __init__(self) -> None:
        self.marked: list[tuple[str, str]] = []

    def mark_speech_input_handled(self, text: str, *, reason: str = "") -> None:
        self.marked.append((text, reason))

    def is_speech_input_handled(self, text: str) -> bool:
        return any(marked_text == text for marked_text, _ in self.marked)


class _FakeSession:
    def __init__(self, user_name: str = "雪吱") -> None:
        self.user_name = user_name
        self.event_bus = input_events.InputEventBus()
        self.life_runtime = _FakeLifeRuntime()
        self.events: list[input_events.InputEvent] = []

    def record_input_event(
        self,
        content: str,
        *,
        source: str = "text",
        event_type: str = "text",
        metadata: dict | None = None,
        priority: input_events.InputPriority = "normal",
        lifetime: input_events.InputLifetime = "session",
        privacy=None,
    ) -> input_events.InputEvent:
        event = input_events.InputEvent(
            type=event_type,
            source=source,
            content=content,
            metadata=metadata or {},
            priority=priority,
            lifetime=lifetime,
            privacy=privacy,
        )
        self.events.append(event)
        self.event_bus.publish(event)
        return event


class _FakeState:
    value = "idle"


class _FakeMachine:
    def __init__(self) -> None:
        self.state = _FakeState()


class _FakeDialogue:
    def __init__(self) -> None:
        self.cancel_calls = 0

    def cancel_plans(self) -> None:
        self.cancel_calls += 1


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _wait_until(predicate, *, timeout: float = 3.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class DebugInputSpeechTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.inbox = self.root / "data" / "debug" / "inbox.jsonl"
        self.outbox = self.root / "data" / "debug" / "outbox.jsonl"
        self.config = {
            "debug_input": {
                "enabled": True,
                "inbox": str(self.inbox),
                "outbox": str(self.outbox),
                "poll_seconds": 0.02,
            }
        }
        self.session = _FakeSession()
        self.machine = _FakeMachine()
        self.dialogue = _FakeDialogue()
        self.cancel_slot: list[threading.Event | None] = [threading.Event()]
        self.turn_started = threading.Event()
        self.seen_texts: list[str] = []
        self.handled_flags: list[bool] = []
        self.runtime = None

    def tearDown(self) -> None:
        if self.runtime is not None:
            self.runtime.stop()
        self._tmp.cleanup()

    def _handle_turn(self, text: str) -> None:
        self.seen_texts.append(text)
        self.handled_flags.append(self.session.life_runtime.is_speech_input_handled(text))
        self.turn_started.set()

    def _start(self) -> None:
        self.runtime = debug_input_runtime.start(
            config=self.config,
            root=self.root,
            session=self.session,
            machine=self.machine,
            handle_turn=self._handle_turn,
            cancel_slot=self.cancel_slot,
            dialogue=self.dialogue,
        )
        self.assertIsNotNone(self.runtime.thread)
        # Give the watcher time to record the initial inbox offset before appending.
        time.sleep(0.25)

    def _send(self, payload: dict) -> None:
        with self.inbox.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _outbox_records(self, record_type: str) -> list[dict]:
        return [record for record in _read_jsonl(self.outbox) if record.get("type") == record_type]

    def test_speech_publishes_stt_event_and_runs_inline_reply(self) -> None:
        self._start()
        self._send({"mode": "speech", "text": "今天有点累", "debug_id": "speech-1"})

        self.assertTrue(self.turn_started.wait(3.0), "speech mode did not invoke handle_turn")
        self.assertEqual(self.seen_texts, ["今天有点累"])
        self.assertEqual(self.handled_flags, [True])
        self.assertEqual(self.session.life_runtime.marked, [("今天有点累", "debug_input_speech")])

        self.assertEqual(len(self.session.events), 1)
        event = self.session.events[0]
        self.assertEqual(event.source, "speech")
        self.assertEqual(event.type, "text")
        self.assertEqual(event.priority, "high")
        self.assertEqual(event.metadata["speaker"], "雪吱")
        self.assertEqual(event.metadata["input_source"], "stt")
        self.assertEqual(event.metadata["reason"], "debug_input_speech")
        self.assertTrue(event.metadata["interrupts_prior_focus"])
        self.assertEqual(event.metadata["attention_reset"], "latest_user_input")

        accepted = self._outbox_records("debug_accepted")
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["mode"], "speech")
        self.assertEqual(accepted[0]["event_id"], event.id)
        self.assertEqual(accepted[0]["text"], "今天有点累")
        self.assertEqual(len(self._outbox_records("debug_turn_started")), 1)

        self.assertTrue(self.cancel_slot[0].is_set())
        self.assertGreaterEqual(self.dialogue.cancel_calls, 1)

    def test_speech_interrupt_can_be_disabled(self) -> None:
        self._start()
        self._send({"mode": "speech", "text": "好的", "interrupt": False})

        self.assertTrue(self.turn_started.wait(3.0))
        self.assertFalse(self.cancel_slot[0].is_set())

    def test_event_mode_publishes_without_reply(self) -> None:
        self._start()
        self._send({"mode": "event", "text": "背景里的电视声"})

        self.assertTrue(
            _wait_until(lambda: bool(self._outbox_records("debug_accepted"))),
            "event mode was not accepted",
        )
        time.sleep(0.3)
        self.assertFalse(self.turn_started.is_set())
        self.assertEqual(self.seen_texts, [])
        self.assertEqual(self.dialogue.cancel_calls, 0)
        self.assertFalse(self.cancel_slot[0].is_set())

        self.assertEqual(len(self.session.events), 1)
        event = self.session.events[0]
        self.assertEqual(event.source, "debug_text")
        self.assertEqual(event.metadata["mode"], "event")

    def test_command_mode_has_no_regression(self) -> None:
        self._start()
        self._send({"mode": "command", "text": "state"})
        self.assertTrue(
            _wait_until(lambda: bool(self._outbox_records("debug_state"))),
            "state command produced no result",
        )

        self._send({"mode": "command", "text": "cancel"})
        self.assertTrue(
            _wait_until(lambda: bool(self._outbox_records("debug_command_result"))),
            "cancel command produced no result",
        )
        result = self._outbox_records("debug_command_result")[0]
        self.assertEqual(result["command"], "cancel")
        self.assertTrue(result["cancelled"])
        self.assertTrue(self.cancel_slot[0].is_set())

        self.assertFalse(self.turn_started.is_set())
        self.assertEqual(self.session.events, [])

    def test_empty_speech_is_rejected(self) -> None:
        self._start()
        self._send({"mode": "speech", "text": "   "})

        self.assertTrue(
            _wait_until(lambda: bool(self._outbox_records("debug_rejected"))),
            "empty speech was not rejected",
        )
        rejected = self._outbox_records("debug_rejected")[0]
        self.assertEqual(rejected["reason"], "empty text")
        self.assertEqual(self.session.events, [])
        self.assertFalse(self.turn_started.is_set())

    def test_unknown_mode_is_rejected(self) -> None:
        self._start()
        self._send({"mode": "teleport", "text": "随意"})

        self.assertTrue(
            _wait_until(lambda: bool(self._outbox_records("debug_rejected"))),
            "unknown mode was not rejected",
        )
        rejected = self._outbox_records("debug_rejected")[0]
        self.assertEqual(rejected["reason"], "unknown mode: teleport")
        self.assertEqual(self.session.events, [])
        self.assertFalse(self.turn_started.is_set())

    def test_turn_mode_still_defaults_interrupt(self) -> None:
        self._start()
        self._send({"mode": "turn", "text": "你好"})

        self.assertTrue(self.turn_started.wait(3.0))
        self.assertEqual(self.seen_texts, ["你好"])
        self.assertEqual(len(self.session.events), 1)
        self.assertEqual(self.session.events[0].source, "debug_text")
        self.assertTrue(self.cancel_slot[0].is_set())


if __name__ == "__main__":
    unittest.main()
