"""Local speech simulation for the TUI debug input channel.

``DebugInputChannel.send_speech`` only appends one record to the runtime's
existing ``[debug_input]`` inbox.  The runtime consumer owns the rest: it
publishes the text as a refined STT segment (``source="speech"``) and starts
the same inline reply turn as a real utterance.  Nothing in this path opens a
microphone, calls a model, or reaches the network.

Every test uses a temporary project root; the runtime handoff test mocks the
session and reply callback so no live runtime is involved.
"""

from __future__ import annotations

import json
import socket
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from kokoro.action.tools.debug_input.runtime import _handle_line
from kokoro.tui import services
from kokoro.tui.services import DebugInputChannel, TuiServiceError

INBOX_RELATIVE = "data/debug/inbox.jsonl"
OUTBOX_RELATIVE = "data/debug/outbox.jsonl"


def _channel(root: Path) -> DebugInputChannel:
    return DebugInputChannel(
        root,
        config={
            "debug_input": {
                "inbox": INBOX_RELATIVE,
                "outbox": OUTBOX_RELATIVE,
            }
        },
    )


def _read_records(root: Path) -> list[dict]:
    path = root / INBOX_RELATIVE
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class SpeechModeAllowlistTests(unittest.TestCase):
    def test_speech_is_the_only_new_allowed_mode(self) -> None:
        self.assertEqual(DebugInputChannel.ALLOWED_MODES, ("turn", "event", "speech"))

    def test_mode_is_normalized_before_the_allowlist_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel(Path(tmp))
            sent = channel.send_text("嗨", mode="SPEECH")
            self.assertEqual(sent["mode"], "speech")
            self.assertEqual(_read_records(Path(tmp))[0]["mode"], "speech")

    def test_other_modes_are_rejected_without_touching_the_inbox(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = _channel(root)
            for mode in ("command", "shell", "voice", "stt", "mic", "llm", "network"):
                with self.assertRaises(TuiServiceError):
                    channel.send_text("测试", mode=mode)
            self.assertFalse((root / INBOX_RELATIVE).exists())


class SpeechRecordTests(unittest.TestCase):
    def test_send_speech_writes_the_existing_inbox_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = _channel(root)
            self.assertEqual(channel.paths["inbox"], INBOX_RELATIVE)
            self.assertTrue(channel.inbox.is_relative_to(root))

            with mock.patch.object(
                socket, "socket", side_effect=AssertionError("speech input opened a socket")
            ), mock.patch.object(
                subprocess, "Popen", side_effect=AssertionError("speech input spawned a process")
            ):
                sent = channel.send_speech("雪吱，晚上好！", debug_id="speech-1")

            records = _read_records(root)
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(
                set(record), {"ts", "mode", "text", "debug_id", "interrupt"}
            )
            self.assertEqual(record["mode"], "speech")
            self.assertEqual(record["text"], "雪吱，晚上好！")
            self.assertEqual(record["debug_id"], "speech-1")
            self.assertTrue(record["interrupt"])
            self.assertTrue(record["ts"])
            self.assertEqual(sent["text"], record["text"])
            self.assertFalse((root / OUTBOX_RELATIVE).exists())

    def test_speech_content_is_preserved_verbatim(self) -> None:
        text = '他说：“别把引号、反斜杠 \\ 和换行\n都丢掉。”带 emoji 😊 和标点——都要保留。'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = _channel(root)
            channel.send_speech(text)
            record = _read_records(root)[0]
            self.assertEqual(record["text"], text)
            self.assertEqual(channel.read_inbox(limit=5)[0]["text"], text)

    def test_long_speech_is_preserved_up_to_the_protocol_limit(self) -> None:
        text = "说" * (services.MAX_DEBUG_INPUT_CHARS - 10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = _channel(root)
            channel.send_speech(text)
            self.assertEqual(_read_records(root)[0]["text"], text)

    def test_interrupt_can_be_disabled_for_speech(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = _channel(root)
            channel.send_speech("在吗？", interrupt=False)
            self.assertFalse(_read_records(root)[0]["interrupt"])

    def test_empty_or_control_only_speech_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel(Path(tmp))
            for text in ("", "   ", "\x1b]0;title\x07"):
                with self.assertRaises(ValueError):
                    channel.send_speech(text)
            with self.assertRaises(TuiServiceError):
                channel.send_speech("在吗？", debug_id="bad id")

    def test_runtime_consumes_speech_as_stt_input_and_replies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = _channel(root)
            channel.send_speech("雪吱，在吗？", interrupt=True, debug_id="speech-2")
            record = _read_records(root)[0]

            published: list[tuple[str, dict]] = []
            replies: list[str] = []
            reply_done = threading.Event()

            class _FakeSession:
                user_name = "用户"
                life_runtime = mock.Mock()

                def record_input_event(self, text: str, **kwargs):
                    published.append((text, kwargs))
                    return mock.Mock(id="evt-1", priority="high")

            def _handle_turn(text: str) -> None:
                replies.append(text)
                reply_done.set()

            outbox = root / OUTBOX_RELATIVE
            outbox.parent.mkdir(parents=True, exist_ok=True)
            _handle_line(
                json.dumps(record, ensure_ascii=False),
                outbox=outbox,
                session=_FakeSession(),
                machine=None,
                handle_turn=_handle_turn,
                cancel_slot=[None],
                dialogue=None,
                seq=1,
                allow_interrupt=True,
                default_mode="turn",
            )

            self.assertTrue(reply_done.wait(2.0))
            self.assertEqual(replies, ["雪吱，在吗？"])
            self.assertEqual(len(published), 1)
            text, kwargs = published[0]
            self.assertEqual(text, "雪吱，在吗？")
            self.assertEqual(kwargs["source"], "speech")
            self.assertEqual(kwargs["metadata"]["input_source"], "stt")
            self.assertEqual(kwargs["metadata"]["reason"], "debug_input_speech")


class SupervisorSpeechTests(unittest.TestCase):
    def _supervisor(self, root: Path) -> services.RuntimeSupervisor:
        config_dir = root / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "15_debug_input.toml").write_text(
            '[debug_input]\n'
            f'inbox = "{INBOX_RELATIVE}"\n'
            f'outbox = "{OUTBOX_RELATIVE}"\n',
            encoding="utf-8",
        )
        supervisor = services.RuntimeSupervisor(root)
        process = mock.Mock()
        process.poll.return_value = None
        supervisor._process = process
        supervisor._options = services.RuntimeLaunchOptions(character="lerwa")
        return supervisor

    def test_send_speech_delegates_to_the_local_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            supervisor = self._supervisor(root)
            sent = supervisor.send_speech("雪吱？")
            self.assertEqual(sent["mode"], "speech")
            self.assertTrue(sent["interrupt"])
            self.assertEqual(_read_records(root)[0]["text"], "雪吱？")

    def test_send_speech_requires_a_running_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            supervisor = self._supervisor(Path(tmp))
            supervisor._process = None
            with self.assertRaises(services.RuntimeBusyError):
                supervisor.send_speech("在吗？")


if __name__ == "__main__":
    unittest.main()
