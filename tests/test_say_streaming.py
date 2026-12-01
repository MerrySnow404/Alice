"""Deterministic tests for say LLM-to-TTS streaming and speech segmentation.

No network, no audio, no real TTS backend: the engine and the LLM stream are
mocked, so first-segment timing, continuation, cancellation and empty replies
are exercised exactly and repeatably.
"""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from collections import deque
from unittest import mock

from kokoro.action.tools.say import streaming
from kokoro.action.tools.say.speech_segmentation import (
    SpeechSegmenter,
    next_segment,
    visible_len,
)


_MIN = 8
_MAX = 28


def _segmenter() -> SpeechSegmenter:
    return SpeechSegmenter(min_sentence_chars=_MIN, max_chunk_chars=_MAX)


def _make_stream(steps):
    """Build a fake llm_client.stream_chat.

    Each step is either a token to yield or a zero-arg callable executed at
    that point in the stream (used to assert state mid-stream).
    """

    def stream_chat(*_args, **_kwargs):
        for step in steps:
            if callable(step):
                step()
            else:
                yield step

    return stream_chat


class FakeTTS:
    def __init__(self) -> None:
        self.pushes: list[str] = []
        self.end_sentence_calls: list[object] = []
        self.interrupted = False
        self.is_playing = False

    def push(self, text: str) -> None:
        self.pushes.append(text)

    def end_sentence(self, wait: bool = True) -> None:
        self.end_sentence_calls.append(wait)

    def interrupt(self) -> None:
        self.interrupted = True


def _run_chat(steps, *, engine, cancel_event=None, log=None):
    patches = [
        mock.patch.object(streaming.llm_client, "stream_chat", _make_stream(steps)),
        mock.patch.object(streaming, "_segmenter_from_config", _segmenter),
    ]
    if log is not None:
        patches.append(mock.patch.object(streaming.lifecycle_debug, "log", log))
    out = io.StringIO()
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        with contextlib.redirect_stdout(out):
            reply, cancelled = streaming.chat_stream(
                [{"role": "user", "content": "hi"}],
                "Alice",
                "test-model",
                engine,
                cancel_event=cancel_event,
            )
    return reply, cancelled


class SpeechSegmenterTests(unittest.TestCase):
    def test_short_hard_sentence_emits_immediately(self):
        seg = _segmenter()
        self.assertEqual(seg.feed("嗯。"), ["嗯。"])

    def test_soft_boundary_waits_for_minimum_chars(self):
        seg = _segmenter()
        self.assertEqual(seg.feed("你好，"), [])
        self.assertEqual(seg.pending, "你好，")
        self.assertEqual(seg.feed("我是爱丽丝。"), ["你好，我是爱丽丝。"])

    def test_soft_boundary_emits_once_long_enough(self):
        seg = _segmenter()
        out = seg.feed("今天天气真的很不错，我们走吧。")
        self.assertEqual(out, ["今天天气真的很不错，", "我们走吧。"])

    def test_bare_ellipsis_is_never_spoken_alone(self):
        seg = _segmenter()
        self.assertEqual(seg.feed("……"), [])
        self.assertEqual(seg.feed("好吧。"), ["……好吧。"])
        self.assertIsNone(_segmenter().flush())

    def test_ellipsis_split_only_when_run_complete(self):
        seg = _segmenter()
        self.assertEqual(seg.feed("我想……"), [])
        self.assertEqual(seg.feed("你。"), ["我想……", "你。"])

    def test_closing_quote_stays_with_sentence(self):
        seg = _segmenter()
        self.assertEqual(seg.feed("“你好。”她说。"), ["“你好。”", "她说。"])

    def test_force_cut_without_punctuation(self):
        seg = SpeechSegmenter(min_sentence_chars=_MIN, max_chunk_chars=10)
        self.assertEqual(seg.feed("一二三四五六七八九十十一"), ["一二三四五六七八九十"])
        self.assertEqual(seg.flush(), "十一")

    def test_flush_returns_tail_and_ignores_punctuation_only(self):
        seg = _segmenter()
        seg.feed("还没说完")
        self.assertEqual(seg.flush(), "还没说完")
        self.assertIsNone(seg.flush())

    def test_segments_reconstruct_original_text(self):
        text = "你好，我是爱丽丝。今天天气不错，我们出去走走吧。……嗯。"
        seg = _segmenter()
        pieces: list[str] = []
        for ch in text:
            pieces.extend(seg.feed(ch))
        tail = seg.flush()
        if tail:
            pieces.append(tail)
        self.assertEqual("".join(pieces), text.strip())

    def test_next_segment_never_returns_punctuation_only(self):
        self.assertIsNone(next_segment("……", min_sentence_chars=_MIN, max_chunk_chars=_MAX))
        self.assertIsNone(next_segment("。。", min_sentence_chars=_MIN, max_chunk_chars=_MAX))


class ChatStreamTests(unittest.TestCase):
    def test_first_sentence_pushed_immediately_then_continuation(self):
        engine = FakeTTS()
        observed: dict[str, list[str]] = {}

        def snapshot_after_first():
            observed["pushes"] = list(engine.pushes)

        reply, cancelled = _run_chat(
            ["你", "好", "。", snapshot_after_first, "今", "天", "很", "好", "。"],
            engine=engine,
        )
        # The first complete sentence reaches TTS before the rest of the stream.
        self.assertEqual(observed.get("pushes"), ["你好。"])
        self.assertEqual(engine.pushes, ["你好。", "今天很好。"])
        self.assertEqual(reply, "你好。今天很好。")
        self.assertFalse(cancelled)
        self.assertEqual(engine.end_sentence_calls, [False])

    def test_no_fragment_is_pushed_as_first_segment(self):
        engine = FakeTTS()
        _run_chat(["……", "我", "想", "想", "。", "嗯", "。"], engine=engine)
        for push in engine.pushes:
            self.assertGreater(visible_len(push), 0, push)
        self.assertEqual(engine.pushes, ["……我想想。", "嗯。"])

    def test_cancellation_stops_pushes_and_skips_end_sentence(self):
        engine = FakeTTS()
        cancel_event = threading.Event()

        def cancel_after_first():
            cancel_event.set()

        reply, cancelled = _run_chat(
            ["你好。", cancel_after_first, "迟到的。"],
            engine=engine,
            cancel_event=cancel_event,
        )
        self.assertTrue(cancelled)
        self.assertEqual(engine.pushes, ["你好。"])
        self.assertEqual(reply, "你好。")
        self.assertEqual(engine.end_sentence_calls, [])

    def test_empty_response_pushes_nothing(self):
        engine = FakeTTS()
        reply, cancelled = _run_chat([], engine=engine)
        self.assertEqual(reply, "")
        self.assertFalse(cancelled)
        self.assertEqual(engine.pushes, [])
        self.assertEqual(engine.end_sentence_calls, [])

    def test_first_segment_trace_event_has_no_text(self):
        engine = FakeTTS()
        log = mock.Mock()
        _run_chat(["你", "好", "。"], engine=engine, log=log)
        log.assert_called_once()
        args, kwargs = log.call_args
        self.assertEqual(args, ("say.tts.first_segment",))
        self.assertEqual(set(kwargs), {"elapsed_s", "chars"})
        self.assertEqual(kwargs["chars"], 3)
        self.assertNotIn("你好", repr(kwargs))


class FirstAudioEventTests(unittest.TestCase):
    def test_note_first_audio_logs_timing_only(self):
        from kokoro.action.tools.say import tts as tts_mod

        with mock.patch("kokoro.core.lifecycle_debug.log") as log:
            tts_mod.note_first_audio("minimax", 0.42)
        log.assert_called_once()
        args, kwargs = log.call_args
        self.assertEqual(args, ("say.tts.first_audio",))
        self.assertEqual(kwargs["engine"], "minimax")
        self.assertEqual(kwargs["elapsed_s"], 0.42)
        self.assertEqual(kwargs["source"], "playback")
        self.assertEqual(set(kwargs), {"engine", "elapsed_s", "source"})


class MinimaxPushTests(unittest.TestCase):
    """The MiniMax buffer must not emit a bare ellipsis or a short crumb."""

    def _engine(self):
        try:
            from kokoro.action.tools.say import tts_minimax_streaming as mm
        except Exception as exc:  # audio deps missing in some environments
            self.skipTest(f"minimax backend unavailable: {exc}")
        engine = object.__new__(mm.StreamingTTS)
        engine._prepare_fail_count = 0
        engine._last_prepare_fail_at = 0.0
        engine._llm_text_started_at = 0.0
        engine._min_sentence_chars = _MIN
        engine._max_chunk_chars = _MAX
        engine._buf = []
        engine._session_done = False
        engine._ws_started = threading.Event()
        engine._ws_started.set()
        engine._ws = object()
        engine._sent = []
        engine._try_send = lambda text: engine._sent.append(text) or True
        return engine

    def test_bare_ellipsis_held_until_text_arrives(self):
        engine = self._engine()
        engine.push("……")
        self.assertEqual(engine._sent, [])
        engine.push("好吧。")
        self.assertEqual(engine._sent, ["……好吧。"])

    def test_short_soft_clause_is_held(self):
        engine = self._engine()
        engine.push("嗯，")
        self.assertEqual(engine._sent, [])
        engine.push("我知道了。")
        self.assertEqual(engine._sent, ["嗯，我知道了。"])


class MinimaxSendPayloadTests(unittest.TestCase):
    """_try_send must serialize task_continue JSON onto a mocked WebSocket.

    The WebSocket is a Mock, so nothing leaves the process.  Credential checks
    compare against config values without ever printing them.
    """

    def _engine(self):
        try:
            from kokoro.action.tools.say import tts_minimax_streaming as mm
        except Exception as exc:  # audio deps missing in some environments
            self.skipTest(f"minimax backend unavailable: {exc}")
        engine = object.__new__(mm.StreamingTTS)
        engine._prepare_fail_count = 0
        engine._last_prepare_fail_at = 0.0
        engine._llm_text_started_at = 0.0
        engine._min_sentence_chars = _MIN
        engine._max_chunk_chars = _MAX
        engine._buf = []
        engine._session_done = False
        engine._ws_started = threading.Event()
        engine._ws_started.set()
        engine._ws = mock.Mock()
        engine._pending_lock = threading.Lock()
        engine._pending_count = 0
        engine._inflight_texts = deque()
        engine._all_done = threading.Event()
        engine._all_done.set()
        return engine

    def _sent_payload(self, engine) -> str:
        self.assertEqual(engine._ws.send.call_count, 1)
        payload = engine._ws.send.call_args.args[0]
        self.assertIsInstance(payload, str)
        return payload

    def test_try_send_serializes_task_continue(self):
        engine = self._engine()
        self.assertTrue(engine._try_send("你好。"))
        self.assertEqual(
            json.loads(self._sent_payload(engine)),
            {"event": "task_continue", "text": "你好。"},
        )
        self.assertEqual(engine._pending_count, 1)
        self.assertEqual(list(engine._inflight_texts), ["你好。"])
        self.assertFalse(engine._all_done.is_set())

    def test_push_reaches_same_payload_without_reconnect(self):
        engine = self._engine()
        engine.prepare = mock.Mock(side_effect=AssertionError("must not reconnect"))
        engine.push("今天很好。")
        self.assertEqual(
            json.loads(self._sent_payload(engine)),
            {"event": "task_continue", "text": "今天很好。"},
        )
        engine.prepare.assert_not_called()

    def test_payload_carries_no_credentials(self):
        from kokoro.action.tools.say import tts_minimax_config as mm_config

        engine = self._engine()
        self.assertTrue(engine._try_send("嗯。"))
        payload = self._sent_payload(engine)
        self.assertNotIn("Authorization", payload)
        self.assertNotIn("Bearer", payload)
        api_key = str(getattr(mm_config, "MINIMAX_API_KEY", "") or "")
        self.assertFalse(api_key and api_key in payload, "payload must not echo credentials")

    def test_send_failure_is_reported_without_credentials(self):
        from kokoro.action.tools.say import tts_minimax_config as mm_config

        engine = self._engine()
        engine._ws.send.side_effect = RuntimeError("mock websocket closed")
        with self.assertLogs("kokoro.action.tools.say.tts_minimax_streaming", level="DEBUG") as captured:
            self.assertFalse(engine._try_send("嗯。"))
        logged = "\n".join(captured.output)
        self.assertIn("mock websocket closed", logged)
        api_key = str(getattr(mm_config, "MINIMAX_API_KEY", "") or "")
        self.assertFalse(api_key and api_key in logged, "log must not echo credentials")
        self.assertTrue(engine._session_done)
        self.assertEqual(engine._pending_count, 0)
        self.assertEqual(list(engine._buf), ["嗯。"])


if __name__ == "__main__":
    unittest.main()
