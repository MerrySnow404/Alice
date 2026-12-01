"""Pending speech turn buffer: short utterance deadlines, flush, and text safety.

Covers the short-utterance deadline rule (`turn_deadline_delay`) and the
text/deadline buffer semantics used before echo filtering and turn publishing.
"""

from __future__ import annotations

import threading
import unittest
from unittest import mock

import kokoro.action.tools.speech_input.buffer as buffer_mod
from kokoro.action.tools.speech_input.buffer import (
    PendingSpeechTurnBuffer,
    merge_text,
    turn_deadline_delay,
)
from kokoro.action.tools.speech_input.single_turns import (
    flush_single_speech_turn,
    queue_single_user_utterance,
)
from kokoro.core import state_machine as sm


def _base_seconds(value: float):
    return mock.patch.object(buffer_mod.cfg, "stt_turn_merge_seconds", return_value=value)


class ShortUtteranceDeadlineTests(unittest.TestCase):
    def test_plain_short_utterance_gets_extra_wait(self) -> None:
        with _base_seconds(0.0):
            self.assertEqual(turn_deadline_delay("你好"), 1.2)
            self.assertEqual(turn_deadline_delay("我"), 1.2)
            self.assertEqual(turn_deadline_delay("你好吧你"), 1.2)

    def test_terminal_punctuation_and_particles_use_base(self) -> None:
        with _base_seconds(0.0):
            for text in ("嗯？", "嗯?", "你好。", "好！", "真的!", "嗯…", "嗯...", "好吧", "你好吗", "好呢", "走呀", "什么"):
                with self.subTest(text=text):
                    self.assertEqual(turn_deadline_delay(text), 0.0)

    def test_padded_short_utterance_is_judged_on_stripped_text(self) -> None:
        with _base_seconds(0.0):
            self.assertEqual(turn_deadline_delay("  你好  "), 1.2)
            self.assertEqual(turn_deadline_delay("  嗯？\n"), 0.0)

    def test_extra_wait_never_shrinks_configured_base(self) -> None:
        with _base_seconds(2.5):
            self.assertEqual(turn_deadline_delay("你好"), 2.5)
            self.assertEqual(turn_deadline_delay("嗯？"), 2.5)
        with _base_seconds(1.0):
            self.assertEqual(turn_deadline_delay("你好"), 1.2)
            self.assertEqual(turn_deadline_delay("嗯？"), 1.0)

    def test_longer_text_uses_base(self) -> None:
        with _base_seconds(0.0):
            self.assertEqual(turn_deadline_delay("今天过得怎么样"), 0.0)

    def test_blank_and_whitespace_use_base_without_extra_wait(self) -> None:
        with _base_seconds(0.0):
            for text in ("", "   ", "\n\t", None):
                with self.subTest(text=text):
                    self.assertEqual(turn_deadline_delay(text), 0.0)

    def test_broken_characters_do_not_raise(self) -> None:
        with _base_seconds(0.0):
            for text in ("\ufffd", "\ud800", "\x00\x01", "\u200b", "a\ufffdb", "。\ufffd"):
                with self.subTest(text=text):
                    self.assertIsInstance(turn_deadline_delay(text), float)


class MergeTextTests(unittest.TestCase):
    def test_merges_duplicates_and_overlaps(self) -> None:
        self.assertEqual(merge_text("你好", "你好"), "你好")
        self.assertEqual(merge_text("你好", "你好吗"), "你好吗")
        self.assertEqual(merge_text("你好", "好吗"), "你好吗")
        self.assertEqual(merge_text("", "嗯？"), "嗯？")
        self.assertEqual(merge_text("嗯", ""), "嗯")
        self.assertEqual(merge_text(" 你好 ", " 世界 "), "你好世界")

    def test_whitespace_only_pieces_are_dropped(self) -> None:
        self.assertEqual(merge_text("你好", "   "), "你好")
        self.assertEqual(merge_text("   ", "嗯？"), "嗯？")


class PendingSpeechTurnBufferTests(unittest.TestCase):
    def test_short_utterance_flushes_after_extra_wait(self) -> None:
        buffer = PendingSpeechTurnBuffer()
        with _base_seconds(0.0):
            text, delay = buffer.queue("你好", now=100.0)
        self.assertEqual(text, "你好")
        self.assertEqual(delay, 1.2)
        self.assertIsNone(buffer.pop_ready(now=101.0))
        turn = buffer.pop_ready(now=101.2)
        self.assertIsNotNone(turn)
        self.assertEqual(turn.text, "你好")
        self.assertEqual(turn.reason, "endpoint")
        self.assertAlmostEqual(turn.merge_wait_seconds, 0.0)

    def test_punctuated_short_utterance_flushes_immediately(self) -> None:
        buffer = PendingSpeechTurnBuffer()
        with _base_seconds(0.0):
            buffer.queue("嗯？", now=100.0)
        turn = buffer.pop_ready(now=100.0)
        self.assertIsNotNone(turn)
        self.assertEqual(turn.text, "嗯？")

    def test_whitespace_only_queue_does_not_publish_a_turn(self) -> None:
        buffer = PendingSpeechTurnBuffer()
        with _base_seconds(0.0):
            buffer.queue("   ", now=100.0)
            self.assertIsNone(buffer.pop_ready(force=True, now=100.0))

    def test_force_flush_returns_pending_text_and_reason(self) -> None:
        buffer = PendingSpeechTurnBuffer()
        with _base_seconds(0.0):
            buffer.queue("你好", reason="barge_in", now=100.0)
            turn = buffer.pop_ready(force=True, now=100.1)
        self.assertIsNotNone(turn)
        self.assertEqual(turn.text, "你好")
        self.assertEqual(turn.reason, "barge_in")
        buffer.queue("嗯？", now=100.2)
        self.assertEqual(buffer.pop_ready(force=True, now=100.3).reason, "endpoint")

    def test_second_fragment_recomputes_deadline_from_merged_text(self) -> None:
        buffer = PendingSpeechTurnBuffer()
        with _base_seconds(0.0):
            buffer.queue("你好", now=100.0)
            text, delay = buffer.queue("吗", now=100.5)
            self.assertEqual(text, "你好吗")
            self.assertEqual(delay, 0.0)
            self.assertIsNotNone(buffer.pop_ready(now=100.6))

    def test_prepend_and_extend_keep_buffer_flushable(self) -> None:
        buffer = PendingSpeechTurnBuffer()
        with _base_seconds(0.0):
            buffer.queue("你好", now=100.0)
            buffer.prepend("那个", now=100.1)
            self.assertIsNone(buffer.pop_ready(now=100.5))
            turn = buffer.pop_ready(now=102.0)
        self.assertIsNotNone(turn)
        self.assertEqual(turn.text, "那个你好")

        with _base_seconds(0.0):
            buffer.extend_or_replace("嗯", min_delay=2.5, now=200.0)
            self.assertIsNone(buffer.pop_ready(now=202.0))
            turn = buffer.pop_ready(now=202.5)
        self.assertEqual(turn.text, "嗯")

    def test_replace_if_empty_only_accepts_real_text(self) -> None:
        buffer = PendingSpeechTurnBuffer()
        with _base_seconds(0.0):
            self.assertFalse(buffer.replace_if_empty("   ", now=100.0))
            self.assertTrue(buffer.replace_if_empty("待输入", now=100.0))
            self.assertFalse(buffer.replace_if_empty("别的", now=100.0))
            turn = buffer.pop_ready(force=True, now=100.1)
        self.assertEqual(turn.text, "待输入")


class _FakeMachine:
    def __init__(self) -> None:
        self.is_busy = False
        self.tts_state = sm.TTSState.IDLE
        self.stt_state = sm.STTState.LISTENING
        self.events: list[object] = []

    def emit(self, event) -> bool:
        self.events.append(event)
        return True

    def set_tts_state(self, state) -> None:
        self.tts_state = state

    def set_stt_state(self, state) -> None:
        self.stt_state = state


class _FakeConversation:
    last_reason = "endpoint"

    def __init__(self) -> None:
        self.reset_count = 0

    def reset_stream(self) -> None:
        self.reset_count += 1


class _FakeSession:
    user_name = "用户"
    character_name = "角色"
    life_runtime = None

    def __init__(self) -> None:
        self.input_events: list[object] = []

    def record_input_event(self, content, *, source="text", event_type="text", metadata=None, priority="normal", lifetime="session", privacy=None):
        event = {"content": content, "source": source, "metadata": metadata or {}, "priority": priority}
        self.input_events.append(event)
        return event


class _FakeDialogue:
    def cancel_plans(self) -> None:
        return None


class FlushPathTests(unittest.TestCase):
    """The short-utterance path must queue and flush without raising."""

    def _queue_and_flush(self, text: str, *, echo: bool) -> tuple[_FakeSession, _FakeConversation, list[str]]:
        session = _FakeSession()
        conversation = _FakeConversation()
        machine = _FakeMachine()
        buffer = PendingSpeechTurnBuffer()
        published: list[str] = []
        flushed = threading.Event()

        def handle_conversation(turn_text: str) -> None:
            published.append(turn_text)
            flushed.set()

        with _base_seconds(0.0):
            queue_single_user_utterance(
                text=text,
                pending_turn=buffer,
                is_probable_tts_echo=lambda value: echo,
                conversation=conversation,
                machine=machine,
                cancel_slot=[None],
                printer=lambda *args, **kwargs: None,
            )
            if turn_deadline_delay(text) > 0:
                self.assertIsNone(buffer.pop_ready())
            flush_single_speech_turn(
                pending_turn=buffer,
                force=True,
                is_probable_tts_echo=lambda value: echo,
                conversation=conversation,
                machine=machine,
                session=session,
                dialogue=_FakeDialogue(),
                dialogue_pool_enabled=False,
                handle_conversation=handle_conversation,
                handle_stt_pool_turn=lambda value: None,
                display_user=lambda value: None,
                printer=lambda *args, **kwargs: None,
            )
        flushed.wait(2.0)
        return session, conversation, published

    def test_short_utterance_flushes_unchanged_text(self) -> None:
        session, conversation, published = self._queue_and_flush("你好", echo=False)
        self.assertEqual(len(session.input_events), 1)
        self.assertEqual(session.input_events[0]["content"], "你好")
        self.assertEqual(session.input_events[0]["metadata"]["reason"], "endpoint")
        self.assertEqual(published, ["你好"])
        self.assertEqual(conversation.reset_count, 1)

    def test_punctuated_short_utterance_flushes_unchanged_text(self) -> None:
        session, _, published = self._queue_and_flush("嗯？", echo=False)
        self.assertEqual([event["content"] for event in session.input_events], ["嗯？"])
        self.assertEqual(published, ["嗯？"])

    def test_short_echo_is_still_dropped(self) -> None:
        session, conversation, published = self._queue_and_flush("嗯？", echo=True)
        self.assertEqual(session.input_events, [])
        self.assertEqual(published, [])
        self.assertEqual(conversation.reset_count, 1)


if __name__ == "__main__":
    unittest.main()
