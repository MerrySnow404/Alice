"""Low-latency speech input path: routing, dedupe, and cancellation.

These tests mock the character/model/TTS boundary. They verify that:

* both speech input paths (direct turn, dialogue pool) publish one speech
  event, mark it as inline-handled, and run the streaming reply once;
* probable TTS echo is dropped before publishing or replying;
* a newer utterance cancels an older in-flight inline reply;
* LifeRuntime turns a handled speech event into a reflection-only tick and
  drops the duplicate speech copy produced by the reply's memory write-back.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import kokoro.action.tools.speech_input.single_runtime as single_runtime_mod
from kokoro.action.tools.speech_input.single_runtime import SingleSpeechRuntime
from kokoro.core import input_events
from kokoro.core import state_machine as sm
from kokoro.life import LifeRuntime
from kokoro.life.stream_patch import InnerStreamPatch, apply_inner_stream_patch


class FakeMachine:
    def __init__(self) -> None:
        self.state = sm.SystemState.IDLE
        self.tts_state = sm.TTSState.IDLE
        self.is_busy = False
        self.stt_state = sm.STTState.LISTENING
        self.events: list[object] = []

    def emit(self, event) -> bool:
        self.events.append(event)
        if event == sm.SystemEvent.STT_REFINED:
            self.state = sm.SystemState.THINKING
        elif event == sm.SystemEvent.LLM_DONE:
            self.state = sm.SystemState.SPEAKING
        elif event == sm.SystemEvent.TTS_DONE:
            self.state = sm.SystemState.IDLE
        return True

    def set_tts_state(self, state) -> None:
        self.tts_state = state

    def set_stt_state(self, state) -> None:
        self.stt_state = state

    def reset_error_count(self) -> None:
        return None


class FakeConversation:
    last_reason = "endpoint"

    def __init__(self) -> None:
        self.reset_count = 0

    def reset_stream(self) -> None:
        self.reset_count += 1


class FakeLifeRuntime:
    enabled = True

    def __init__(self) -> None:
        self.handled: dict[str, float] = {}

    def mark_speech_input_handled(self, text: str, *, reason: str = "") -> None:
        self.handled[text.strip().lower()] = time.monotonic()

    def is_speech_input_handled(self, text: str) -> bool:
        return text.strip().lower() in self.handled


class FakeSession:
    user_name = "用户"
    character_name = "角色"

    def __init__(self, life_runtime: object) -> None:
        self.life_runtime = life_runtime
        self.input_events: list[input_events.InputEvent] = []

    def record_input_event(
        self,
        content,
        *,
        source="text",
        event_type="text",
        metadata=None,
        priority="normal",
        lifetime="session",
        privacy=None,
    ):
        event = input_events.InputEvent(
            type=event_type,
            source=source,
            content=content,
            metadata=metadata or {},
            priority=priority,
            lifetime=lifetime,
        )
        self.input_events.append(event)
        return event


class FakeDialogue:
    def __init__(self) -> None:
        self.cancel_calls = 0

    def cancel_plans(self) -> None:
        self.cancel_calls += 1


def build_speech_runtime(
    *,
    life_runtime,
    dialogue_pool_enabled: bool = False,
    echo: bool = False,
) -> tuple[SingleSpeechRuntime, FakeSession]:
    session = FakeSession(life_runtime)
    runtime = SingleSpeechRuntime(
        is_probable_tts_echo=lambda text: echo,
        machine=FakeMachine(),
        session=session,
        dialogue=FakeDialogue(),
        action_runtime=object(),
        cancel_slot=[None],
        transports=object(),
        tool_enabled=True,
        stt_refine_inline=False,
        dialogue_pool_enabled=dialogue_pool_enabled,
        display_user=lambda text: None,
        printer=lambda *args, **kwargs: None,
    )
    return runtime, session


class SpeechInputRoutingTests(unittest.TestCase):
    def test_direct_path_publishes_once_marks_handled_and_streams_reply(self) -> None:
        life = FakeLifeRuntime()
        runtime, session = build_speech_runtime(life_runtime=life)
        runtime.conversation = FakeConversation()
        calls: list[dict] = []
        done = threading.Event()

        def fake_reply(**kwargs) -> None:
            calls.append(kwargs)
            done.set()

        utterance = "你好呀，今天过得怎么样"
        with mock.patch.object(single_runtime_mod, "handle_single_direct_speech_turn", fake_reply):
            runtime.on_user_utterance(utterance)
            runtime.maybe_flush_user_turn(force=True)
            self.assertTrue(done.wait(2.0))

        speech_events = [event for event in session.input_events if event.source == "speech"]
        self.assertEqual(len(speech_events), 1)
        self.assertEqual(speech_events[0].content, utterance)
        self.assertEqual(speech_events[0].priority, "high")
        self.assertIn(utterance, life.handled)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["text"], utterance)
        self.assertIsInstance(calls[0]["cancel_event"], threading.Event)

    def test_pool_path_publishes_once_marks_handled_and_streams_reply(self) -> None:
        life = FakeLifeRuntime()
        runtime, session = build_speech_runtime(life_runtime=life, dialogue_pool_enabled=True)
        calls: list[dict] = []

        def fake_reply(**kwargs) -> None:
            calls.append(kwargs)

        with mock.patch.object(single_runtime_mod, "handle_single_direct_speech_turn", fake_reply):
            runtime.handle_stt_pool_turn("池化的一句话")

        speech_events = [event for event in session.input_events if event.source == "speech"]
        self.assertEqual(len(speech_events), 1)
        self.assertEqual(speech_events[0].content, "池化的一句话")
        self.assertIn("池化的一句话", life.handled)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["text"], "池化的一句话")

    def test_probable_echo_is_dropped_before_publish_or_reply(self) -> None:
        life = FakeLifeRuntime()
        runtime, session = build_speech_runtime(life_runtime=life, echo=True)
        conversation = FakeConversation()
        runtime.conversation = conversation
        calls: list[dict] = []

        def fake_reply(**kwargs) -> None:
            calls.append(kwargs)

        with mock.patch.object(single_runtime_mod, "handle_single_direct_speech_turn", fake_reply):
            runtime.on_user_utterance("这是TTS回声")
            runtime.maybe_flush_user_turn(force=True)

        self.assertEqual(session.input_events, [])
        self.assertEqual(calls, [])
        self.assertNotIn("这是tts回声", life.handled)
        self.assertEqual(conversation.reset_count, 1)

    def test_new_utterance_cancels_previous_inline_reply(self) -> None:
        life = FakeLifeRuntime()
        runtime, _ = build_speech_runtime(life_runtime=life)
        life.mark_speech_input_handled("第一句")
        life.mark_speech_input_handled("第二句")
        results: list[tuple[str, bool]] = []

        def fake_reply(**kwargs) -> None:
            cancel_event = kwargs["cancel_event"]
            text = kwargs["text"]
            deadline = time.monotonic() + 0.6
            while time.monotonic() < deadline and not cancel_event.is_set():
                time.sleep(0.01)
            results.append((text, cancel_event.is_set()))

        with mock.patch.object(single_runtime_mod, "handle_single_direct_speech_turn", fake_reply):
            first = threading.Thread(target=runtime._run_inline_speech_reply, args=("第一句",))
            first.start()
            time.sleep(0.1)
            second = threading.Thread(target=runtime._run_inline_speech_reply, args=("第二句",))
            second.start()
            first.join(2.0)
            time.sleep(0.05)
            active = runtime.cancel_slot[0]
            if active is not None:
                active.set()
            second.join(2.0)

        self.assertEqual(results[0][0], "第一句")
        self.assertTrue(results[0][1], "the first reply should observe cancellation")
        self.assertIsNone(runtime.cancel_slot[0])


class _Stream:
    def __init__(self, text: str = "still holding one thread.") -> None:
        self.text = text

    def _save(self) -> None:
        return None

    def apply_patch(self, raw_patch, *, max_chars=None):
        result = apply_inner_stream_patch(
            self.text,
            InnerStreamPatch.from_raw(raw_patch),
            max_chars=max_chars or 1600,
        )
        if result.applied:
            self.text = result.text
        return {"applied": result.applied, "reason": result.reason, "after": self.text}


class _LifeSession:
    character_id = "speech_low_latency"
    character_name = "Speech Role"

    def __init__(self) -> None:
        self.inner_stream = _Stream()
        self.memory_system = None


class _ScriptedLlm:
    def __init__(self, responses) -> None:
        self.responses = list(responses) if isinstance(responses, (list, tuple)) else [responses]
        self.calls: list[tuple[list[dict], dict]] = []

    def chat(self, messages, options=None):
        self.calls.append((messages, dict(options or {})))
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]

    def functions(self) -> list[str]:
        return [str(options.get("function") or "") for _, options in self.calls]

    def last_prompt(self) -> str:
        if not self.calls:
            return ""
        return "\n".join(str(message.get("content", "")) for message in self.calls[-1][0])


_LIFE_SECTION = {
    "enabled": True,
    "local_thinking": {"enabled": True},
    "tool_followup_rounds": 0,
}


def build_life_runtime(session: _LifeSession, llm: _ScriptedLlm, tmp: str) -> LifeRuntime:
    runtime = LifeRuntime(session=session, section=dict(_LIFE_SECTION), llm=llm, root=Path(tmp))
    runtime.compactor.llm_call = None
    return runtime


class LifeRuntimeHandledSpeechTests(unittest.TestCase):
    def test_handled_speech_tick_reflects_without_tool_select(self) -> None:
        thought = json.dumps(
            {
                "thinking_intensity": 50,
                "action_intent": "再回应一句",
                "inner_stream_patch": {
                    "patches": [{"op": "append", "text": "听到了她刚才那句话。"}],
                    "reason": "absorb the handled speech",
                },
            }
        )
        llm = _ScriptedLlm(thought)
        session = _LifeSession()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_life_runtime(session, llm, tmp)
            runtime.mark_speech_input_handled("你好呀")
            runtime.submit(
                input_events.build_text_event(
                    "你好呀",
                    source="speech",
                    priority="high",
                    metadata={"speaker": "用户"},
                )
            )
            result = runtime.tick_once()

        self.assertEqual(result.selection_phase, "reflection_only")
        self.assertIsNone(result.action_plan)
        self.assertIn("life_tick", llm.functions())
        self.assertNotIn("life_tool_select", llm.functions())
        self.assertIn("你好呀", llm.last_prompt())
        self.assertIn("听到了她刚才那句话", session.inner_stream.text)

    def test_duplicate_inline_speech_copy_is_dropped(self) -> None:
        llm = _ScriptedLlm(json.dumps({"thinking_intensity": 10}))
        session = _LifeSession()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_life_runtime(session, llm, tmp)
            runtime.mark_speech_input_handled("重复的一句")
            runtime.submit(
                input_events.build_text_event("重复的一句", source="speech", priority="high")
            )
            first_count = len(runtime.pool.snapshot())
            runtime.submit(
                input_events.build_text_event(
                    "重复的一句",
                    source="speech",
                    metadata={"path": "conversation"},
                )
            )
            second_count = len(runtime.pool.snapshot())

        self.assertEqual(first_count, 1)
        self.assertEqual(second_count, 1)

    def test_self_action_writeback_tick_does_not_respeak(self) -> None:
        thought = json.dumps({"thinking_intensity": 40, "action_intent": "再说一句"})
        llm = _ScriptedLlm([thought, thought])
        session = _LifeSession()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_life_runtime(session, llm, tmp)
            runtime.mark_speech_input_handled("你好")
            runtime.submit(
                input_events.build_text_event("你好", source="speech", priority="high")
            )
            runtime.tick_once()
            runtime.submit(
                input_events.build_self_action_event(
                    "我刚才选择回应，并说了：嗯。",
                    source="speech_output",
                    action="speak",
                    metadata={"reply": "嗯。"},
                )
            )
            result = runtime.tick_once()

        self.assertEqual(result.selection_phase, "reflection_only")
        self.assertNotIn("life_tool_select", llm.functions())
        self.assertEqual(llm.functions().count("life_tick"), 2)

    def test_fresh_external_input_still_selects_a_plan(self) -> None:
        thought = json.dumps({"thinking_intensity": 30, "action_intent": "查一下现在几点"})
        selection = json.dumps(
            {"action_plan": {"actions": [{"id": "t", "tool": "get_current_time", "args": {}}]}}
        )
        llm = _ScriptedLlm([thought, selection])
        session = _LifeSession()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_life_runtime(session, llm, tmp)
            runtime.mark_speech_input_handled("你好")
            runtime.submit(
                input_events.build_text_event("你好", source="speech", priority="high")
            )
            runtime.submit(
                input_events.build_text_event("屏幕上有新的变化", source="debug", priority="high")
            )
            with mock.patch.object(
                runtime, "_execute_action_plan", return_value=("executed", "", {"t": "12:00"})
            ):
                result = runtime.tick_once()

        self.assertIn("life_tool_select", llm.functions())
        self.assertEqual(result.selection_phase, "plan")
        self.assertEqual(result.action_plan["actions"][0]["tool"], "get_current_time")


if __name__ == "__main__":
    unittest.main()
