from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kokoro.core import input_events
from kokoro.life import LifeRuntime
from kokoro.life.stream_patch import InnerStreamPatch, apply_inner_stream_patch


class RecordingStream:
    def __init__(self, text: str = "I am still holding one unfinished thread.") -> None:
        self.text = text
        self.saved = False

    def _save(self) -> None:
        self.saved = True

    def apply_patch(self, raw_patch, *, max_chars=None):
        result = apply_inner_stream_patch(
            self.text,
            InnerStreamPatch.from_raw(raw_patch),
            max_chars=max_chars or 1600,
        )
        if result.applied:
            self.text = result.text
            self._save()
        return {"applied": result.applied, "reason": result.reason, "after": self.text}


class Session:
    character_id = "yield_role"
    character_name = "Yield Role"

    def __init__(self, *, with_memory: bool = False) -> None:
        self.inner_stream = RecordingStream()
        self.memory_system = MemoryRecorder() if with_memory else None


class ScriptedLlm:
    """Deterministic life model stand-in that records call order."""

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


class MemoryRecorder:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def append_event(self, event):
        self.events.append(dict(event.as_json()))
        return event.event_id

    def default_context(self, **kwargs) -> str:
        return ""

    def event_types(self) -> list[str]:
        return [str(event.get("type") or "") for event in self.events]


BASE_SECTION = {
    "enabled": True,
    "local_thinking": {"enabled": True},
    "tool_followup_rounds": 0,
}


def build_runtime(session: Session, llm: ScriptedLlm, tmp: str, **section) -> LifeRuntime:
    merged = dict(BASE_SECTION)
    merged.update(section)
    runtime = LifeRuntime(session=session, section=merged, llm=llm, root=Path(tmp))
    # Compaction calls the same scripted llm; keep the script purely about tick stages.
    runtime.compactor.llm_call = None
    return runtime


def wrap_compaction(runtime: LifeRuntime, hook) -> None:
    """Inject an input inside the compaction stage, whatever its entry point is called."""
    for name in ("maybe_compact_once", "compact_once"):
        original = getattr(runtime.compactor, name, None)
        if not callable(original):
            continue

        def wrapper(*args, __original=original, **kwargs):
            hook()
            return __original(*args, **kwargs)

        setattr(runtime.compactor, name, wrapper)
        return
    raise AssertionError("runtime has no compaction entry point to wrap")


class ForegroundYieldTests(unittest.TestCase):
    def test_background_tick_yields_before_compaction_when_foreground_arrives(self) -> None:
        session = Session()
        llm = ScriptedLlm(json.dumps({"thinking_intensity": 30, "notes": "quiet"}))
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp)
            runtime.submit(input_events.build_text_event("group chatter arrives", source="debug"))
            real_batch_since = runtime.pool.batch_since
            calls = {"count": 0}

            def batch_since(sequence, max_items=None):
                calls["count"] += 1
                if calls["count"] == 2:
                    # the live line lands after the batch was picked, before the first stage
                    runtime.submit(input_events.build_text_event("live text arrives", source="debug", priority="high"))
                return real_batch_since(sequence, max_items=max_items)

            runtime.pool.batch_since = batch_since
            result = runtime.tick_once()

            self.assertTrue(result.yielded)
            self.assertEqual(result.yield_stage, "pre_compact")
            self.assertEqual(result.processed_events, 0)
            self.assertEqual(llm.calls, [])
            self.assertEqual(runtime._last_processed_sequence, 0)

            second = runtime.tick_once()

        self.assertFalse(second.yielded)
        self.assertEqual(second.processed_events, 2)
        self.assertIn("life_tick", llm.functions())
        prompt_text = llm.calls[-1][0][-1]["content"]
        self.assertIn("group chatter arrives", prompt_text)
        self.assertIn("live text arrives", prompt_text)

    def test_idle_tick_yields_before_thinking_when_foreground_arrives_during_compaction(self) -> None:
        session = Session()
        llm = ScriptedLlm(json.dumps({"thinking_intensity": 55, "notes": "idle reflection"}))
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp)
            wrap_compaction(
                runtime,
                lambda: runtime.submit(
                    input_events.build_text_event("live text during compaction", source="debug", priority="urgent")
                ),
            )

            result = runtime.tick_once(force=True)

            self.assertTrue(result.yielded)
            self.assertEqual(result.yield_stage, "post_compact")
            self.assertNotIn("life_tick", llm.functions())
            self.assertEqual(runtime._last_processed_sequence, 0)

            second = runtime.tick_once()

        self.assertFalse(second.yielded)
        self.assertEqual(second.processed_events, 1)
        self.assertEqual(llm.functions().count("life_tick"), 1)

    def test_post_compact_yield_keeps_deferred_background_batch_for_next_tick(self) -> None:
        session = Session()
        llm = ScriptedLlm(json.dumps({"thinking_intensity": 35, "notes": "settled after the live input"}))
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(
                session,
                llm,
                tmp,
                context_compact_min_chars=5000,
                context_compact_min_events=50,
                context_compact_max_wait_seconds=600.0,
            )
            runtime.compactor.llm_call = None
            wrap_compaction(
                runtime,
                lambda: runtime.submit(
                    input_events.build_text_event(
                        "foreground during deferred compaction", source="debug", priority="high"
                    )
                ),
            )
            runtime.submit(input_events.build_text_event("background note kept live", source="debug"))

            result = runtime.tick_once()
            live_after_first = (runtime.compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            digest_after_first = runtime.compactor.recent_digest()

            self.assertTrue(result.yielded)
            self.assertEqual(result.yield_stage, "post_compact")
            self.assertEqual(result.processed_events, 0)
            self.assertEqual(runtime._last_processed_sequence, 0)
            self.assertIn("background note kept live", live_after_first)
            self.assertEqual(digest_after_first.strip(), "")

            second = runtime.tick_once()

        self.assertFalse(second.yielded)
        self.assertEqual(second.processed_events, 2)
        prompt_text = llm.last_prompt()
        self.assertIn("background note kept live", prompt_text)
        self.assertIn("foreground during deferred compaction", prompt_text)

    def test_post_compact_yield_marks_batch_consumed_when_compaction_committed(self) -> None:
        session = Session()
        llm = ScriptedLlm(json.dumps({"thinking_intensity": 35, "notes": "live input answered"}))
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp)
            runtime.compactor.llm_call = None
            wrap_compaction(
                runtime,
                lambda: runtime.submit(
                    input_events.build_text_event(
                        "foreground after committed compaction", source="debug", priority="high"
                    )
                ),
            )
            runtime.submit(input_events.build_text_event("background note compacted", source="debug"))

            result = runtime.tick_once()
            live_after_first = (runtime.compactor.path / "live_timeline.txt").read_text(encoding="utf-8")
            digest_after_first = runtime.compactor.recent_digest()

            self.assertTrue(result.yielded)
            self.assertEqual(result.yield_stage, "post_compact")
            self.assertEqual(result.processed_events, 1)
            self.assertEqual(runtime._last_processed_sequence, 1)
            self.assertNotIn("background note compacted", live_after_first)
            self.assertIn("background note compacted", digest_after_first)

            second = runtime.tick_once()

        self.assertFalse(second.yielded)
        self.assertEqual(second.processed_events, 1)
        prompt_text = llm.last_prompt()
        self.assertIn("background note compacted", prompt_text)
        self.assertIn("foreground after committed compaction", prompt_text)

    def test_background_tick_keeps_thought_and_patch_but_skips_tool_select(self) -> None:
        thought = json.dumps(
            {
                "thinking_intensity": 62,
                "action_intent": "给群里的线索写一句回应",
                "inner_stream_patch": {
                    "patches": [{"op": "append", "text": "The quiet thread has a shape now."}],
                    "reason": "the background thought found an angle",
                },
                "pending_threads": "把这条线索留到下一拍再动手。",
            }
        )
        session = Session(with_memory=True)
        llm = ScriptedLlm([thought, json.dumps({"thinking_intensity": 20, "notes": "settled"})])
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp)
            original_think = runtime._think

            def think_then_receive(**kwargs):
                output = original_think(**kwargs)
                runtime.submit(input_events.build_text_event("live text arrives", source="debug", priority="high"))
                return output

            runtime._think = think_then_receive
            runtime.submit(input_events.build_text_event("background note", source="debug"))
            result = runtime.tick_once()

            self.assertTrue(result.yielded)
            self.assertEqual(result.yield_stage, "pre_tool_select")
            self.assertTrue(result.patch_applied)
            self.assertEqual(result.selection_phase, "deferred")
            self.assertEqual(result.thinking_intensity, 62)
            self.assertIn("shape now", session.inner_stream.text)
            self.assertIn("留到下一拍", runtime.compactor.pending_threads())
            self.assertNotIn("life_tool_select", llm.functions())
            self.assertEqual(llm.functions().count("life_tick"), 1)
            self.assertIn("tick_yielded_to_foreground", session.memory_system.event_types())

            second = runtime.tick_once()

        self.assertFalse(second.yielded)
        self.assertEqual(second.processed_events, 1)
        self.assertIn("给群里的线索写一句回应", llm.last_prompt())
        self.assertNotIn("life_tool_select", llm.functions())

    def test_yielded_background_plan_is_deferred_and_never_sent_for_another_conversation(self) -> None:
        thought = json.dumps({"thinking_intensity": 44, "action_intent": "查一下现在几点"})
        selection = json.dumps(
            {
                "action_plan": {
                    "reason": "time check",
                    "actions": [{"id": "t", "tool": "get_current_time", "args": {}}],
                }
            }
        )
        session = Session()
        llm = ScriptedLlm([thought, selection, json.dumps({"thinking_intensity": 25, "notes": "answered"})])
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp)
            runtime.action_runtime.tool_context["recent_qq_conversation_id"] = "private:10001"
            original_select = runtime._select_action_plan_from_data

            def select_then_receive(data, **kwargs):
                plan = original_select(data, **kwargs)
                runtime.submit(
                    input_events.build_chat_environment_event(
                        "另一位: 你在吗",
                        source="qq",
                        metadata={
                            "message_type": "private",
                            "conversation_id": "private:20002",
                            "trace_id": "qq-trace-b",
                        },
                        priority="high",
                    )
                )
                return plan

            runtime._select_action_plan_from_data = select_then_receive
            with mock.patch.object(runtime, "_execute_action_plan") as execute:
                runtime.submit(input_events.build_text_event("background note", source="debug"))
                result = runtime.tick_once()
                execute.assert_not_called()

                self.assertTrue(result.yielded)
                self.assertEqual(result.yield_stage, "pre_execute")
                self.assertEqual(result.action_plan_status, "deferred")
                self.assertEqual(result.selection_phase, "plan")
                self.assertEqual(result.action_plan["actions"][0]["tool"], "get_current_time")

                second = runtime.tick_once()
                execute.assert_not_called()

        self.assertFalse(second.yielded)
        self.assertEqual(second.processed_events, 1)
        self.assertEqual(llm.calls[-1][1]["function"], "life_tick")
        self.assertEqual(llm.calls[-1][1]["trace_id"], "qq-trace-b")
        self.assertEqual(runtime.action_runtime.tool_context["recent_qq_conversation_id"], "private:20002")
        self.assertIn("另一位: 你在吗", llm.last_prompt())
        self.assertIn("查一下现在几点", llm.last_prompt())

    def test_foreground_tick_is_not_interrupted_by_more_foreground_input(self) -> None:
        thought = json.dumps({"thinking_intensity": 50, "action_intent": "报一句时间"})
        selection = json.dumps(
            {"action_plan": {"actions": [{"id": "t", "tool": "get_current_time", "args": {}}]}}
        )
        session = Session()
        llm = ScriptedLlm([thought, selection])
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp)
            original_think = runtime._think

            def think_then_receive(**kwargs):
                output = original_think(**kwargs)
                runtime.submit(input_events.build_text_event("a later live line", source="debug", priority="high"))
                return output

            runtime._think = think_then_receive
            runtime.submit(input_events.build_text_event("first live line", source="debug", priority="high"))
            result = runtime.tick_once()

        self.assertFalse(result.yielded)
        self.assertEqual(result.action_plan_status, "executed")
        self.assertIn("life_tool_select", llm.functions())

    def test_yield_after_executed_expression_records_it_and_keeps_tool_results(self) -> None:
        thought = json.dumps({"thinking_intensity": 70, "action_intent": "回真冬一句“我在。”"})
        selection = json.dumps(
            {
                "action_plan": {
                    "actions": [
                        {
                            "id": "a",
                            "tool": "send_qq_message",
                            "args": {"message": "我在。", "conversation_id": "private:10001"},
                        },
                        {"id": "t", "tool": "get_current_time", "args": {}},
                    ]
                }
            }
        )
        session = Session()
        llm = ScriptedLlm([thought, selection, json.dumps({"thinking_intensity": 30, "notes": "answered"})])
        executed = {"a": "已发送：我在。", "t": "12:00"}
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp, tool_followup_rounds=1)
            tool_context = runtime.action_runtime.tool_context
            tool_context["recent_qq_conversation_id"] = "private:10001"
            tool_context["recent_qq_trace_id"] = "qq-trace-a"
            tool_context["recent_qq_event_batch"] = "真冬: 喂喂喂"
            original_absorb = runtime._absorb_action_results_context

            def absorb_then_receive(**kwargs):
                text = original_absorb(**kwargs)
                runtime.submit(input_events.build_text_event("live text arrives", source="debug", priority="high"))
                return text

            runtime._absorb_action_results_context = absorb_then_receive
            with mock.patch.object(runtime, "_execute_action_plan", return_value=("executed", "", executed)) as execute:
                runtime.submit(input_events.build_text_event("background note", source="debug"))
                result = runtime.tick_once()
                self.assertEqual(execute.call_count, 1)

                duplicate = runtime._recent_self_expression_duplicate(
                    {"message": "我在。", "conversation_id": "private:10001"}
                )
                self.assertTrue(duplicate)
                self.assertEqual(tool_context["recent_qq_trace_id"], "")
                self.assertEqual(tool_context["recent_qq_event_batch"], "")
                self.assertIn("已发送：我在。", runtime.compactor.tool_results_digest())

                runtime.tick_once()
                self.assertEqual(execute.call_count, 1)

        self.assertTrue(result.yielded)
        self.assertEqual(result.yield_stage, "tool_followup")
        self.assertEqual(result.action_plan_status, "executed")
        self.assertEqual(len(tool_context["recent_self_expressions"]), 1)

    def test_yield_after_later_followup_plan_still_records_earlier_expression(self) -> None:
        thought = json.dumps({"thinking_intensity": 70, "action_intent": "回真冬一句“我在。”"})
        selection = json.dumps(
            {
                "action_plan": {
                    "actions": [
                        {
                            "id": "a",
                            "tool": "send_qq_message",
                            "args": {"message": "我在。", "conversation_id": "private:10001"},
                        },
                        {"id": "t", "tool": "get_current_time", "args": {}},
                    ]
                }
            }
        )
        followup_thought = json.dumps({"thinking_intensity": 60, "action_intent": "再确认一下时间"})
        followup_selection = json.dumps(
            {"action_plan": {"actions": [{"id": "t2", "tool": "get_current_time", "args": {}}]}}
        )
        session = Session()
        llm = ScriptedLlm([thought, selection, followup_thought, followup_selection])
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp, tool_followup_rounds=2)
            tool_context = runtime.action_runtime.tool_context
            tool_context["recent_qq_conversation_id"] = "private:10001"
            tool_context["recent_qq_trace_id"] = "qq-trace-a"
            tool_context["recent_qq_event_batch"] = "真冬: 喂喂喂"
            original_absorb = runtime._absorb_action_results_context
            absorb_calls = {"count": 0}

            def absorb_then_receive(**kwargs):
                absorb_calls["count"] += 1
                text = original_absorb(**kwargs)
                if absorb_calls["count"] == 2:
                    runtime.submit(input_events.build_text_event("live text arrives", source="debug", priority="high"))
                return text

            runtime._absorb_action_results_context = absorb_then_receive
            executed = [
                ("executed", "", {"a": "已发送：我在。", "t": "12:00"}),
                ("executed", "", {"t2": "12:01"}),
            ]
            with mock.patch.object(runtime, "_execute_action_plan", side_effect=executed) as execute:
                runtime.submit(input_events.build_text_event("background note", source="debug"))
                result = runtime.tick_once()

                self.assertTrue(result.yielded)
                self.assertEqual(result.yield_stage, "tool_followup")
                self.assertEqual(result.action_plan_status, "executed")
                self.assertEqual(result.action_plan["actions"][0]["tool"], "get_current_time")
                self.assertEqual(execute.call_count, 2)
                self.assertTrue(
                    runtime._recent_self_expression_duplicate(
                        {"message": "我在。", "conversation_id": "private:10001"}
                    )
                )
                self.assertEqual(tool_context["recent_qq_event_batch"], "")

        self.assertEqual(len(tool_context["recent_self_expressions"]), 1)

    def test_runtime_loop_runs_foreground_tick_right_after_a_background_yield(self) -> None:
        thought = json.dumps({"thinking_intensity": 40, "action_intent": "准备说点什么"})
        session = Session()
        llm = ScriptedLlm([thought, json.dumps({"thinking_intensity": 45, "notes": "answered live text"})])
        with tempfile.TemporaryDirectory() as tmp:
            runtime = build_runtime(session, llm, tmp)
            original_think = runtime._think

            def think_then_receive(**kwargs):
                output = original_think(**kwargs)
                runtime.submit(input_events.build_text_event("live text", source="debug", priority="high"))
                return output

            runtime._think = think_then_receive
            stages: list[str] = []
            real_tick = runtime.tick_once

            def tick(*, force=False):
                result = real_tick(force=force)
                stages.append(result.yield_stage or "tick")
                if len(stages) >= 2:
                    runtime._stop.set()
                return result

            runtime.tick_once = tick
            runtime.submit(input_events.build_text_event("background note", source="debug"))
            runtime._run()

        self.assertEqual(len(stages), 2)
        self.assertEqual(stages[0], "pre_tool_select")
        self.assertEqual(stages[1], "tick")


if __name__ == "__main__":
    unittest.main()
