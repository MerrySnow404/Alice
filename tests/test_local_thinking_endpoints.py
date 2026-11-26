"""Independent tests for per-endpoint LocalThinking scheduling and QQ reply tracing."""

from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from kokoro.action import model as action_model
from kokoro.action import tool_spec
from kokoro.action.tools.qq import reply_trace
from kokoro.action.tools.qq.environment import QQEnvironment
from kokoro.action.tools.qq.models import QQContextPacket
from kokoro.action.tools.send_qq_message.execute import execute_send_qq_message
from kokoro.action.tools.send_qq_message.prepare import prepare_message
from kokoro.core import input_events
from kokoro.life import local_thinking as local_thinking_mod
from kokoro.life.local_thinking import LocalThinking


def _local_thinker(**overrides) -> LocalThinking:
    section = {
        "enabled": True,
        "primary_model": "local-model",
        "auxiliary_model": "local-model",
        "base_url": "http://127.0.0.1:14515",
        "api_style": "openai",
        "priority_queue": True,
        **overrides,
    }
    return LocalThinking(section)


def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not met before timeout")


class LocalThinkingEndpointSchedulingTests(unittest.TestCase):
    def test_same_endpoint_keeps_priority_order(self) -> None:
        thinker = _local_thinker()
        executed: list[str] = []
        thinker._chat_now = lambda messages, options: executed.append(options["function"]) or "ok"
        results: dict[str, str] = {}

        with mock.patch.object(thinker, "_ensure_worker", lambda: None):
            low = threading.Thread(
                target=lambda: results.update(memory=thinker.chat([], {"function": "memory_lifecycle"})),
                daemon=True,
            )
            low.start()
            _wait_until(lambda: thinker._queue.qsize() >= 1)
            high = threading.Thread(
                target=lambda: results.update(life=thinker.chat([], {"function": "life_tick"})),
                daemon=True,
            )
            high.start()
            _wait_until(lambda: thinker._queue.qsize() >= 2)
        thinker._ensure_worker()
        low.join(timeout=2.0)
        high.join(timeout=2.0)

        self.assertFalse(low.is_alive())
        self.assertFalse(high.is_alive())
        self.assertEqual(executed, ["life_tick", "memory_lifecycle"])
        self.assertEqual(results, {"memory": "ok", "life": "ok"})

    def test_cross_endpoint_request_does_not_block_other_endpoint(self) -> None:
        thinker = _local_thinker(primary_model="deepseek-v4.1-flash")
        deepseek_started = threading.Event()
        release_deepseek = threading.Event()
        calls: list[str] = []

        def fake_chat_now(messages, options):
            function = options["function"]
            calls.append(function)
            if function == "life_tick":
                deepseek_started.set()
                self.assertTrue(release_deepseek.wait(timeout=3.0))
                return "deep"
            return "local"

        thinker._chat_now = fake_chat_now
        deep_results: dict[str, str] = {}
        deep = threading.Thread(
            target=lambda: deep_results.update(deep=thinker.chat([], {"function": "life_tick"})),
            daemon=True,
        )
        deep.start()
        self.assertTrue(deepseek_started.wait(timeout=2.0))

        local_result: dict[str, str] = {}
        local = threading.Thread(
            target=lambda: local_result.update(local=thinker.chat([], {"function": "memory_lifecycle"})),
            daemon=True,
        )
        local.start()
        local.join(timeout=1.0)

        self.assertFalse(local.is_alive(), "local endpoint was blocked by the deepseek request")
        self.assertEqual(local_result, {"local": "local"})
        self.assertEqual(len(thinker._endpoints), 2)
        self.assertIn("deepseek", thinker._endpoint_spec("life_tick", {}).key)
        self.assertIn("local", thinker._endpoint_spec("memory_lifecycle", {}).key)

        release_deepseek.set()
        deep.join(timeout=2.0)
        self.assertFalse(deep.is_alive())
        self.assertEqual(deep_results, {"deep": "deep"})

    def test_request_exception_is_raised_and_endpoint_worker_survives(self) -> None:
        thinker = _local_thinker()
        calls = 0

        def fake_chat_now(messages, options):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise SystemExit("simulated abnormal request exit")
            return "ok"

        thinker._chat_now = fake_chat_now

        with self.assertRaises(SystemExit):
            thinker.chat([], {"function": "life_context_compact"})
        self.assertEqual(thinker.chat([], {"function": "life_context_compact"}), "ok")
        self.assertEqual(calls, 2)

    def test_worker_exit_fails_pending_callers_instead_of_hanging(self) -> None:
        thinker = _local_thinker()
        spec = thinker._endpoint_spec("life_context_compact", {})
        state = thinker._endpoint_state(spec)
        results: dict[str, BaseException | str] = {}

        with mock.patch.object(thinker, "_ensure_worker", lambda: None):
            first = threading.Thread(
                target=lambda: results.update(first=_capture_chat(thinker, "life_context_compact")),
                daemon=True,
            )
            second = threading.Thread(
                target=lambda: results.update(second=_capture_chat(thinker, "memory_experience_workspace")),
                daemon=True,
            )
            first.start()
            _wait_until(lambda: state.queue.qsize() >= 1)
            second.start()
            _wait_until(lambda: state.queue.qsize() >= 2)

        original_get = state.queue.get

        def broken_get(block: bool = True, timeout=None):
            if block:
                raise RuntimeError("simulated worker crash")
            return original_get(block=block, timeout=timeout)

        with mock.patch.object(state.queue, "get", side_effect=broken_get):
            thinker._ensure_worker()
            first.join(timeout=2.0)
            second.join(timeout=2.0)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertIsInstance(results["first"], RuntimeError)
        self.assertIsInstance(results["second"], RuntimeError)
        self.assertIn("worker crash", str(results["first"]))

        thinker._chat_now = lambda messages, options: "recovered"
        self.assertEqual(thinker.chat([], {"function": "life_context_compact"}), "recovered")

    def test_queue_and_request_events_carry_phase_and_endpoint(self) -> None:
        thinker = _local_thinker()

        def fake_post(url, payload, *, timeout):
            return {"choices": [{"message": {"content": "ok"}}]}

        thinker._post_json = fake_post
        records: list[tuple[str, dict]] = []
        original_log = local_thinking_mod.lifecycle_debug.log

        def capture(event_name, **fields):
            records.append((event_name, fields))
            return original_log(event_name, **fields)

        with mock.patch.object(local_thinking_mod.lifecycle_debug, "log", side_effect=capture):
            self.assertEqual(thinker.chat([], {"function": "life_context_compact"}), "ok")

        relevant = [
            (name, fields)
            for name, fields in records
            if name in {
                "life.local_thinking.queued",
                "life.local_thinking.start",
                "life.local_thinking.done",
            }
        ]
        self.assertEqual(
            [name for name, _ in relevant],
            [
                "life.local_thinking.queued",
                "life.local_thinking.start",
                "life.local_thinking.done",
            ],
        )
        for _, fields in relevant:
            self.assertEqual(fields["phase"], {
                "life.local_thinking.queued": "queued",
                "life.local_thinking.start": "request",
                "life.local_thinking.done": "done",
            }[next(name for name, item in relevant if item is fields)])
            self.assertTrue(fields["request_id"])
            self.assertIn("local|", fields["endpoint"])
        start_fields = relevant[1][1]
        done_fields = relevant[2][1]
        self.assertEqual(start_fields["request_id"], done_fields["request_id"])
        self.assertGreaterEqual(done_fields["elapsed_seconds"], 0.0)


class LocalThinkingModelDefaultsTests(unittest.TestCase):
    def test_auxiliary_model_falls_back_to_primary_not_stt_refine(self) -> None:
        def fail_stt_refine() -> str:
            raise AssertionError("auxiliary model must not fall back to the STT refine model")

        with mock.patch.object(local_thinking_mod.cfg, "llm_model", lambda: "primary-from-config"), \
                mock.patch.object(local_thinking_mod.cfg, "stt_refine_model", fail_stt_refine):
            thinker = LocalThinking({"enabled": True})

        self.assertEqual(thinker.primary_model, "primary-from-config")
        self.assertEqual(thinker.auxiliary_model, "primary-from-config")
        self.assertEqual(thinker._model_for_function("life_tick"), "primary-from-config")
        self.assertEqual(thinker._model_for_function("memory_lifecycle"), "primary-from-config")

    def test_explicit_auxiliary_model_still_overrides_primary(self) -> None:
        thinker = LocalThinking(
            {"enabled": True, "primary_model": "primary", "auxiliary_model": "aux"}
        )

        self.assertEqual(thinker.auxiliary_model, "aux")
        self.assertEqual(thinker._model_for_function("memory_lifecycle"), "aux")
        self.assertEqual(thinker._model_for_function("life_tool_select"), "primary")


class QQReplyTraceTests(unittest.TestCase):
    def test_begin_and_mark_share_one_existing_trace(self) -> None:
        conversation = f"private:test-{time.monotonic_ns()}"
        records: list[tuple[str, dict]] = []
        original_log = local_thinking_mod.lifecycle_debug.log

        def capture(event_name, **fields):
            records.append((event_name, fields))
            return original_log(event_name, **fields)

        with mock.patch.object(local_thinking_mod.lifecycle_debug, "log", side_effect=capture):
            trace_id = reply_trace.begin(conversation, message_id="m1")
            reply_trace.mark(conversation, "published", priority="high")
            current = reply_trace.current(conversation)

        phases = [fields for name, fields in records if name == "qq.reply.phase"]
        self.assertEqual([item["phase"] for item in phases], ["input", "published"])
        self.assertEqual({item["trace_id"] for item in phases}, {trace_id})
        self.assertEqual(current, trace_id)
        self.assertTrue(all(item["conversation_id"] == conversation for item in phases))
        self.assertTrue(all(item["tool"] == "qq" for item in phases))

    def test_send_prepare_reuses_input_trace_and_links_audit_request(self) -> None:
        conversation = f"private:test-{time.monotonic_ns()}"
        trace_id = reply_trace.begin(conversation, message_id="m1")
        audit_options: dict = {}

        class _Llm:
            def chat(self, messages, options=None):
                audit_options.update(dict(options or {}))
                return '{"allow": true, "block_type": "none", "reason": "ok"}'

        class _Runtime:
            llm = _Llm()

        class _Session:
            life_runtime = _Runtime()

        ctx = tool_spec.ToolContext(
            session=_Session(),
            data={
                "recent_qq_conversation_id": conversation,
                "recent_qq_event_batch": "真冬: 喂喂喂",
            },
        )
        action = action_model.Action(
            action="send_qq_message",
            args={"message": "根据搜索结果，你昨天说的那个设定我查到了。"},
        )

        prepared = prepare_message(ctx, action)

        self.assertFalse(prepared.metadata["blocked"])
        self.assertEqual(prepared.metadata["trace_id"], trace_id)
        self.assertEqual(audit_options["trace_id"], trace_id)
        self.assertEqual(audit_options["function"], "send_qq_message_audit")
        self.assertEqual(reply_trace.current(conversation), trace_id)

    def test_prepare_and_execute_share_one_reply_trace(self) -> None:
        conversation = f"private:test-{time.monotonic_ns()}"
        records: list[tuple[str, dict]] = []
        original_log = local_thinking_mod.lifecycle_debug.log

        def capture(event_name, **fields):
            records.append((event_name, fields))
            return original_log(event_name, **fields)

        class _Session:
            life_runtime = None

        ctx = tool_spec.ToolContext(
            session=_Session(),
            data={
                "recent_qq_conversation_id": conversation,
                "recent_qq_event_batch": "真冬: 喂喂喂",
                "qq_send_message": lambda message, **kwargs: "QQ message sent to private:test",
            },
        )
        action = action_model.Action(
            action="send_qq_message",
            args={"message": "我在，刚刚在发呆。"},
        )

        with mock.patch.object(local_thinking_mod.lifecycle_debug, "log", side_effect=capture):
            trace_id = reply_trace.begin(conversation, message_id="m1")
            prepared = prepare_message(ctx, action)
            result = execute_send_qq_message(ctx, prepared)

        phases = [fields for name, fields in records if name == "qq.reply.phase"]
        self.assertEqual(
            [item["phase"] for item in phases],
            ["input", "prepare_start", "prepared", "execute_start", "execute_sent"],
        )
        self.assertEqual({item["trace_id"] for item in phases}, {trace_id})
        self.assertEqual(prepared.metadata["trace_id"], trace_id)
        self.assertEqual(result.status, "success")

    def test_prepare_correction_keeps_trace_of_actual_conversation(self) -> None:
        received = f"private:test-{time.monotonic_ns()}-received"
        requested = f"private:test-{time.monotonic_ns()}-requested"
        received_trace = reply_trace.begin(received, message_id="m1")
        requested_trace = reply_trace.begin(requested, message_id="m2")
        self.assertNotEqual(received_trace, requested_trace)

        class _Session:
            life_runtime = None

        ctx = tool_spec.ToolContext(
            session=_Session(),
            data={
                "recent_qq_conversation_id": received,
                "recent_qq_trace_id": received_trace,
                "recent_qq_event_batch": "真冬: 喂喂喂",
            },
        )
        action = action_model.Action(
            action="send_qq_message",
            args={"message": "我在。", "conversation_id": requested},
        )

        prepared = prepare_message(ctx, action)

        self.assertEqual(prepared.args["conversation_id"], received)
        self.assertEqual(prepared.metadata["trace_id"], received_trace)
        self.assertNotEqual(prepared.metadata["trace_id"], requested_trace)
        self.assertEqual(reply_trace.current(received), received_trace)
        self.assertEqual(reply_trace.current(requested), requested_trace)

    def test_published_qq_packet_carries_input_trace(self) -> None:
        conversation = f"private:test-{time.monotonic_ns()}"
        captured: dict = {}

        class _Session:
            def record_input_event(self, content, *, source, event_type, metadata, priority, lifetime):
                captured.update(metadata)
                return input_events.build_chat_environment_event(
                    content,
                    source=source,
                    metadata=metadata,
                    priority=priority,
                    lifetime=lifetime,
                )

        environment = QQEnvironment(session=_Session())
        trace_id = reply_trace.begin(conversation, message_id="m1")
        packet = QQContextPacket(
            conversation_id=conversation,
            message_type="private",
            label="真冬",
            lines=["真冬: 喂喂喂"],
            participant_names=["真冬"],
            started_at=time.time(),
            ended_at=time.time(),
            unread_count=1,
        )

        environment.publish_packet(packet, priority="high")

        self.assertEqual(captured["conversation_id"], conversation)
        self.assertEqual(captured["trace_id"], trace_id)


def _capture_chat(thinker: LocalThinking, function: str) -> BaseException | str:
    try:
        return thinker.chat([], {"function": function})
    except BaseException as exc:  # noqa: BLE001 - test records the propagated failure
        return exc


if __name__ == "__main__":
    unittest.main()
