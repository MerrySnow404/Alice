from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kokoro.core import chat_session
from kokoro.core import character as character_mod
from kokoro.core import console as console_mod
from kokoro.core import config as cfg
from kokoro.core import input_events
from kokoro.core import lifecycle_debug
from kokoro.core import memory as memory_mod
from kokoro.memory import create_memory_system
from kokoro.action.tools import qq as qq_tool
from kokoro.action.tools import search_web as search_web_tool
from kokoro.life.stream_patch import InnerStreamPatch, apply_inner_stream_patch


console_mod.ensure_utf8_console()


class DebugInnerStream:
    def __init__(self, path: Path, text: str = "") -> None:
        self.path = path
        self.text = text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._save()

    def get_context(self) -> str:
        return self.text.strip()

    def apply_patch(self, raw_patch, *, max_chars=None):
        result = apply_inner_stream_patch(
            self.text,
            InnerStreamPatch.from_raw(raw_patch),
            max_chars=int(max_chars or 1600),
        )
        if result.applied:
            self.text = result.text
            self._save()
        return {"applied": result.applied, "reason": result.reason, "after": self.text}

    def _save(self) -> None:
        self.path.write_text(self.text.strip() + "\n", encoding="utf-8")


class ScriptedLifeLlm:
    """Deterministic LLM for validating the LifeRuntime skeleton.

    Fixture file protocol (``--script-fixture``): a JSON object keyed by LLM
    function name. Values are either one response or a list of responses.
    Strings are returned verbatim; other JSON values are serialized with
    ``json.dumps(..., ensure_ascii=False)``. Responses are consumed in order and
    the last response repeats after the sequence is exhausted. Functions that
    are absent from the fixture keep the built-in deterministic behavior.
    """

    def __init__(self, fixture: dict[str, list[str]] | None = None) -> None:
        self.life_tick_count = 0
        self._fixture = dict(fixture or {})
        self._fixture_index: dict[str, int] = {}

    def chat(self, messages, options=None):
        options = dict(options or {})
        function = str(options.get("function") or "")
        lifecycle_debug.log(
            "life_debug.scripted_llm.call",
            function=function,
            message_count=len(messages),
            last_message=messages[-1] if messages else {},
            fixture=function in self._fixture,
        )
        scripted = self._fixture_response(function)
        if scripted is not None:
            return scripted
        if function == "life_context_compact":
            return "A compact debug timeline: the life runtime is receiving events, sensing time, and keeping unfinished threads visible."
        if function == "life_inner_stream_patch_fallback":
            return "I notice the debug run continuing, keep the time thread in view, and stay ready to use tools when they help."
        if function == "life_tool_select":
            return json.dumps(
                {
                    "action_plan": {
                        "reason": "Translate the debug action intent into an available benign action.",
                        "actions": [
                            {
                                "id": "time_check",
                                "tool": "get_current_time",
                                "args": {},
                                "parallel": True,
                                "result_policy": "feed_back",
                            }
                        ],
                    }
                },
                ensure_ascii=False,
            )
        self.life_tick_count += 1
        if self.life_tick_count == 1:
            return json.dumps(
                {
                    "thinking_intensity": 76,
                    "inner_stream_patch": {
                        "base_version": 0,
                        "patches": [
                            {
                                "op": "append",
                                "text": "The debug run has started; I can feel time becoming part of the situation instead of a background tick.",
                            }
                        ],
                        "reason": "The first life tick absorbed the debug event and time context.",
                    },
                    "action_intent": "Check the current time as a benign external action while keeping the stream active.",
                    "notes": "first deterministic life tick",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "thinking_intensity": 58,
                "inner_stream_patch": {
                    "base_version": 0,
                    "patches": [
                        {
                            "op": "append",
                            "text": "The loop continues after the tool result; I keep the unfinished diagnostic thread compressed but available.",
                        }
                    ],
                    "reason": "The runtime kept cycling after feedback.",
                },
                "notes": "continued deterministic life tick",
            },
            ensure_ascii=False,
        )

    def _fixture_response(self, function: str) -> str | None:
        responses = self._fixture.get(function)
        if not responses:
            return None
        index = min(self._fixture_index.get(function, 0), len(responses) - 1)
        self._fixture_index[function] = index + 1
        return responses[index]


def load_script_fixture(path: str | Path) -> dict[str, list[str]]:
    """Load the scripted fixture file protocol into per-function responses."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("script fixture must be a JSON object keyed by LLM function name")
    fixture: dict[str, list[str]] = {}
    for function, value in raw.items():
        name = str(function or "").strip()
        if not name:
            continue
        values = value if isinstance(value, list) else [value]
        responses = [_encode_fixture_response(item) for item in values]
        responses = [item for item in responses if item is not None]
        if responses:
            fixture[name] = responses
    return fixture


def _encode_fixture_response(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a LifeRuntime debug trace for one character.")
    parser.add_argument("--character", default="lerwa")
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--duration-seconds", type=float, default=0.0, help="Run the LifeRuntime background loop for this many seconds instead of manual ticks.")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--real-llm", action="store_true", help="Use configured local/remote LLM instead of deterministic scripted responses.")
    parser.add_argument("--llm-model", default="", help="Override LifeRuntime local thinking model for --real-llm.")
    parser.add_argument("--llm-url", default="", help="Override LifeRuntime local thinking base URL for --real-llm.")
    parser.add_argument("--api-style", default="", choices=["", "auto", "ollama", "openai"], help="Override local thinking API style.")
    parser.add_argument(
        "--initial-event",
        default="LifeRuntime debug start: absorb this event, notice elapsed time, and decide whether a tool helps.",
        help="Initial external event submitted to the life runtime.",
    )
    parser.add_argument(
        "--guide-event",
        action="append",
        default=[],
        help="Timed guide event as seconds:text. Can be repeated.",
    )
    parser.add_argument(
        "--memory-event",
        action="append",
        default=[],
        help="Timed memory-candidate input as seconds:text. Can be repeated.",
    )
    parser.add_argument(
        "--real-memory",
        action="store_true",
        help="Use the configured vector memory backend as an index. Alice-owned role memory is always real.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Scripted LLM, no vector memory, no QQ server, no web search daemon (no real services).",
    )
    parser.add_argument(
        "--script-fixture",
        default="",
        help="JSON fixture of scripted LLM responses keyed by function name; implies scripted mode.",
    )
    return parser


def main(args: argparse.Namespace | None = None) -> int:
    if args is None:
        args = build_parser().parse_args()

    full_config = cfg.load()
    _apply_config_defaults(args, full_config)
    script_fixture_path = str(getattr(args, "script_fixture", "") or "").strip()
    script_fixture = load_script_fixture(script_fixture_path) if script_fixture_path else {}
    life_config = full_config.get("life_runtime", {}) if isinstance(full_config, dict) else {}
    if not isinstance(life_config, dict):
        life_config = {}
    local_config = life_config.get("local_thinking", {})
    if not isinstance(local_config, dict):
        local_config = {}

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    mode = "real" if args.real_llm else "scripted"
    out_dir = Path(args.out_dir or Path("test_runs") / f"life_runtime_debug_{args.character}_{mode}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "lifecycle_trace.jsonl"
    lifecycle_debug.configure_run(
        out_dir,
        metadata={
            "character": args.character,
            "output_mode": "life-debug",
            "scripted": not args.real_llm,
            "duration_seconds": args.duration_seconds,
            "ticks": args.ticks,
            "script_fixture": script_fixture_path,
        },
    )
    offline = bool(getattr(args, "offline", False))
    if script_fixture:
        lifecycle_debug.log(
            "life_debug.script_fixture.loaded",
            path=script_fixture_path,
            functions={name: len(responses) for name, responses in sorted(script_fixture.items())},
        )
    web_search_runtime = _start_web_search_runtime(full_config, out_dir=out_dir, offline=offline)

    section = {
        "enabled": True,
        "debug": True,
        "prompt_trace_dir": str(out_dir / "prompt_trace"),
        "idle_tick_seconds": 0.2,
        "min_tick_seconds": 0.05,
        "max_tick_seconds": 0.5,
        "batch_max_events": 16,
        "batch_max_chars": 12000,
        "context_max_chars": 60000,
        "context_compact_min_chars": max(0, int(life_config.get("context_compact_min_chars", 600) or 0)),
        "context_compact_min_events": max(0, int(life_config.get("context_compact_min_events", 4) or 0)),
        "context_compact_max_wait_seconds": max(
            0.0,
            float(life_config.get("context_compact_max_wait_seconds", 45.0) or 0.0),
        ),
        "context_compact_realtime_max_chars": int(
            life_config.get("context_compact_realtime_max_chars", 1200) or 1200
        ),
        "context_compact_retry_seconds": max(
            0.0,
            float(life_config.get("context_compact_retry_seconds", 20.0) or 0.0),
        ),
        "memory_fragment_max_chars": 12000,
        "tool_results_fragment_max_chars": 8000,
        "tick_max_tokens": 640,
        "fallback_max_tokens": 640,
        "result_merge_window_seconds": 0.0,
        "memory_core_inline": True,
        "memory_core_interval_seconds": 15.0,
        "memory_core_batches_per_tick": 2,
        "memory_experience_batch_size": 32,
        "memory_experience_max_chars": 12000,
        "local_thinking": {
            "enabled": True,
            "primary_model": str(local_config.get("primary_model") or local_config.get("model") or ""),
            "auxiliary_model": str(local_config.get("auxiliary_model") or local_config.get("local_model") or ""),
            "maintenance_concurrency": int(local_config.get("maintenance_concurrency", 1) or 1),
            "auxiliary_base_url": str(local_config.get("auxiliary_base_url") or ""),
            "auxiliary_api_style": str(local_config.get("auxiliary_api_style") or ""),
            "auxiliary_api_key": str(local_config.get("auxiliary_api_key") or ""),
            **({"primary_model": args.llm_model} if args.llm_model else {}),
            **({"base_url": args.llm_url} if args.llm_url else {}),
            **({"api_style": args.api_style} if args.api_style else {}),
        },
    }
    characters = character_mod.load()
    if args.character not in characters:
        raise KeyError(args.character)
    backend = memory_mod.create_backend(full_config) if args.real_memory else memory_mod.NoMemoryBackend()
    memory_user_id = memory_mod.scoped_user_id(args.character)
    memory_system = create_memory_system(
        character_id=args.character,
        root=ROOT,
        vector_backend=backend,
        maintenance_min_pending_events=int(
            life_config.get("memory_maintenance_min_pending_events", 8) or 8
        ),
        maintenance_max_wait_seconds=float(
            life_config.get("memory_maintenance_max_wait_seconds", 120.0) or 120.0
        ),
        maintenance_max_batches=int(life_config.get("memory_maintenance_max_batches", 3) or 3),
    )
    _write_memory_snapshot(memory_system, memory_user_id, out_dir / "memory_before.json")
    session = chat_session.ChatSession(
        character_id=args.character,
        character_data=characters[args.character],
        memory_backend=backend,
        memory_system=memory_system,
        user_name=cfg.user_name(),
        inner_stream=DebugInnerStream(out_dir / "characters" / args.character / "inner_stream.txt"),
        auto_life_runtime=False,
    )

    from kokoro.life import LifeRuntime

    llm = None if args.real_llm else ScriptedLifeLlm(script_fixture)
    runtime = LifeRuntime(session=session, section=section, llm=llm, root=out_dir)
    session.life_runtime = runtime
    session.event_bus = input_events.InputEventBus()
    session.event_bus.subscribe(runtime.submit)
    qq_bridge = _start_qq_bridge(args, session=session, config=full_config)
    _attach_qq_sender(runtime, qq_bridge)

    lifecycle_debug.log(
        "life_debug.start",
        character=args.character,
        ticks=args.ticks,
        duration_seconds=args.duration_seconds,
        out_dir=str(out_dir),
        scripted=not args.real_llm,
        initial_event=args.initial_event,
    )
    guide_events = _parse_guide_events(args.guide_event)
    memory_events = _parse_timed_text_events(args.memory_event)
    lifecycle_debug.log(
        "life_debug.control.initial_event",
        text=args.initial_event,
        memory_policy="control",
    )
    results = []
    error = ""
    try:
        if args.duration_seconds and args.duration_seconds > 0:
            runtime.start()
            start = time.monotonic()
            deadline = time.monotonic() + float(args.duration_seconds)
            pending_guides = list(guide_events)
            pending_memory_events = list(memory_events)
            while time.monotonic() < deadline:
                elapsed = time.monotonic() - start
                ready = [item for item in pending_guides if item[0] <= elapsed]
                pending_guides = [item for item in pending_guides if item[0] > elapsed]
                ready_memory = [item for item in pending_memory_events if item[0] <= elapsed]
                pending_memory_events = [item for item in pending_memory_events if item[0] > elapsed]
                for seconds, text in ready:
                    lifecycle_debug.log("life_debug.guide_event", seconds=seconds, text=text)
                    session.record_input_event(
                        text,
                        source="life_runtime_debug_guide",
                        metadata={"debug_run": True, "phase": "guide", "at_seconds": seconds, "memory_policy": "debug"},
                        priority="high",
                        lifetime="session",
                    )
                for seconds, text in ready_memory:
                    lifecycle_debug.log("life_debug.memory_candidate_event", seconds=seconds, text=text)
                    session.record_input_event(
                        text,
                        source="life_runtime_debug_memory_candidate",
                        metadata={"debug_run": True, "phase": "memory_candidate", "at_seconds": seconds, "memory_policy": "debug"},
                        priority="normal",
                        lifetime="memorize_candidate",
                    )
                time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))
        else:
            for index in range(max(1, args.ticks)):
                try:
                    result = runtime.tick_once(force=index > 0)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    lifecycle_debug.log("life_debug.tick_error", tick=index + 1, error=error)
                    break
                results.append(_tick_result_summary(index + 1, result))
                time.sleep(0.05)
    finally:
        runtime.stop(wait=True, timeout=5.0)
        _stop_runtime(qq_bridge)
        _stop_runtime(web_search_runtime)
        _write_memory_snapshot(memory_system, memory_user_id, out_dir / "memory_after.json")
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    if args.duration_seconds and args.duration_seconds > 0:
        results = _tick_summaries_from_trace(trace_path)

    summary = {
        "character": args.character,
        "scripted": not args.real_llm,
        "error": error,
        "duration_seconds": float(args.duration_seconds or 0.0),
        "ticks": results,
        "selection_phase_counts": _selection_phase_counts(results),
        "script_fixture": script_fixture_path,
        "trace_counts": _trace_counts(trace_path),
        "trace_path": str(trace_path),
        "inner_stream": getattr(getattr(session, "inner_stream", None), "text", ""),
        "context_digest": runtime.compactor.recent_digest(),
        "pending_threads": runtime.compactor.pending_threads(),
        "tool_results_digest": runtime.compactor.tool_results_digest(),
        "memory_user_id": memory_user_id,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lifecycle_debug.log("life_debug.done", summary=summary)
    print(str(out_dir))
    return 0


def _apply_config_defaults(args: argparse.Namespace, config: dict) -> None:
    life = config.get("life_runtime", {}) if isinstance(config, dict) else {}
    if not isinstance(life, dict):
        life = {}
    debug = life.get("debug_cli", {})
    if not isinstance(debug, dict):
        debug = {}
    local = life.get("local_thinking", {})
    if not isinstance(local, dict):
        local = {}
    qq = config.get("qq", {}) if isinstance(config, dict) else {}
    if not isinstance(qq, dict):
        qq = {}

    if not bool(getattr(args, "real_llm", False)):
        args.real_llm = bool(debug.get("real_llm", True))
    if not bool(getattr(args, "real_memory", False)):
        args.real_memory = bool(debug.get("real_memory", True))
    if not str(getattr(args, "llm_model", "") or "").strip():
        args.llm_model = str(
            debug.get("llm_model")
            or local.get("primary_model")
            or local.get("model")
            or ""
        )
    if not str(getattr(args, "llm_url", "") or "").strip():
        args.llm_url = str(debug.get("llm_url") or local.get("base_url") or "")
    if not str(getattr(args, "api_style", "") or "").strip():
        args.api_style = str(debug.get("api_style") or local.get("api_style") or "")
    if not float(getattr(args, "duration_seconds", 0.0) or 0.0):
        args.duration_seconds = float(debug.get("duration_seconds", 0.0) or 0.0)
    if int(getattr(args, "ticks", 0) or 0) == 3:
        args.ticks = int(debug.get("ticks", args.ticks) or args.ticks)
    if not str(getattr(args, "initial_event", "") or "").strip() or str(args.initial_event).startswith("LifeRuntime debug start:"):
        args.initial_event = str(debug.get("initial_event") or args.initial_event)
    if not str(getattr(args, "out_dir", "") or "").strip():
        args.out_dir = str(debug.get("out_dir") or "")
    if not str(getattr(args, "debug_run_dir", "") or "").strip():
        args.debug_run_dir = str(debug.get("debug_run_dir") or "")
    if not bool(getattr(args, "debug_run", False)):
        args.debug_run = bool(debug.get("debug_run", True))
    if not bool(getattr(args, "qq", False)):
        args.qq = bool(debug.get("qq", qq.get("enabled", False)))
    if bool(getattr(args, "offline", False)):
        args.real_llm = False
        args.real_memory = False
        args.qq = False
    if str(getattr(args, "script_fixture", "") or "").strip():
        args.real_llm = False


def _tick_result_summary(index: int, result) -> dict:
    return {
        "tick": index,
        "processed_events": result.processed_events,
        "patch_applied": result.patch_applied,
        "thinking_intensity": result.thinking_intensity,
        "action_intent": result.action_intent,
        "selection_phase": result.selection_phase,
        "action_plan": result.action_plan,
        "action_plan_status": result.action_plan_status,
        "action_plan_error": result.action_plan_error,
    }


def _selection_phase_counts(results: list[dict]) -> dict[str, int]:
    return dict(Counter(str(item.get("selection_phase") or "") for item in results))


def _parse_guide_events(raw_events: list[str]) -> list[tuple[float, str]]:
    events: list[tuple[float, str]] = []
    for raw in raw_events or []:
        text = str(raw or "")
        if ":" not in text:
            continue
        seconds_text, content = text.split(":", 1)
        content = content.strip()
        if not content:
            continue
        try:
            seconds = max(0.0, float(seconds_text.strip()))
        except ValueError:
            continue
        events.append((seconds, content))
    events.sort(key=lambda item: item[0])
    return events


def _parse_timed_text_events(raw_events: list[str]) -> list[tuple[float, str]]:
    events: list[tuple[float, str]] = []
    for raw in raw_events or []:
        text = str(raw or "")
        if ":" not in text:
            continue
        seconds_text, content = text.split(":", 1)
        content = content.strip()
        if not content:
            continue
        try:
            seconds = max(0.0, float(seconds_text.strip()))
        except ValueError:
            continue
        events.append((seconds, content))
    events.sort(key=lambda item: item[0])
    return events


def _start_web_search_runtime(config: dict, *, out_dir: Path, offline: bool = False):
    if offline:
        lifecycle_debug.log("life_debug.transport.web_search", enabled=False, has_runtime=False, offline=True)
        return None
    runtime = search_web_tool.start_runtime(config, root=out_dir)
    section = config.get("inner_stream_search") if isinstance(config, dict) else {}
    lifecycle_debug.log(
        "life_debug.transport.web_search",
        enabled=bool(section.get("enabled", False)) if isinstance(section, dict) else False,
        has_runtime=runtime is not None,
        process_started=bool(getattr(runtime, "process", None)),
    )
    return runtime


def _start_qq_bridge(args: argparse.Namespace, *, session, config: dict):
    if bool(getattr(args, "offline", False)):
        lifecycle_debug.log("life_debug.transport.qq", enabled=False, has_runtime=False, offline=True)
        return None
    section = config.get("qq", {}) if isinstance(config, dict) else {}
    if not isinstance(section, dict):
        section = {}
    enabled = bool(getattr(args, "qq", False) or section.get("enabled", False))
    if not enabled:
        lifecycle_debug.log("life_debug.transport.qq", enabled=False, has_runtime=False)
        return None
    bridge = qq_tool.create_from_cli(args=args, session=session, config=config)
    bridge.start()
    runtime = getattr(bridge, "runtime", None)
    lifecycle_debug.log(
        "life_debug.transport.qq",
        enabled=bool(getattr(bridge, "enabled", False)),
        has_runtime=runtime is not None,
        host=getattr(bridge, "host", ""),
        port=getattr(bridge, "port", None),
        group_chat_enabled=bool(getattr(runtime, "group_chat_enabled", True)) if runtime is not None else None,
    )
    return bridge


def _attach_qq_sender(runtime, qq_bridge) -> None:
    action_runtime = getattr(runtime, "action_runtime", None)
    if qq_bridge is None or action_runtime is None or not hasattr(action_runtime, "tool_context"):
        return
    action_runtime.tool_context["qq_send_message"] = qq_bridge.send_message
    attach = getattr(runtime, "attach_action_runtime", None)
    if callable(attach):
        attach(action_runtime)


def _stop_runtime(runtime: object) -> None:
    stop = getattr(runtime, "stop", None)
    if callable(stop):
        stop()


def _write_memory_snapshot(source: object, user_id: str, path: Path) -> None:
    items = []
    try:
        store = getattr(source, "store", None)
        store_path = getattr(store, "path", None)
        if store_path:
            items = _export_memory_store(Path(store_path))
        list_memories = getattr(source, "list_memories", None)
        if callable(list_memories):
            items = list_memories(user_id=user_id, limit=500)
    except Exception as exc:
        items = [{"error": str(exc)}]
    try:
        path.write_text(json.dumps(items, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    except Exception as exc:
        lifecycle_debug.log("life_debug.memory_snapshot_error", path=str(path), error=str(exc))


def _export_memory_store(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            select *
            from memory_records
            where deleted_at = ''
            order by created_at desc
            limit 1000
            """
        ).fetchall()
    return [dict(row) for row in rows]


def _tick_summaries_from_trace(trace_path: Path) -> list[dict]:
    summaries: list[dict] = []
    if not trace_path.exists():
        return summaries
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except Exception:
            continue
        if record.get("event") != "life.runtime.tick_done":
            continue
        summaries.append(
            {
                "tick": len(summaries) + 1,
                "processed_events": record.get("processed_events"),
                "patch_applied": record.get("patch_applied"),
                "thinking_intensity": record.get("thinking_intensity"),
                "has_action_intent": record.get("has_action_intent"),
                "selection_phase": record.get("selection_phase", ""),
                "has_action_plan": record.get("has_action_plan"),
                "action_plan_status": record.get("action_plan_status", ""),
                "action_plan_error": record.get("action_plan_error", ""),
            }
        )
    return summaries


def _trace_counts(trace_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not trace_path.exists():
        return counts
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = str(json.loads(line).get("event") or "")
        except Exception:
            continue
        if event:
            counts[event] = counts.get(event, 0) + 1
    return counts


if __name__ == "__main__":
    import os
    import subprocess

    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                str(ROOT / "cli.py"),
                "--output-mode",
                "life-debug",
                *sys.argv[1:],
            ],
            env=env,
        )
    )
