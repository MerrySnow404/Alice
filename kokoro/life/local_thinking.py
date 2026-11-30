"""Local/high-frequency LLM calls for life runtime prompt work."""

from __future__ import annotations

import json
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from kokoro.core import config as cfg
from kokoro.core import deepseek_api
from kokoro.core import lifecycle_debug


LANE_FOREGROUND = "foreground"
LANE_MAINTENANCE = "maintenance"

# Background upkeep may take tens of seconds (compaction, memory digestion).
# Everything else stays on the foreground lane: live thinking, tool selection
# and tool prepare/after are part of the character's present moment.
_MAINTENANCE_FUNCTIONS = frozenset({"life_context_compact", "memory_prepare_write"})
_MAINTENANCE_PREFIXES = ("memory_",)

# A call issued from inside one of our own workers cannot wait for that worker,
# so it runs inline instead of deadlocking the lane.
_WORKER_THREAD_PREFIX = "life-local-thinking-"


@dataclass(order=True)
class _QueuedCall:
    priority: int
    sequence: int
    messages: list[dict] = field(compare=False)
    options: dict[str, Any] = field(compare=False)
    endpoint: str = field(default="", compare=False)
    lane: str = field(default="", compare=False)
    request_id: str = field(default="", compare=False)
    coalesce_key: str = field(default="", compare=False)
    enqueued_at: float = field(default=0.0, compare=False)
    started_at: float = field(default=0.0, compare=False)
    started: bool = field(default=False, compare=False)
    done: threading.Event = field(default_factory=threading.Event, compare=False)
    content: str = field(default="", compare=False)
    error: BaseException | None = field(default=None, compare=False)
    cancelled: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class _EndpointSpec:
    key: str
    label: str
    base_url: str
    api_style: str
    model: str
    lane: str = LANE_FOREGROUND
    api_key: str = ""


@dataclass
class _LaneState:
    """One scheduling lane of an upstream endpoint, with its own queue."""

    name: str
    max_workers: int = 1
    queue: queue.PriorityQueue[_QueuedCall] = field(default_factory=queue.PriorityQueue)
    pending_by_key: dict[str, _QueuedCall] = field(default_factory=dict)
    pending: dict[str, _QueuedCall] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    worker_lock: threading.Lock = field(default_factory=threading.Lock)
    workers: set[threading.Thread] = field(default_factory=set)
    worker_starts: int = 0
    last_worker_exit_at: float = 0.0


@dataclass
class _EndpointState:
    """One physical upstream endpoint with one isolated queue per lane."""

    key: str
    label: str
    base_url: str
    api_style: str
    api_key: str = ""
    lanes: dict[str, _LaneState] = field(default_factory=dict)
    lanes_lock: threading.Lock = field(default_factory=threading.Lock)

    def lane(self, name: str, max_workers: int) -> _LaneState:
        with self.lanes_lock:
            lane = self.lanes.get(name)
            if lane is None:
                lane = _LaneState(name=name, max_workers=max(1, int(max_workers)))
                self.lanes[name] = lane
            return lane

    def lane_snapshot(self) -> list[_LaneState]:
        with self.lanes_lock:
            return list(self.lanes.values())


class LocalThinking:
    """Thin prompt caller.

    It deliberately does not decide when thinking is important.  The prompts
    ask the LLM to decide; runtime only provides a fast model path.

    Calls are queued per *physical* upstream endpoint and split into two lanes:
    ``foreground`` (life tick, tool selection, tool prepare/after) and
    ``maintenance`` (context compaction, memory digestion).  Even when both
    models point at the same OpenCode route, a slow maintenance request cannot
    occupy the only foreground worker.  Each endpoint therefore has at most one
    foreground worker plus ``maintenance_concurrency`` maintenance workers,
    which bounds concurrency against the upstream.  Priority ordering and
    coalescing still apply inside each lane.
    """

    def __init__(self, section: dict[str, Any] | None = None) -> None:
        section = dict(section or {})
        self.enabled = bool(section.get("enabled", True))
        fallback_model = str(section.get("model") or cfg.llm_model())
        self.primary_model = str(section.get("primary_model") or fallback_model).strip()
        self.auxiliary_model = str(
            section.get("auxiliary_model")
            or section.get("local_model")
            or section.get("model")
            or self.primary_model
        ).strip()
        # Kept for compatibility with callers that inspect the selected model.
        self.model = self.primary_model
        self.base_url = str(section.get("base_url") or cfg.llm_url()).rstrip("/")
        self.api_style = str(section.get("api_style") or "auto").strip().lower() or "auto"
        self.api_key = str(section.get("api_key") or "").strip()
        # Optional dedicated maintenance endpoint.  Empty means the auxiliary
        # lane reuses the local endpoint above.  DeepSeek-prefixed models always
        # go through the DeepSeek route, so this only targets OpenAI/Ollama
        # compatible auxiliary models.
        self.auxiliary_base_url = str(section.get("auxiliary_base_url") or "").rstrip("/")
        self.auxiliary_api_style = str(section.get("auxiliary_api_style") or "").strip().lower()
        self.auxiliary_api_key = str(section.get("auxiliary_api_key") or "").strip()
        self.timeout = int(section.get("timeout", 20) or 20)
        self.temperature = float(section.get("temperature", 0.4) or 0.4)
        self.queue_enabled = bool(section.get("priority_queue", True))
        # Foreground is fixed at one worker so live thinking stays ordered.
        # Maintenance is bounded but separate, so long background calls never
        # sit in front of a foreground request to the same upstream.
        self.maintenance_concurrency = _int_value(section.get("maintenance_concurrency"), default=1, minimum=1)
        self._sequence = 0
        self._sequence_lock = threading.Lock()
        self._endpoints_lock = threading.Lock()
        self._endpoints: dict[str, _EndpointState] = {}

    def chat(self, messages: list[dict], options: dict[str, Any] | None = None) -> str:
        if not self.enabled:
            return ""
        options = dict(options or {})
        if not (self.queue_enabled and not bool(options.get("bypass_priority_queue", False))):
            return self._chat_bypass(messages, options)
        if threading.current_thread().name.startswith(_WORKER_THREAD_PREFIX):
            return self._chat_inline_from_worker(messages, options)
        return self._chat_queued(messages, options)

    def _chat_queued(self, messages: list[dict], options: dict[str, Any]) -> str:
        function = str(options.get("function") or "life_local_thinking")
        spec = self._endpoint_spec(function, options)
        state = self._endpoint_state(spec)
        lane_state = state.lane(spec.lane, self._lane_max_workers(spec.lane))
        with self._sequence_lock:
            self._sequence += 1
            sequence = self._sequence
        request_id = f"{spec.label}-{sequence}"
        call = _QueuedCall(
            priority=_priority_for_function(function, options),
            sequence=sequence,
            messages=messages,
            options=options,
            endpoint=spec.key,
            lane=lane_state.name,
            request_id=request_id,
            coalesce_key=_coalesce_key_for_function(function, options),
            enqueued_at=time.monotonic(),
        )
        if call.coalesce_key:
            with lane_state.lock:
                previous = lane_state.pending_by_key.get(call.coalesce_key)
                if previous is not None and not previous.done.is_set():
                    previous.cancelled = True
                    previous.done.set()
                    lifecycle_debug.log(
                        "life.local_thinking.coalesced",
                        phase="coalesced",
                        function=function,
                        coalesce_key=call.coalesce_key,
                        cancelled_sequence=previous.sequence,
                        cancelled_request_id=previous.request_id,
                        sequence=sequence,
                        request_id=request_id,
                        endpoint=spec.key,
                        endpoint_label=spec.label,
                        base_url=spec.base_url,
                        api_style=spec.api_style,
                        lane=lane_state.name,
                    )
                lane_state.pending_by_key[call.coalesce_key] = call
        with lane_state.lock:
            lane_state.pending[request_id] = call
        lifecycle_debug.log(
            "life.local_thinking.queued",
            phase="queued",
            function=function,
            priority=call.priority,
            sequence=sequence,
            request_id=request_id,
            endpoint=spec.key,
            endpoint_label=spec.label,
            base_url=spec.base_url,
            api_style=spec.api_style,
            lane=lane_state.name,
            model=spec.model,
            queue_size=lane_state.queue.qsize() + 1,
            lane_pending=len(lane_state.pending),
            trace_id=_trace_id_from_options(options),
            wait_timeout_seconds=_wait_timeout(options),
        )
        lane_state.queue.put(call)
        self._ensure_worker()
        self._wait_for_call(state, lane_state, call)
        if call.error is not None:
            raise call.error
        return call.content

    def _chat_bypass(self, messages: list[dict], options: dict[str, Any]) -> str:
        function = str(options.get("function") or "life_local_thinking")
        spec = self._endpoint_spec(function, options)
        with self._sequence_lock:
            self._sequence += 1
            sequence = self._sequence
        request_id = f"{spec.label}-direct-{sequence}"
        direct_options = dict(options)
        direct_options["_request_id"] = request_id
        direct_options["_queued_at"] = time.monotonic()
        return self._chat_now(messages, direct_options)

    def _chat_inline_from_worker(self, messages: list[dict], options: dict[str, Any]) -> str:
        """Run a nested call inline instead of waiting on our own worker."""

        function = str(options.get("function") or "life_local_thinking")
        spec = self._endpoint_spec(function, options)
        with self._sequence_lock:
            self._sequence += 1
            sequence = self._sequence
        request_id = f"{spec.label}-inline-{sequence}"
        inline_options = dict(options)
        inline_options["_request_id"] = request_id
        inline_options["_queued_at"] = time.monotonic()
        lifecycle_debug.log(
            "life.local_thinking.nested_inline",
            phase="nested",
            function=function,
            endpoint=spec.key,
            endpoint_label=spec.label,
            base_url=spec.base_url,
            api_style=spec.api_style,
            lane=spec.lane,
            request_id=request_id,
            worker=threading.current_thread().name,
            trace_id=_trace_id_from_options(options),
        )
        return self._chat_now(messages, inline_options)

    def _wait_for_call(self, state: _EndpointState, lane: _LaneState, call: _QueuedCall) -> None:
        """Wait for one call without hanging if its lane worker exited."""

        wait_timeout = _wait_timeout(call.options)
        deadline = time.monotonic() + wait_timeout if wait_timeout > 0 else 0.0
        while not call.done.wait(timeout=0.2):
            with lane.worker_lock:
                alive = any(worker.is_alive() for worker in lane.workers)
                worker_starts = lane.worker_starts
                last_exit = lane.last_worker_exit_at
            if alive:
                if deadline and not call.started and time.monotonic() >= deadline:
                    self._expire_queued_call(state, lane, call)
                continue
            if worker_starts <= 0:
                # A caller may deliberately suppress worker startup in tests.
                continue
            if last_exit and call.enqueued_at > last_exit:
                # This call was queued after the previous worker stopped; start a
                # fresh worker instead of failing a request that never belonged
                # to the failed generation.
                self._ensure_worker()
                continue
            error = RuntimeError(
                f"local thinking worker for endpoint {state.key!r} lane {lane.name!r} "
                "exited before request completed"
            )
            lifecycle_debug.log(
                "life.local_thinking.worker_exit_unexpected",
                phase="worker_exit",
                endpoint=state.key,
                endpoint_label=state.label,
                lane=lane.name,
                request_id=call.request_id,
                error=str(error),
            )
            self._fail_lane_calls(state, lane, error)
            self._ensure_worker()
            break

    def _expire_queued_call(self, state: _EndpointState, lane: _LaneState, call: _QueuedCall) -> None:
        """Give up on a call that never started within its wait budget."""

        with lane.lock:
            if call.started or call.done.is_set():
                return
            wait_timeout = _wait_timeout(call.options)
            error = TimeoutError(
                f"local thinking request {call.request_id} waited more than "
                f"{wait_timeout:.1f}s for lane {lane.name!r} of endpoint {state.key!r}"
            )
            call.cancelled = True
            call.error = error
            lane.pending.pop(call.request_id, None)
            if call.coalesce_key and lane.pending_by_key.get(call.coalesce_key) is call:
                lane.pending_by_key.pop(call.coalesce_key, None)
            call.done.set()
        lifecycle_debug.log(
            "life.local_thinking.wait_timeout",
            phase="timeout",
            endpoint=state.key,
            endpoint_label=state.label,
            lane=lane.name,
            request_id=call.request_id,
            wait_timeout_seconds=round(wait_timeout, 3),
            trace_id=_trace_id_from_options(call.options),
        )

    def _lane_max_workers(self, lane_name: str) -> int:
        if lane_name == LANE_MAINTENANCE:
            return self.maintenance_concurrency
        return 1

    def _ensure_worker(self) -> None:
        for state in self._endpoint_snapshot():
            for lane_state in state.lane_snapshot():
                self._ensure_lane_workers(state, lane_state)

    def _ensure_lane_workers(self, state: _EndpointState, lane_state: _LaneState) -> None:
        with lane_state.worker_lock:
            lane_state.workers = {worker for worker in lane_state.workers if worker.is_alive()}
            while len(lane_state.workers) < lane_state.max_workers:
                lane_state.worker_starts += 1
                worker = threading.Thread(
                    target=self._run_worker,
                    args=(state, lane_state),
                    daemon=True,
                    name=f"{_WORKER_THREAD_PREFIX}{state.label}-{lane_state.name}-{lane_state.worker_starts}",
                )
                lane_state.workers.add(worker)
                worker.start()
                lifecycle_debug.log(
                    "life.local_thinking.worker_start",
                    phase="worker_start",
                    endpoint=state.key,
                    endpoint_label=state.label,
                    base_url=state.base_url,
                    api_style=state.api_style,
                    lane=lane_state.name,
                    max_workers=lane_state.max_workers,
                    worker=worker.name,
                    worker_starts=lane_state.worker_starts,
                    queue_size=lane_state.queue.qsize(),
                )

    def _run_worker(self, state: _EndpointState, lane_state: _LaneState) -> None:
        current = threading.current_thread()
        try:
            while True:
                call = lane_state.queue.get()
                try:
                    if call.cancelled:
                        call.done.set()
                        continue
                    call.started = True
                    call.started_at = time.monotonic()
                    worker_options = dict(call.options)
                    worker_options["_request_id"] = call.request_id
                    worker_options["_queued_at"] = call.enqueued_at
                    try:
                        call.content = self._chat_now(call.messages, worker_options)
                    except BaseException as exc:
                        call.error = exc
                finally:
                    self._finish_call(lane_state, call)
                    if not call.done.is_set():
                        call.done.set()
                    lane_state.queue.task_done()
        except BaseException as exc:
            lifecycle_debug.log(
                "life.local_thinking.worker_exit",
                phase="worker_exit",
                endpoint=state.key,
                endpoint_label=state.label,
                lane=lane_state.name,
                worker=current.name,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._fail_lane_calls(state, lane_state, exc)
        finally:
            with lane_state.worker_lock:
                lane_state.workers.discard(current)
                lane_state.last_worker_exit_at = time.monotonic()

    def _finish_call(self, lane_state: _LaneState, call: _QueuedCall) -> None:
        with lane_state.lock:
            lane_state.pending.pop(call.request_id, None)
            if call.coalesce_key and lane_state.pending_by_key.get(call.coalesce_key) is call:
                lane_state.pending_by_key.pop(call.coalesce_key, None)

    def _fail_lane_calls(self, state: _EndpointState, lane_state: _LaneState, exc: BaseException) -> None:
        while True:
            try:
                call = lane_state.queue.get_nowait()
            except queue.Empty:
                break
            call.cancelled = True
            call.error = exc
            self._finish_call(lane_state, call)
            call.done.set()
            lane_state.queue.task_done()
        with lane_state.lock:
            pending = list(lane_state.pending.values())
            lane_state.pending.clear()
            lane_state.pending_by_key.clear()
        for call in pending:
            if call.done.is_set():
                continue
            call.cancelled = True
            call.error = exc
            call.done.set()

    def _endpoint_snapshot(self) -> list[_EndpointState]:
        with self._endpoints_lock:
            return list(self._endpoints.values())

    def _endpoint_state(self, spec: _EndpointSpec) -> _EndpointState:
        with self._endpoints_lock:
            state = self._endpoints.get(spec.key)
            if state is None:
                state = _EndpointState(
                    key=spec.key,
                    label=spec.label,
                    base_url=spec.base_url,
                    api_style=spec.api_style,
                    api_key=spec.api_key,
                )
                self._endpoints[spec.key] = state
            return state

    def _endpoint_spec(self, function: str, options: dict[str, Any] | None = None) -> _EndpointSpec:
        options = options or {}
        lane = _lane_for_function(function, options)
        model = str(options.get("model") or self._model_for_function(function)).strip()
        if cfg.is_deepseek_model(model):
            base_url = str(cfg.deepseek_url() or "").rstrip("/")
            api_style = "openai"
            label = "deepseek"
            api_key = ""
        elif lane == LANE_MAINTENANCE and self.auxiliary_base_url:
            base_url = self.auxiliary_base_url
            api_style = self.auxiliary_api_style or self.api_style
            label = "auxiliary"
            api_key = self.auxiliary_api_key
            if not api_key and base_url == self.base_url:
                api_key = self.api_key
        else:
            base_url = self.base_url
            api_style = self.api_style
            label = "local"
            api_key = self.api_key
        return _EndpointSpec(
            key=f"{label}|{api_style}|{base_url}",
            label=label,
            base_url=base_url,
            api_style=api_style,
            model=model,
            lane=lane,
            api_key=api_key,
        )

    def _lane_state_for(self, function: str, options: dict[str, Any] | None = None) -> _LaneState:
        """Compatibility helper for callers/tests that inspect a lane queue."""

        spec = self._endpoint_spec(function, options or {})
        state = self._endpoint_state(spec)
        return state.lane(spec.lane, self._lane_max_workers(spec.lane))

    def _chat_now(self, messages: list[dict], options: dict[str, Any]) -> str:
        function = str(options.get("function") or "life_local_thinking")
        model = str(options.get("model") or self._model_for_function(function))
        max_tokens = int(options.get("max_tokens", 384) or 384)
        timeout = int(options.get("timeout", self.timeout))
        temperature = float(options.get("temperature", self.temperature))
        spec = self._endpoint_spec(function, options)
        request_id = str(options.get("_request_id") or "")
        queue_wait_seconds = _elapsed_since(options.get("_queued_at"), default=0.0)
        lifecycle_debug.log(
            "life.local_thinking.start",
            phase="request",
            model=model,
            function=function,
            max_tokens=max_tokens,
            api_style=spec.api_style,
            base_url=spec.base_url,
            endpoint=spec.key,
            endpoint_label=spec.label,
            lane=spec.lane,
            request_id=request_id,
            queue_wait_seconds=queue_wait_seconds,
            trace_id=_trace_id_from_options(options),
            worker=threading.current_thread().name,
        )
        started = time.monotonic()
        try:
            if cfg.is_deepseek_model(model):
                result = deepseek_api.chat(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    function=function,
                )
                content = str(result.get("content") or "").strip()
            else:
                content = self._chat_local(
                    spec,
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
        except BaseException as exc:
            lifecycle_debug.log(
                "life.local_thinking.error",
                phase="error",
                model=model,
                function=function,
                endpoint=spec.key,
                endpoint_label=spec.label,
                lane=spec.lane,
                request_id=request_id,
                elapsed_seconds=round(time.monotonic() - started, 3),
                error=f"{type(exc).__name__}: {exc}",
                trace_id=_trace_id_from_options(options),
            )
            raise
        elapsed = time.monotonic() - started
        lifecycle_debug.log(
            "life.local_thinking.done",
            phase="done",
            model=model,
            function=function,
            chars=len(content),
            api_style=spec.api_style,
            endpoint=spec.key,
            endpoint_label=spec.label,
            lane=spec.lane,
            request_id=request_id,
            elapsed_seconds=round(elapsed, 3),
            trace_id=_trace_id_from_options(options),
        )
        return content

    def _model_for_function(self, function: str) -> str:
        # The life tick is the character's central act of thought. Tool
        # selection is still on the foreground path: it translates the chosen
        # intent into executable form and must not block live dialogue behind a
        # slow auxiliary model.
        if str(function or "").strip() in {"life_tick", "life_tool_select"}:
            return self.primary_model
        return self.auxiliary_model

    def _chat_local(
        self,
        spec: _EndpointSpec,
        messages: list[dict],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        style = spec.api_style
        if style == "ollama":
            return self._chat_ollama(spec, messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        if style in {"openai", "openai-compatible"}:
            return self._chat_openai(spec, messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        if re.search(r"/v\d+$", spec.base_url):
            return self._chat_openai(spec, messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        try:
            return self._chat_ollama(spec, messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            lifecycle_debug.log("life.local_thinking.ollama_404_fallback_openai", base_url=spec.base_url, model=model)
            return self._chat_openai(spec, messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)

    def _chat_ollama(
        self,
        spec: _EndpointSpec,
        messages: list[dict],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        data = self._post_json(f"{spec.base_url}/api/chat", payload, timeout=timeout, api_key=spec.api_key)
        return str(data.get("message", {}).get("content") or "").strip()

    def _chat_openai(
        self,
        spec: _EndpointSpec,
        messages: list[dict],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        base = spec.base_url
        if not re.search(r"/v\d+$", base):
            base += "/v1"
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = self._post_json(f"{base}/chat/completions", payload, timeout=timeout, api_key=spec.api_key)
        return str(data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()

    def _post_json(self, url: str, payload: dict, *, timeout: int, api_key: str | None = None) -> dict:
        headers = {"Content-Type": "application/json"}
        key = api_key if api_key is not None else self.api_key
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read())


def _lane_for_function(function: str, options: dict[str, Any]) -> str:
    override = str(options.get("lane") or "").strip().lower()
    if override in {LANE_FOREGROUND, LANE_MAINTENANCE}:
        return override
    name = str(function or "").strip()
    if name in _MAINTENANCE_FUNCTIONS or name.startswith(_MAINTENANCE_PREFIXES):
        return LANE_MAINTENANCE
    return LANE_FOREGROUND


def _priority_for_function(function: str, options: dict[str, Any]) -> int:
    if "priority" in options:
        try:
            return int(options["priority"])
        except Exception:
            pass
    name = str(function or "").strip()
    if name == "life_tick":
        return 0
    if name in {"life_tool_select", "life_tick_json_repair", "life_inner_stream_patch_fallback"}:
        return 1
    if name == "life_context_compact":
        return 2
    if name == "memory_experience_workspace":
        return 6
    if name == "memory_lifecycle":
        return 7
    return 4


def _coalesce_key_for_function(function: str, options: dict[str, Any]) -> str:
    if bool(options.get("no_coalesce", False)):
        return ""
    name = str(function or "").strip()
    if name in {"memory_experience_workspace", "memory_lifecycle"}:
        return name
    return ""


def _trace_id_from_options(options: dict[str, Any]) -> str:
    return str(options.get("trace_id") or options.get("_trace_id") or "").strip()


def _wait_timeout(options: dict[str, Any]) -> float:
    try:
        return round(float(options.get("wait_timeout_seconds", 0.0) or 0.0), 3)
    except Exception:
        return 0.0


def _int_value(value: Any, *, default: int, minimum: int) -> int:
    try:
        return max(minimum, int(value))
    except Exception:
        return default


def _elapsed_since(value: Any, *, default: float) -> float:
    try:
        return round(max(0.0, time.monotonic() - float(value)), 3)
    except Exception:
        return default
