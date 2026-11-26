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


@dataclass(order=True)
class _QueuedCall:
    priority: int
    sequence: int
    messages: list[dict] = field(compare=False)
    options: dict[str, Any] = field(compare=False)
    endpoint: str = field(default="", compare=False)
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


@dataclass
class _EndpointState:
    """One physical upstream endpoint with its own queue and worker."""

    key: str
    label: str
    base_url: str
    api_style: str
    queue: queue.PriorityQueue[_QueuedCall] = field(default_factory=queue.PriorityQueue)
    pending_by_key: dict[str, _QueuedCall] = field(default_factory=dict)
    pending: dict[str, _QueuedCall] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    worker_lock: threading.Lock = field(default_factory=threading.Lock)
    worker: threading.Thread | None = None
    worker_starts: int = 0
    last_worker_exit_at: float = 0.0


class LocalThinking:
    """Thin prompt caller.

    It deliberately does not decide when thinking is important.  The prompts
    ask the LLM to decide; runtime only provides a fast model path.

    Calls are queued per *actual* upstream endpoint.  A slow local auxiliary
    request therefore cannot delay a foreground DeepSeek tick, while calls that
    share an endpoint still honour priority and coalescing.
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
        self.timeout = int(section.get("timeout", 20) or 20)
        self.temperature = float(section.get("temperature", 0.4) or 0.4)
        self.queue_enabled = bool(section.get("priority_queue", True))
        self._sequence = 0
        self._sequence_lock = threading.Lock()
        self._endpoints_lock = threading.Lock()
        self._endpoints: dict[str, _EndpointState] = {}

    def chat(self, messages: list[dict], options: dict[str, Any] | None = None) -> str:
        if not self.enabled:
            return ""
        options = dict(options or {})
        if self.queue_enabled and not bool(options.get("bypass_priority_queue", False)):
            return self._chat_queued(messages, options)
        return self._chat_bypass(messages, options)

    def _chat_queued(self, messages: list[dict], options: dict[str, Any]) -> str:
        function = str(options.get("function") or "life_local_thinking")
        spec = self._endpoint_spec(function, options)
        state = self._endpoint_state(spec)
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
            request_id=request_id,
            coalesce_key=_coalesce_key_for_function(function, options),
            enqueued_at=time.monotonic(),
        )
        if call.coalesce_key:
            with state.lock:
                previous = state.pending_by_key.get(call.coalesce_key)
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
                    )
                state.pending_by_key[call.coalesce_key] = call
        with state.lock:
            state.pending[request_id] = call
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
            model=spec.model,
            queue_size=state.queue.qsize() + 1,
            endpoint_pending=len(state.pending),
            trace_id=_trace_id_from_options(options),
            wait_timeout_seconds=_wait_timeout(options),
        )
        state.queue.put(call)
        self._ensure_worker()
        self._wait_for_call(state, call)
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

    def _wait_for_call(self, state: _EndpointState, call: _QueuedCall) -> None:
        """Wait for one call without hanging if its worker exited unexpectedly."""

        while not call.done.wait(timeout=0.2):
            with state.worker_lock:
                worker = state.worker
            if worker is not None:
                continue
            if state.worker_starts <= 0:
                # A caller may deliberately suppress worker startup in tests.
                continue
            if state.last_worker_exit_at and call.enqueued_at > state.last_worker_exit_at:
                # This call was queued after the previous worker stopped; start a
                # fresh worker instead of failing a request that never belonged
                # to the failed generation.
                self._ensure_worker()
                continue
            error = RuntimeError(
                f"local thinking worker for endpoint {state.key!r} exited before request completed"
            )
            lifecycle_debug.log(
                "life.local_thinking.worker_exit_unexpected",
                phase="worker_exit",
                endpoint=state.key,
                endpoint_label=state.label,
                request_id=call.request_id,
                error=str(error),
            )
            self._fail_endpoint_calls(state, error)
            self._ensure_worker()
            break

    def _ensure_worker(self) -> None:
        for state in self._endpoint_snapshot():
            self._ensure_endpoint_worker(state)

    def _ensure_endpoint_worker(self, state: _EndpointState) -> None:
        with state.worker_lock:
            if state.worker is not None and state.worker.is_alive():
                return
            state.worker_starts += 1
            worker = threading.Thread(
                target=self._run_worker,
                args=(state,),
                daemon=True,
                name=f"life-local-thinking-{state.label}-{state.worker_starts}",
            )
            state.worker = worker
            worker.start()
            lifecycle_debug.log(
                "life.local_thinking.worker_start",
                phase="worker_start",
                endpoint=state.key,
                endpoint_label=state.label,
                base_url=state.base_url,
                api_style=state.api_style,
                worker=worker.name,
                worker_starts=state.worker_starts,
                queue_size=state.queue.qsize(),
            )

    def _run_worker(self, state: _EndpointState) -> None:
        current = threading.current_thread()
        try:
            while True:
                call = state.queue.get()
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
                    self._finish_call(state, call)
                    if not call.done.is_set():
                        call.done.set()
                    state.queue.task_done()
        except BaseException as exc:
            lifecycle_debug.log(
                "life.local_thinking.worker_exit",
                phase="worker_exit",
                endpoint=state.key,
                endpoint_label=state.label,
                worker=current.name,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._fail_endpoint_calls(state, exc)
        finally:
            with state.worker_lock:
                if state.worker is current:
                    state.last_worker_exit_at = time.monotonic()
                    state.worker = None

    def _finish_call(self, state: _EndpointState, call: _QueuedCall) -> None:
        with state.lock:
            state.pending.pop(call.request_id, None)
            if call.coalesce_key and state.pending_by_key.get(call.coalesce_key) is call:
                state.pending_by_key.pop(call.coalesce_key, None)

    def _fail_endpoint_calls(self, state: _EndpointState, exc: BaseException) -> None:
        while True:
            try:
                call = state.queue.get_nowait()
            except queue.Empty:
                break
            call.cancelled = True
            call.error = exc
            self._finish_call(state, call)
            call.done.set()
            state.queue.task_done()
        with state.lock:
            pending = list(state.pending.values())
            state.pending.clear()
            state.pending_by_key.clear()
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
                )
                self._endpoints[spec.key] = state
            return state

    def _endpoint_spec(self, function: str, options: dict[str, Any]) -> _EndpointSpec:
        model = str(options.get("model") or self._model_for_function(function)).strip()
        if cfg.is_deepseek_model(model):
            base_url = str(cfg.deepseek_url() or "").rstrip("/")
            api_style = "openai"
            label = "deepseek"
        else:
            base_url = self.base_url
            api_style = self.api_style
            label = "local"
        return _EndpointSpec(
            key=f"{label}|{api_style}|{base_url}",
            label=label,
            base_url=base_url,
            api_style=api_style,
            model=model,
        )

    @property
    def _queue(self) -> queue.PriorityQueue[_QueuedCall]:
        """Compatibility alias for the configured auxiliary endpoint queue."""

        spec = self._endpoint_spec("life_local_thinking", {})
        return self._endpoint_state(spec).queue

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
        messages: list[dict],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        style = self.api_style
        if style == "ollama":
            return self._chat_ollama(messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        if style in {"openai", "openai-compatible"}:
            return self._chat_openai(messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        if re.search(r"/v\d+$", self.base_url):
            return self._chat_openai(messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        try:
            return self._chat_ollama(messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            lifecycle_debug.log("life.local_thinking.ollama_404_fallback_openai", base_url=self.base_url, model=model)
            return self._chat_openai(messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)

    def _chat_ollama(
        self,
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
        data = self._post_json(f"{self.base_url}/api/chat", payload, timeout=timeout)
        return str(data.get("message", {}).get("content") or "").strip()

    def _chat_openai(
        self,
        messages: list[dict],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        base = self.base_url
        if not re.search(r"/v\d+$", base):
            base += "/v1"
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = self._post_json(f"{base}/chat/completions", payload, timeout=timeout)
        return str(data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()

    def _post_json(self, url: str, payload: dict, *, timeout: int) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())


def _priority_for_function(function: str, options: dict[str, Any]) -> int:
    if "priority" in options:
        try:
            return int(options["priority"])
        except Exception:
            pass
    name = str(function or "").strip()
    if name == "life_tick":
        return 0
    if name in {"life_tick_json_repair", "life_inner_stream_patch_fallback"}:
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


def _elapsed_since(value: Any, *, default: float) -> float:
    try:
        return round(max(0.0, time.monotonic() - float(value)), 3)
    except Exception:
        return default
