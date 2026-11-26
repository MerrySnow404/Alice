"""Correlation ids for QQ reply phases.

The helper deliberately writes through :mod:`kokoro.core.lifecycle_debug`, so
QQ reply phases stay in the same ``lifecycle_trace.jsonl`` and split logs as
the rest of the runtime instead of creating a second tracing system.
"""

from __future__ import annotations

import itertools
import threading
import time
from typing import Any

from kokoro.core import lifecycle_debug

_LOCK = threading.Lock()
_SEQUENCE = itertools.count(1)
_CURRENT: dict[str, tuple[str, float]] = {}
_TTL_SECONDS = 900.0
_MAX_CONVERSATIONS = 256


def begin(conversation_id: str, *, origin: str = "qq_input", **fields: Any) -> str:
    """Start a reply trace for one conversation and record its input phase."""

    conversation = _clean_conversation(conversation_id)
    trace_id = _new_trace_id()
    if conversation:
        with _LOCK:
            _CURRENT[conversation] = (trace_id, time.time())
            _prune_locked()
    _log(conversation, trace_id, "input", origin=origin, **fields)
    return trace_id


def current(conversation_id: str) -> str:
    conversation = _clean_conversation(conversation_id)
    if not conversation:
        return ""
    now = time.time()
    with _LOCK:
        item = _CURRENT.get(conversation)
        if item is None:
            return ""
        trace_id, updated_at = item
        if now - updated_at > _TTL_SECONDS:
            _CURRENT.pop(conversation, None)
            return ""
        return trace_id


def mark(conversation_id: str, phase: str, *, trace_id: str = "", **fields: Any) -> str:
    """Record one reply phase and return the trace id used for correlation."""

    conversation = _clean_conversation(conversation_id)
    trace = str(trace_id or "").strip() or current(conversation)
    if not trace:
        trace = _new_trace_id()
        if conversation:
            with _LOCK:
                _CURRENT[conversation] = (trace, time.time())
                _prune_locked()
    elif conversation:
        with _LOCK:
            _CURRENT[conversation] = (trace, time.time())
            _prune_locked()
    _log(conversation, trace, phase, **fields)
    return trace


def _log(conversation: str, trace_id: str, phase: str, **fields: Any) -> None:
    lifecycle_debug.log(
        "qq.reply.phase",
        tool="qq",
        phase=str(phase or "unknown"),
        trace_id=trace_id,
        conversation_id=conversation,
        **fields,
    )


def _new_trace_id() -> str:
    return f"qq-{int(time.time() * 1000)}-{next(_SEQUENCE)}"


def _clean_conversation(conversation_id: str) -> str:
    return str(conversation_id or "").strip()


def _prune_locked() -> None:
    now = time.time()
    expired = [
        conversation
        for conversation, (_, updated_at) in _CURRENT.items()
        if now - updated_at > _TTL_SECONDS
    ]
    for conversation in expired:
        _CURRENT.pop(conversation, None)
    if len(_CURRENT) <= _MAX_CONVERSATIONS:
        return
    oldest = sorted(_CURRENT.items(), key=lambda item: item[1][1])[: len(_CURRENT) - _MAX_CONVERSATIONS]
    for conversation, _ in oldest:
        _CURRENT.pop(conversation, None)
