"""Input source boundaries for runtime adapters."""

from __future__ import annotations

from kokoro.core import input_events


def mark_speech_input_handled(session, text: str, *, reason: str = "") -> None:
    """Tell LifeRuntime that this speech segment has an inline reply owner.

    The realtime voice path answers speech directly and later hands the same
    words to LifeRuntime for reflection. Marking the segment keeps the
    reflection tick from acting on input that was already answered.
    """
    life_runtime = getattr(session, "life_runtime", None)
    mark = getattr(life_runtime, "mark_speech_input_handled", None)
    if not callable(mark):
        return
    try:
        mark(text, reason=reason)
    except Exception:
        pass


def publish_speech_text(
    session,
    text: str,
    *,
    speaker: str,
    reason: str,
    priority: input_events.InputPriority = "high",
) -> input_events.InputEvent | None:
    """Publish a user speech segment as an InputEvent."""
    mark_speech_input_handled(session, text, reason=reason)
    return session.record_input_event(
        text,
        source="speech",
        event_type="text",
        metadata={
            "speaker": speaker,
            "interrupts_prior_focus": True,
            "attention_reset": "latest_user_input",
            "reason": reason,
            "input_source": "stt",
        },
        priority=priority,
    )


def publish_observation_text(
    session,
    text: str,
    *,
    source: str,
    metadata: dict | None = None,
    priority: input_events.InputPriority = "normal",
) -> input_events.InputEvent | None:
    """Publish an observation from an input/tool adapter."""
    return session.record_input_event(
        text,
        source=source,
        event_type="text",
        metadata={"input_source": source, **(metadata or {})},
        priority=priority,
    )


def publish_debug_text(
    session,
    text: str,
    *,
    mode: str,
    debug_id: str,
    seq: int,
    priority: input_events.InputPriority = "urgent",
) -> input_events.InputEvent | None:
    """Publish a high-priority plain-text debug input."""
    return session.record_input_event(
        text,
        source="debug_text",
        event_type="text",
        metadata={
            "input_source": "debug",
            "debug": True,
            "debug_id": debug_id,
            "seq": seq,
            "mode": mode,
            "speaker": "debug",
            "interrupts_prior_focus": True,
            "attention_reset": "debug_input",
        },
        priority=priority,
        lifetime="ephemeral" if mode == "command" else "session",
    )
