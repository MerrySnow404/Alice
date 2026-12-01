"""Turn a raw LLM token stream into speakable, complete Chinese phrases.

The say tool receives text one token at a time. Feeding every token straight
into TTS makes the first audio either wait for the whole reply or start on a
tiny fragment such as a bare ``……``. This module keeps the buffer and only
releases a segment when it is a complete, readable unit:

* hard terminators (``。！？!?`` and newlines) end a segment immediately, so
  the first sentence starts streaming as soon as it is finished;
* clause separators (``，,、；;：:``) end a segment only once at least
  ``min_sentence_chars`` readable characters have accumulated, which avoids
  spitting out two-character crumbs;
* an ellipsis / em-dash run (``……`` / ``——``) ends a segment only when the run
  is finished and real text follows it, so a half-written ``…`` is never
  played on its own;
* if the model runs on without any punctuation, the buffer is force-cut at
  ``max_chunk_chars`` characters, backing off any punctuation run so a mark is
  never split in half.

The concatenation of every emitted segment plus the final :meth:`flush` tail
reproduces the input text (modulo surrounding whitespace on each segment).
"""

from __future__ import annotations

_HARD_END = frozenset("。！？!?")
_SOFT_END = frozenset("，,、；;：:")
_PAUSE_RUN = frozenset("…—")
_CLOSERS = frozenset("”’）)】」』》〉\"'")
_NEWLINES = frozenset("\n\r")

# Characters that never count as spoken content.
_PUNCT = (
    _HARD_END
    | _SOFT_END
    | _PAUSE_RUN
    | _CLOSERS
    | _NEWLINES
    | frozenset("“”‘’「」『』（）()【】《》〈〉〔〕")
)

# Boundary characters can drag a following run of terminators / closers / pauses
# into the same segment so a closing quote is never orphaned.
_TRAIL_RUN = _HARD_END | _PAUSE_RUN | _CLOSERS | _NEWLINES


def visible_len(text: str) -> int:
    """Number of speakable characters in ``text`` (no spaces or punctuation)."""
    return sum(1 for ch in text if not ch.isspace() and ch not in _PUNCT)


def _extend_end(text: str, end: int) -> int:
    n = len(text)
    while end < n and text[end] in _TRAIL_RUN:
        end += 1
    return end


def _force_cut(text: str, limit: int) -> int:
    hi = min(limit, len(text))
    for k in range(hi - 1, 0, -1):
        if text[k] in _SOFT_END or text[k] in _HARD_END:
            return _extend_end(text, k + 1)
    cut = hi
    # Never split an ellipsis / em-dash pair in half.
    while cut > 1 and (text[cut - 1] in _PAUSE_RUN or text[cut] in _PAUSE_RUN):
        cut -= 1
    return max(1, cut)


def next_segment(
    text: str,
    *,
    min_sentence_chars: int = 8,
    max_chunk_chars: int = 28,
) -> tuple[str, str] | None:
    """Return ``(segment, rest)`` when ``text`` holds a speakable unit.

    ``segment`` is stripped; ``rest`` is the untouched remainder. Returns
    ``None`` while the buffered text is still too short or too fragmentary to
    speak.
    """
    if not text:
        return None
    min_sentence_chars = max(1, int(min_sentence_chars or 1))
    max_chunk_chars = max(1, int(max_chunk_chars or 1))
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _NEWLINES:
            end = _extend_end(text, i + 1)
            if visible_len(text[:end]) > 0:
                return text[:end].strip(), text[end:]
            i = end
            continue
        if ch in _HARD_END:
            end = _extend_end(text, i + 1)
            if visible_len(text[:end]) > 0:
                return text[:end].strip(), text[end:]
            i = end
            continue
        if ch in _PAUSE_RUN:
            j = i
            while j < n and text[j] == ch:
                j += 1
            run = j - i
            # A real pause is a finished run (>=2 marks) with text after it and
            # some spoken content before it. Otherwise keep buffering.
            if run >= 2 and text[j:].strip() and visible_len(text[:i]) > 0:
                end = _extend_end(text, j)
                return text[:end].strip(), text[end:]
            i = j
            continue
        if ch in _SOFT_END:
            if visible_len(text[:i]) >= min_sentence_chars:
                end = _extend_end(text, i + 1)
                return text[:end].strip(), text[end:]
            i += 1
            continue
        i += 1

    if visible_len(text) >= max_chunk_chars:
        cut = _force_cut(text, max_chunk_chars)
        if cut > 0 and visible_len(text[:cut]) > 0:
            return text[:cut].strip(), text[cut:]
    return None


class SpeechSegmenter:
    """Stateful buffer that feeds an LLM token stream into TTS in phrases."""

    def __init__(self, *, min_sentence_chars: int = 8, max_chunk_chars: int = 28):
        self.min_sentence_chars = max(1, int(min_sentence_chars or 1))
        self.max_chunk_chars = max(1, int(max_chunk_chars or 1))
        self._buf = ""

    @property
    def pending(self) -> str:
        return self._buf

    def feed(self, text: str) -> list[str]:
        if text:
            self._buf += text
        segments: list[str] = []
        while self._buf:
            ready = next_segment(
                self._buf,
                min_sentence_chars=self.min_sentence_chars,
                max_chunk_chars=self.max_chunk_chars,
            )
            if ready is None:
                break
            segment, rest = ready
            self._buf = rest
            if segment:
                segments.append(segment)
        return segments

    def flush(self) -> str | None:
        """Release the buffered tail as a final segment (end of utterance)."""
        rest = self._buf.strip()
        self._buf = ""
        if rest and visible_len(rest) > 0:
            return rest
        return None
