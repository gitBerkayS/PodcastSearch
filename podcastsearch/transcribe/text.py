"""Group Parakeet tokens into timed words and short transcript segments."""

from __future__ import annotations

import math
import unicodedata

from podcastsearch.transcribe.constants import (
    ABBREVIATIONS,
    SAMPLE_RATE,
    SEGMENT_MAX_SEC,
    SEGMENT_MAX_WORDS,
    SEGMENT_PAUSE_SEC,
    SKIP_TOKENS,
    WORD_BOUNDARY,
)


def _token_bounds(index: int, timestamps, durations) -> tuple[float, float]:
    start = float(timestamps[index]) if index < len(timestamps) else 0.0
    if index < len(durations):
        duration = float(durations[index])
        if duration > 0:
            return start, start + duration
    if index + 1 < len(timestamps):
        nxt = float(timestamps[index + 1])
        if nxt > start:
            return start, nxt
    return start, start


def _is_punctuation(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    return all(unicodedata.category(char).startswith("P") for char in stripped)


def _is_control_token(token: str) -> bool:
    return token in SKIP_TOKENS or (token.startswith("<|") and token.endswith("|>"))


def _starts_word(token: str) -> bool:
    # Parakeet v3 uses a leading space; some sherpa exports use U+2581.
    return token.startswith(" ") or token.startswith(WORD_BOUNDARY)


def render_tokens(tokens: list[str]) -> str:
    """Join model pieces the way Parakeet's result text is displayed."""
    return "".join(tokens).replace(WORD_BOUNDARY, " ").strip()


def tokens_to_words(tokens, timestamps, durations) -> list[dict]:
    """Group timed tokens into words. Durations win over the next timestamp."""
    groups: list[list[tuple[str, float, float]]] = []
    current: list[tuple[str, float, float]] = []
    for index, token in enumerate(tokens):
        if not token or _is_control_token(token):
            continue
        start, end = _token_bounds(index, timestamps, durations)
        if _starts_word(token) and current:
            groups.append(current)
            current = []
        current.append((token, start, end))
    if current:
        groups.append(current)

    words: list[dict] = []
    for group in groups:
        text = render_tokens([token for token, _, _ in group])
        if not text:
            continue
        # bare punctuation sticks to the previous word; a boundary mark stays its own word
        if words and _is_punctuation(text) and not _starts_word(group[0][0]):
            words[-1]["text"] += text
            words[-1]["end_sec"] = max(words[-1]["end_sec"], group[-1][2])
            words[-1]["tokens"].extend(token for token, _, _ in group)
            continue
        words.append(
            {
                "text": text,
                "start_sec": group[0][1],
                "end_sec": group[-1][2],
                "tokens": [token for token, _, _ in group],
            }
        )
    return words


def commit_bounds(
    start_sample: int,
    sample_count: int,
    is_first: bool,
    is_last: bool,
    overlap_samples: int,
) -> tuple[float, float]:
    """Time range kept from this window. The cut is the overlap midpoint, so each word is kept once."""
    start_sec = start_sample / SAMPLE_RATE
    end_sec = (start_sample + sample_count) / SAMPLE_RATE
    half = (overlap_samples / SAMPLE_RATE) / 2.0
    keep_from = -math.inf if is_first else start_sec + half
    keep_until = math.inf if is_last else end_sec - half
    return keep_from, keep_until


def reconcile_overlap(committed: list[dict], new_words: list[dict], overlap_sec: float) -> list[dict]:
    """Drop already-kept words: same text overlapping at least half the span, or a repeated prefix."""
    if not committed or not new_words:
        return new_words
    last_end = float(committed[-1]["end_sec"])
    horizon = last_end - max(overlap_sec, 0.0)
    recent = [word for word in committed if float(word["end_sec"]) >= horizon]

    def duplicates_recent(word: dict) -> bool:
        start = float(word["start_sec"])
        end = max(float(word["end_sec"]), start)
        span = max(end - start, 0.001)
        key = word["text"].casefold()
        for old in recent:
            overlap = min(end, float(old["end_sec"])) - max(start, float(old["start_sec"]))
            if overlap >= 0.5 * span and old["text"].casefold() == key:
                return True
        return False

    filtered = [word for word in new_words if not duplicates_recent(word)]
    tail = [word["text"].casefold() for word in recent]
    fresh = [word["text"].casefold() for word in filtered]
    drop = 0
    for size in range(min(len(tail), len(fresh)), 0, -1):
        if tail[-size:] == fresh[:size]:
            drop = size
            break
    return filtered[drop:]


def _sentence_end(text: str) -> bool:
    lowered = text.casefold()
    if lowered in ABBREVIATIONS:
        return False
    return text.endswith((".", "!", "?"))


def group_words(words: list[dict]) -> list[dict]:
    """Pack words into short segments. Abbreviations like ``dr.`` do not end a sentence."""
    segments: list[dict] = []
    bucket: list[dict] = []

    def flush() -> None:
        if not bucket:
            return
        text = render_tokens([token for word in bucket for token in word["tokens"]]).strip()
        if not text:
            text = " ".join(word["text"] for word in bucket).strip()
        if text:
            start_sec = round(float(bucket[0]["start_sec"]), 3)
            end_sec = round(float(bucket[-1]["end_sec"]), 3)
            if end_sec < start_sec:
                end_sec = start_sec
            segments.append(
                {
                    "text": text,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "words": [
                        {
                            "text": word["text"],
                            "start_sec": round(float(word["start_sec"]), 3),
                            "end_sec": round(
                                max(float(word["end_sec"]), float(word["start_sec"])),
                                3,
                            ),
                        }
                        for word in bucket
                    ],
                }
            )
        bucket.clear()

    for word in words:
        if bucket:
            gap = float(word["start_sec"]) - float(bucket[-1]["end_sec"])
            projected_words = sum(len(item["text"].split()) for item in bucket) + len(word["text"].split())
            projected_span = float(word["end_sec"]) - float(bucket[0]["start_sec"])
            if (
                _sentence_end(bucket[-1]["text"])
                or gap >= SEGMENT_PAUSE_SEC
                or projected_words > SEGMENT_MAX_WORDS
                or projected_span > SEGMENT_MAX_SEC
            ):
                flush()
        bucket.append(word)
    flush()
    return segments
