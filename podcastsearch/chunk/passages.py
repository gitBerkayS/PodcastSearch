"""Group transcript segments into passages that fit a word budget."""

from __future__ import annotations

DEFAULT_MAX_WORDS = 120
DEFAULT_OVERLAP_SEGMENTS = 1


def count_units(text: str) -> int:
    """Budget units. Whitespace words until this is swapped for the embedding tokenizer."""
    if not text or not text.strip():
        return 0
    return len(text.split())


def _preview(text: str, limit: int = 120) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3] + "..."


def _report_segment(
    episode_id: str,
    index: int,
    segment: dict,
    word_count: int,
    max_units: int,
    reason: str,
) -> str:
    return (
        f"[oversized] episode_id={episode_id} segment={index} "
        f"start_sec={segment.get('start_sec')} end_sec={segment.get('end_sec')} "
        f"words={word_count} max_words={max_units}. {reason} "
        "Regenerate this transcript with shorter timed segments. "
        f"Text: {_preview(str(segment.get('text', '')))}"
    )


def _timed_words(segment: dict) -> list[dict] | None:
    raw_words = segment.get("words")
    if not isinstance(raw_words, list) or not raw_words:
        return None
    words: list[dict] = []
    for word in raw_words:
        if not isinstance(word, dict):
            return None
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        try:
            start_sec = float(word["start_sec"])
            end_sec = float(word["end_sec"])
        except (KeyError, TypeError, ValueError):
            return None
        words.append({"text": text, "start_sec": start_sec, "end_sec": end_sec})
    return words or None


def _piece_from_words(words: list[dict]) -> dict:
    return {
        "text": " ".join(word["text"] for word in words),
        "start_sec": words[0]["start_sec"],
        "end_sec": words[-1]["end_sec"],
    }


def _split_oversized(
    segment: dict,
    episode_id: str,
    index: int,
    max_units: int,
) -> tuple[list[dict], list[str]]:
    text = str(segment.get("text", "")).strip()
    word_count = count_units(text)
    if word_count <= max_units:
        return [{"text": text, "start_sec": segment["start_sec"], "end_sec": segment["end_sec"]}], []

    timed = _timed_words(segment)
    if timed is None:
        return [], [
            _report_segment(
                episode_id,
                index,
                segment,
                word_count,
                max_units,
                "No word timings are available, so it cannot be split on an audio boundary.",
            )
        ]

    covered = sum(count_units(word["text"]) for word in timed)
    if covered < word_count:
        return [], [
            _report_segment(
                episode_id,
                index,
                segment,
                word_count,
                max_units,
                "Word timings do not cover the segment text, so it cannot be split on an audio boundary.",
            )
        ]

    pieces: list[dict] = []
    reports: list[str] = []
    bucket: list[dict] = []
    bucket_units = 0
    for word in timed:
        units = count_units(word["text"])
        if units > max_units:
            if bucket:
                pieces.append(_piece_from_words(bucket))
                bucket = []
                bucket_units = 0
            reports.append(
                _report_segment(
                    episode_id,
                    index,
                    {
                        "text": word["text"],
                        "start_sec": word["start_sec"],
                        "end_sec": word["end_sec"],
                    },
                    units,
                    max_units,
                    "A single timed word exceeds the chunk budget.",
                )
            )
            continue
        if bucket and bucket_units + units > max_units:
            pieces.append(_piece_from_words(bucket))
            bucket = []
            bucket_units = 0
        bucket.append(word)
        bucket_units += units
    if bucket:
        pieces.append(_piece_from_words(bucket))
    return pieces, reports


def prepare_segments(
    segments: list,
    episode_id: str,
    max_units: int,
) -> tuple[list[dict], list[str]]:
    """Pieces that fit the budget. Oversized segments without word timings are dropped."""
    prepared: list[dict] = []
    reports: list[str] = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            reports.append(
                f"[invalid] episode_id={episode_id} segment={index} is not an object."
            )
            continue
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        try:
            start_sec = float(segment["start_sec"])
            end_sec = float(segment["end_sec"])
        except (KeyError, TypeError, ValueError):
            reports.append(
                f"[invalid] episode_id={episode_id} segment={index} "
                "is missing numeric start_sec or end_sec."
            )
            continue
        normalized = dict(segment)
        normalized["text"] = text
        normalized["start_sec"] = start_sec
        normalized["end_sec"] = end_sec
        pieces, piece_reports = _split_oversized(normalized, episode_id, index, max_units)
        prepared.extend(pieces)
        reports.extend(piece_reports)
    return prepared, reports


def _make_chunk(episode_id: str, number: int, segments: list[dict]) -> dict:
    text = " ".join(segment["text"].strip() for segment in segments if segment["text"].strip())
    return {
        "chunk_id": f"{episode_id}:{number:04d}",
        "episode_id": episode_id,
        "text": text,
        "start_sec": segments[0]["start_sec"],
        "end_sec": segments[-1]["end_sec"],
    }


def build_chunks(
    segments: list,
    episode_id: str,
    max_units: int = DEFAULT_MAX_WORDS,
    overlap_segments: int = DEFAULT_OVERLAP_SEGMENTS,
) -> tuple[list[dict], list[str]]:
    """Pack consecutive segments. Overlap counts toward the next budget; a copy-only passage is skipped."""
    if max_units < 1:
        raise ValueError("max_units must be at least 1")
    if overlap_segments < 0:
        raise ValueError("overlap_segments cannot be negative")

    pieces, reports = prepare_segments(segments, episode_id, max_units)
    chunks: list[dict] = []
    index = 0
    total = len(pieces)
    while index < total:
        bucket: list[dict] = []
        used = 0
        cursor = index
        while cursor < total:
            units = count_units(pieces[cursor]["text"])
            if units > max_units:
                raise RuntimeError(
                    f"{episode_id}: a prepared segment has {units} words, above {max_units}"
                )
            if bucket and used + units > max_units:
                break
            bucket.append(pieces[cursor])
            used += units
            cursor += 1
        if not bucket:
            break
        chunks.append(_make_chunk(episode_id, len(chunks) + 1, bucket))
        if cursor >= total:
            break
        # leave room for at least one new segment so the next passage is not overlap alone
        overlap = min(overlap_segments, len(bucket) - 1)
        while overlap > 0:
            overlap_units = sum(
                count_units(pieces[pos]["text"]) for pos in range(cursor - overlap, cursor)
            )
            incoming = count_units(pieces[cursor]["text"])
            if overlap_units + incoming <= max_units:
                break
            overlap -= 1
        next_index = cursor - overlap
        if next_index <= index:
            next_index = index + 1
        index = next_index
    return chunks, reports


def dumps_jsonl(chunks: list[dict]) -> str:
    import json

    if not chunks:
        return ""
    return "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks)
