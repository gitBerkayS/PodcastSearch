"""Episode metadata and transcript file locations."""

from __future__ import annotations

import json
import math
from pathlib import Path


def resolve_audio_path(record: dict, project_root: Path, audio_root: Path | None) -> Path:
    """Locate the audio file. ``audio_root`` remaps to ``<root>/<podcast_folder>/<filename>``."""
    stored = Path(str(record["audio_file"]))
    if audio_root is not None:
        folder = str(record.get("podcast_folder") or "").strip().strip("/\\")
        if folder:
            return audio_root / folder / stored.name
        return audio_root / stored.name
    if stored.is_absolute():
        return stored
    return project_root / stored


def prepare_audio_root(value: Path | None) -> Path | None:
    if value is None:
        return None
    path = value.expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def load_episodes(meta_path: Path) -> list[dict]:
    if not meta_path.is_file():
        raise FileNotFoundError(f"metadata not found: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"metadata must be a JSON array: {meta_path}")
    episodes: list[dict] = []
    for index, record in enumerate(payload):
        if not isinstance(record, dict) or "episode_id" not in record or "audio_file" not in record:
            raise ValueError(
                f"metadata record {index} is missing episode_id or audio_file"
            )
        episodes.append(record)
    return episodes


def transcript_path(directory: Path, episode_id: str) -> Path:
    if episode_id in ("", ".", "..") or any(part in episode_id for part in ("/", "\\", "\0")):
        raise ValueError(f"episode_id cannot be used as a file name: {episode_id}")
    return directory / f"{episode_id}.json"


def transcript_is_complete(path: Path, episode_id: str) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or payload.get("episode_id") != episode_id:
        return False
    segments = payload.get("segments")
    if not isinstance(segments, list):
        return False
    for segment in segments:
        if not isinstance(segment, dict):
            return False
        if not all(key in segment for key in ("text", "start_sec", "end_sec")):
            return False
    return True


def audio_source(audio_path: Path, duration_sec: float | None) -> dict:
    """Identity of the audio file a transcript was built from."""
    stat = audio_path.stat()
    source = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if duration_sec is not None:
        source["duration_sec"] = round(float(duration_sec), 3)
    return source


def assess_transcript(
    path: Path,
    episode_id: str,
    audio_path: Path,
    duration_sec: float | None,
) -> tuple[bool, str]:
    """Whether an existing transcript matches this audio. A redo overwrites the same file."""
    payload = _read_transcript(path)
    if payload is None:
        return False, "no transcript"
    if payload.get("episode_id") != episode_id:
        return False, "transcript episode_id does not match"
    segments = payload.get("segments")
    if isinstance(segments, list) and not segments:
        same_file, identity_problem = _same_audio(payload.get("audio"), audio_path, duration_sec)
        if identity_problem:
            return False, identity_problem
        if same_file:
            return True, "transcript matches this audio"
        return False, "transcript has no segments"
    problem = _segment_problem(segments, duration_sec)
    if problem:
        return False, problem
    same_file, identity_problem = _same_audio(payload.get("audio"), audio_path, duration_sec)
    if identity_problem:
        return False, identity_problem
    if same_file:
        return True, "transcript matches this audio"
    coverage = _coverage_problem(segments, duration_sec)
    if coverage:
        return False, coverage
    return True, "transcript matches this audio"


def _read_transcript(path: Path) -> dict | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _segment_problem(segments, duration_sec: float | None) -> str | None:
    if not isinstance(segments, list) or not segments:
        return "transcript has no segments"
    previous_start = -math.inf
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            return f"segment {index} is not an object"
        text = segment.get("text")
        start = _finite_number(segment.get("start_sec"))
        end = _finite_number(segment.get("end_sec"))
        if not isinstance(text, str) or start is None or end is None:
            return f"segment {index} is missing text or timestamps"
        if start < -0.05 or end + 0.001 < start:
            return f"segment {index} timestamps are out of order"
        if start + 0.001 < previous_start:
            return "segment timestamps are out of order"
        previous_start = start
        if duration_sec is not None and end > duration_sec + 2:
            return "transcript timestamps run past the audio"
        word_problem = _word_problem(segment.get("words"), start, end, index)
        if word_problem:
            return word_problem
    return None


def _word_problem(words, segment_start: float, segment_end: float, segment_index: int) -> str | None:
    if words is None:
        return None
    if not isinstance(words, list):
        return f"segment {segment_index} word timings are invalid"
    previous = -math.inf
    for word in words:
        if not isinstance(word, dict):
            return f"segment {segment_index} word timings are invalid"
        start = _finite_number(word.get("start_sec"))
        end = _finite_number(word.get("end_sec"))
        if not isinstance(word.get("text"), str) or start is None or end is None:
            return f"segment {segment_index} word timings are invalid"
        if end + 0.001 < start or start + 0.05 < segment_start or end > segment_end + 0.05:
            return f"segment {segment_index} word timings are outside the segment"
        if start + 0.001 < previous:
            return f"segment {segment_index} word timestamps are out of order"
        previous = start
    return None


def _same_audio(stored, audio_path: Path, duration_sec: float | None) -> tuple[bool, str | None]:
    if not isinstance(stored, dict):
        return False, None
    try:
        stat = audio_path.stat()
    except OSError:
        return False, "audio file is missing"
    stored_size = stored.get("size")
    if isinstance(stored_size, int) and not isinstance(stored_size, bool) and stored_size != stat.st_size:
        return False, "audio file changed"
    stored_duration = _finite_number(stored.get("duration_sec"))
    if stored_duration is not None and duration_sec is not None and abs(stored_duration - duration_sec) > 1.5:
        return False, "audio duration changed"
    stored_mtime = stored.get("mtime_ns")
    mtime_matches = isinstance(stored_mtime, int) and not isinstance(stored_mtime, bool) and stored_mtime == stat.st_mtime_ns
    size_matches = stored_size == stat.st_size
    duration_matches = (
        stored_duration is not None
        and duration_sec is not None
        and abs(stored_duration - duration_sec) <= 1.5
    )
    if size_matches and (mtime_matches or duration_matches or duration_sec is None):
        return True, None
    return False, None


def _coverage_problem(segments, duration_sec: float | None) -> str | None:
    if duration_sec is None or duration_sec <= 0 or not segments:
        return None
    first = float(segments[0]["start_sec"])
    last = float(segments[-1]["end_sec"])
    lead = max(45.0, duration_sec * 0.05)
    tail = max(120.0, duration_sec * 0.1)
    if first > lead:
        return f"transcript starts at {first:.1f}s, audio is {duration_sec:.1f}s"
    if last < duration_sec - tail:
        return f"transcript ends at {last:.1f}s, audio is {duration_sec:.1f}s"
    return None


def _finite_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number
