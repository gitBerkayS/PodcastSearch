"""CLI for chunk files from saved transcripts. Does not load Parakeet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from podcastsearch.chunk.passages import (
    DEFAULT_MAX_WORDS,
    DEFAULT_OVERLAP_SEGMENTS,
    build_chunks,
    dumps_jsonl,
)
from podcastsearch.io import ROOT, atomic_write_text


def chunk_paths(chunks_dir: Path, episode_id: str) -> tuple[Path, Path]:
    destination = chunks_dir / f"{episode_id}.jsonl"
    return destination, destination.with_name(destination.name + ".stamp")


def chunks_are_current(
    transcript_path: Path,
    chunks_dir: Path,
    episode_id: str,
    max_units: int,
    overlap_segments: int,
) -> bool:
    """True when the stamp still matches this transcript and these settings."""
    chunks_path, stamp_path = chunk_paths(chunks_dir, episode_id)
    if not chunks_path.is_file() or not stamp_path.is_file():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        stat = transcript_path.stat()
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(stamp, dict):
        return False
    return (
        stamp.get("transcript_size") == stat.st_size
        and stamp.get("transcript_mtime_ns") == stat.st_mtime_ns
        and stamp.get("max_words") == max_units
        and stamp.get("overlap_segments") == overlap_segments
    )


def chunk_transcript_file(
    transcript_path: Path,
    chunks_dir: Path,
    max_units: int,
    overlap_segments: int,
    announce: bool = True,
) -> list[str]:
    """Build one episode's chunks from a saved transcript."""
    with transcript_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise ValueError(f"transcript is missing a segments array: {transcript_path}")
    if "episode_id" not in payload:
        raise ValueError(f"transcript is missing episode_id: {transcript_path}")
    episode_id = str(payload["episode_id"])
    chunks, reports = build_chunks(
        payload["segments"],
        episode_id,
        max_units=max_units,
        overlap_segments=overlap_segments,
    )
    destination, stamp_path = chunk_paths(chunks_dir, episode_id)
    atomic_write_text(destination, dumps_jsonl(chunks))
    stat = transcript_path.stat()
    atomic_write_text(
        stamp_path,
        json.dumps(
            {
                "transcript_size": stat.st_size,
                "transcript_mtime_ns": stat.st_mtime_ns,
                "max_words": max_units,
                "overlap_segments": overlap_segments,
            },
            indent=2,
        )
        + "\n",
    )
    if announce:
        print(
            f"[ok] {episode_id} chunks={len(chunks)} -> {destination}",
            flush=True,
        )
    return reports


def ensure_episode_chunks(
    transcript_path: Path,
    chunks_dir: Path,
    episode_id: str,
    max_units: int = DEFAULT_MAX_WORDS,
    overlap_segments: int = DEFAULT_OVERLAP_SEGMENTS,
) -> str:
    """Write chunks when missing or stale. Returns ``built`` or ``current``."""
    destination, _stamp_path = chunk_paths(chunks_dir, episode_id)
    if chunks_are_current(transcript_path, chunks_dir, episode_id, max_units, overlap_segments):
        print(f"[chunks] {episode_id} current", flush=True)
        return "current"
    reports = chunk_transcript_file(
        transcript_path,
        chunks_dir,
        max_units=max_units,
        overlap_segments=overlap_segments,
        announce=False,
    )
    count = 0
    if destination.is_file():
        count = sum(1 for line in destination.read_text(encoding="utf-8").splitlines() if line.strip())
    print(f"[chunks] {episode_id} chunks={count} -> {destination}", flush=True)
    for report in reports:
        print(report, file=sys.stderr, flush=True)
    return "built"


def iter_transcripts(transcripts_dir: Path, episode_id: str | None) -> list[Path]:
    if episode_id:
        path = transcripts_dir / f"{episode_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"transcript not found: {path}")
        return [path]
    paths = [
        path
        for path in sorted(transcripts_dir.glob("*.json"))
        if path.is_file() and not path.name.startswith(".")
    ]
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turn timestamped transcripts into searchable text chunks."
    )
    parser.add_argument("--episode-id", help="Chunk only this episode_id.")
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=ROOT / "data" / "transcripts",
        help="Directory of <episode_id>.json transcripts.",
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=ROOT / "data" / "chunks",
        help="Directory for <episode_id>.jsonl chunk files.",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=DEFAULT_MAX_WORDS,
        help="Maximum words per chunk (default: 120). Count with the embedding tokenizer once one is selected.",
    )
    parser.add_argument(
        "--overlap-segments",
        type=int,
        default=DEFAULT_OVERLAP_SEGMENTS,
        help="Complete segments repeated at the start of the next chunk (default: 1).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_words < 1:
        print("[error] --max-words must be at least 1", file=sys.stderr)
        return 2
    if args.overlap_segments < 0:
        print("[error] --overlap-segments cannot be negative", file=sys.stderr)
        return 2
    transcripts_dir = args.transcripts_dir
    if not transcripts_dir.is_dir():
        print(f"[error] transcripts directory not found: {transcripts_dir}", file=sys.stderr)
        return 1
    try:
        paths = iter_transcripts(transcripts_dir, args.episode_id)
    except FileNotFoundError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    if not paths:
        print(f"No transcripts in {transcripts_dir}")
        return 0

    failures: list[str] = []
    reports: list[str] = []
    for path in paths:
        episode_label = path.stem
        try:
            reports.extend(
                chunk_transcript_file(
                    path,
                    args.chunks_dir,
                    max_units=args.max_words,
                    overlap_segments=args.overlap_segments,
                )
            )
        except Exception as exc:
            failures.append(episode_label)
            print(f"[error] {episode_label}: {exc}", file=sys.stderr, flush=True)
    for report in reports:
        print(report, file=sys.stderr, flush=True)
    if failures:
        print("Failed episodes: " + ", ".join(failures), file=sys.stderr, flush=True)
        return 1
    if reports:
        print(
            f"Unsplittable segments: {len(reports)}. Chunk files omit those segments.",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0
