"""CLI for transcribing downloaded episodes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from podcastsearch.io import ROOT, atomic_write_text, configure_stdio
from podcastsearch.transcribe.constants import DEFAULT_OVERLAP_SEC, DEFAULT_WINDOW_SEC
from podcastsearch.transcribe.audio import probe_duration_sec
from podcastsearch.transcribe.metadata import (
    assess_transcript,
    audio_source,
    load_episodes,
    prepare_audio_root,
    resolve_audio_path,
    transcript_path,
)
from podcastsearch.transcribe.model import default_threads, load_recognizer, transcribe_audio


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe downloaded episodes with NVIDIA Parakeet TDT 0.6B v3 (sherpa-onnx INT8)."
    )
    parser.add_argument("--episode-id", help="Transcribe only this episode_id.")
    parser.add_argument(
        "--meta",
        type=Path,
        default=ROOT / "data" / "episodes_meta.json",
        help="Path to the downloader's episodes_meta.json.",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help="Remap audio to <audio-root>/<podcast_folder>/<filename>.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "models" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        help="Directory with encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, and tokens.txt.",
    )
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=ROOT / "data" / "transcripts",
        help="Output directory for <episode_id>.json transcripts.",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=None,
        help="Audio window length in seconds. Default is 45 on CPU. Omit on CUDA to fit the slice to the GPU.",
    )
    parser.add_argument(
        "--overlap-sec",
        type=float,
        default=DEFAULT_OVERLAP_SEC,
        help="Overlap between windows in seconds (default: 5).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads(),
        help="ONNX Runtime threads for the one shared recognizer.",
    )
    parser.add_argument(
        "--provider",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Where to run the model. cuda requires a CUDA build of sherpa-onnx.",
    )
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=0,
        help="NVIDIA GPU index used when --provider cuda is set.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Rewrite transcripts that already exist.",
    )
    return parser.parse_args(argv)


def _chunk_saved_transcript(transcript_path: Path, chunks_dir: Path, episode_id: str) -> None:
    """Chunk one saved transcript. A chunking failure leaves the transcript in place."""
    from podcastsearch.chunk.cli import ensure_episode_chunks

    try:
        ensure_episode_chunks(transcript_path, chunks_dir, episode_id)
    except Exception as exc:
        print(f"[chunks] {episode_id} failed: {exc}", file=sys.stderr, flush=True)


def transcribe_episode(
    recognizer,
    record: dict,
    project_root: Path,
    audio_root: Path | None,
    transcripts_dir: Path,
    window_sec: float,
    overlap_sec: float,
    regenerate: bool,
) -> str:
    """Transcribe one episode. Returns ``ok``, ``skip``, or raises."""
    episode_id = str(record["episode_id"])
    destination = transcript_path(transcripts_dir, episode_id)
    audio_path = resolve_audio_path(record, project_root, audio_root)
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")
    duration_sec = probe_duration_sec(audio_path)
    if not regenerate:
        reuse, reason = assess_transcript(destination, episode_id, audio_path, duration_sec)
        if reuse:
            print(f"[skip] {episode_id} ({reason})", flush=True)
            outcome = "skip"
        else:
            if destination.is_file():
                print(f"[transcribe] {episode_id} ({reason}) <- {audio_path}", flush=True)
            else:
                print(f"[transcribe] {episode_id} <- {audio_path}", flush=True)
            outcome = "transcribe"
    else:
        print(f"[transcribe] {episode_id} <- {audio_path}", flush=True)
        outcome = "transcribe"
    if outcome == "transcribe":
        payload = transcribe_audio(
            recognizer,
            audio_path,
            episode_id,
            window_sec=window_sec,
            overlap_sec=overlap_sec,
        )
        payload["audio"] = audio_source(audio_path, duration_sec)
        atomic_write_text(
            destination,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )
        print(
            f"[ok] {episode_id} segments={len(payload['segments'])} -> {destination}",
            flush=True,
        )
        outcome = "ok"
    _chunk_saved_transcript(destination, project_root / "data" / "chunks", episode_id)
    return outcome


def _first_audio(episodes: list[dict], audio_root: Path | None) -> Path | None:
    for record in episodes:
        try:
            audio_path = resolve_audio_path(record, ROOT, audio_root)
        except (KeyError, TypeError, ValueError):
            continue
        if audio_path.is_file():
            return audio_path
    return None


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    args = parse_args(argv)
    if args.provider == "cpu" and args.window_sec is None:
        args.window_sec = DEFAULT_WINDOW_SEC
    if args.window_sec is not None and args.window_sec <= 0:
        print("[error] Require window-sec > 0", file=sys.stderr)
        return 2
    if args.overlap_sec < 0 or (args.window_sec is not None and args.overlap_sec >= args.window_sec):
        print("[error] Require window-sec > overlap-sec >= 0", file=sys.stderr)
        return 2
    if args.threads < 1:
        print("[error] --threads must be at least 1", file=sys.stderr)
        return 2
    if args.cuda_device < 0:
        print("[error] --cuda-device must be 0 or greater", file=sys.stderr)
        return 2
    try:
        episodes = load_episodes(args.meta)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    if args.episode_id:
        episodes = [record for record in episodes if str(record["episode_id"]) == args.episode_id]
        if not episodes:
            print(f"[error] episode_id not found: {args.episode_id}", file=sys.stderr)
            return 1
    if not episodes:
        print(f"No episodes in {args.meta}")
        return 0

    gpu_name = ""
    gpu_memory = 0

    def load_model():
        return load_recognizer(
            args.model_dir,
            args.threads,
            provider=args.provider,
            device_index=args.cuda_device,
        )

    try:
        if args.provider == "cuda" and args.window_sec is None:
            from podcastsearch.transcribe.devices import gpu_identity
            from podcastsearch.transcribe.windows import cuda_overlap_sec, probe_cuda_window

            gpu_name, gpu_memory = gpu_identity(args.cuda_device)
            args.overlap_sec = min(args.overlap_sec, cuda_overlap_sec())
            sample_audio = _first_audio(episodes, prepare_audio_root(args.audio_root))
            args.window_sec, recognizer = probe_cuda_window(
                load_model,
                gpu_name,
                gpu_memory,
                sample_audio,
            )
        else:
            recognizer = load_model()
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    where = args.provider if args.provider == "cpu" else f"cuda:{args.cuda_device}"
    print(f"Recognizer loaded from {args.model_dir} on {where}", flush=True)

    audio_root = prepare_audio_root(args.audio_root)
    failures: list[str] = []
    for record in episodes:
        episode_id = str(record["episode_id"])
        try:
            transcribe_episode(
                recognizer,
                record,
                ROOT,
                audio_root,
                args.transcripts_dir,
                args.window_sec,
                args.overlap_sec,
                args.regenerate,
            )
        except RuntimeError as exc:
            from podcastsearch.transcribe.windows import is_oom, save_cached_window, shrink_window

            if args.provider != "cuda" or not is_oom(exc) or args.window_sec <= 45:
                failures.append(episode_id)
                print(f"[error] {episode_id}: {exc}", file=sys.stderr, flush=True)
                continue
            smaller = shrink_window(args.window_sec)
            print(
                f"[slice] {args.window_sec:.0f}s ran out of GPU memory. Using {smaller:.0f}s.",
                flush=True,
            )
            args.window_sec = smaller
            if gpu_name:
                save_cached_window(gpu_name, gpu_memory, smaller)
            try:
                recognizer = load_model()
                transcribe_episode(
                    recognizer,
                    record,
                    ROOT,
                    audio_root,
                    args.transcripts_dir,
                    args.window_sec,
                    args.overlap_sec,
                    args.regenerate,
                )
            except Exception as retry_exc:
                failures.append(episode_id)
                print(f"[error] {episode_id}: {retry_exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            failures.append(episode_id)
            print(f"[error] {episode_id}: {exc}", file=sys.stderr, flush=True)
            if not isinstance(exc, (FileNotFoundError, RuntimeError, ValueError, OSError)):
                import traceback

                traceback.print_exc()
    if failures:
        print("Failed episodes: " + ", ".join(failures), file=sys.stderr, flush=True)
        return 1
    return 0
