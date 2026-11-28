"""Load Parakeet once and turn audio windows into an episode transcript."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from podcastsearch.transcribe.audio import iter_pcm_windows
from podcastsearch.transcribe.constants import MODEL_FILES, MODEL_URL, SAMPLE_RATE
from podcastsearch.transcribe.devices import sherpa_cuda_library_names
from podcastsearch.transcribe.runtimes import prepare_cuda_runtime
from podcastsearch.transcribe.text import (
    commit_bounds,
    group_words,
    reconcile_overlap,
    tokens_to_words,
)


def decode_window(recognizer, samples: np.ndarray, start_sample: int, is_first: bool, is_last: bool, overlap_samples: int) -> list[dict]:
    if samples.size == 0:
        return []
    waveform = np.ascontiguousarray(samples, dtype=np.float32)
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, waveform)
    recognizer.decode_stream(stream)
    result = stream.result
    tokens = list(result.tokens)
    timestamps = list(result.timestamps)
    durations = list(result.durations) if result.durations is not None else []
    words = tokens_to_words(tokens, timestamps, durations)
    offset = start_sample / SAMPLE_RATE
    for word in words:
        word["start_sec"] = float(word["start_sec"]) + offset
        word["end_sec"] = float(word["end_sec"]) + offset
    keep_from, keep_until = commit_bounds(
        start_sample,
        int(samples.size),
        is_first,
        is_last,
        overlap_samples,
    )
    return [
        word
        for word in words
        if keep_from <= float(word["start_sec"]) < keep_until
    ]


def transcribe_audio(
    recognizer,
    audio_path: Path,
    episode_id: str,
    window_sec: float,
    overlap_sec: float,
) -> dict:
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")
    overlap_samples = int(round(overlap_sec * SAMPLE_RATE))
    committed: list[dict] = []
    pending: tuple[int, np.ndarray] | None = None
    window_index = 0

    def consume(start_sample: int, samples: np.ndarray, is_last: bool) -> None:
        nonlocal window_index
        window_index += 1
        is_first = window_index == 1
        words = decode_window(
            recognizer,
            samples,
            start_sample,
            is_first=is_first,
            is_last=is_last,
            overlap_samples=overlap_samples,
        )
        words = reconcile_overlap(committed, words, overlap_sec)
        committed.extend(words)
        start_sec = start_sample / SAMPLE_RATE
        print(
            f"[window] {episode_id} start={start_sec:.2f}s "
            f"duration={samples.size / SAMPLE_RATE:.2f}s kept_words={len(words)}",
            flush=True,
        )

    for start_sample, samples in iter_pcm_windows(audio_path, window_sec, overlap_sec):
        if pending is not None:
            consume(pending[0], pending[1], is_last=False)
        pending = (start_sample, samples)
    if pending is not None:
        consume(pending[0], pending[1], is_last=True)
    return {"episode_id": episode_id, "segments": group_words(committed)}


def load_recognizer(
    model_dir: Path,
    num_threads: int,
    provider: str = "cpu",
    device_index: int = 0,
):
    """Load ``nemo_transducer`` once. Plain ``transducer`` uses a different joiner. CUDA masks the process to one GPU before the session is created."""
    if provider not in {"cpu", "cuda"}:
        raise ValueError(f"provider must be cpu or cuda, got {provider!r}")
    if device_index < 0:
        raise ValueError("device_index must be 0 or greater")
    if provider == "cuda":
        if not sherpa_cuda_library_names():
            raise RuntimeError(
                "CUDA was selected, but this sherpa-onnx install has no CUDA provider. "
                "Use the CPU, or install a CUDA build of sherpa-onnx."
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_index)
        prepare_cuda_runtime()
    import sherpa_onnx

    missing = [
        name
        for name in MODEL_FILES
        if not (model_dir / name).is_file() or (model_dir / name).stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(
            "Missing Parakeet INT8 files in "
            f"{model_dir}: {', '.join(missing)}. Download {MODEL_URL} "
            "and extract that release so the encoder, decoder, joiner, and tokens.txt "
            "come from the same package."
        )
    encoder = str((model_dir / "encoder.int8.onnx").resolve())
    decoder = str((model_dir / "decoder.int8.onnx").resolve())
    joiner = str((model_dir / "joiner.int8.onnx").resolve())
    tokens = str((model_dir / "tokens.txt").resolve())
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=encoder,
        decoder=decoder,
        joiner=joiner,
        tokens=tokens,
        num_threads=num_threads,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        provider=provider,
        model_type="nemo_transducer",
    )


def default_threads() -> int:
    count = os.cpu_count() or 2
    return max(1, min(4, count))
