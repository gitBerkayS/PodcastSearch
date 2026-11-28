"""Pick the fastest CUDA slice for this GPU. Persist each winner before the next try."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from podcastsearch.io import ROOT, atomic_write_text
from podcastsearch.transcribe.constants import (
    CUDA_OVERLAP_SEC,
    CUDA_WINDOW_CAP_SEC,
    CUDA_WINDOW_FLOOR_SEC,
    CUDA_WINDOW_SEC,
    SAMPLE_RATE,
)

CACHE_PATH = ROOT / "data" / "gpu_windows.json"
CACHE_VERSION = 2
# reject a longer slice more than 8% slower; past that the GPU is thrashing
SLOWER_LIMIT = 1.08


def cache_key(name: str, memory_mb: int) -> str:
    return f"{name}|{int(memory_mb)}"


def candidate_windows(memory_mb: int) -> list[float]:
    """60s steps from 120s. Cap is 300*sqrt(mem/8192), 180s if memory is unknown; 8GB stops at 5min after an RTX 3070 OOM."""
    if memory_mb <= 0:
        cap = 180.0
    else:
        cap = 300.0 * math.sqrt(memory_mb / 8192.0)
    cap = min(CUDA_WINDOW_CAP_SEC, max(CUDA_WINDOW_SEC, cap))
    last = int(cap // 60) * 60
    return [float(seconds) for seconds in range(int(CUDA_WINDOW_SEC), last + 1, 60)]


def load_cached_window(name: str, memory_mb: int) -> float | None:
    entry = _load().get(cache_key(name, memory_mb))
    if not isinstance(entry, dict) or entry.get("version") != CACHE_VERSION:
        return None
    try:
        window = float(entry["window_sec"])
    except (KeyError, TypeError, ValueError):
        return None
    if window < CUDA_WINDOW_FLOOR_SEC or window > CUDA_WINDOW_CAP_SEC:
        return None
    return window


def save_cached_window(name: str, memory_mb: int, window_sec: float) -> None:
    payload = _load()
    payload[cache_key(name, memory_mb)] = {"window_sec": float(window_sec), "version": CACHE_VERSION}
    atomic_write_text(CACHE_PATH, json.dumps(payload, indent=2) + "\n")


def is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "allocat" in text or "out of memory" in text


def probe_cuda_window(factory, name: str, memory_mb: int, audio_path: Path | None = None):
    """Return ``(window_sec, recognizer)`` for the rest of the run, reusing a cached length."""
    cached = load_cached_window(name, memory_mb)
    recognizer = factory()
    if cached is not None:
        print(f"[slice] using {cached:.0f}s on {name}", flush=True)
        return cached, recognizer

    print(f"[slice] measuring {name}", flush=True)
    best: float | None = None
    best_rtf: float | None = None
    for seconds in candidate_windows(memory_mb):
        try:
            samples = _speech_samples(audio_path, seconds)
            if samples.size < int(seconds * SAMPLE_RATE * 0.9):
                break
            rtf = _steady_rtf(recognizer, samples, best_rtf)
        except RuntimeError as exc:
            if not is_oom(exc):
                raise
            print(f"[slice] {seconds:.0f}s is too large for {name}", flush=True)
            recognizer = factory()
            break
        if rtf is None:
            print(f"[slice] {seconds:.0f}s is slower on {name}", flush=True)
            break
        best = seconds
        best_rtf = rtf
        save_cached_window(name, memory_mb, best)
        print(f"[slice] {seconds:.0f}s fits {name}", flush=True)

    if best is not None:
        print(f"[slice] using {best:.0f}s on {name}", flush=True)
        return best, recognizer

    for seconds in (90.0, 60.0, CUDA_WINDOW_FLOOR_SEC):
        try:
            samples = _speech_samples(audio_path, seconds)
            _steady_rtf(recognizer, samples, None)
        except RuntimeError as exc:
            if not is_oom(exc):
                raise
            recognizer = factory()
            continue
        save_cached_window(name, memory_mb, seconds)
        print(f"[slice] using {seconds:.0f}s on {name}", flush=True)
        return seconds, recognizer
    raise RuntimeError(f"{name} ran out of memory on a {CUDA_WINDOW_FLOOR_SEC:.0f}s slice")


def shrink_window(window_sec: float) -> float:
    return max(CUDA_WINDOW_FLOOR_SEC, window_sec - 60.0)


def cuda_overlap_sec() -> float:
    return CUDA_OVERLAP_SEC


def _steady_rtf(recognizer, samples: np.ndarray, best_rtf: float | None) -> float | None:
    """Second-pass RTF, or None when this length is slower than the best so far."""
    audio_sec = max(samples.size / SAMPLE_RATE, 0.001)
    first = _timed_decode(recognizer, samples)
    if best_rtf is not None and first / audio_sec > best_rtf * 1.5:
        return None
    second = _timed_decode(recognizer, samples)
    rtf = second / audio_sec
    if best_rtf is not None and rtf > best_rtf * SLOWER_LIMIT:
        return None
    return rtf


def _timed_decode(recognizer, samples: np.ndarray) -> float:
    started = time.perf_counter()
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(samples, dtype=np.float32))
    recognizer.decode_stream(stream)
    return time.perf_counter() - started


def _speech_samples(audio_path: Path | None, seconds: float) -> np.ndarray:
    if audio_path is not None and audio_path.is_file():
        from podcastsearch.transcribe.audio import iter_pcm_windows

        for _start, samples in iter_pcm_windows(audio_path, seconds, 0):
            needed = int(seconds * SAMPLE_RATE)
            if samples.size > needed:
                return np.ascontiguousarray(samples[:needed])
            if samples.size > 0:
                return np.ascontiguousarray(samples)
    count = int(seconds * SAMPLE_RATE)
    return np.random.default_rng(0).standard_normal(count).astype(np.float32) * 0.02


def _load() -> dict:
    try:
        payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): value for key, value in payload.items() if isinstance(value, dict)}
