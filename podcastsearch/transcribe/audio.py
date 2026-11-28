"""Decode podcast audio to mono 16 kHz windows with FFmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

from podcastsearch.transcribe.constants import SAMPLE_RATE


def _read_f32le(stream, sample_count: int) -> np.ndarray:
    needed = sample_count * 4
    chunks: list[bytes] = []
    got = 0
    while got < needed:
        block = stream.read(min(1024 * 1024, needed - got))
        if not block:
            break
        chunks.append(block)
        got += len(block)
    if got == 0:
        return np.empty(0, dtype=np.float32)
    raw = b"".join(chunks)
    usable = len(raw) - (len(raw) % 4)
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(raw[:usable], dtype="<f4").copy()


def iter_pcm_windows(audio_path: Path, window_sec: float, overlap_sec: float):
    """Yield ``(start_sample, samples)``. Include a short tail; skip overlap with no new audio."""
    if window_sec <= 0:
        raise ValueError("window_sec must be positive")
    if overlap_sec < 0 or overlap_sec >= window_sec:
        raise ValueError("overlap_sec must be >= 0 and shorter than window_sec")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg was not found on PATH. Install it, then open a new terminal."
        )
    window_samples = int(round(window_sec * SAMPLE_RATE))
    overlap_samples = int(round(overlap_sec * SAMPLE_RATE))
    step_samples = window_samples - overlap_samples
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        os.fspath(audio_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
    )
    if process.stdout is None or process.stderr is None:
        raise RuntimeError("failed to open an FFmpeg pipe")
    stderr_parts: list[bytes] = []

    def _drain() -> None:
        stderr_parts.append(process.stderr.read())

    drainer = threading.Thread(target=_drain, daemon=True)
    drainer.start()
    completed = False
    try:
        buffer = np.empty(0, dtype=np.float32)
        start_sample = 0
        while True:
            needed = window_samples - int(buffer.size)
            fresh = _read_f32le(process.stdout, needed) if needed > 0 else np.empty(0, dtype=np.float32)
            if fresh.size == 0:
                break
            buffer = np.concatenate([buffer, fresh])
            if buffer.size < window_samples:
                yield start_sample, buffer.copy()
                break
            yield start_sample, buffer[:window_samples].copy()
            buffer = np.ascontiguousarray(buffer[step_samples:])
            start_sample += step_samples
        completed = True
    finally:
        if process.stdout is not None and not process.stdout.closed:
            process.stdout.close()
        if not completed and process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        drainer.join(timeout=30)
    if completed and process.returncode != 0:
        message = b"".join(stderr_parts).decode("utf-8", errors="replace").strip()
        if len(message) > 2000:
            message = message[-2000:]
        detail = message or f"ffmpeg exited with status {process.returncode}"
        raise RuntimeError(detail)


def probe_duration_sec(audio_path: Path) -> float | None:
    """Container duration in seconds, or None when it cannot be read."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            sibling = Path(ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
            if sibling.is_file():
                ffprobe = str(sibling)
    if not ffprobe or not audio_path.is_file():
        return None
    try:
        completed = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                os.fspath(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    try:
        duration = float(completed.stdout.strip())
    except ValueError:
        return None
    if duration < 0:
        return None
    return duration
