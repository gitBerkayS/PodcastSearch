"""ETA from per-device RTF. Live updates ease toward a window EMA instead of jumping."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from podcastsearch.io import atomic_write_text
from podcastsearch.transcribe.constants import DEFAULT_OVERLAP_SEC, DEFAULT_WINDOW_SEC

# cold start until the first finished episode: cpu ~0.11, cuda ~0.06 on an RTX 3070
DEFAULT_PROFILES = {
    "cpu": {"rtf": 0.113, "model_load_sec": 12.0},
    "cuda": {"rtf": 0.062, "model_load_sec": 10.0},
}
EMA_ALPHA = 0.25
HISTORY_ALPHA = 0.30
MIN_CALIBRATION_AUDIO_SEC = 30.0
WARMUP_WINDOWS = 1
STALL_FACTOR = 4.0
DISPLAY_JUMP_FRACTION = 0.12
DISPLAY_JUMP_FLOOR_SEC = 5.0

_WINDOW_LINE = re.compile(
    r"^\[window\] (.+) start=([0-9.]+)s duration=([0-9.]+)s\b"
)
_DONE_LINE = re.compile(r"^\[(?:ok|skip)\] (\S+)")


@dataclass(frozen=True)
class DeviceProfile:
    rtf: float
    model_load_sec: float
    calibrated: bool


class RtfHistory:
    """Per-device RTF memory, persisted across launches."""

    def __init__(self, path: Path):
        self.path = path
        self._devices: dict[str, dict] = {}
        self._load()

    def profile(self, provider: str, device_name: str) -> DeviceProfile:
        entry = self._devices.get(_key(provider, device_name))
        defaults = DEFAULT_PROFILES.get(provider, DEFAULT_PROFILES["cpu"])
        if entry is None:
            return DeviceProfile(defaults["rtf"], defaults["model_load_sec"], False)
        return DeviceProfile(
            float(entry.get("rtf", defaults["rtf"])),
            float(entry.get("model_load_sec", defaults["model_load_sec"])),
            int(entry.get("samples", 0)) > 0,
        )

    def record(self, provider: str, device_name: str, rtf: float | None, model_load_sec: float | None) -> None:
        key = _key(provider, device_name)
        defaults = DEFAULT_PROFILES.get(provider, DEFAULT_PROFILES["cpu"])
        entry = self._devices.get(key, {"rtf": defaults["rtf"], "model_load_sec": defaults["model_load_sec"], "samples": 0, "load_samples": 0})
        if rtf is not None and rtf > 0:
            observed = min(5.0, max(0.002, rtf))
            if int(entry.get("samples", 0)) <= 0:
                entry["rtf"] = observed
            else:
                entry["rtf"] = HISTORY_ALPHA * observed + (1.0 - HISTORY_ALPHA) * float(entry["rtf"])
            entry["samples"] = int(entry.get("samples", 0)) + 1
        if model_load_sec is not None and model_load_sec > 0:
            observed_load = min(180.0, model_load_sec)
            if int(entry.get("load_samples", 0)) <= 0:
                entry["model_load_sec"] = observed_load
            else:
                entry["model_load_sec"] = HISTORY_ALPHA * observed_load + (1.0 - HISTORY_ALPHA) * float(entry["model_load_sec"])
            entry["load_samples"] = int(entry.get("load_samples", 0)) + 1
        self._devices[key] = entry
        self._save()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return
        devices = payload.get("devices") if isinstance(payload, dict) else None
        if isinstance(devices, dict):
            self._devices = {str(key): value for key, value in devices.items() if isinstance(value, dict)}

    def _save(self) -> None:
        atomic_write_text(
            self.path,
            json.dumps({"devices": self._devices}, indent=2) + "\n",
        )


class SessionEta:
    """Live remaining time for one transcription run."""

    def __init__(self, episodes: list[tuple[str, float]], profile: DeviceProfile):
        self.episode_durations = {episode_id: max(0.0, float(seconds)) for episode_id, seconds in episodes}
        self.total_audio_sec = sum(self.episode_durations.values())
        self.episode_count = len(self.episode_durations)
        self.current_episode_id: str | None = None
        self.ema_rtf = profile.rtf
        self.phase = "loading"
        self.covered: dict[str, float] = {}
        self.windows = 0
        self.display_sec: float | None = None
        self.model_load_sec: float | None = None
        self._started = time.monotonic()
        self._last_window_at: float | None = None
        self._anchor = time.monotonic()
        self.active_audio = 0.0
        self.active_wall = 0.0

    def note_model_ready(self, now: float | None = None) -> None:
        moment = time.monotonic() if now is None else now
        if self.model_load_sec is None:
            self.model_load_sec = max(0.0, moment - self._started)

    def observe_window(self, episode_id: str, start_sec: float, duration_sec: float, now: float | None = None) -> None:
        moment = time.monotonic() if now is None else now
        end = max(0.0, start_sec) + max(0.0, duration_sec)
        previous = self.covered.get(episode_id, 0.0)
        self.covered[episode_id] = max(previous, end)
        advance = self.covered[episode_id] - previous
        switched = self.current_episode_id != episode_id
        self.current_episode_id = episode_id
        self.windows += 1
        if self.phase == "loading":
            self.phase = "active"
            self._last_window_at = moment
            self._anchor = moment
            self.display_sec = self._current_target()
            return
        wall = max(0.0, moment - (self._last_window_at or moment))
        self._last_window_at = moment
        self._catch_up_display(moment)
        if switched:
            self.display_sec = self._current_target()
            return
        if advance >= 1.0 and self.windows > WARMUP_WINDOWS:
            expected = max(0.05, advance * self.ema_rtf)
            if wall <= max(8.0, expected * STALL_FACTOR):
                sample = wall / advance
                self.ema_rtf = EMA_ALPHA * sample + (1.0 - EMA_ALPHA) * self.ema_rtf
                self.active_wall += wall
                self.active_audio += advance
            else:
                self.active_audio += advance
                self.active_wall += expected
        elif advance >= 1.0:
            self.active_audio += advance
            self.active_wall += wall
        self._ease_toward(self._current_target())

    def tick(self, now: float | None = None) -> str | None:
        if self.phase != "active" or self.display_sec is None:
            return None
        moment = time.monotonic() if now is None else now
        self._catch_up_display(moment)
        return self.status_text()

    def mark_episode_done(self, episode_id: str) -> None:
        duration = self.episode_durations.get(episode_id)
        if duration is None:
            return
        self.covered[episode_id] = duration

    def audio_done_sec(self) -> float:
        done = 0.0
        for episode_id, duration in self.episode_durations.items():
            done += min(duration, self.covered.get(episode_id, 0.0))
        return done

    def status_text(self) -> str:
        if self.phase != "active" or self.display_sec is None:
            if self.episode_count > 1:
                return f"Loading the speech model… {self.episode_count} episodes queued"
            return "Loading the speech model…"
        return format_live_eta(self.display_sec, self._queue_target(), self.episode_count)

    def _current_target(self) -> float:
        duration = self.episode_durations.get(self.current_episode_id or "")
        if duration is None:
            return self._queue_target()
        left = max(0.0, duration - self.covered.get(self.current_episode_id or "", 0.0))
        return left * self.ema_rtf

    def _queue_target(self) -> float:
        return self.remaining_audio_sec * self.ema_rtf

    def observed_rtf(self) -> float | None:
        if self.active_audio < MIN_CALIBRATION_AUDIO_SEC:
            return None
        return self.active_wall / self.active_audio

    @property
    def remaining_audio_sec(self) -> float:
        return max(0.0, self.total_audio_sec - sum(self.covered.values()))

    def _catch_up_display(self, now: float) -> None:
        elapsed = max(0.0, now - self._anchor)
        self._anchor = now
        if self.display_sec is not None:
            self.display_sec = max(0.0, self.display_sec - elapsed)

    def _ease_toward(self, target: float) -> None:
        if self.display_sec is None:
            self.display_sec = target
            return
        delta = target - self.display_sec
        limit = max(DISPLAY_JUMP_FLOOR_SEC, DISPLAY_JUMP_FRACTION * max(self.display_sec, target, 1.0))
        if delta > limit:
            delta = limit
        elif delta < -limit:
            delta = -limit
        self.display_sec = max(0.0, self.display_sec + delta)


def pre_run_seconds(audio_sec: float, profile: DeviceProfile) -> float:
    """Transcription time plus one model load. The load is outside the RTF."""
    return max(0.0, audio_sec) * profile.rtf + profile.model_load_sec


def format_clock(seconds: float) -> str:
    total = max(1, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, _secs = divmod(rest, 60)
    if hours and minutes:
        return f"{hours} hr {minutes} min"
    if hours:
        return f"{hours} hr"
    if minutes:
        return f"{minutes} min"
    return f"{total} sec"


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} hr {minutes} min"
    if minutes:
        return f"{minutes} min {secs} sec"
    return f"{secs} sec"


def format_pre_estimate(audio_sec: float, profile: DeviceProfile, episode_count: int = 1) -> str:
    if audio_sec <= 0 or episode_count <= 0:
        return ""
    return f"~{format_clock(audio_sec * profile.rtf)}"


def format_live_eta(current_sec: float, queue_sec: float, episode_count: int) -> str:
    del queue_sec, episode_count
    return f"~{format_clock(current_sec)} left"


def parse_done_line(line: str) -> str | None:
    match = _DONE_LINE.match(line.strip())
    if match is None:
        return None
    return match.group(1)


def parse_window_line(line: str) -> tuple[str, float, float] | None:
    match = _WINDOW_LINE.match(line.strip())
    if match is None:
        return None
    return match.group(1), float(match.group(2)), float(match.group(3))


def window_step_sec() -> float:
    return DEFAULT_WINDOW_SEC - DEFAULT_OVERLAP_SEC


def queued_episodes(records: list[dict], transcripts_dir: Path, project_root: Path) -> list[tuple[str, float]]:
    """Episodes whose saved transcript is missing or stale, with durations."""
    from podcastsearch.transcribe.audio import probe_duration_sec
    from podcastsearch.transcribe.metadata import assess_transcript, resolve_audio_path, transcript_path

    queued: list[tuple[str, float]] = []
    for record in records:
        if not isinstance(record, dict) or "episode_id" not in record:
            continue
        try:
            audio = resolve_audio_path(record, project_root, None)
        except (KeyError, TypeError, ValueError):
            continue
        if not audio.is_file():
            continue
        duration = probe_duration_sec(audio)
        if duration is None:
            duration = parse_clock(record.get("duration"))
        if duration is None or duration <= 0:
            continue
        episode_id = str(record["episode_id"])
        try:
            destination = transcript_path(transcripts_dir, episode_id)
            reuse, _reason = assess_transcript(destination, episode_id, audio, duration)
        except (OSError, ValueError):
            reuse = False
        if not reuse:
            queued.append((episode_id, duration))
    return queued


def parse_clock(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if ":" not in text:
        try:
            number = float(text)
        except ValueError:
            return None
        return number if number > 0 else None
    parts = text.split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    seconds = 0.0
    for part in numbers:
        seconds = seconds * 60 + part
    return seconds if seconds > 0 else None


def _key(provider: str, device_name: str) -> str:
    return f"{provider}|{device_name}"
