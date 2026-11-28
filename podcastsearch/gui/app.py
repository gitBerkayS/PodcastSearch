"""Desktop window for downloading and transcribing episodes."""
from __future__ import annotations

import contextlib
import json
import queue
import re
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

from podcastsearch.download import engine
from podcastsearch.io import ROOT


APP_DIR = ROOT
DATA_DIR = APP_DIR / "data"
FEEDS_FILE = DATA_DIR / "feeds.json"
SETTINGS_FILE = DATA_DIR / "settings.json"
META_FILE = DATA_DIR / "episodes_meta.json"
USER_AGENT = "Mozilla/5.0 (PodcastSearch/1.0)"


def load_json(path: Path, default):
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    temporary.replace(path)


def clean_url(value: str) -> str:
    value = value.strip()
    if value.lower().startswith("feed://"):
        return "https://" + value[7:]
    return value


def feed_title(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=10, context=engine.SSL_CONTEXT) as response:
        root = ET.fromstring(response.read(2_000_000))
    channel = root.find("channel")
    if channel is None:
        raise ValueError("This does not appear to be an RSS feed.")
    return (channel.findtext("title") or "Untitled podcast").strip()


class QueueWriter:
    def __init__(self, events):
        self.events = events
        self.partial = ""

    def write(self, text):
        self.partial += text
        while "\n" in self.partial:
            line, self.partial = self.partial.split("\n", 1)
            if line.strip():
                self.events.put(("log", line.rstrip("\r")))
        return len(text)

    def flush(self):
        pass

    def close(self):
        if self.partial.strip():
            self.events.put(("log", self.partial.rstrip("\r")))
        self.partial = ""


class PodcastGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Podcast Downloader")
        self.geometry("920x680")
        self.minsize(760, 520)
        self.events = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker = None
        self.feeds = self.load_feeds()
        self.settings = self.load_settings()
        self.devices = []
        self.build_ui()
        self.refresh_feed_list()
        threading.Thread(target=self.detect_devices_worker, daemon=True).start()
        self.after(100, self.process_events)

    def load_feeds(self):
        feeds = load_json(FEEDS_FILE, None)
        if not isinstance(feeds, list):
            feeds = [{"title": "Untitled podcast", "url": url} for url in engine.RSS_FEEDS]
            save_json(FEEDS_FILE, feeds)
        return feeds

    def load_settings(self):
        settings = load_json(SETTINGS_FILE, {})
        return {
            "audio_root": settings.get("audio_root", str(APP_DIR / "audio")),
            "limit_per_feed": max(1, min(50, int(settings.get("limit_per_feed", 2)))),
            "skip_existing": bool(settings.get("skip_existing", True)),
            "transcribe_after_download": bool(settings.get("transcribe_after_download", True)),
            "device_id": str(settings.get("device_id") or ""),
        }

    def build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        top = ttk.Frame(self, padding=10)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)
        self.url_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.url_var).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.add_button = ttk.Button(top, text="Add feed", command=self.add_feed)
        self.add_button.grid(row=0, column=1)

        main = ttk.Frame(self, padding=(10, 0, 10, 10))
        main.grid(row=1, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)

        feed_frame = ttk.LabelFrame(main, text="Podcast feeds", padding=6)
        feed_frame.grid(row=0, column=0, sticky="nsew")
        feed_frame.columnconfigure(0, weight=1)
        feed_frame.rowconfigure(0, weight=1)
        self.feed_list = tk.Listbox(feed_frame, height=8, exportselection=False, selectmode=tk.EXTENDED)
        self.feed_list.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(feed_frame, orient="vertical", command=self.feed_list.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.feed_list.configure(yscrollcommand=scroll.set)
        ttk.Button(feed_frame, text="Remove selected", command=self.remove_feed).grid(row=1, column=0, sticky="w", pady=(6, 0))

        options = ttk.LabelFrame(main, text="Download options", padding=6)
        options.grid(row=1, column=0, sticky="ew", pady=10)
        options.columnconfigure(1, weight=1)
        ttk.Label(options, text="Audio folder:").grid(row=0, column=0, sticky="w")
        self.audio_var = tk.StringVar(value=self.settings["audio_root"])
        ttk.Entry(options, textvariable=self.audio_var).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(options, text="Browse", command=self.choose_folder).grid(row=0, column=2)
        ttk.Label(options, text="Episodes per feed:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.limit_var = tk.IntVar(value=self.settings["limit_per_feed"])
        ttk.Spinbox(options, from_=1, to=50, width=6, textvariable=self.limit_var).grid(row=1, column=1, sticky="w", padx=6, pady=(6, 0))
        self.skip_var = tk.BooleanVar(value=self.settings["skip_existing"])
        self.transcribe_var = tk.BooleanVar(value=self.settings["transcribe_after_download"])
        checks = ttk.Frame(options)
        checks.grid(row=1, column=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(checks, text="Skip downloaded episodes", variable=self.skip_var).pack(side=tk.LEFT)
        ttk.Checkbutton(
            checks,
            text="Transcribe",
            variable=self.transcribe_var,
            command=self.refresh_action_labels,
        ).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Label(options, text="Transcription device:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.device_var = tk.StringVar(value="Detecting devices…")
        self.device_combo = ttk.Combobox(options, textvariable=self.device_var, state="disabled")
        self.device_combo.grid(row=2, column=1, columnspan=2, sticky="ew", padx=6, pady=(6, 0))
        self.device_combo.bind("<<ComboboxSelected>>", self.on_device_selected)
        self.estimate_label = ttk.Label(options, text="", wraplength=760)
        self.estimate_label.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.feed_list.bind("<<ListboxSelect>>", lambda _event: self.schedule_estimate())

        log_frame = ttk.LabelFrame(main, text="Activity", padding=6)
        log_frame.grid(row=2, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log = tk.Text(log_frame, height=8, state="disabled", wrap="word")
        self.log.grid(row=0, column=0, sticky="nsew")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=log_scroll.set)

        bottom = ttk.Frame(self, padding=(10, 0, 10, 10))
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        style = ttk.Style(self)
        style.configure("Podcast.Horizontal.TProgressbar", thickness=18)
        self.progress = ttk.Progressbar(
            bottom,
            mode="determinate",
            maximum=100,
            style="Podcast.Horizontal.TProgressbar",
        )
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 8), ipady=2)
        self.progress_label = ttk.Label(bottom, text="", width=5, anchor="e")
        self.progress_label.grid(row=0, column=1, padx=(0, 8))
        self.start_button = ttk.Button(bottom, text="Download selected", command=self.start_download)
        self.start_button.grid(row=0, column=2, padx=(0, 6))
        self.all_button = ttk.Button(bottom, text="Download all", command=self.start_download_all)
        self.all_button.grid(row=0, column=3, padx=(0, 6))
        self.cancel_button = ttk.Button(bottom, text="Cancel", command=self.cancel_download, state="disabled")
        self.cancel_button.grid(row=0, column=4)
        self.status = ttk.Label(bottom, text="Ready")
        self.status.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))
        from podcastsearch.transcribe.eta import RtfHistory

        self.rtf_history = RtfHistory(DATA_DIR / "rtf_history.json")
        self.eta_session = None
        self._audio_seconds = None
        self._audio_count = 0
        self._estimate_token = 0
        self._awaiting_slice = False
        self._estimate_job = None
        self.refresh_action_labels()
        self.after(500, self._tick_eta)

    def refresh_feed_list(self):
        self.feed_list.delete(0, tk.END)
        for feed in self.feeds:
            self.feed_list.insert(tk.END, f"{feed.get('title', 'Untitled podcast')}  —  {feed.get('url', '')}")

    def add_feed(self):
        url = clean_url(self.url_var.get())
        if not re.match(r"^https?://[^\s]+$", url, re.I):
            messagebox.showerror("Invalid feed", "Enter an http:// or https:// RSS feed URL.")
            return
        if any(feed.get("url", "").rstrip("/").lower() == url.rstrip("/").lower() for feed in self.feeds):
            messagebox.showinfo("Already added", "That feed is already in the list.")
            return
        self.add_button.configure(state="disabled")
        self.status.configure(text="Checking feed…")
        threading.Thread(target=self.preview_feed, args=(url,), daemon=True).start()

    def preview_feed(self, url):
        try:
            title = feed_title(url)
            self.events.put(("feed_checked", url, title, None))
        except Exception as exc:
            self.events.put(("feed_checked", url, None, str(exc)))

    def remove_feed(self):
        selection = self.feed_list.curselection()
        if selection and not self.worker:
            for index in reversed(selection):
                del self.feeds[index]
            save_json(FEEDS_FILE, self.feeds)
            self.refresh_feed_list()

    def refresh_action_labels(self):
        if self.transcribe_var.get():
            self.start_button.configure(text="Download and transcribe")
            self.all_button.configure(text="All feeds and transcribe")
        else:
            self.start_button.configure(text="Download selected")
            self.all_button.configure(text="Download all")
        self.schedule_estimate()

    def detect_devices_worker(self):
        try:
            from podcastsearch.transcribe.devices import detect_devices

            devices = detect_devices()
            self.events.put(("devices", devices, None))
        except Exception as exc:
            self.events.put(("devices", [], str(exc)))

    def selected_device(self):
        label = self.device_var.get()
        for device in self.devices:
            if device.selector_label() == label:
                return device
        return None

    def apply_devices(self, devices):
        self.devices = list(devices)
        if not self.devices:
            self.device_combo.configure(state="disabled")
            self.device_var.set("No devices detected")
            return
        labels = [device.selector_label() for device in self.devices]
        self.device_combo.configure(values=labels, state="readonly")
        saved = next(
            (device for device in self.devices if device.id == self.settings.get("device_id") and device.usable),
            None,
        )
        chosen = saved or next(device for device in self.devices if device.recommended)
        self.device_var.set(chosen.selector_label())
        self.schedule_estimate()

    def on_device_selected(self, _event=None):
        if self.eta_session is None:
            self._show_pre_estimate()

    def schedule_estimate(self):
        if self.worker or self.eta_session is not None:
            return
        if self._estimate_job is not None:
            self.after_cancel(self._estimate_job)
        self._show_pre_estimate()
        self._estimate_job = self.after(250, self._start_estimate_scan)

    def _start_estimate_scan(self):
        self._estimate_job = None
        if self.worker or self.eta_session is not None:
            return
        if not self.transcribe_var.get():
            self.estimate_label.configure(text="")
            return
        selected = self.feed_list.curselection()
        feeds = [self.feeds[index] for index in selected] if selected else list(self.feeds)
        self._estimate_token += 1
        token = self._estimate_token
        threading.Thread(target=self._estimate_scan, args=(feeds, token), daemon=True).start()

    def _estimate_scan(self, feeds, token):
        from podcastsearch.io import ROOT
        from podcastsearch.transcribe.eta import queued_episodes

        records = []
        meta = load_json(META_FILE, [])
        if isinstance(meta, list):
            suffixes = set()
            for feed in feeds:
                url = feed.get("url") or ""
                if url:
                    suffixes.add("_" + engine.hashlib.md5(url.encode("utf-8")).hexdigest()[:6])
            records = [
                record
                for record in meta
                if isinstance(record, dict)
                and any(str(record.get("podcast_folder") or "").endswith(suffix) for suffix in suffixes)
            ]
        try:
            queued = queued_episodes(records, ROOT / "data" / "transcripts", ROOT)
        except Exception:
            queued = []
        self.events.put(("estimate_audio", len(queued), sum(seconds for _episode_id, seconds in queued), token))

    def _show_pre_estimate(self):
        if self.eta_session is not None:
            return
        if not self.transcribe_var.get():
            self.estimate_label.configure(text="")
            return
        device = self.selected_device()
        if device is None or self._audio_seconds is None:
            if device is not None and self.feeds:
                self.estimate_label.configure(text="")
            else:
                self.estimate_label.configure(text="")
            return
        from podcastsearch.transcribe.eta import format_pre_estimate

        profile = self.rtf_history.profile(device.provider, device.name)
        self.estimate_label.configure(text=format_pre_estimate(self._audio_seconds, profile, self._audio_count))

    def _tick_eta(self):
        session = self.eta_session
        if session is not None and session.phase == "active":
            remaining = session.tick()
            if remaining is not None:
                self.estimate_label.configure(text=remaining)
        self.after(500, self._tick_eta)

    def _busy_progress(self):
        self.progress_label.configure(text="")
        self.progress.configure(mode="indeterminate", maximum=100, value=0)
        self.progress.start(12)

    def _set_progress(self, done: float, total: float):
        total = max(float(total), 1.0)
        done = min(max(float(done), 0.0), total)
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=total, value=done)
        self.progress_label.configure(text=f"{int(round(100 * done / total))}%")

    def _idle_progress(self):
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=100, value=0)
        self.progress_label.configure(text="")

    def _show_audio_progress(self):
        session = self.eta_session
        if session is None or session.total_audio_sec <= 0:
            return
        done = session.audio_done_sec()
        self._set_progress(done, session.total_audio_sec)
        percent = int(round(100 * done / session.total_audio_sec))
        self.status.configure(text=f"Transcribing · {percent}%")

    def _begin_eta(self, episodes, provider, device_name):
        from podcastsearch.transcribe.eta import SessionEta

        if not episodes:
            self.eta_session = None
            self._awaiting_slice = False
            self.estimate_label.configure(text="No untranscribed audio is waiting.")
            self._idle_progress()
            return
        profile = self.rtf_history.profile(provider, device_name)
        self.eta_session = SessionEta(episodes, profile)
        self._eta_provider = provider
        self._eta_device_name = device_name
        self.estimate_label.configure(text=self.eta_session.status_text())
        cached = None
        if provider == "cuda":
            from podcastsearch.transcribe.windows import load_cached_window

            device = next((item for item in self.devices if item.name == device_name and item.provider == "cuda"), None)
            memory_mb = device.memory_mb if device is not None else 0
            cached = load_cached_window(device_name, memory_mb)
        self._awaiting_slice = provider == "cuda" and cached is None
        if self._awaiting_slice:
            self._busy_progress()
            self.status.configure(text="Measuring this GPU…")
        else:
            self._show_audio_progress()

    def _note_eta_log(self, line):
        if line.startswith("[slice] measuring"):
            self._awaiting_slice = True
            self._busy_progress()
            self.status.configure(text="Measuring this GPU…")
        elif line.startswith("[slice] using"):
            self._awaiting_slice = False
            self._show_audio_progress()
        elif line.startswith("[slice]") and "too large" in line:
            self.status.configure(text="That slice is too large. Trying a shorter one…")
        session = self.eta_session
        if session is None:
            return
        from podcastsearch.transcribe.eta import parse_done_line, parse_window_line

        if line.startswith("Recognizer loaded"):
            session.note_model_ready()
            if session.phase == "loading":
                self.estimate_label.configure(text=session.status_text())
            return
        done_id = parse_done_line(line)
        if done_id is not None:
            session.mark_episode_done(done_id)
            if not self._awaiting_slice:
                self._show_audio_progress()
            return
        parsed = parse_window_line(line)
        if parsed is None:
            return
        episode_id, start_sec, duration_sec = parsed
        session.observe_window(episode_id, start_sec, duration_sec)
        if session.phase == "active" and session.display_sec is not None:
            self.estimate_label.configure(text=session.status_text())
        if not self._awaiting_slice:
            self._show_audio_progress()

    def _finish_eta(self):
        session = self.eta_session
        if session is None:
            return
        provider = getattr(self, "_eta_provider", "cpu")
        name = getattr(self, "_eta_device_name", "")
        self.rtf_history.record(provider, name, session.observed_rtf(), session.model_load_sec)
        self.eta_session = None
        self._audio_seconds = None
        self._audio_count = 0
        self.schedule_estimate()

    def choose_folder(self):
        folder = filedialog.askdirectory(initialdir=self.audio_var.get())
        if folder:
            self.audio_var.set(folder)

    def start_download(self):
        selected = self.feed_list.curselection()
        if not selected:
            messagebox.showinfo("No podcast selected", "Select one or more podcasts first.")
            return
        self.begin_download([self.feeds[index] for index in selected])

    def start_download_all(self):
        if not self.feeds:
            messagebox.showinfo("No feeds", "Add at least one podcast feed first.")
            return
        self.begin_download(list(self.feeds))

    def begin_download(self, feeds):
        try:
            limit = max(1, min(50, int(self.limit_var.get())))
        except (TypeError, ValueError):
            messagebox.showerror("Invalid setting", "Episodes per feed must be between 1 and 50.")
            return
        if not self.devices:
            try:
                from podcastsearch.transcribe.devices import detect_devices

                self.apply_devices(detect_devices())
            except Exception as exc:
                messagebox.showerror("Could not detect devices", str(exc))
                return
        device = self.selected_device()
        transcribe = bool(self.transcribe_var.get())
        if transcribe and (device is None or not device.usable):
            messagebox.showerror(
                "Device unavailable",
                device.note if device is not None else "Choose a transcription device.",
            )
            return
        self.settings = {
            "audio_root": self.audio_var.get().strip() or str(APP_DIR / "audio"),
            "limit_per_feed": limit,
            "skip_existing": self.skip_var.get(),
            "transcribe_after_download": transcribe,
            "device_id": device.id if device is not None else "",
        }
        save_json(SETTINGS_FILE, self.settings)
        self.cancel_event.clear()
        self.worker = True
        self.start_button.configure(state="disabled")
        self.all_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.add_button.configure(state="disabled")
        self._busy_progress()
        self.status.configure(text="Downloading, then transcribing…" if transcribe else "Downloading…")
        threading.Thread(target=self.download_worker, args=(feeds, device, transcribe), daemon=True).start()

    def download_worker(self, feeds, device, transcribe):
        writer = QueueWriter(self.events)
        summary = {"downloaded": 0, "skipped": 0, "errors": 0, "transcribed": 0, "transcript_errors": 0, "transcribe": transcribe}
        handled: list[str] = []
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                for index, feed in enumerate(feeds, 1):
                    if self.cancel_event.is_set():
                        break
                    self.events.put(("feed_start", index, len(feeds), feed.get("title", "Untitled podcast")))
                    before = len(load_json(META_FILE, []) or [])
                    try:
                        engine.download_podcast_episodes(
                            [feed["url"]],
                            audio_root=self.settings["audio_root"],
                            meta_path=str(META_FILE),
                            limit_per_feed=self.settings["limit_per_feed"],
                            skip_existing=self.settings["skip_existing"],
                            handled_episode_ids=handled,
                        )
                    except Exception as exc:
                        summary["errors"] += 1
                        self.events.put(("log", f"[error] {type(exc).__name__}: {exc}"))
                    after = len(load_json(META_FILE, []) or [])
                    summary["downloaded"] += max(0, after - before)
                if transcribe and not self.cancel_event.is_set():
                    self.transcribe_handled(handled, device, summary)
        finally:
            writer.close()
            self.events.put(("finished", summary, self.cancel_event.is_set()))

    def transcribe_handled(self, episode_ids, device, summary):
        from podcastsearch.io import ROOT
        from podcastsearch.transcribe.cli import transcribe_episode
        from podcastsearch.transcribe.constants import window_settings
        from podcastsearch.transcribe.metadata import load_episodes
        from podcastsearch.transcribe.model import default_threads, load_recognizer

        wanted: list[str] = []
        seen: set[str] = set()
        for episode_id in episode_ids:
            if episode_id in seen:
                continue
            seen.add(episode_id)
            wanted.append(episode_id)
        if not wanted:
            print("No episodes to transcribe.", flush=True)
            return
        try:
            episodes = load_episodes(META_FILE)
        except (OSError, ValueError) as exc:
            summary["transcript_errors"] += 1
            print(f"[error] {exc}", flush=True)
            return
        by_id = {str(record["episode_id"]): record for record in episodes}
        records = [by_id[episode_id] for episode_id in wanted if episode_id in by_id]
        self.events.put(("status", f"Transcribing on {device.selector_label()}"))
        self.events.put(("transcribe_start", len(records)))
        print(f"Transcribing {len(records)} episode(s) on {device.selector_label()}", flush=True)
        from podcastsearch.transcribe.eta import queued_episodes

        queued = queued_episodes(records, ROOT / "data" / "transcripts", ROOT)
        self.events.put(("eta_begin", queued, device.provider, device.name))
        window_sec, overlap_sec = window_settings(device.provider)
        from podcastsearch.transcribe.runtimes import python_for_provider, uses_current_interpreter

        try:
            external = not uses_current_interpreter(device.provider)
            runtime = python_for_provider(device.provider) if external else None
        except Exception as exc:
            summary["transcript_errors"] += 1
            print(f"[error] {exc}", flush=True)
            return
        if runtime is not None:
            self.transcribe_with_runtime(runtime, records, device, summary, window_sec, overlap_sec)
            return
        model_dir = ROOT / "models" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"

        def load_model():
            return load_recognizer(
                model_dir,
                default_threads(),
                provider=device.provider,
                device_index=device.index,
            )

        try:
            if device.provider == "cuda":
                from podcastsearch.transcribe.metadata import resolve_audio_path
                from podcastsearch.transcribe.windows import probe_cuda_window

                sample_audio = None
                for record in records:
                    try:
                        candidate = resolve_audio_path(record, ROOT, None)
                    except (KeyError, TypeError, ValueError):
                        continue
                    if candidate.is_file():
                        sample_audio = candidate
                        break
                window_sec, recognizer = probe_cuda_window(
                    load_model,
                    device.name,
                    device.memory_mb,
                    sample_audio,
                )
            else:
                recognizer = load_model()
        except Exception as exc:
            summary["transcript_errors"] += 1
            print(f"[error] {exc}", flush=True)
            return
        transcripts_dir = ROOT / "data" / "transcripts"
        for index, record in enumerate(records, 1):
            if self.cancel_event.is_set():
                print("Transcription cancelled.", flush=True)
                break
            self.events.put(("status", f"Transcribing {index} of {len(records)}"))
            try:
                result = transcribe_episode(
                    recognizer,
                    record,
                    ROOT,
                    None,
                    transcripts_dir,
                    window_sec,
                    overlap_sec,
                    False,
                )
            except RuntimeError as exc:
                from podcastsearch.transcribe.windows import is_oom, save_cached_window, shrink_window

                if device.provider != "cuda" or not is_oom(exc) or window_sec <= 45:
                    summary["transcript_errors"] += 1
                    print(f"[error] {record.get('episode_id')}: {exc}", flush=True)
                    continue
                window_sec = shrink_window(window_sec)
                save_cached_window(device.name, device.memory_mb, window_sec)
                print(f"[slice] ran out of GPU memory. Using {window_sec:.0f}s.", flush=True)
                try:
                    recognizer = load_model()
                    result = transcribe_episode(
                        recognizer,
                        record,
                        ROOT,
                        None,
                        transcripts_dir,
                        window_sec,
                        overlap_sec,
                        False,
                    )
                except Exception as retry_exc:
                    summary["transcript_errors"] += 1
                    print(f"[error] {record.get('episode_id')}: {retry_exc}", flush=True)
                    continue
            except Exception as exc:
                summary["transcript_errors"] += 1
                print(f"[error] {record.get('episode_id')}: {exc}", flush=True)
            else:
                if result == "ok":
                    summary["transcribed"] += 1
            self.events.put(("transcribe_progress", index, len(records)))

    def transcribe_with_runtime(self, python, records, device, summary, window_sec, overlap_sec):
        from podcastsearch.io import ROOT

        meta_handle = tempfile.NamedTemporaryFile(
            prefix="podcastsearch-transcribe-",
            suffix=".json",
            delete=False,
            mode="w",
            encoding="utf-8",
        )
        meta_path = Path(meta_handle.name)
        try:
            json.dump(records, meta_handle, ensure_ascii=False)
            meta_handle.close()
            command = [
                str(python),
                str(ROOT / "transcribe_episodes.py"),
                "--meta",
                str(meta_path),
                "--provider",
                device.provider,
                "--cuda-device",
                str(device.index),
                "--overlap-sec",
                str(overlap_sec),
                "--model-dir",
                str(ROOT / "models" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
                "--transcripts-dir",
                str(ROOT / "data" / "transcripts"),
            ]
            if device.provider != "cuda":
                command.extend(["--window-sec", str(window_sec)])
            print(f"Launching {python.name} for {device.provider}", flush=True)
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            finished = 0
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.startswith("[ok]") or line.startswith("[skip]") or line.startswith("[error]"):
                    finished += 1
                    self.events.put(("transcribe_progress", min(finished, len(records)), len(records)))
                if line.startswith("[ok]"):
                    summary["transcribed"] += 1
                elif line.startswith("[error]"):
                    summary["transcript_errors"] += 1
                if self.cancel_event.is_set() and process.poll() is None:
                    process.terminate()
                    print("Transcription cancelled. The episode in progress is left unfinished.", flush=True)
                    break
            return_code = process.wait()
            if (
                not self.cancel_event.is_set()
                and return_code not in (0, 1)
                and summary["transcript_errors"] == 0
            ):
                summary["transcript_errors"] += 1
                print(f"[error] transcription build exited with status {return_code}", flush=True)
        except Exception as exc:
            summary["transcript_errors"] += 1
            print(f"[error] {exc}", flush=True)
        finally:
            meta_path.unlink(missing_ok=True)

    def cancel_download(self):
        self.cancel_event.set()
        self.status.configure(text="Cancelling after the current operation…")

    def process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "log":
                    self.log.configure(state="normal")
                    self.log.insert(tk.END, event[1] + "\n")
                    self.log.see(tk.END)
                    self.log.configure(state="disabled")
                    self._note_eta_log(event[1])
                elif kind == "feed_checked":
                    _, url, title, error = event
                    self.add_button.configure(state="normal")
                    if error:
                        self.status.configure(text="Ready")
                        messagebox.showerror("Could not read feed", error)
                    else:
                        self.feeds.append({"title": title or "Untitled podcast", "url": url})
                        save_json(FEEDS_FILE, self.feeds)
                        self.refresh_feed_list()
                        self.url_var.set("")
                        self.status.configure(text=f"Added: {title or 'Untitled podcast'}")
                elif kind == "feed_start":
                    self.status.configure(text=f"Feed {event[1]} of {event[2]}: {event[3]}")
                elif kind == "status":
                    self.status.configure(text=event[1])
                elif kind == "estimate_audio":
                    _kind, count, seconds, token = event
                    if token == self._estimate_token and self.eta_session is None:
                        self._audio_count = int(count)
                        self._audio_seconds = float(seconds)
                        self._show_pre_estimate()
                elif kind == "eta_begin":
                    _kind, episodes, provider, device_name = event
                    self._begin_eta(episodes, provider, device_name)
                elif kind == "devices":
                    _kind, devices, error = event
                    self.apply_devices(devices)
                    if error:
                        self.status.configure(text=error)
                elif kind == "finished":
                    summary, cancelled = event[1], event[2]
                    self.worker = None
                    self._awaiting_slice = False
                    if cancelled or not summary.get("transcribe"):
                        self._idle_progress()
                    elif summary.get("transcript_errors"):
                        self.progress.stop()
                    else:
                        self._set_progress(1, 1)
                    self.start_button.configure(state="normal")
                    self.all_button.configure(state="normal")
                    self.cancel_button.configure(state="disabled")
                    self.add_button.configure(state="normal")
                    label = "Cancelled" if cancelled else "Finished"
                    parts = [f"{summary['downloaded']} downloaded", f"{summary['errors']} feed error(s)"]
                    if summary.get("transcribe"):
                        parts.insert(1, f"{summary['transcribed']} transcribed")
                        if summary["transcript_errors"]:
                            parts.append(f"{summary['transcript_errors']} transcript error(s)")
                    self.status.configure(text=f"{label}: {', '.join(parts)}")
                    self._finish_eta()
        except queue.Empty:
            pass
        self.after(100, self.process_events)


if __name__ == "__main__":
    PodcastGUI().mainloop()
