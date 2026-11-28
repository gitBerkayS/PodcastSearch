"""Simple desktop GUI for PodcastDownloader.py."""
from __future__ import annotations

import contextlib
import json
import queue
import re
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

import PodcastDownloader as engine


APP_DIR = Path(__file__).resolve().parent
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
        self.geometry("820x560")
        self.minsize(680, 430)
        self.events = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker = None
        self.feeds = self.load_feeds()
        self.settings = self.load_settings()
        self.build_ui()
        self.refresh_feed_list()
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
        ttk.Checkbutton(options, text="Skip existing episodes", variable=self.skip_var).grid(row=1, column=2, sticky="w", pady=(6, 0))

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
        self.progress = ttk.Progressbar(bottom, mode="indeterminate")
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.start_button = ttk.Button(bottom, text="Download selected", command=self.start_download)
        self.start_button.grid(row=0, column=1, padx=(0, 6))
        self.all_button = ttk.Button(bottom, text="Download all", command=self.start_download_all)
        self.all_button.grid(row=0, column=2, padx=(0, 6))
        self.cancel_button = ttk.Button(bottom, text="Cancel", command=self.cancel_download, state="disabled")
        self.cancel_button.grid(row=0, column=3)
        self.status = ttk.Label(bottom, text="Ready")
        self.status.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))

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
        self.settings = {"audio_root": self.audio_var.get().strip() or str(APP_DIR / "audio"), "limit_per_feed": limit, "skip_existing": self.skip_var.get()}
        save_json(SETTINGS_FILE, self.settings)
        self.cancel_event.clear()
        self.worker = True
        self.start_button.configure(state="disabled")
        self.all_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.add_button.configure(state="disabled")
        self.progress.configure(mode="indeterminate")
        self.progress.start(10)
        self.status.configure(text="Downloading…")
        threading.Thread(target=self.download_worker, args=(feeds,), daemon=True).start()

    def download_worker(self, feeds):
        writer = QueueWriter(self.events)
        summary = {"downloaded": 0, "skipped": 0, "errors": 0}
        try:
            with contextlib.redirect_stdout(writer):
                for index, feed in enumerate(feeds, 1):
                    if self.cancel_event.is_set():
                        break
                    self.events.put(("feed_start", index, len(feeds), feed.get("title", "Untitled podcast")))
                    before = len(load_json(META_FILE, []) or [])
                    try:
                        engine.download_podcast_episodes([feed["url"]], audio_root=self.settings["audio_root"], meta_path=str(META_FILE), limit_per_feed=self.settings["limit_per_feed"], skip_existing=self.settings["skip_existing"])
                    except Exception as exc:
                        summary["errors"] += 1
                        self.events.put(("log", f"[error] {type(exc).__name__}: {exc}"))
                    after = len(load_json(META_FILE, []) or [])
                    summary["downloaded"] += max(0, after - before)
        finally:
            writer.close()
            self.events.put(("finished", summary, self.cancel_event.is_set()))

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
                elif kind == "finished":
                    summary, cancelled = event[1], event[2]
                    self.worker = None
                    self.progress.stop()
                    self.start_button.configure(state="normal")
                    self.all_button.configure(state="normal")
                    self.cancel_button.configure(state="disabled")
                    self.add_button.configure(state="normal")
                    label = "Cancelled" if cancelled else "Finished"
                    self.status.configure(text=f"{label}: {summary['downloaded']} downloaded, {summary['errors']} feed error(s)")
        except queue.Empty:
            pass
        self.after(100, self.process_events)


if __name__ == "__main__":
    PodcastGUI().mainloop()
