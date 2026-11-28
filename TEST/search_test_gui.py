#!/usr/bin/env python3
"""Window for building a BM25 index and trying keyword search. No playback."""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from podcastsearch.search.bm25 import (
    BlankQueryError,
    ChunkCorpusError,
    IndexNotFoundError,
    IndexUnreadableError,
    build_bm25_index,
    default_chunks_dir,
    default_index_path,
    default_meta_path,
    load_bm25_index,
    search_bm25,
)


SEARCH_LIMIT = 10
NO_MATCHES_MESSAGE = "No matching passages."


def format_timestamp(seconds: float) -> str:
    """Episode-relative start time as ``M:SS`` or ``H:MM:SS``."""
    try:
        magnitude = abs(float(seconds))
    except (TypeError, ValueError, OverflowError):
        return str(seconds)
    if magnitude != magnitude or magnitude == float("inf"):
        return str(seconds)
    sign = "-" if float(seconds) < 0 else ""
    total = int(magnitude)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{sign}{hours}:{minutes:02d}:{secs:02d}"
    return f"{sign}{minutes}:{secs:02d}"


def render_hits(hits: list[dict]) -> str:
    """Plain-text listing of ranked passages for the results pane."""
    blocks: list[str] = []
    for rank, hit in enumerate(hits, start=1):
        lines = [f"{rank}. {hit.get('episode_title') or hit['episode_id']}"]
        podcast_title = hit.get("podcast_title") or ""
        if podcast_title:
            lines.append(podcast_title)
        lines.append(f"{format_timestamp(hit['start_sec'])}  score {hit['score']:.3f}")
        lines.append(hit["text"])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _count_word(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def counts_phrase(episode_count: int, chunk_count: int) -> str:
    episodes = _count_word(episode_count, "episode", "episodes")
    chunks = _count_word(chunk_count, "chunk", "chunks")
    return f"{episodes} and {chunks}"


def indexed_message(episode_count: int, chunk_count: int) -> str:
    return f"Indexed {counts_phrase(episode_count, chunk_count)}."


class SearchTestApp(tk.Tk):
    """Build the saved BM25 index and search it. Playback is omitted."""

    def __init__(
        self,
        chunks_dir: Path | None = None,
        index_path: Path | None = None,
        meta_path: Path | None = None,
    ):
        super().__init__()
        self.chunks_dir = default_chunks_dir() if chunks_dir is None else Path(chunks_dir)
        self.index_path = default_index_path() if index_path is None else Path(index_path)
        self.meta_path = default_meta_path() if meta_path is None else Path(meta_path)
        self.busy = False
        self.title("BM25 Search Test")
        self.geometry("960x680")
        self.minsize(720, 480)
        self._build_ui()
        self._show_saved_index_status()
        self.query_entry.focus_set()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        toolbar = ttk.Frame(self, padding=(10, 10, 10, 0))
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.columnconfigure(1, weight=1)
        self.build_button = ttk.Button(
            toolbar,
            text="Build / Rebuild Index",
            command=self.on_build,
        )
        self.build_button.grid(row=0, column=0, sticky="w")
        self.status = ttk.Label(toolbar, anchor="w", justify="left", wraplength=680)
        self.status.grid(row=0, column=1, sticky="ew", padx=(12, 0))

        search_row = ttk.Frame(self, padding=(10, 10, 10, 0))
        search_row.grid(row=1, column=0, sticky="ew")
        search_row.columnconfigure(1, weight=1)
        ttk.Label(search_row, text="Query").grid(row=0, column=0, sticky="w")
        self.query_var = tk.StringVar()
        self.query_entry = ttk.Entry(search_row, textvariable=self.query_var)
        self.query_entry.grid(row=0, column=1, sticky="ew", padx=6)
        self.query_entry.bind("<Return>", self._search_from_return)
        self.search_button = ttk.Button(search_row, text="Search", command=self.on_search)
        self.search_button.grid(row=0, column=2, sticky="e")

        results = ttk.LabelFrame(self, text="Results", padding=6)
        results.grid(row=2, column=0, sticky="nsew", padx=10, pady=10)
        results.columnconfigure(0, weight=1)
        results.rowconfigure(0, weight=1)
        self.results = tk.Text(results, wrap="word", height=18, padx=8, pady=8)
        self.results.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(results, orient="vertical", command=self.results.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.results.configure(yscrollcommand=scroll.set)
        self._results_bg = self.results.cget("background")
        self._results_fg = self.results.cget("foreground")
        self._set_results("")

    def _search_from_return(self, _event) -> str:
        self.on_search()
        return "break"

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.build_button.configure(state=state)
        self.search_button.configure(state=state)

    def _set_results(self, text: str) -> None:
        self.results.configure(state="normal", background=self._results_bg, foreground=self._results_fg)
        self.results.delete("1.0", "end")
        if text:
            self.results.insert("1.0", text)
        self.results.configure(state="disabled", background=self._results_bg, foreground=self._results_fg)

    def _show_message(self, message: str) -> None:
        self.status.configure(text=message)
        self._set_results(message)

    def _show_saved_index_status(self) -> None:
        try:
            index = load_bm25_index(self.index_path)
        except IndexNotFoundError as exc:
            self._show_message(str(exc))
            return
        except IndexUnreadableError as exc:
            self._show_message(str(exc))
            return
        episodes = len({chunk["episode_id"] for chunk in index["chunks"]})
        ready = f"Index ready: {counts_phrase(episodes, len(index['chunks']))}."
        self._show_message(ready)

    def on_build(self) -> None:
        if self.busy:
            return
        had_index = self.index_path.is_file()
        self._set_busy(True)
        self.status.configure(text="Building index…")
        self.update_idletasks()
        try:
            report = build_bm25_index(self.chunks_dir, self.index_path, self.meta_path)
        except ChunkCorpusError as exc:
            message = str(exc)
            if had_index:
                message += " The previous index is unchanged."
            self._show_message(message)
        except Exception as exc:
            message = f"Index build failed: {exc}"
            if had_index:
                message += " The previous index is unchanged."
            self._show_message(message)
        else:
            self._show_message(indexed_message(report.episode_count, report.chunk_count))
        finally:
            self._set_busy(False)

    def on_search(self) -> None:
        if self.busy:
            return
        try:
            hits = search_bm25(
                self.query_var.get(),
                limit=SEARCH_LIMIT,
                index_path=self.index_path,
            )
        except (BlankQueryError, IndexNotFoundError, IndexUnreadableError) as exc:
            self._show_message(str(exc))
            return
        if not hits:
            self._show_message(NO_MATCHES_MESSAGE)
            return
        if len(hits) >= SEARCH_LIMIT:
            self.status.configure(text=f"Top {len(hits)} matching passages.")
        else:
            label = _count_word(len(hits), "matching passage", "matching passages")
            self.status.configure(text=f"{label}.")
        self._set_results(render_hits(hits))


def main() -> None:
    SearchTestApp().mainloop()


if __name__ == "__main__":
    main()
