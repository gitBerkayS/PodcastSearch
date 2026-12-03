#!/usr/bin/env python3
"""Window for building a BM25 index and trying keyword search. No playback."""

from __future__ import annotations

import sys
from pathlib import Path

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
from search_window import (
    SEARCH_LIMIT,
    SearchTestWindow,
    counts_phrase,
    indexed_message,
)


class SearchTestApp(SearchTestWindow):
    """Build the saved BM25 index and search it. Playback is omitted."""

    def __init__(
        self,
        chunks_dir: Path | None = None,
        index_path: Path | None = None,
        meta_path: Path | None = None,
    ):
        self.chunks_dir = default_chunks_dir() if chunks_dir is None else Path(chunks_dir)
        self.index_path = default_index_path() if index_path is None else Path(index_path)
        self.meta_path = default_meta_path() if meta_path is None else Path(meta_path)
        super().__init__("BM25 Search Test")

    def show_ready_status(self) -> None:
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
            self._show_message(self._with_unchanged(str(exc), had_index))
        except Exception as exc:
            self._show_message(self._with_unchanged(f"Index build failed: {exc}", had_index))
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
        self.show_hits(hits)


def main() -> None:
    SearchTestApp().mainloop()


if __name__ == "__main__":
    main()
