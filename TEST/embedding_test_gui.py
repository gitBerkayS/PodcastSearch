#!/usr/bin/env python3
"""Window for rebuilding the keyword index, embedding it, and trying semantic search. No playback."""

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
)
from podcastsearch.search.semantic import (
    DEFAULT_MODEL,
    EmbeddingModelNotFoundError,
    SemanticIndexNotFoundError,
    SemanticIndexUnreadableError,
    build_semantic_index,
    load_semantic_index,
    search_semantic,
    semantic_index_path,
)
from search_window import SEARCH_LIMIT, SearchTestWindow, counts_phrase, indexed_message


class EmbeddingSearchTestApp(SearchTestWindow):
    """Rebuild the keyword index from the chunk files, embed it, and search by meaning."""

    def __init__(
        self,
        chunks_dir: Path | None = None,
        bm25_index_path: Path | None = None,
        meta_path: Path | None = None,
        index_path: Path | None = None,
        model_name: str = DEFAULT_MODEL,
    ):
        self.chunks_dir = default_chunks_dir() if chunks_dir is None else Path(chunks_dir)
        self.bm25_index_path = default_index_path() if bm25_index_path is None else Path(bm25_index_path)
        self.meta_path = default_meta_path() if meta_path is None else Path(meta_path)
        self.model_name = model_name
        self.index_path = semantic_index_path(model_name) if index_path is None else Path(index_path)
        super().__init__("Embedding Search Test")

    def show_ready_status(self) -> None:
        try:
            index = load_semantic_index(self.index_path)
        except SemanticIndexNotFoundError as exc:
            self._show_message(str(exc))
            return
        except SemanticIndexUnreadableError as exc:
            self._show_message(str(exc))
            return
        chunks = index["chunks"]
        episodes = len({chunk["episode_id"] for chunk in chunks})
        self._show_message(f"Index ready: {counts_phrase(episodes, len(chunks))}.")

    def on_build(self) -> None:
        if self.busy:
            return
        had_bm25 = self.bm25_index_path.is_file()
        had_semantic = self.index_path.is_file()
        self._set_busy(True)
        self.status.configure(text="Building the keyword index…")
        self.update_idletasks()
        try:
            try:
                keyword = build_bm25_index(self.chunks_dir, self.bm25_index_path, self.meta_path)
            except ChunkCorpusError as exc:
                self._show_message(self._with_unchanged(str(exc), had_bm25))
                return
            except Exception as exc:
                self._show_message(self._with_unchanged(f"Index build failed: {exc}", had_bm25))
                return
            self.status.configure(text="Embedding passages…")
            self.update_idletasks()
            try:
                build_semantic_index(
                    self.model_name,
                    bm25_index_path=self.bm25_index_path,
                    index_path=self.index_path,
                )
            except (
                ChunkCorpusError,
                IndexNotFoundError,
                IndexUnreadableError,
                SemanticIndexNotFoundError,
                SemanticIndexUnreadableError,
                EmbeddingModelNotFoundError,
                ImportError,
            ) as exc:
                message = str(exc)
                if had_semantic:
                    message += " The previous embedding index is unchanged."
                self._show_message(message)
                return
            except Exception as exc:
                message = f"Index build failed: {exc}"
                if had_semantic:
                    message += " The previous embedding index is unchanged."
                self._show_message(message)
                return
            self._show_message(indexed_message(keyword.episode_count, keyword.chunk_count))
        finally:
            self._set_busy(False)

    def on_search(self) -> None:
        if self.busy:
            return
        try:
            hits = search_semantic(
                self.query_var.get(),
                limit=SEARCH_LIMIT,
                model_name=self.model_name,
                index_path=self.index_path,
            )
        except (
            BlankQueryError,
            SemanticIndexNotFoundError,
            SemanticIndexUnreadableError,
            EmbeddingModelNotFoundError,
            ImportError,
        ) as exc:
            self._show_message(str(exc))
            return
        self.show_hits(hits)


def main() -> None:
    EmbeddingSearchTestApp().mainloop()


if __name__ == "__main__":
    main()
