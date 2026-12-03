#!/usr/bin/env python3
"""Window for building both indexes and trying hybrid search. No playback."""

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
)
from podcastsearch.search.hybrid import search_hybrid
from podcastsearch.search.semantic import (
    DEFAULT_MODEL,
    EmbeddingModelNotFoundError,
    SemanticIndexNotFoundError,
    SemanticIndexUnreadableError,
    build_semantic_index,
    load_semantic_index,
    semantic_index_path as default_semantic_index_path,
)
from search_window import SEARCH_LIMIT, SearchTestWindow, counts_phrase, indexed_message


class HybridSearchTestApp(SearchTestWindow):
    """Build the BM25 and embedding indexes, then search with both. Playback is omitted."""

    def __init__(
        self,
        chunks_dir: Path | None = None,
        bm25_index_path: Path | None = None,
        meta_path: Path | None = None,
        semantic_index_path: Path | None = None,
        model_name: str = DEFAULT_MODEL,
    ):
        self.chunks_dir = default_chunks_dir() if chunks_dir is None else Path(chunks_dir)
        self.bm25_index_path = default_index_path() if bm25_index_path is None else Path(bm25_index_path)
        self.meta_path = default_meta_path() if meta_path is None else Path(meta_path)
        self.model_name = model_name
        self.semantic_index_path = (
            default_semantic_index_path(model_name)
            if semantic_index_path is None
            else Path(semantic_index_path)
        )
        super().__init__("Hybrid Search Test")

    def show_ready_status(self) -> None:
        try:
            index = load_bm25_index(self.bm25_index_path)
            load_semantic_index(self.semantic_index_path)
        except (
            IndexNotFoundError,
            IndexUnreadableError,
            SemanticIndexNotFoundError,
            SemanticIndexUnreadableError,
        ) as exc:
            self._show_message(str(exc))
            return
        episodes = len({chunk["episode_id"] for chunk in index["chunks"]})
        self._show_message(f"Indexes ready: {counts_phrase(episodes, len(index['chunks']))}.")

    def on_build(self) -> None:
        if self.busy:
            return
        had_bm25 = self.bm25_index_path.is_file()
        had_semantic = self.semantic_index_path.is_file()
        self._set_busy(True)
        self.status.configure(text="Building indexes…")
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
            try:
                build_semantic_index(
                    self.model_name,
                    bm25_index_path=self.bm25_index_path,
                    index_path=self.semantic_index_path,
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
            hits = search_hybrid(
                self.query_var.get(),
                limit=SEARCH_LIMIT,
                model_name=self.model_name,
                bm25_index_path=self.bm25_index_path,
                semantic_index_path=self.semantic_index_path,
            )
        except (
            BlankQueryError,
            IndexNotFoundError,
            IndexUnreadableError,
            SemanticIndexNotFoundError,
            SemanticIndexUnreadableError,
            EmbeddingModelNotFoundError,
            ImportError,
        ) as exc:
            self._show_message(str(exc))
            return
        self.show_hits(hits)


def main() -> None:
    HybridSearchTestApp().mainloop()


if __name__ == "__main__":
    main()
