"""Hybrid search: reciprocal rank fusion (Cormack et al., 2009) of BM25 and semantic rankings."""

from __future__ import annotations

from pathlib import Path

from podcastsearch.search.bm25 import search_bm25
from podcastsearch.search.semantic import DEFAULT_MODEL, search_semantic

RRF_K = 60
DEPTH = 100


def search_hybrid(
    query: str,
    limit: int = 10,
    *,
    model_name: str = DEFAULT_MODEL,
    depth: int = DEPTH,
    bm25_index_path: Path | None = None,
    semantic_index_path: Path | None = None,
) -> list[dict]:
    """Fuse the top ``depth`` results of each method. ``score`` is the RRF score.

    Each hit also carries ``bm25_rank`` and ``semantic_rank`` (1-based, or ``None`` if that method missed it).
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    bm25_hits = search_bm25(query, max(depth, limit), index_path=bm25_index_path)
    semantic_hits = search_semantic(
        query, max(depth, limit), model_name=model_name, index_path=semantic_index_path
    )

    fused: dict[str, dict] = {}
    for method, hits in (("bm25", bm25_hits), ("semantic", semantic_hits)):
        for rank, hit in enumerate(hits, start=1):
            entry = fused.get(hit["chunk_id"])
            if entry is None:
                entry = dict(hit, score=0.0, bm25_rank=None, semantic_rank=None)
                fused[hit["chunk_id"]] = entry
            entry["score"] += 1.0 / (RRF_K + rank)
            entry[f"{method}_rank"] = rank

    ranked = sorted(fused.values(), key=lambda hit: (-hit["score"], hit["chunk_id"]))
    return ranked[:limit]
