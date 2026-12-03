#!/usr/bin/env python3
"""Build the search indexes and query them with BM25, semantic, or hybrid ranking.

    python search_podcasts.py --build                      # BM25 index, then embeddings
    python search_podcasts.py "kangaroo boxing"            # all three methods
    python search_podcasts.py --method hybrid -k 10 "animals that fight with their fists"
    python search_podcasts.py                              # interactive: one query per line
"""

from __future__ import annotations

import argparse
import sys
import time

from podcastsearch.io import configure_stdio
from podcastsearch.search.bm25 import build_bm25_index, search_bm25
from podcastsearch.search.semantic import DEFAULT_MODEL, build_semantic_index, search_semantic

METHODS = ("bm25", "semantic", "hybrid")


def fmt_time(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def run(method: str, query: str, k: int, model: str) -> list[dict]:
    if method == "bm25":
        return search_bm25(query, k)
    if method == "semantic":
        return search_semantic(query, k, model_name=model)
    from podcastsearch.search.hybrid import search_hybrid

    return search_hybrid(query, k, model_name=model)


def show(method: str, hits: list[dict]) -> None:
    print(f"\n  [{method}]")
    if not hits:
        print("  (no matches)")
    for rank, hit in enumerate(hits, start=1):
        text = hit["text"] if len(hit["text"]) <= 160 else hit["text"][:157] + "..."
        where = hit.get("podcast_title") or hit["episode_id"]
        if hit.get("episode_title"):
            where += f" / {hit['episode_title']}"
        print(f"  {rank}. {where}  {fmt_time(hit['start_sec'])}-{fmt_time(hit['end_sec'])}  ({hit['score']:.3f})")
        print(f"     {text}")


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queries", nargs="*")
    ap.add_argument("--build", action="store_true", help="rebuild the BM25 and semantic indexes from data/chunks")
    ap.add_argument("--method", default="all", choices=[*METHODS, "all"])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    if args.build:
        t = time.perf_counter()
        report = build_bm25_index()
        print(f"BM25: {report.chunk_count} chunks from {report.episode_count} episodes -> {report.index_path}")
        report = build_semantic_index(args.model)
        print(f"Semantic: {report.chunk_count} chunks with {report.model} -> {report.index_path}")
        print(f"Built in {time.perf_counter() - t:.0f} s")
        if not args.queries:
            return

    methods = METHODS if args.method == "all" else (args.method,)
    interactive = not args.queries
    queries = args.queries or (line.strip() for line in sys.stdin)
    if interactive:
        print("query> ", end="", flush=True)
    for query in queries:
        if query:
            print(f"\n=== {query}")
            for method in methods:
                show(method, run(method, query, args.k, args.model))
        if interactive:
            print("\nquery> ", end="", flush=True)


if __name__ == "__main__":
    main()
