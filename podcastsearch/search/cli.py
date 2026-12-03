"""CLI to build the search indexes and print BM25, semantic, and hybrid hits."""

from __future__ import annotations

import argparse
import sys
import time

from podcastsearch.io import configure_stdio
from podcastsearch.search.bm25 import (
    BlankQueryError,
    ChunkCorpusError,
    IndexNotFoundError,
    IndexUnreadableError,
    build_bm25_index,
    search_bm25,
)
from podcastsearch.search.hybrid import search_hybrid
from podcastsearch.search.semantic import (
    DEFAULT_MODEL,
    EmbeddingModelNotFoundError,
    SemanticIndexNotFoundError,
    SemanticIndexUnreadableError,
    build_semantic_index,
    download_model,
    search_semantic,
)

METHODS = ("bm25", "semantic", "hybrid")

_SEARCH_ERRORS = (
    BlankQueryError,
    ChunkCorpusError,
    EmbeddingModelNotFoundError,
    ImportError,
    IndexNotFoundError,
    IndexUnreadableError,
    SemanticIndexNotFoundError,
    SemanticIndexUnreadableError,
)


def fmt_time(seconds: float) -> str:
    total = int(seconds)
    if total >= 3600:
        return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"
    return f"{total // 60}:{total % 60:02d}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the BM25 and semantic indexes and search with BM25, semantic, or hybrid ranking."
    )
    parser.add_argument("queries", nargs="*", help="Queries to run. Omit to read one query per line.")
    parser.add_argument(
        "--build",
        action="store_true",
        help="Rebuild the BM25 index and the semantic index from data/chunks.",
    )
    parser.add_argument(
        "--method",
        default="all",
        choices=[*METHODS, "all"],
        help="Ranking to print (default: all).",
    )
    parser.add_argument("-k", type=int, default=5, help="Hits to print (default: 5).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Embedding model (default: {DEFAULT_MODEL}).")
    parser.add_argument(
        "--download-model",
        action="store_true",
        help=(
            "Download the default embedding model into models/ at its pinned commit. "
            "Later searches do not use the network."
        ),
    )
    return parser.parse_args(argv)


def _run(method: str, query: str, limit: int, model: str) -> list[dict]:
    if method == "bm25":
        return search_bm25(query, limit)
    if method == "semantic":
        return search_semantic(query, limit, model_name=model)
    return search_hybrid(query, limit, model_name=model)


def _show(method: str, hits: list[dict]) -> None:
    print(f"\n  [{method}]", flush=True)
    if not hits:
        print("  (no matches)", flush=True)
    for rank, hit in enumerate(hits, start=1):
        text = hit["text"] if len(hit["text"]) <= 160 else hit["text"][:157] + "..."
        where = hit.get("podcast_title") or hit["episode_id"]
        if hit.get("episode_title"):
            where += f" / {hit['episode_title']}"
        print(
            f"  {rank}. {where}  {fmt_time(hit['start_sec'])}-{fmt_time(hit['end_sec'])}  ({hit['score']:.3f})",
            flush=True,
        )
        print(f"     {text}", flush=True)


def _build(model: str) -> None:
    started = time.perf_counter()
    keyword = build_bm25_index()
    print(
        f"[ok] BM25 chunks={keyword.chunk_count} episodes={keyword.episode_count} -> {keyword.index_path}",
        flush=True,
    )
    semantic = build_semantic_index(model)
    print(
        f"[ok] semantic chunks={semantic.chunk_count} model={semantic.model} -> {semantic.index_path}",
        flush=True,
    )
    print(f"Built in {time.perf_counter() - started:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    args = parse_args(argv)
    if args.k < 1:
        print("[error] -k must be a positive integer", file=sys.stderr)
        return 2
    try:
        if args.download_model:
            path = download_model(args.model)
            print(f"[ok] embedding model -> {path}", flush=True)
            if not args.build and not args.queries:
                return 0
        if args.build:
            _build(args.model)
            if not args.queries:
                return 0
        methods = METHODS if args.method == "all" else (args.method,)
        interactive = not args.queries
        prompt = interactive and sys.stdin.isatty()
        if prompt:
            print("query> ", end="", flush=True)
        source = args.queries if args.queries else sys.stdin
        for raw in source:
            query = raw.strip()
            if query:
                print(f"\n=== {query}", flush=True)
                for method in methods:
                    _show(method, _run(method, query, args.k, args.model))
            if prompt:
                print("\nquery> ", end="", flush=True)
    except _SEARCH_ERRORS as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0
