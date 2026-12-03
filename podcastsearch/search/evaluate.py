"""P@K, R@K, F1, MAP, and nDCG for the labeled queries in ``eval/queries.json``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from podcastsearch.io import ROOT, atomic_write_text, configure_stdio
from podcastsearch.search.bm25 import IndexNotFoundError, IndexUnreadableError, search_bm25
from podcastsearch.search.hybrid import search_hybrid
from podcastsearch.search.semantic import (
    EmbeddingModelNotFoundError,
    SemanticIndexNotFoundError,
    SemanticIndexUnreadableError,
    search_semantic,
)

EVAL_DIR = ROOT / "eval"
QUERIES = EVAL_DIR / "queries.json"
METHODS = {
    "BM25": search_bm25,
    "Semantic": search_semantic,
    "Hybrid (RRF)": search_hybrid,
}
K = 10

_SEARCH_ERRORS = (
    EmbeddingModelNotFoundError,
    ImportError,
    IndexNotFoundError,
    IndexUnreadableError,
    SemanticIndexNotFoundError,
    SemanticIndexUnreadableError,
)


def load_queries(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def precision_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    return sum(1 for chunk_id in ranked[:k] if rel.get(chunk_id, 0) > 0) / k


def recall_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    total = sum(1 for grade in rel.values() if grade > 0)
    if not total:
        return 0.0
    return sum(1 for chunk_id in ranked[:k] if rel.get(chunk_id, 0) > 0) / total


def f1_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    precision = precision_at(ranked, rel, k)
    recall = recall_at(ranked, rel, k)
    if not precision + recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def average_precision(ranked: list[str], rel: dict[str, int]) -> float:
    """Mean of P@k at each relevant hit. Relevant passages never retrieved count as 0."""
    total = sum(1 for grade in rel.values() if grade > 0)
    hits = 0
    precisions: list[float] = []
    for rank, chunk_id in enumerate(ranked, start=1):
        if rel.get(chunk_id, 0) > 0:
            hits += 1
            precisions.append(hits / rank)
    if not total:
        return 0.0
    return sum(precisions) / total


def ndcg_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    dcg = sum((2 ** rel.get(chunk_id, 0) - 1) / math.log2(rank + 1) for rank, chunk_id in enumerate(ranked[:k], start=1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ideal, start=1))
    if not idcg:
        return 0.0
    return dcg / idcg


def pool(queries: list[dict], depth: int) -> None:
    lines = ["# Candidates to label", "", "Grade each chunk 2 (answers it), 1 (partly), or leave it out (0).", ""]
    for query in queries:
        lines += [f"## {query['id']}: {query['query']}", ""]
        seen: dict[str, tuple[dict, list[str]]] = {}
        for name, search in METHODS.items():
            for rank, hit in enumerate(search(query["query"], depth), start=1):
                seen.setdefault(hit["chunk_id"], (hit, []))[1].append(f"{name} #{rank}")
        for chunk_id, (hit, found_by) in seen.items():
            mark = f" (current grade {query['relevant'][chunk_id]})" if chunk_id in query.get("relevant", {}) else ""
            lines += [f"- `{chunk_id}`{mark} — {', '.join(found_by)}", f"  > {hit['text']}", ""]
    out = EVAL_DIR / "pool.md"
    atomic_write_text(out, "\n".join(lines) + "\n")
    print(f"Wrote {out}", flush=True)


def evaluate(queries: list[dict]) -> str:
    labeled = [query for query in queries if query.get("relevant")]
    rows = []
    per_query = []
    for name, search in METHODS.items():
        sums = {"P@5": 0.0, "P@10": 0.0, "R@10": 0.0, "F1@10": 0.0, "MAP": 0.0, "nDCG@10": 0.0}
        for query in labeled:
            ranked = [hit["chunk_id"] for hit in search(query["query"], K)]
            relevant = query["relevant"]
            scores = {
                "P@5": precision_at(ranked, relevant, 5),
                "P@10": precision_at(ranked, relevant, K),
                "R@10": recall_at(ranked, relevant, K),
                "F1@10": f1_at(ranked, relevant, K),
                "MAP": average_precision(ranked, relevant),
                "nDCG@10": ndcg_at(ranked, relevant, K),
            }
            for metric, value in scores.items():
                sums[metric] += value
            per_query.append((query["id"], name, scores["MAP"]))
        count = len(labeled) or 1
        rows.append((name, {metric: value / count for metric, value in sums.items()}))

    metrics = list(rows[0][1])
    out = [f"Queries evaluated: {len(labeled)} (of {len(queries)})", ""]
    out.append("| Method | " + " | ".join(metrics) + " |")
    out.append("|---|" + "---|" * len(metrics))
    for name, values in rows:
        out.append("| " + name + " | " + " | ".join(f"{values[metric]:.3f}" for metric in metrics) + " |")
    out.append("")
    out.append(
        "Binary relevance (grade >= 1) for P, R, F1 and MAP (Manning ch. 8); nDCG@10 uses grades 1-2 (BEIR)."
    )
    out.append(
        f"MAP is computed over the top {K} results; relevant passages outside them count as missed."
    )
    out.append("")
    out.append("Average precision per query:")
    out.append("")
    out.append("| Query | " + " | ".join(METHODS) + " |")
    out.append("|---|" + "---|" * len(METHODS))
    by_query: dict[str, dict[str, float]] = {}
    for query_id, name, value in per_query:
        by_query.setdefault(query_id, {})[name] = value
    text_by_id = {query["id"]: query["query"] for query in labeled}
    for query_id, values in by_query.items():
        out.append(
            f"| {query_id}: {text_by_id[query_id]} | "
            + " | ".join(f"{values[name]:.2f}" for name in METHODS)
            + " |"
        )
    return "\n".join(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score BM25, semantic, and hybrid search on labeled queries.")
    parser.add_argument("command", nargs="?", default="score", choices=["score", "pool"])
    parser.add_argument("--queries", type=Path, default=QUERIES)
    parser.add_argument("--depth", type=int, default=10, help="Results per method to pool for labeling.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    args = parse_args(argv)
    if args.depth < 1:
        print("[error] --depth must be a positive integer", file=sys.stderr)
        return 2
    if not args.queries.is_file():
        print(f"[error] queries not found: {args.queries}", file=sys.stderr)
        return 1
    try:
        queries = load_queries(args.queries)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(f"[error] {args.queries}: {exc}", file=sys.stderr)
        return 1
    try:
        if args.command == "pool":
            pool(queries, args.depth)
            return 0
        report = evaluate(queries)
    except _SEARCH_ERRORS as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    print(report, flush=True)
    atomic_write_text(EVAL_DIR / "results.md", report + "\n")
    return 0
