#!/usr/bin/env python3
"""Compare BM25, semantic and hybrid search on labeled queries.
Metrics from the course (Manning ch. 8): P@K, R@K, F1, MAP; plus nDCG@10 as used by BEIR.

Workflow:
    1. Write queries in eval/queries.json:  [{"id": "q01", "query": "...", "relevant": {}}]
    2. python evaluate_search.py pool       # top results of all methods -> eval/pool.md for labeling
    3. Fill "relevant" with {"<chunk_id>": grade}, grade 2 = answers the query, 1 = partly relevant.
       Unlisted chunks count as not relevant.
    4. python evaluate_search.py            # metrics table -> stdout and eval/results.md
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from podcastsearch.io import ROOT, atomic_write_text, configure_stdio
from podcastsearch.search.bm25 import search_bm25
from podcastsearch.search.hybrid import search_hybrid
from podcastsearch.search.semantic import search_semantic

EVAL_DIR = ROOT / "eval"
QUERIES = EVAL_DIR / "queries.json"
METHODS = {
    "BM25": search_bm25,
    "Semantic": search_semantic,
    "Hybrid (RRF)": search_hybrid,
}
K = 10


def load_queries(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def precision_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    return sum(1 for c in ranked[:k] if rel.get(c, 0) > 0) / k


def recall_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    total = sum(1 for g in rel.values() if g > 0)
    return sum(1 for c in ranked[:k] if rel.get(c, 0) > 0) / total if total else 0.0


def f1_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    p, r = precision_at(ranked, rel, k), recall_at(ranked, rel, k)
    return 2 * p * r / (p + r) if p + r else 0.0


def average_precision(ranked: list[str], rel: dict[str, int]) -> float:
    """Manning ch. 8: mean of P@k at the rank of each relevant passage; relevant ones never retrieved count as 0."""
    total = sum(1 for g in rel.values() if g > 0)
    hits, precisions = 0, []
    for i, c in enumerate(ranked, start=1):
        if rel.get(c, 0) > 0:
            hits += 1
            precisions.append(hits / i)
    return sum(precisions) / total if total else 0.0


def ndcg_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    dcg = sum((2 ** rel.get(c, 0) - 1) / math.log2(i + 1) for i, c in enumerate(ranked[:k], start=1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def pool(queries: list[dict], depth: int) -> None:
    lines = ["# Candidates to label", "", "Grade each chunk 2 (answers it), 1 (partly), or leave it out (0).", ""]
    for q in queries:
        lines += [f"## {q['id']}: {q['query']}", ""]
        seen: dict[str, tuple[dict, list[str]]] = {}
        for name, search in METHODS.items():
            for rank, hit in enumerate(search(q["query"], depth), start=1):
                seen.setdefault(hit["chunk_id"], (hit, []))[1].append(f"{name} #{rank}")
        for chunk_id, (hit, found_by) in seen.items():
            mark = f" (current grade {q['relevant'][chunk_id]})" if chunk_id in q.get("relevant", {}) else ""
            lines += [f"- `{chunk_id}`{mark} — {', '.join(found_by)}", f"  > {hit['text']}", ""]
    out = EVAL_DIR / "pool.md"
    atomic_write_text(out, "\n".join(lines) + "\n")
    print(f"Wrote {out}")


def evaluate(queries: list[dict]) -> str:
    labeled = [q for q in queries if q.get("relevant")]
    rows = []
    per_query = []
    for name, search in METHODS.items():
        sums = {"P@5": 0.0, "P@10": 0.0, "R@10": 0.0, "F1@10": 0.0, "MAP": 0.0, "nDCG@10": 0.0}
        for q in labeled:
            ranked = [h["chunk_id"] for h in search(q["query"], K)]
            rel = q["relevant"]
            scores = {
                "P@5": precision_at(ranked, rel, 5),
                "P@10": precision_at(ranked, rel, K),
                "R@10": recall_at(ranked, rel, K),
                "F1@10": f1_at(ranked, rel, K),
                "MAP": average_precision(ranked, rel),
                "nDCG@10": ndcg_at(ranked, rel, K),
            }
            for m, v in scores.items():
                sums[m] += v
            per_query.append((q["id"], name, scores["MAP"]))
        n = len(labeled) or 1
        rows.append((name, {m: v / n for m, v in sums.items()}))

    metrics = list(rows[0][1])
    out = [f"Queries evaluated: {len(labeled)} (of {len(queries)})", ""]
    out.append("| Method | " + " | ".join(metrics) + " |")
    out.append("|---|" + "---|" * len(metrics))
    for name, vals in rows:
        out.append(f"| {name} | " + " | ".join(f"{vals[m]:.3f}" for m in metrics) + " |")
    out += ["", "Binary relevance (grade >= 1) for P, R, F1 and MAP (Manning ch. 8); nDCG@10 uses grades 1-2 (BEIR).",
            "MAP is computed over the top {K} results; relevant passages outside them count as missed.".format(K=K),
            "", "Average precision per query:", "", "| Query | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    by_q: dict[str, dict[str, float]] = {}
    for qid, name, v in per_query:
        by_q.setdefault(qid, {})[name] = v
    text_by_id = {q["id"]: q["query"] for q in labeled}
    for qid, vals in by_q.items():
        out.append(f"| {qid}: {text_by_id[qid]} | " + " | ".join(f"{vals[m]:.2f}" for m in METHODS) + " |")
    return "\n".join(out)


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="score", choices=["score", "pool"])
    ap.add_argument("--queries", type=Path, default=QUERIES)
    ap.add_argument("--depth", type=int, default=10, help="results per method to pool for labeling")
    args = ap.parse_args()

    queries = load_queries(args.queries)
    if args.command == "pool":
        pool(queries, args.depth)
        return
    report = evaluate(queries)
    print(report)
    atomic_write_text(EVAL_DIR / "results.md", report + "\n")


if __name__ == "__main__":
    main()
