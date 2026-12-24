"""Evaluation harness comparing dense-only, hybrid RRF, and lineage-aware reranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from circulartrace.retrieval import CircularRetriever


def evaluate_mode(retriever: CircularRetriever, qa_pairs: list[dict[str, Any]], mode: str, top_k: int = 3) -> dict[str, Any]:
    hits = 0
    mrr_sum = 0.0
    stale_leaks = 0
    stale_denom = 0
    fact_hits = 0
    fact_total = 0

    for qa in qa_pairs:
        results = retriever.search(qa["question"], top_k=top_k, mode=mode, exclude_stale=(mode == "hybrid_lineage"))
        ids = [r["id"] for r in results]
        expected = set(qa["expected_active_ids"])
        forbidden = set(qa.get("forbidden_stale_ids", []))

        # Recall@K & MRR
        found_rank = None
        for rank, rid in enumerate(ids, start=1):
            if rid in expected:
                found_rank = rank
                break
        if found_rank is not None:
            hits += 1
            mrr_sum += 1.0 / found_rank

        # Stale-clause leakage rate (for queries that have superseded counterparts)
        if forbidden:
            stale_denom += 1
            if any(rid in forbidden for rid in ids):
                stale_leaks += 1

        # Groundedness proxy: required factual phrases present in retrieved context
        combined_text = " ".join(r["text"].lower() for r in results)
        for phrase in qa.get("must_mention", []):
            fact_total += 1
            if phrase.lower() in combined_text:
                fact_hits += 1

    n = max(len(qa_pairs), 1)
    return {
        f"recall_at_{top_k}": round(hits / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "stale_clause_leak_rate": round(stale_leaks / max(stale_denom, 1), 4),
        "citation_fact_coverage": round(fact_hits / max(fact_total, 1), 4),
    }


def run_benchmark(
    circulars_path: Path | str = "data/circulars.json",
    qa_path: Path | str = "data/eval_qa.json",
    top_k: int = 3,
    output_path: Path | str = "artifacts/eval_report.json",
) -> dict[str, Any]:
    circulars = json.loads(Path(circulars_path).read_text())
    qa_pairs = json.loads(Path(qa_path).read_text())
    retriever = CircularRetriever(circulars)

    report = {
        "n_circulars": len(circulars),
        "n_qa_pairs": len(qa_pairs),
        "top_k": top_k,
        "modes": {
            "dense_only": evaluate_mode(retriever, qa_pairs, mode="dense_only", top_k=top_k),
            "hybrid_rrf": evaluate_mode(retriever, qa_pairs, mode="hybrid_rrf", top_k=top_k),
            "hybrid_lineage": evaluate_mode(retriever, qa_pairs, mode="hybrid_lineage", top_k=top_k),
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--circulars", default="data/circulars.json")
    parser.add_argument("--qa", default="data/eval_qa.json")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out", default="artifacts/eval_report.json")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.circulars, args.qa, args.top_k, args.out), indent=2))


if __name__ == "__main__":
    main()
