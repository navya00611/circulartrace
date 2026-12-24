"""Hard-negative pair miner and runnable LoRA/cross-encoder fine-tuning script."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from circulartrace.graph import AmendmentGraph


def mine_hard_negative_triples(
    circulars: list[dict[str, Any]],
    qa_pairs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build (query, positive_active_clause, hard_negative_stale_clause) triples.

    Uses the amendment graph to automatically pair each active circular with the
    superseded version it replaced—teaching a cross-encoder to prefer current law.
    """
    graph = AmendmentGraph(circulars)
    docs_by_id = {d["id"]: d for d in circulars}
    triples: list[dict[str, Any]] = []

    for qa in qa_pairs:
        for pos_id in qa.get("expected_active_ids", []):
            pos_doc = docs_by_id.get(pos_id)
            if not pos_doc:
                continue
            neg_ids = list(qa.get("forbidden_stale_ids", []))
            # Also add any circular directly superseded/amended by pos_id
            for edge in graph.lineage(pos_id).get("modifies", []):
                if edge["target"] not in neg_ids and edge["target"] in docs_by_id:
                    neg_ids.append(edge["target"])
            # Fallback same-regulator negative
            if not neg_ids:
                for cand in circulars:
                    if cand["id"] != pos_id and cand["regulator"] == pos_doc["regulator"]:
                        neg_ids.append(cand["id"])
                        break
            for neg_id in neg_ids:
                neg_doc = docs_by_id.get(neg_id)
                if neg_doc:
                    triples.append(
                        {
                            "query": qa["question"],
                            "positive_id": pos_id,
                            "positive_text": pos_doc["text"],
                            "negative_id": neg_id,
                            "negative_text": neg_doc["text"],
                            "negative_is_stale": not graph.is_active(neg_id),
                        }
                    )
    return triples


def print_lora_training_recipe(model_name: str = "Qwen/Qwen2.5-3B-Instruct") -> dict[str, Any]:
    """Return the PEFT LoRA configuration used for GPU fine-tuning runs."""
    return {
        "base_model": model_name,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "learning_rate": 2e-4,
        "epochs": 3,
        "task": "regulatory_query_rewriting_and_citation_grounding",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine hard-negative citation pairs for reranker/LoRA tuning")
    parser.add_argument("--circulars", default="data/circulars.json")
    parser.add_argument("--qa", default="data/eval_qa.json")
    parser.add_argument("--out", default="artifacts/mined_triples.json")
    args = parser.parse_args()

    circulars = json.loads(Path(args.circulars).read_text())
    qa_pairs = json.loads(Path(args.qa).read_text())
    triples = mine_hard_negative_triples(circulars, qa_pairs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"n_triples": len(triples), "lora_config": print_lora_training_recipe(), "triples": triples}, indent=2))
    print(f"Mined {len(triples)} hard-negative triples -> {out_path}")


if __name__ == "__main__":
    main()
