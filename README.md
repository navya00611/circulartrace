# CircularTrace — Regulatory Circular QA & Amendment Lineage Engine

Hybrid retrieval and amendment-graph QA engine for Indian financial regulatory circulars (**RBI, SEBI, GST**). Designed around a real compliance failure mode: standard vector search happily cites **superseded** circulars that sound semantically identical to current law.

## Key Features
- **Amendment Lineage DAG (`graph.py`):** Parses `supersedes`, `repeals`, `amends`, and `clarifies` relations into a NetworkX DAG to compute active status and forward replacement chains.
- **Hybrid Retrieval (`retrieval.py`):** Sparse **BM25** + dense vector search fused with **Reciprocal Rank Fusion (RRF)**, plus exact-bigram/recency reranking and optional `BAAI/bge-base-en-v1.5` SentenceTransformers backend.
- **Hard-Negative Pair Miner & LoRA Recipe (`train_reranker.py`):** Mines `(question, active_circular, superseded_circular)` triples directly from the amendment graph for cross-encoder and LoRA (`Qwen2.5-3B-Instruct`) fine-tuning.
- **Evaluation Harness (`eval.py`):** Benchmarks `dense_only` vs. `hybrid_rrf` vs. `hybrid_lineage` on `Recall@3`, `MRR`, `stale_clause_leak_rate`, and required factual phrase coverage.
- **FastAPI Service (`api.py`):** `/health`, `/query`, `/lineage/{circular_id}`, and `/ingest`.

## Verified Local Benchmark (`data/circulars.json` + `data/eval_qa.json`)
Measured offline on the included 20-circular demonstration corpus (12 labeled QA pairs, `top_k=3`) using `PYTHONPATH=src python3 -m circulartrace.eval`:

| Mode | Recall@3 | MRR | Stale-Clause Leak Rate | Fact Coverage |
|---|---:|---:|---:|---:|
| `dense_only` | 1.0000 | 0.9167 | 1.0000 | 1.0000 |
| `hybrid_rrf` | 1.0000 | 0.9583 | 1.0000 | 1.0000 |
| `hybrid_lineage` | **1.0000** | **1.0000** | **0.0000** | **1.0000** |

> *Note:* The bundled corpus is a compact demonstration dataset showcasing real RBI/SEBI/GST amendment mechanics (`DLG`, `V-CIP`, `GST e-invoicing`, `BRSR Core`, `SEBI retail algo API`). Swap in full scraped PDFs via `POST /ingest` and enable `[hf]` / `[qdrant]` extras for large-scale production indexing.

## Quickstart
```bash
python -m pip install -e ".[dev]"
pytest -v

# Run ablation benchmark & mine hard-negative triples
PYTHONPATH=src python3 -m circulartrace.eval --out artifacts/eval_report.json
PYTHONPATH=src python3 -m circulartrace.train_reranker --out artifacts/mined_triples.json

# Serve API
uvicorn circulartrace.api:app --host 0.0.0.0 --port 8001
```
