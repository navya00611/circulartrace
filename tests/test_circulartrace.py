import json
from pathlib import Path

from fastapi.testclient import TestClient

from circulartrace.api import _STATE, app
from circulartrace.eval import run_benchmark
from circulartrace.graph import AmendmentGraph
from circulartrace.train_reranker import mine_hard_negative_triples

ROOT = Path(__file__).resolve().parents[1]


def test_amendment_graph_marks_superseded_stale():
    circulars = json.loads((ROOT / "data/circulars.json").read_text())
    graph = AmendmentGraph(circulars)
    assert graph.is_active("RBI-DNBR-2020-092") is False
    assert graph.latest_replacement("RBI-DNBR-2020-092") == "RBI-DOR-2023-041"
    assert graph.is_active("RBI-DOR-2023-041") is True
    assert graph.is_active("GST-INV-2021-009") is False
    assert graph.latest_replacement("GST-INV-2021-009") == "GST-INV-2023-031"


def test_hybrid_lineage_blocks_stale_citations(tmp_path):
    report = run_benchmark(
        circulars_path=ROOT / "data/circulars.json",
        qa_path=ROOT / "data/eval_qa.json",
        top_k=3,
        output_path=tmp_path / "eval.json",
    )
    hl = report["modes"]["hybrid_lineage"]
    assert hl["stale_clause_leak_rate"] == 0.0
    assert hl["recall_at_3"] >= 0.85


def test_hard_negative_miner():
    circulars = json.loads((ROOT / "data/circulars.json").read_text())
    qa = json.loads((ROOT / "data/eval_qa.json").read_text())
    triples = mine_hard_negative_triples(circulars, qa)
    assert len(triples) >= 10
    assert any(t["negative_is_stale"] for t in triples)


def test_api_query_and_lineage(monkeypatch):
    monkeypatch.setenv("CIRCULARTRACE_DATA", str(ROOT / "data/circulars.json"))
    _STATE.clear()
    client = TestClient(app)

    assert client.get("/health").json()["n_circulars"] == 20
    q = client.post("/query", json={"question": "What is the DLG cap for digital lending LSPs?", "top_k": 2})
    assert q.status_code == 200
    assert q.json()["citations"][0]["id"] == "RBI-DOR-2023-041"

    lin = client.get("/lineage/RBI-DNBR-2020-092")
    assert lin.status_code == 200
    assert lin.json()["latest_active_id"] == "RBI-DOR-2023-041"
