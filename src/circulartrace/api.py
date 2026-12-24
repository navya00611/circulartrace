"""FastAPI service for CircularTrace regulatory circular QA and lineage inspection."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from circulartrace.retrieval import CircularRetriever

app = FastAPI(title="CircularTrace Regulatory QA Engine", version="0.1.0")

_STATE: dict[str, CircularRetriever] = {}


def _get_retriever() -> CircularRetriever:
    if "retriever" not in _STATE:
        data_path = Path(os.getenv("CIRCULARTRACE_DATA", "data/circulars.json"))
        if not data_path.exists():
            raise HTTPException(status_code=503, detail=f"Corpus not found at {data_path}")
        circulars = json.loads(data_path.read_text())
        _STATE["retriever"] = CircularRetriever(circulars)
    return _STATE["retriever"]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(3, ge=1, le=10)
    mode: str = "hybrid_lineage"
    exclude_stale: bool = True


class CircularInput(BaseModel):
    id: str
    regulator: str
    title: str
    date: str
    topic: str = "general"
    text: str


@app.get("/health")
def health() -> dict[str, Any]:
    r = _get_retriever()
    return {"status": "ok", "n_circulars": len(r.circulars)}


@app.post("/query")
def query_circulars(req: QueryRequest) -> dict[str, Any]:
    r = _get_retriever()
    hits = r.search(req.question, top_k=req.top_k, mode=req.mode, exclude_stale=req.exclude_stale)
    answer = (
        f"Based on active circular {hits[0]['id']} ({hits[0]['date']}): {hits[0]['text']}"
        if hits
        else "No matching active circular found."
    )
    return {"question": req.question, "answer": answer, "citations": hits}


@app.get("/lineage/{circular_id}")
def get_lineage(circular_id: str) -> dict[str, Any]:
    r = _get_retriever()
    info = r.graph.lineage(circular_id)
    if not info.get("found"):
        raise HTTPException(status_code=404, detail=f"Circular {circular_id} not found")
    return info


@app.post("/ingest")
def ingest_circular(doc: CircularInput) -> dict[str, Any]:
    r = _get_retriever()
    r.add_circular(doc.model_dump())
    return {"status": "indexed", "id": doc.id, "total_circulars": len(r.circulars)}
