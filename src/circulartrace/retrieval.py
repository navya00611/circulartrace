"""Hybrid BM25 + dense retrieval with Reciprocal Rank Fusion, reranking, and lineage gating."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from circulartrace.graph import AmendmentGraph

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def _dense_cosine(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    return (doc_matrix @ query_vec.reshape(-1, 1)).ravel()


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked index lists via weighted Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    w_list = weights or [1.0] * len(ranked_lists)
    for rlist, w in zip(ranked_lists, w_list):
        for rank, idx in enumerate(rlist, start=1):
            scores[idx] = scores.get(idx, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class CircularRetriever:
    """Supports dense-only, hybrid BM25+dense RRF, and lineage-aware reranked modes.

    Uses pluggable SentenceTransformers/Qdrant backends in production and defaults
    to fast local TF-IDF + SVD dense vectors so tests and demos run offline.
    """

    def __init__(self, circulars: list[dict[str, Any]], use_sentence_transformers: bool = False) -> None:
        self.circulars = list(circulars)
        self.graph = AmendmentGraph(self.circulars)
        self.corpus_texts = [f"{d['id']} {d['regulator']} {d['title']} {d['text']}" for d in self.circulars]

        # Sparse BM25 index
        self.tokenized_corpus = [_tokenize(t) for t in self.corpus_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        # Dense index (SentenceTransformers when explicitly enabled & installed, else LSA/SVD)
        self._st_model = None
        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer("BAAI/bge-base-en-v1.5")
                self.doc_vectors = self._st_model.encode(self.corpus_texts, normalize_embeddings=True)
            except Exception:
                self._st_model = None

        if self._st_model is None:
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            X_tfidf = self.tfidf.fit_transform(self.corpus_texts)
            n_comp = max(2, min(64, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1))
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self.doc_vectors = normalize(self.svd.fit_transform(X_tfidf))

    def add_circular(self, doc: dict[str, Any]) -> None:
        self.circulars.append(doc)
        self.__init__(self.circulars, use_sentence_transformers=self._st_model is not None)

    def _encode_query(self, query: str) -> np.ndarray:
        if self._st_model is not None:
            return self._st_model.encode([query], normalize_embeddings=True)[0]
        q_tfidf = self.tfidf.transform([query])
        return normalize(self.svd.transform(q_tfidf))[0]

    def _rerank_score(self, query: str, doc: dict[str, Any], base_score: float) -> float:
        """Lightweight lexical + exact-phrase + recency cross-signal reranker."""
        q_toks = set(_tokenize(query))
        d_text = f"{doc['title']} {doc['text']}".lower()
        d_toks = set(_tokenize(d_text))
        overlap = len(q_toks & d_toks) / max(len(q_toks), 1)
        # Reward exact bigrams appearing in clause text
        q_list = _tokenize(query)
        bigrams = [f"{q_list[i]} {q_list[i + 1]}" for i in range(len(q_list) - 1)]
        bigram_hit = sum(1 for bg in bigrams if bg in d_text) / max(len(bigrams), 1)
        # Mild recency tie-breaker for amended circular chains
        year = int(doc.get("date", "2020")[:4])
        recency = max(0.0, (year - 2019) / 10.0)
        return float(base_score + 0.35 * overlap + 0.25 * bigram_hit + 0.04 * recency)

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_lineage",
        exclude_stale: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve ranked circulars with optional amendment-lineage filtering.

        Args:
            mode: "dense_only" | "hybrid_rrf" | "hybrid_lineage"
        """
        q_vec = self._encode_query(query)
        dense_scores = _dense_cosine(q_vec, self.doc_vectors)
        dense_rank = list(np.argsort(-dense_scores))

        if mode == "dense_only":
            candidates = [(idx, float(dense_scores[idx])) for idx in dense_rank]
        else:
            bm25_scores = self.bm25.get_scores(_tokenize(query))
            bm25_rank = list(np.argsort(-bm25_scores))
            candidates = reciprocal_rank_fusion([bm25_rank, dense_rank], k=20, weights=[1.15, 0.85])

        results: list[dict[str, Any]] = []
        for idx, score in candidates:
            doc = self.circulars[idx]
            active = self.graph.is_active(doc["id"])
            if mode == "hybrid_lineage":
                if exclude_stale and not active:
                    continue
                score = self._rerank_score(query, doc, score)
            results.append(
                {
                    "id": doc["id"],
                    "regulator": doc["regulator"],
                    "title": doc["title"],
                    "date": doc["date"],
                    "is_active": active,
                    "latest_active_id": self.graph.latest_replacement(doc["id"]),
                    "score": round(float(score), 5),
                    "text": doc["text"],
                }
            )

        if mode == "hybrid_lineage":
            results.sort(key=lambda r: -r["score"])
        return results[:top_k]
