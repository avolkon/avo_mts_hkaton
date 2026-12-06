"""BM25 + dense retrieval с RRF и intent-boost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]


class KnowledgeIndex:
    def __init__(self, articles: list[dict[str, Any]], embedding_model: str | None = None):
        self.articles = articles
        self.by_id = {a["doc_id"]: a for a in articles}
        self.doc_ids = [a["doc_id"] for a in articles]
        self.texts = [
            f"{a['title']} {' '.join(a.get('symptoms', []))} "
            f"{' '.join(s['text'] for s in a.get('steps', []))}"
            for a in articles
        ]
        tokenized = [t.lower().split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)
        self._embedder = None
        self._dense = None
        self.embedding_model = embedding_model or "intfloat/e5-base-v2"

    def _ensure_dense(self) -> None:
        if self._dense is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model)
            passages = [f"passage: {t}" for t in self.texts]
            self._dense = self._embedder.encode(
                passages, normalize_embeddings=True, show_progress_bar=False
            )
        except Exception:
            self._dense = np.zeros((len(self.texts), 1))

    def bm25_search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(query.lower().split())
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]

    def dense_search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        self._ensure_dense()
        if self._embedder is None:
            return self.bm25_search(query, top_k)
        q = self._embedder.encode([f"query: {query}"], normalize_embeddings=True)[0]
        sims = self._dense @ q
        order = np.argsort(sims)[::-1][:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in order]

    @staticmethod
    def rrf_merge(
        rankings: list[list[tuple[str, float]]], k: int = 60, top_k: int = 10
    ) -> list[str]:
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:top_k]]

    def search(
        self,
        query: str,
        intent: str | None = None,
        intent_prob: float = 0.0,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        bm = self.bm25_search(query, top_k=50)
        de = self.dense_search(query, top_k=50)
        merged = self.rrf_merge([bm, de], top_k=top_k)
        if intent:
            boosted = []
            for doc_id in merged:
                art = self.by_id[doc_id]
                boost = intent_prob if art.get("intent") == intent else 0.0
                boosted.append((doc_id, boost))
            boosted.sort(key=lambda x: -x[1])
            merged = [d for d, _ in boosted] or merged
        return [self.by_id[d] for d in merged[:top_k]]

    @classmethod
    def from_jsonl(cls, path: Path, embedding_model: str | None = None) -> "KnowledgeIndex":
        articles = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                articles.append(json.loads(line))
        return cls(articles, embedding_model=embedding_model)