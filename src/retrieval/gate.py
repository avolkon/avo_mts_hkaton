"""Answerability gate для retrieval."""

from __future__ import annotations


def answerability_score(top_dense: float, top_bm25: float) -> float:
    """Нормализованный скор уверенности (эвристика для dev)."""
    bm = min(top_bm25 / 15.0, 1.0) if top_bm25 > 0 else 0.0
    de = max(min(top_dense, 1.0), 0.0)
    return 0.5 * bm + 0.5 * de


def is_answerable(score: float, threshold: float = 0.35) -> bool:
    return score >= threshold