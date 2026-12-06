"""Метрики классификации и retrieval."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import f1_score, classification_report


def macro_f1(y_true: Iterable, y_pred: Iterable, labels: list | None = None) -> float:
    return float(
        f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    )


def classification_report_dict(
    y_true: Iterable, y_pred: Iterable, labels: list | None = None
) -> dict:
    return classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True)


def recall_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(ranked[:k])
    return len(relevant & top) / len(relevant)


def hit_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(ranked[:k])
    return 1.0 if relevant & top else 0.0


def mrr_at_k(relevant: set[str], ranked: list[str], k: int = 10) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: set[str], ranked: list[str], k: int = 5) -> float:
    dcg = 0.0
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            dcg += 1.0 / np.log2(i + 1)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0