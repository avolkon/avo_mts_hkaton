"""Кластерный бутстреп для доверительных интервалов метрик."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def cluster_bootstrap_ci(
    y_true: list,
    y_pred: list,
    groups: list,
    metric_fn: Callable[[list, list], float],
    n_bootstrap: int = 500,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Возвращает (point, ci_low, ci_high) при ресемплинге групп."""
    rng = np.random.default_rng(seed)
    group_ids = list(dict.fromkeys(groups))
    by_group: dict = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)

    point = metric_fn(y_true, y_pred)
    scores = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
        idx = []
        for g in sampled:
            idx.extend(by_group[g])
        yt = [y_true[i] for i in idx]
        yp = [y_pred[i] for i in idx]
        if len(yt) < 2:
            continue
        scores.append(metric_fn(yt, yp))
    if not scores:
        return point, point, point
    low, high = np.percentile(scores, [2.5, 97.5])
    return point, float(low), float(high)