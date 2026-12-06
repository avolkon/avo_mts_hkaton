#!/usr/bin/env python
"""Обучение baseline-моделей и отчёт метрик."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import macro_f1  # noqa: E402
from src.eval.test_guard import load_test_labels  # noqa: E402
from src.models.intent_baseline import save_baseline, train_intent_baseline  # noqa: E402
from src.models.sentiment_urgency import save_models, train_sentiment_urgency  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    interim = ROOT / "data" / "interim"
    train_df = pd.read_parquet(interim / "train.parquet")
    test_df = pd.read_parquet(interim / "test.parquet")

    val_fold = train_df[train_df["fold"] == 0]
    tr_df = train_df[train_df["fold"] != 0]
    if tr_df.empty:
        tr_df = train_df
        val_fold = test_df.head(200)

    intent_dir = ROOT / "artifacts" / "intent" / "baseline"
    pipe, intent_metrics = train_intent_baseline(tr_df, val_fold, label_col="intent")
    save_baseline(pipe, intent_metrics, intent_dir)
    sub_pipe, sub_metrics = train_intent_baseline(tr_df, val_fold, label_col="sub_intent")
    save_baseline(
        sub_pipe,
        sub_metrics,
        intent_dir,
        model_name="sub_intent_baseline.joblib",
        metrics_name="sub_intent_metrics.json",
    )

    sent, urg, su_metrics = train_sentiment_urgency(tr_df)
    save_models(sent, urg, su_metrics, ROOT / "artifacts" / "su")

    test_pred = pipe.predict(
        (test_df["context"].fillna("") + " " + test_df["text"]).tolist()
    )
    test_f1 = macro_f1(test_df["intent"], test_pred)

    test_sub = macro_f1(
        test_df["sub_intent"],
        sub_pipe.predict((test_df["context"].fillna("") + " " + test_df["text"]).tolist()),
    )
    metrics = {
        "intent": intent_metrics,
        "sub_intent": sub_metrics,
        "sentiment_urgency": su_metrics,
        "test_intent_macro_f1_baseline": test_f1,
        "test_sub_intent_macro_f1_baseline": test_sub,
    }
    metrics_dir = ROOT / "artifacts" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    _ = load_test_labels(
        "T1",
        ROOT / "data" / "splits" / "test_labels.parquet",
        ROOT / "artifacts" / "test_access_log.jsonl",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()