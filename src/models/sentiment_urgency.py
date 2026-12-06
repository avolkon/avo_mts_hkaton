"""Классификация sentiment и urgency (TF-IDF + LR)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.eval.metrics import macro_f1
from src.utils.seed import set_seed


def _pipe() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30_000, sublinear_tf=True)),
            (
                "clf",
                LogisticRegression(class_weight="balanced", max_iter=1500, random_state=42),
            ),
        ]
    )


def train_sentiment_urgency(train_df: pd.DataFrame) -> tuple[Pipeline, Pipeline, dict]:
    set_seed(42)
    text = train_df["context"].fillna("") + " " + train_df["text"]
    sent_pipe = _pipe()
    urg_pipe = _pipe()
    sent_pipe.fit(text, train_df["sentiment"])
    urg_pipe.fit(text, train_df["urgency"])
    metrics = {
        "sentiment_macro_f1_train": macro_f1(
            train_df["sentiment"], sent_pipe.predict(text)
        ),
        "urgency_macro_f1_train": macro_f1(train_df["urgency"], urg_pipe.predict(text)),
    }
    return sent_pipe, urg_pipe, metrics


def save_models(sent: Pipeline, urg: Pipeline, metrics: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(sent, out_dir / "sentiment.joblib")
    joblib.dump(urg, out_dir / "urgency.joblib")
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)