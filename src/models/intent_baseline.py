"""TF-IDF baseline для intent/sub-intent."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import FeatureUnion, Pipeline

from src.eval.metrics import macro_f1
from src.utils.seed import set_seed


def _build_pipeline() -> Pipeline:
    word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=15_000
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, max_features=10_000
    )
    features = FeatureUnion([("word", word), ("char", char)])
    clf = LogisticRegression(
        class_weight="balanced", max_iter=400, solver="lbfgs", C=1.0, random_state=42
    )
    return Pipeline([("tfidf", features), ("clf", clf)])


def _ensure_full_text(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    if text_col in df.columns:
        return df
    out = df.copy()
    out[text_col] = out["context"].fillna("") + " " + out["text"]
    return out


def train_intent_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    text_col: str = "full_text",
    label_col: str = "intent",
) -> tuple[Pipeline, dict]:
    set_seed(42)
    train_df = _ensure_full_text(train_df, text_col)
    pipe = _build_pipeline()
    pipe.fit(train_df[text_col], train_df[label_col])
    metrics = {}
    for split_name, frame in [("train", train_df), ("val", val_df)]:
        if frame is None or frame.empty:
            continue
        frame = _ensure_full_text(frame, text_col)
        pred = pipe.predict(frame[text_col])
        metrics[split_name] = {
            "macro_f1": macro_f1(frame[label_col], pred),
            "report": classification_report(
                frame[label_col], pred, zero_division=0, output_dict=True
            ),
        }
    return pipe, metrics


def save_baseline(
    pipe: Pipeline,
    metrics: dict,
    out_dir: Path,
    model_name: str = "intent_baseline.joblib",
    metrics_name: str = "metrics.json",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_dir / model_name)
    with (out_dir / metrics_name).open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_baseline(path: Path) -> Pipeline:
    return joblib.load(path)