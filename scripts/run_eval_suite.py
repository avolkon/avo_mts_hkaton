#!/usr/bin/env python
"""Полный прогон метрик: intent, NER, SU, retrieval, generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.bootstrap import cluster_bootstrap_ci  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    hit_at_k,
    macro_f1,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from src.eval.ner_metrics import entity_f1  # noqa: E402
from src.eval.test_guard import load_test_labels  # noqa: E402
from src.generation.guardrail import build_draft  # noqa: E402
from src.models.intent_baseline import _ensure_full_text  # noqa: E402
from src.models.ner import extract_entities_rules  # noqa: E402
from src.pipeline import TriagePipeline  # noqa: E402
from src.retrieval.hybrid import KnowledgeIndex  # noqa: E402


def eval_classification(df, pipe, label_col: str) -> dict:
    df = _ensure_full_text(df, "full_text")
    pred = pipe.predict(df["full_text"]).tolist()
    yt = df[label_col].tolist()
    groups = df["dialog_id"].tolist()
    point, lo, hi = cluster_bootstrap_ci(yt, pred, groups, macro_f1, n_bootstrap=300)
    return {
        "macro_f1": point,
        "ci95_low": lo,
        "ci95_high": hi,
        "n": len(df),
        "label_source": df["label_source"].iloc[0] if "label_source" in df else "unknown",
    }


def eval_retrieval(path: Path, index: KnowledgeIndex, k_values: list[int]) -> dict:
    queries = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            queries.append(json.loads(line))
    answerable = [q for q in queries if q.get("answerable", True)]
    metrics = {f"recall@{k}": [] for k in k_values}
    metrics.update({f"hit@{k}": [] for k in k_values})
    mrr, ndcg = [], []
    for q in answerable:
        rel = set(q.get("relevant_doc_ids", []))
        if not rel:
            continue
        bm = index.bm25_search(q["text"], top_k=max(k_values))
        # BM25-only в eval suite для воспроизводимости без загрузки e5 на каждый запрос
        merged = [d for d, _ in bm]
        for k in k_values:
            metrics[f"recall@{k}"].append(recall_at_k(rel, merged, k))
            metrics[f"hit@{k}"].append(hit_at_k(rel, merged, k))
        mrr.append(mrr_at_k(rel, merged, 10))
        ndcg.append(ndcg_at_k(rel, merged, 5))
    out = {"n_answerable": len(answerable), "n_total": len(queries)}
    for k in k_values:
        out[f"recall@{k}"] = float(sum(metrics[f"recall@{k}"]) / max(len(metrics[f"recall@{k}"]), 1))
        out[f"hit@{k}"] = float(sum(metrics[f"hit@{k}"]) / max(len(metrics[f"hit@{k}"]), 1))
    out["mrr@10"] = float(sum(mrr) / max(len(mrr), 1))
    out["ndcg@5"] = float(sum(ndcg) / max(len(ndcg), 1))
    return out


def eval_generation(test_df: pd.DataFrame, pipeline: TriagePipeline) -> dict:
    refused = draft = 0
    grounded_steps = total_steps = 0
    for _, row in test_df.head(150).iterrows():
        r = pipeline.predict(row["text"], row.get("context", ""))
        if r["draft"]["status"] == "refused":
            refused += 1
        else:
            draft += 1
            for s in r["draft"].get("steps", []):
                total_steps += 1
                if s.get("grounded"):
                    grounded_steps += 1
    return {
        "n": min(150, len(test_df)),
        "draft_rate": draft / max(draft + refused, 1),
        "refusal_rate": refused / max(draft + refused, 1),
        "groundedness": grounded_steps / max(total_steps, 1),
    }


def main() -> None:
    metrics_dir = ROOT / "artifacts" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    interim = ROOT / "data" / "interim"
    test_df = pd.read_parquet(interim / "test.parquet")
    _ = load_test_labels(
        "T1",
        ROOT / "data" / "splits" / "test_labels.parquet",
        ROOT / "artifacts" / "test_access_log.jsonl",
    )

    base = ROOT / "artifacts" / "intent" / "baseline"
    intent_pipe = joblib.load(base / "intent_baseline.joblib")
    sub_path = base / "sub_intent_baseline.joblib"
    sub_pipe = joblib.load(sub_path) if sub_path.exists() else intent_pipe

    intent_test = eval_classification(test_df, intent_pipe, "intent")
    sub_test = eval_classification(test_df, sub_pipe, "sub_intent")

    pred_ents = [extract_entities_rules(t) for t in test_df["text"]]
    true_ents = test_df["entities"].tolist()
    ner = entity_f1(true_ents, pred_ents)

    sent = joblib.load(ROOT / "artifacts" / "su" / "sentiment.joblib")
    urg = joblib.load(ROOT / "artifacts" / "su" / "urgency.joblib")
    full = _ensure_full_text(test_df, "full_text")
    su = {
        "sentiment_macro_f1": macro_f1(
            test_df["sentiment"], sent.predict(full["full_text"])
        ),
        "urgency_macro_f1": macro_f1(test_df["urgency"], urg.predict(full["full_text"])),
    }

    index = KnowledgeIndex.from_jsonl(ROOT / "kb" / "articles.jsonl", embedding_model=None)
    ret_dev = eval_retrieval(ROOT / "data" / "gold" / "retrieval_dev.jsonl", index, [1, 3, 5, 10])
    ret_test = eval_retrieval(ROOT / "data" / "gold" / "retrieval_test.jsonl", index, [1, 3, 5, 10])

    pipeline = TriagePipeline()
    gen = eval_generation(test_df, pipeline)

    bundle = {
        "intent_test": intent_test,
        "sub_intent_test": sub_test,
        "ner_test": ner,
        "sentiment_urgency_test": su,
        "retrieval_dev": ret_dev,
        "retrieval_test": ret_test,
        "generation": gen,
    }
    with (metrics_dir / "eval_suite.json").open("w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    for event, key in [("T2", "ner"), ("T3", "su"), ("T4", "retrieval"), ("T5", "generation")]:
        load_test_labels(
            event,  # type: ignore[arg-type]
            ROOT / "data" / "splits" / "test_labels.parquet",
            ROOT / "artifacts" / "test_access_log.jsonl",
        )
    print(json.dumps(bundle, indent=2))


if __name__ == "__main__":
    main()