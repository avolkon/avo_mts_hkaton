#!/usr/bin/env python
"""Генерация markdown-отчётов из artifacts/metrics/*.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "artifacts" / "metrics"
REPORTS = ROOT / "reports"


def _load(name: str) -> dict:
    p = METRICS / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def write_intent_report(summary: dict, eval_suite: dict) -> None:
    lines = [
        "# Intent report",
        "",
        "Числа из `artifacts/metrics/summary.json` и `eval_suite.json`.",
        "",
        "## Test (silver labels)",
        "",
        f"- Intent macro-F1: **{eval_suite.get('intent_test', {}).get('macro_f1', 'n/a')}** "
        f"(95% CI {eval_suite.get('intent_test', {}).get('ci95_low')}–"
        f"{eval_suite.get('intent_test', {}).get('ci95_high')})",
        f"- Sub-intent macro-F1: **{eval_suite.get('sub_intent_test', {}).get('macro_f1', 'n/a')}**",
        f"- Baseline test intent (summary): **{summary.get('test_intent_macro_f1_baseline', 'n/a')}**",
        "",
    ]
    (REPORTS / "intent_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_summary(eval_suite: dict, summary: dict) -> None:
    lines = [
        "# Summary metrics",
        "",
        "| Block | Metric | Value |",
        "|-------|--------|-------|",
        f"| Intent (test) | macro-F1 | {eval_suite.get('intent_test', {}).get('macro_f1')} |",
        f"| Sub-intent (test) | macro-F1 | {eval_suite.get('sub_intent_test', {}).get('macro_f1')} |",
        f"| NER (test) | entity F1 | {eval_suite.get('ner_test', {}).get('f1')} |",
        f"| Sentiment (test) | macro-F1 | {eval_suite.get('sentiment_urgency_test', {}).get('sentiment_macro_f1')} |",
        f"| Urgency (test) | macro-F1 | {eval_suite.get('sentiment_urgency_test', {}).get('urgency_macro_f1')} |",
        f"| Retrieval test | Recall@5 | {eval_suite.get('retrieval_test', {}).get('recall@5')} |",
        f"| Generation | groundedness | {eval_suite.get('generation', {}).get('groundedness')} |",
        "",
        f"Train intent macro-F1 (val): {summary.get('intent', {}).get('val', {}).get('macro_f1')}",
        "",
    ]
    (REPORTS / "summary_metrics.md").write_text("\n".join(lines), encoding="utf-8")


def write_generation_eval(eval_suite: dict) -> None:
    g = eval_suite.get("generation", {})
    lines = [
        "# Generation evaluation",
        "",
        f"- Draft rate: {g.get('draft_rate')}",
        f"- Refusal rate: {g.get('refusal_rate')}",
        f"- Groundedness (step-level): {g.get('groundedness')}",
        "",
        "Рубрика 0/1/2 по человеческим меткам: см. `data/gold/generation_human_labels.csv` (шаблон).",
        "",
    ]
    (REPORTS / "generation_eval.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = _load("summary.json")
    eval_suite = _load("eval_suite.json")
    write_intent_report(summary, eval_suite)
    write_summary(eval_suite, summary)
    write_generation_eval(eval_suite)
    ret = eval_suite.get("retrieval_test", {})
    (REPORTS / "retrieval_report.md").write_text(
        "# Retrieval report\n\n"
        f"Recall@1={ret.get('recall@1')}, Recall@5={ret.get('recall@5')}, "
        f"MRR@10={ret.get('mrr@10')}, nDCG@5={ret.get('ndcg@5')}\n",
        encoding="utf-8",
    )
    print("Reports written to reports/")


if __name__ == "__main__":
    main()