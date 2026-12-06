#!/usr/bin/env python
"""Создание ноутбуков 01–10 (тонкий слой над src/)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

NOTEBOOKS = {
    "01_eda.ipynb": "EDA рабочей выборки",
    "03_intent_transformer.ipynb": "Fine-tune distilroberta (опционально)",
    "04_ner.ipynb": "NER rules evaluation",
    "05_sentiment_urgency.ipynb": "Sentiment / urgency baselines",
    "06_kb_build_qc.ipynb": "KB build and schema QC",
    "07_retrieval_eval.ipynb": "Retrieval Recall@k",
    "08_generation_eval.ipynb": "Generation groundedness",
    "09_final_report.ipynb": "Сводка метрик",
    "10_demo.ipynb": "Демо-сценарии",
}


def cell(code: str, title: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [f"# @title {title}\n", code],
    }


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def scaffold(name: str, desc: str) -> None:
    imports = (
        "import json\nfrom pathlib import Path\n"
        f"ROOT = Path('..').resolve()\n# {desc}\n"
    )
    body = {
        "cells": [
            md(f"# {name}\n\n{desc}"),
            cell(imports, "Импорты"),
            cell(
                f"print((ROOT / 'artifacts/metrics/eval_suite.json').exists())\n",
                "Проверка артефактов",
            ),
            md("## Вывод\n\nАртефакты метрик должны существовать после `make reproduce` и `make eval`."),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (NB / name).write_text(json.dumps(body, indent=1), encoding="utf-8")


def main() -> None:
    NB.mkdir(parents=True, exist_ok=True)
    for fname, desc in NOTEBOOKS.items():
        if not (NB / fname).exists():
            scaffold(fname, desc)
    print("Notebooks ok")


if __name__ == "__main__":
    main()