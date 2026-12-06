#!/usr/bin/env python
"""Аудит корпуса: схема, хеши, базовые счётчики (SUPP полностью, MAIN — выборочно)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PASSPORT = {
    "MAIN_sha256": "db797a025288669a9291073d1dd9add96b11dfef2f45764032889244be87aeb9",
    "SUPP_sha256": "57afa862946abb74492556784b18369ee1bd0086d4e525f8f01b0a09359ff9b2",
    "SUPP_rows": 122149,
}


def sha256_file(path: Path, bufsize: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    data = ROOT / "data"
    main_path = data / "telecom_200k.csv"
    supp_path = data / "telecom_corpus_supplimental.csv"
    checks = {
        "main_sha256_match": sha256_file(main_path) == PASSPORT["MAIN_sha256"],
        "supp_sha256_match": sha256_file(supp_path) == PASSPORT["SUPP_sha256"],
    }
    supp = pd.read_csv(supp_path, dtype=str, keep_default_na=False)
    checks["supp_row_count"] = len(supp)
    checks["supp_row_count_match"] = len(supp) == PASSPORT["SUPP_rows"]
    checks["columns"] = list(supp.columns) == [
        "conversation_id",
        "speaker",
        "date_time",
        "text",
    ]
    main_head = pd.read_csv(main_path, dtype=str, keep_default_na=False, nrows=5000)
    checks["main_sample_dialogs"] = int(main_head["conversation_id"].nunique())

    interim = ROOT / "data" / "interim" / "messages.parquet"
    if interim.exists():
        sample = pd.read_parquet(interim)
        checks["working_sample_size"] = len(sample)
        checks["intent_counts"] = sample["intent"].value_counts().to_dict()

    report = ROOT / "reports" / "data_audit.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Data audit", "", "```json", json.dumps(checks, indent=2), "```", ""]
    report.write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "artifacts" / "metrics" / "data_audit.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts" / "metrics" / "data_audit.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, indent=2))
    if not all(checks.get(k) for k in ("main_sha256_match", "supp_sha256_match", "columns")):
        sys.exit(1)


if __name__ == "__main__":
    main()