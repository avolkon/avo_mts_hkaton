#!/usr/bin/env python
"""Проверка отсутствия утечки между train/test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "interim" / "messages.parquet")
    train_d = set(df.loc[df["split"] == "train", "dialog_id"])
    test_d = set(df.loc[df["split"] == "test", "dialog_id"])
    overlap = train_d & test_d
    result = {
        "dialog_overlap_count": len(overlap),
        "train_dialogs": len(train_d),
        "test_dialogs": len(test_d),
        "ok": len(overlap) == 0,
    }
    path = ROOT / "reports" / "split_audit.md"
    path.write_text(
        "# Split audit\n\n```json\n" + json.dumps(result, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    print(json.dumps(result))
    if overlap:
        sys.exit(1)


if __name__ == "__main__":
    main()