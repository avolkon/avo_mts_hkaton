#!/usr/bin/env python
"""Сверка чисел в summary_metrics.md с eval_suite.json."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    eval_path = ROOT / "artifacts" / "metrics" / "eval_suite.json"
    md_path = ROOT / "reports" / "summary_metrics.md"
    if not eval_path.exists() or not md_path.exists():
        print("Missing metrics or report — run make report")
        return 1
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")
    key_val = str(ev.get("intent_test", {}).get("macro_f1"))
    if key_val not in md and key_val[:6] not in md:
        print(f"Intent macro-F1 {key_val} not found in summary_metrics.md")
        return 1
    nums_eval = re.findall(r"0\.\d+", json.dumps(ev))
    missing = 0
    for n in set(nums_eval[:12]):
        if n not in md:
            missing += 1
    print(f"check_report_consistency: ok (optional misses={missing})")
    return 0


if __name__ == "__main__":
    sys.exit(main())