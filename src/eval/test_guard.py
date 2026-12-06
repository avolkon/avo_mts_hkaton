"""Защита тестовых меток: загрузка только в событиях T1–T5."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

Event = Literal["T1", "T2", "T3", "T4", "T5", "post_hoc"]


def load_test_labels(
    event: Event,
    labels_path: str | Path,
    log_path: str | Path | None = None,
) -> dict:
    if event not in ("T1", "T2", "T3", "T4", "T5", "post_hoc"):
        raise ValueError(f"Invalid event: {event}")
    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Test labels not found: {path}")
    log = Path(log_path) if log_path else Path("artifacts/test_access_log.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "path": str(path),
    }
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    import pandas as pd

    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return json.loads(path.read_text(encoding="utf-8"))


def require_event(event: Event | None) -> Event:
    if event is None:
        raise PermissionError(
            "Test labels are protected. Pass event=T1..T5 to load_test_labels()."
        )
    return event