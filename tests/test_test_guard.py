import json
import tempfile
from pathlib import Path

import pytest

from src.eval.test_guard import load_test_labels, require_event


def test_require_event_raises():
    with pytest.raises(PermissionError):
        require_event(None)


def test_load_test_labels_logs_event():
    with tempfile.TemporaryDirectory() as tmp:
        labels = Path(tmp) / "labels.json"
        labels.write_text('{"a": 1}', encoding="utf-8")
        log = Path(tmp) / "log.jsonl"
        data = load_test_labels("T1", labels, log)
        assert data == {"a": 1}
        lines = log.read_text(encoding="utf-8").strip().splitlines()
        assert json.loads(lines[-1])["event"] == "T1"