from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from src.serve import api


@pytest.fixture(autouse=True)
def _ensure_artifacts(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    if not (root / "artifacts" / "intent" / "baseline" / "intent_baseline.joblib").exists():
        pytest.skip("artifacts missing — run make train-baseline")
    api._pipeline = None


def test_health():
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"


def test_triage_422_on_empty():
    client = TestClient(api.app)
    r = client.post("/triage", json={"message": ""})
    assert r.status_code == 422