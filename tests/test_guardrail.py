from src.generation.guardrail import build_draft


def test_refuse_when_no_article():
    out = build_draft(None, refuse=True, reason="test")
    assert out["status"] == "refused"


def test_draft_grounded_steps():
    article = {
        "doc_id": "KB-0001",
        "title": "Test",
        "symptoms": ["customer reports slow data"],
        "steps": [{"step_id": "s1", "text": "Verify mobile data is enabled on the device."}],
    }
    out = build_draft(article, refuse=False, reason="")
    assert out["status"] == "draft"
    assert out["steps"][0]["grounded"]