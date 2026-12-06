from src.generation.abstention import should_abstain
from src.retrieval.gate import answerability_score, is_answerable


def test_abstain_phatic():
    ok, reason = should_abstain("general_inquiry", "greeting", 10.0)
    assert ok and reason


def test_answerability_threshold():
    assert is_answerable(answerability_score(0.9, 12.0), 0.35)
    assert not is_answerable(0.1, 0.35)