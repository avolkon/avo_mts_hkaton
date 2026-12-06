from pathlib import Path

from src.kb.schema import validate_jsonl


def test_all_kb_articles_validate():
    root = Path(__file__).resolve().parents[1]
    errors = validate_jsonl(root / "kb" / "articles.jsonl")
    assert errors == []