"""JSON Schema для статей KB и валидация."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "kb" / "article.schema.json"


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_article(article: dict, schema: dict | None = None) -> None:
    jsonschema.validate(instance=article, schema=schema or load_schema())


def validate_jsonl(path: Path) -> list[str]:
    schema = load_schema()
    errors = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            art = json.loads(line)
            try:
                validate_article(art, schema)
            except jsonschema.ValidationError as e:
                errors.append(f"line {i} {art.get('doc_id')}: {e.message}")
    return errors