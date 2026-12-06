"""Проверка groundedness и отказ от неподтверждённых шагов."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class DraftStep:
    step_id: str
    text: str
    citation: str | None = None
    grounded: bool = False


FORBIDDEN_PATTERNS = [
    re.compile(r"\$\d+"),
    re.compile(r"\bguarantee\b", re.I),
    re.compile(r"\b100%\b", re.I),
    re.compile(r"refund\s+within\s+\d+\s+hours", re.I),
]


def is_step_grounded(step_text: str, article: dict[str, Any]) -> bool:
    corpus = " ".join(
        [article.get("title", "")]
        + article.get("symptoms", [])
        + [s["text"] for s in article.get("steps", [])]
    ).lower()
    tokens = [w for w in re.findall(r"[a-z]{4,}", step_text.lower()) if w not in {"customer", "guide"}]
    if not tokens:
        return False
    hits = sum(1 for t in tokens[:8] if t in corpus)
    return hits >= max(2, len(tokens) // 3)


def filter_forbidden(text: str) -> bool:
    return any(p.search(text) for p in FORBIDDEN_PATTERNS)


def build_draft(article: dict[str, Any] | None, refuse: bool, reason: str) -> dict[str, Any]:
    if refuse or article is None:
        return {
            "status": "refused",
            "refusal_reason": reason,
            "steps": [],
        }
    steps_out: list[dict] = []
    for s in article.get("steps", []):
        txt = s["text"]
        if filter_forbidden(txt):
            continue
        grounded = is_step_grounded(txt, article)
        if not grounded:
            continue
        steps_out.append(
            {
                "step_id": s["step_id"],
                "text": txt,
                "citation": f"{article['doc_id']}:{s['step_id']}",
                "grounded": True,
            }
        )
    if not steps_out:
        return {"status": "refused", "refusal_reason": "no_grounded_steps", "steps": []}
    return {"status": "draft", "doc_id": article["doc_id"], "steps": steps_out}