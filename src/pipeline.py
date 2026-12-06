"""Сквозной пайплайн триажа обращения."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.data.pii import mask_pii
from src.generation.abstention import should_abstain
from src.generation.guardrail import build_draft
from src.models.ner import extract_entities_rules
from src.retrieval.hybrid import KnowledgeIndex
from src.routing.router import route

ROOT = Path(__file__).resolve().parent.parent


class TriagePipeline:
    def __init__(self, artifacts_dir: Path | None = None, kb_path: Path | None = None):
        self.root = artifacts_dir or ROOT / "artifacts"
        base = self.root / "intent" / "baseline"
        self.intent_model = joblib.load(base / "intent_baseline.joblib")
        sub_path = base / "sub_intent_baseline.joblib"
        self.sub_intent_model = joblib.load(sub_path) if sub_path.exists() else None
        self.sent_model = joblib.load(self.root / "su" / "sentiment.joblib")
        self.urg_model = joblib.load(self.root / "su" / "urgency.joblib")
        kb = kb_path or ROOT / "kb" / "articles.jsonl"
        self.index = KnowledgeIndex.from_jsonl(kb)

    def _text(self, message: str, context: str = "") -> str:
        return f"{context.strip()} {message.strip()}".strip()

    def predict(self, message: str, context: str = "") -> dict[str, Any]:
        full = self._text(message, context)
        intent = str(self.intent_model.predict([full])[0])
        try:
            proba = self.intent_model.predict_proba([full])[0]
            conf = float(np.max(proba))
        except Exception:
            conf = 0.5

        sentiment = str(self.sent_model.predict([full])[0])
        urgency = str(self.urg_model.predict([full])[0])
        entities = extract_entities_rules(message)
        if self.sub_intent_model is not None:
            sub_intent = str(self.sub_intent_model.predict([full])[0])
        else:
            from src.data.silver_label import label_text

            sub_intent = label_text(message, context).sub_intent

        r = route(intent, sub_intent, urgency, conf, text=message)
        hits = self.index.bm25_search(message, top_k=5)
        top_score = hits[0][1] if hits else 0.0
        abstain, reason = should_abstain(intent, sub_intent, top_score)
        articles = self.index.search(message, intent=intent, intent_prob=conf, top_k=3)
        top_article = articles[0] if articles and not abstain else None
        draft = build_draft(top_article, abstain or top_article is None, reason or "no_article")

        return {
            "message": mask_pii(message),
            "intent": intent,
            "sub_intent": sub_intent,
            "intent_confidence": conf,
            "entities": [{**e, "text": mask_pii(e.get("text", ""))} for e in entities],
            "sentiment": sentiment,
            "urgency": urgency,
            "route": {
                "queue": r.queue,
                "priority": r.priority,
                "escalate": r.escalate,
                "reasons": r.reasons,
            },
            "retrieval": {
                "top_doc_ids": [a["doc_id"] for a in articles],
                "top_score": top_score,
            },
            "draft": draft,
        }