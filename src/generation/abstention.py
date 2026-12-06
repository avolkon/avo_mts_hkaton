"""Answerability gate: отказ до генерации, если нет релевантной статьи."""

from __future__ import annotations

UNANSWERABLE_INTENTS = {"general_inquiry"}
UNANSWERABLE_SUB = {"off_topic", "greeting", "acknowledgment"}


def should_abstain(intent: str, sub_intent: str, top_score: float, threshold: float = 0.35) -> tuple[bool, str]:
    if sub_intent in UNANSWERABLE_SUB:
        return True, "phatic_or_out_of_domain"
    if intent in UNANSWERABLE_INTENTS and sub_intent in UNANSWERABLE_SUB:
        return True, "general_inquiry"
    if top_score < threshold:
        return True, "low_retrieval_confidence"
    return False, ""