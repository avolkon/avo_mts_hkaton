"""NER: правила + опциональный CRF поверх признаков."""

from __future__ import annotations

import re
from typing import Any

from src.data.silver_label import NER_PATTERNS


def extract_entities_rules(text: str) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for etype, pat in NER_PATTERNS:
        for m in pat.finditer(text):
            entities.append({"start": m.start(), "end": m.end(), "type": etype, "text": m.group()})
    entities.sort(key=lambda e: e["start"])
    return _resolve_overlaps(entities)


def _resolve_overlaps(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not entities:
        return []
    kept: list[dict[str, Any]] = []
    for ent in entities:
        if kept and ent["start"] < kept[-1]["end"]:
            if ent["end"] - ent["start"] > kept[-1]["end"] - kept[-1]["start"]:
                kept[-1] = ent
            continue
        kept.append(ent)
    return kept


def entities_to_bio(text: str, entities: list[dict[str, Any]]) -> list[tuple[str, str]]:
    tokens = re.findall(r"\S+", text)
    tags = ["O"] * len(tokens)
    if not tokens:
        return []
    offsets = []
    pos = 0
    for tok in tokens:
        start = text.find(tok, pos)
        if start < 0:
            start = pos
        end = start + len(tok)
        offsets.append((start, end))
        pos = end

    for ent in entities:
        for i, (s, e) in enumerate(offsets):
            if s >= ent["end"] or e <= ent["start"]:
                continue
            if s == ent["start"]:
                tags[i] = f"B-{ent['type']}"
            elif ent["start"] < s < ent["end"]:
                tags[i] = f"I-{ent['type']}"
    return list(zip(tokens, tags, strict=True))