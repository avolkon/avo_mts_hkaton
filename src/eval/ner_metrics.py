"""Entity-level F1 (strict overlap) для оценки NER."""

from __future__ import annotations


def _to_set(entities: list[dict]) -> set[tuple[int, int, str]]:
    return {(e["start"], e["end"], e["type"]) for e in entities}


def entity_f1(y_true_entities: list[list[dict]], y_pred_entities: list[list[dict]]) -> dict:
    tp = fp = fn = 0
    for t_ents, p_ents in zip(y_true_entities, y_pred_entities, strict=True):
        t_set = _to_set(t_ents)
        p_set = _to_set(p_ents)
        tp += len(t_set & p_set)
        fp += len(p_set - t_set)
        fn += len(t_set - p_set)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}