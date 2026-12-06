"""Маршрутизация обращения по intent и urgency."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Route:
    queue: str
    priority: str
    escalate: bool
    reasons: list[str] = field(default_factory=list)


def load_routing_config(path: Path | None = None) -> dict:
    root = Path(__file__).resolve().parents[2]
    cfg_path = path or root / "configs" / "routing.yaml"
    with cfg_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_urgency_rules(path: Path | None = None) -> list[dict]:
    root = Path(__file__).resolve().parents[2]
    cfg_path = path or root / "configs" / "urgency_rules.yaml"
    with cfg_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("rules", [])


def apply_urgency_rules(text: str, urgency: str, rules: list[dict] | None = None) -> tuple[str, list[str]]:
    rules = rules or load_urgency_rules()
    reasons = []
    level = urgency
    order = {"low": 0, "medium": 1, "high": 2}
    for rule in rules:
        if re.search(rule["pattern"], text):
            reasons.append(rule["reason_code"])
            if order.get("high", 2) > order.get(level, 0):
                level = "high"
    return level, reasons


def route(
    intent: str,
    sub_intent: str,
    urgency: str,
    confidence: float,
    text: str = "",
    rule_hits: list[str] | None = None,
) -> Route:
    cfg = load_routing_config()
    queues = cfg["queues"]
    queue = queues.get(intent, "general_tier1")
    urgency_adj, auto_reasons = apply_urgency_rules(text, urgency)
    reasons = list(rule_hits or []) + auto_reasons
    priority = cfg["priority_by_urgency"].get(urgency_adj, "P3")
    escalate = urgency_adj == cfg.get("escalate_if_urgency", "high")
    if confidence < float(cfg.get("manual_triage_max_prob", 0.45)):
        queue = "manual_triage"
        reasons.append("low_confidence")
    return Route(queue=queue, priority=priority, escalate=escalate, reasons=reasons)