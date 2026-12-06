"""Silver-разметка intent, sub-intent, sentiment, urgency и NER-спанов по правилам."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

INTENT_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("service_cancellation", re.compile(r"\bcancel\b|cancellation|terminate\s+service", re.I)),
    ("roaming", re.compile(r"\broaming\b|international\s+travel|abroad|overseas", re.I)),
    ("billing_dispute", re.compile(r"unexpected\s+charge|wrong\s+amount|double\s+bill|dispute|refund|overcharg", re.I)),
    ("billing_inquiry", re.compile(r"\bbill\b|balance|payment\s+method|pay\s+my|invoice|how\s+much", re.I)),
    ("account_access", re.compile(r"verify\s+identity|account\s+PIN|can'?t\s+log|locked\s+out|verification", re.I)),
    ("sim_card", re.compile(r"\bSIM\b|eSIM|PUK|replacement\s+card|activate\s+.*\s+card", re.I)),
    ("data_connectivity", re.compile(r"slow\s+data|no\s+data|data\s+connection|mobile\s+data|APN|internet\s+not", re.I)),
    ("network_quality", re.compile(r"dropped\s+call|poor\s+reception|bad\s+signal|can'?t\s+hear|static\s+on", re.I)),
    ("plan_change", re.compile(r"change\s+plan|upgrade|downgrade|add\s+line|new\s+plan|premium\s+data", re.I)),
    ("device_setup", re.compile(r"new\s+phone|set\s+up|voicemail|transfer\s+number|port\s+number", re.I)),
    (
        "technical_support",
        re.compile(r"troubleshoot|software\s+update|restart|settings|update\s+available|not\s+working", re.I),
    ),
]

SUB_INTENT_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "network_quality": [
        ("dropped_calls", re.compile(r"dropped\s+call", re.I)),
        ("poor_reception", re.compile(r"reception|signal|coverage", re.I)),
        ("voice_quality", re.compile(r"hear|static|voice", re.I)),
    ],
    "data_connectivity": [
        ("slow_data", re.compile(r"slow", re.I)),
        ("no_data", re.compile(r"no\s+data|offline|not\s+connect", re.I)),
        ("apn_settings", re.compile(r"APN", re.I)),
    ],
    "billing_dispute": [
        ("unexpected_charge", re.compile(r"unexpected|didn'?t\s+authorize", re.I)),
        ("wrong_amount", re.compile(r"wrong\s+amount|incorrect", re.I)),
        ("refund_request", re.compile(r"refund", re.I)),
    ],
    "service_cancellation": [
        ("cancel_service", re.compile(r"cancel\s+my\s+mobile|cancel\s+service", re.I)),
        ("cancel_line", re.compile(r"cancel\s+line|remove\s+line", re.I)),
        ("retention_offer", re.compile(r"offer|deal|stay", re.I)),
    ],
}

PHATIC = re.compile(
    r"^(thanks?|thank\s+you|hi|hello|okay|ok|got\s+it|yes|no|sure|alright)[\s!.]*$",
    re.I,
)
PIN_PHATIC = re.compile(r"account\s+(PIN|number)\s+is", re.I)

NEGATIVE = re.compile(
    r"frustrat|angry|ridiculous|terrible|awful|not\s+happy|unhappy|disappoint|upset|hate",
    re.I,
)
POSITIVE = re.compile(r"thank|great|awesome|happy|appreciate|wonderful|perfect", re.I)
HIGH_URGENCY = re.compile(
    r"emergency|urgent|immediately|asap|can'?t\s+call\s+911|no\s+service\s+at\s+all|"
    r"completely\s+offline|disconnect|threaten\s+to\s+leave|lawsuit|legal",
    re.I,
)
MEDIUM_URGENCY = re.compile(r"frustrat|again|still\s+not|for\s+days|keeps\s+happen|important", re.I)

NER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("DEVICE", re.compile(r"\b(iPhone\s*\d+\s*\w*|Samsung\s+Galaxy\s*\w*|Pixel\s*\d+|Android phone)\b", re.I)),
    ("LOCATION", re.compile(r"\b(downtown\s+\w+|Los Angeles|New York|abroad|overseas|international)\b", re.I)),
    ("SERVICE", re.compile(r"\b(mobile\s+data|Premium\s+Data|voice\s+service|SMS|VoLTE|roaming\s+pack)\b", re.I)),
    ("PERIOD", re.compile(r"\b(for\s+\d+\s+days?|since\s+yesterday|last\s+week|this\s+morning)\b", re.I)),
    ("AMOUNT", re.compile(r"\$\d+(?:\.\d{2})?|\d+\s*dollars", re.I)),
    ("PLAN", re.compile(r"\b(Premium\s+Data\s+Plan|Unlimited\s+Plan|Basic\s+Plan)\b", re.I)),
]


@dataclass
class SilverLabels:
    intent: str
    sub_intent: str
    sentiment: str
    urgency: str
    entities: list[dict[str, Any]] = field(default_factory=list)
    label_source: str = "silver_rule"


def _pick_sub_intent(intent: str, text: str) -> str:
    rules = SUB_INTENT_PATTERNS.get(intent, [])
    for name, pat in rules:
        if pat.search(text):
            return name
    from pathlib import Path
    import yaml

    root = Path(__file__).resolve().parents[2]
    tax = yaml.safe_load((root / "configs" / "taxonomy.yaml").read_text(encoding="utf-8"))
    subs = tax["intents"].get(intent, {}).get("sub_intents", ["general"])
    return subs[0] if subs else "general"


def label_text(text: str, context: str = "") -> SilverLabels:
    combined = f"{context} {text}".strip()
    if PHATIC.match(text.strip()) or PIN_PHATIC.search(text):
        intent = "general_inquiry"
        sub = "acknowledgment" if PIN_PHATIC.search(text) else "greeting"
    else:
        intent = "general_inquiry"
        sub = "off_topic"
        for name, pat in INTENT_RULES:
            if pat.search(combined):
                intent = name
                sub = _pick_sub_intent(intent, combined)
                break

    if NEGATIVE.search(combined):
        sentiment = "negative"
    elif POSITIVE.search(combined) and not NEGATIVE.search(combined):
        sentiment = "positive"
    else:
        sentiment = "neutral"

    if HIGH_URGENCY.search(combined):
        urgency = "high"
    elif MEDIUM_URGENCY.search(combined) or sentiment == "negative":
        urgency = "medium"
    else:
        urgency = "low"

    entities: list[dict[str, Any]] = []
    for etype, pat in NER_PATTERNS:
        for m in pat.finditer(text):
            entities.append({"start": m.start(), "end": m.end(), "type": etype})

    return SilverLabels(
        intent=intent,
        sub_intent=sub,
        sentiment=sentiment,
        urgency=urgency,
        entities=entities,
    )