"""Маскирование синтетических персональных данных в тексте и логах."""

from __future__ import annotations

import re

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"\baccount PIN is \d+\b", re.I), "account PIN is [PIN]"),
    (re.compile(r"\baccount number is \d+\b", re.I), "account number is [ACCOUNT]"),
    (re.compile(r"\bdriver'?s license number is \d+\b", re.I), "driver's license number is [ID]"),
    (re.compile(r"\bphone number is [\d-]+\b", re.I), "phone number is [PHONE]"),
]


def mask_pii(text: str) -> str:
    if not text:
        return text
    masked = text
    for pattern, repl in _PATTERNS:
        masked = pattern.sub(repl, masked)
    return masked