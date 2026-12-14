"""
PII Redaction Guardrail — strips sensitive data before LLM processing.
"""

import re
from typing import NamedTuple


class RedactionResult(NamedTuple):
    text: str
    redacted_count: int
    redacted_types: list[str]


# Patterns with named groups
_PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")),
    ("PHONE", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("IP_ADDRESS", re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("AWS_KEY", re.compile(r"\b(?:AKIA|ABIA|ACCA|ASIA)[0-9A-Z]{16}\b")),
    ("API_KEY", re.compile(r"\b(?:sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{36})\b")),
]


def redact_pii(text: str) -> RedactionResult:
    """
    Scan text for PII patterns and replace with [REDACTED_<TYPE>].
    Returns the cleaned text, count, and types of redactions made.
    """
    redacted_types = []
    count = 0

    for pii_type, pattern in _PII_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            text = pattern.sub(f"[REDACTED_{pii_type}]", text)
            count += len(matches)
            redacted_types.append(pii_type)

    return RedactionResult(text=text, redacted_count=count, redacted_types=redacted_types)
