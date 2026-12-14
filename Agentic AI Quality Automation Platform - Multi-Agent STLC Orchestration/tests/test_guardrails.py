"""
Unit tests for guardrail modules (PII redaction, confidence, validation).
Run with: pytest tests/test_guardrails.py -v
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guardrails.pii_redactor import redact_pii
from guardrails.confidence import ConfidenceScore
from guardrails.validator import QueryInput


class TestPIIRedactor:
    def test_email_redaction(self):
        result = redact_pii("Contact john.doe@example.com for details")
        assert "[REDACTED_EMAIL]" in result.text
        assert "EMAIL" in result.redacted_types
        assert result.redacted_count == 1

    def test_phone_redaction(self):
        result = redact_pii("Call me at 555-123-4567")
        assert "[REDACTED_PHONE]" in result.text
        assert "PHONE" in result.redacted_types

    def test_ssn_redaction(self):
        result = redact_pii("My SSN is 123-45-6789")
        assert "[REDACTED_SSN]" in result.text
        assert "SSN" in result.redacted_types

    def test_credit_card_redaction(self):
        result = redact_pii("Card number: 4111 1111 1111 1111")
        assert "[REDACTED_CREDIT_CARD]" in result.text

    def test_aws_key_redaction(self):
        result = redact_pii("Key: AKIAIOSFODNN7EXAMPLE")
        assert "[REDACTED_AWS_KEY]" in result.text

    def test_no_pii(self):
        text = "How do I set up regression testing?"
        result = redact_pii(text)
        assert result.text == text
        assert result.redacted_count == 0
        assert result.redacted_types == []

    def test_multiple_pii(self):
        text = "Email john@test.com or call 555-123-4567"
        result = redact_pii(text)
        assert result.redacted_count == 2
        assert "EMAIL" in result.redacted_types
        assert "PHONE" in result.redacted_types

    def test_ip_redaction(self):
        result = redact_pii("Server at 192.168.1.100 is down")
        assert "[REDACTED_IP_ADDRESS]" in result.text


class TestConfidenceScore:
    def test_high_confidence(self):
        score = ConfidenceScore(
            category="bug_triage", confidence=0.95, reasoning="clear bug report"
        )
        assert score.level == "HIGH"
        assert not score.needs_escalation

    def test_medium_confidence(self):
        score = ConfidenceScore(
            category="regression", confidence=0.75, reasoning="could be regression or strategy"
        )
        assert score.level == "MEDIUM"
        assert not score.needs_escalation

    def test_low_confidence(self):
        score = ConfidenceScore(
            category="general_qa", confidence=0.4, reasoning="ambiguous query"
        )
        assert score.level == "LOW"
        assert score.needs_escalation


class TestQueryInput:
    def test_valid_query(self):
        q = QueryInput(query="How do I write a test plan?")
        assert q.query == "How do I write a test plan?"

    def test_too_short(self):
        with pytest.raises(ValueError):
            QueryInput(query="Hi")

    def test_metadata_default(self):
        q = QueryInput(query="Some test query here")
        assert q.metadata == {}
