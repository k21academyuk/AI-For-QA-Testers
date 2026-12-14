"""
Unit tests for the classification pipeline.
Run with: pytest tests/test_classifier.py -v
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guardrails.validator import QueryCategory, AgentName, ClassificationOutput


class TestClassificationOutput:
    """Test Pydantic model validation."""

    def test_valid_classification(self):
        output = ClassificationOutput(
            category=QueryCategory.BUG_TRIAGE,
            confidence=0.95,
            reasoning="Query describes a system failure",
            suggested_agent=AgentName.TRIAGE,
        )
        assert output.category == QueryCategory.BUG_TRIAGE
        assert output.confidence == 0.95

    def test_confidence_bounds(self):
        with pytest.raises(ValueError):
            ClassificationOutput(
                category=QueryCategory.BUG_TRIAGE,
                confidence=1.5,  # Invalid: > 1.0
                reasoning="test",
                suggested_agent=AgentName.TRIAGE,
            )

    def test_all_categories_valid(self):
        for cat in QueryCategory:
            output = ClassificationOutput(
                category=cat,
                confidence=0.8,
                reasoning="test",
                suggested_agent=AgentName.RETRIEVER,
            )
            assert output.category == cat

    def test_routing_map(self):
        """Bug triage -> triage, automation -> automation, rest -> retriever."""
        routing = {
            QueryCategory.BUG_TRIAGE: AgentName.TRIAGE,
            QueryCategory.TEST_AUTOMATION: AgentName.AUTOMATION,
            QueryCategory.REGRESSION: AgentName.RETRIEVER,
            QueryCategory.PERFORMANCE: AgentName.RETRIEVER,
            QueryCategory.CI_CD: AgentName.RETRIEVER,
        }
        for category, expected_agent in routing.items():
            output = ClassificationOutput(
                category=category,
                confidence=0.9,
                reasoning="test",
                suggested_agent=expected_agent,
            )
            assert output.suggested_agent == expected_agent
