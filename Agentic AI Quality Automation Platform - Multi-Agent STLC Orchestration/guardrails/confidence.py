"""
Confidence Thresholding Guardrail.
Routes low-confidence classifications to HITL escalation.
"""

from pydantic import BaseModel, Field
from config import settings


class ConfidenceScore(BaseModel):
    """Structured confidence assessment for a classification."""

    category: str = Field(description="The classified category")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0-1")
    reasoning: str = Field(description="Why this classification was chosen")

    @property
    def needs_escalation(self) -> bool:
        return self.confidence < settings.CONFIDENCE_THRESHOLD

    @property
    def level(self) -> str:
        if self.confidence >= 0.9:
            return "HIGH"
        elif self.confidence >= settings.CONFIDENCE_THRESHOLD:
            return "MEDIUM"
        else:
            return "LOW"
