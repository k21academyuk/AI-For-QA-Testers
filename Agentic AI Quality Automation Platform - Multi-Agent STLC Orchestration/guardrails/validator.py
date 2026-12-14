"""
Pydantic Schema Validation Guardrails.
Ensures all agent inputs/outputs conform to expected schemas.
"""

from pydantic import BaseModel, Field
from enum import Enum


# --- Enums ---

class QueryCategory(str, Enum):
    BUG_TRIAGE = "bug_triage"
    TEST_AUTOMATION = "test_automation"
    REGRESSION = "regression"
    PERFORMANCE = "performance"
    CI_CD = "ci_cd"
    TEST_STRATEGY = "test_strategy"
    GENERAL_QA = "general_qa"
    UNKNOWN = "unknown"


class Priority(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class AgentName(str, Enum):
    CLASSIFIER = "classifier"
    TRIAGE = "triage"
    AUTOMATION = "automation"
    RETRIEVER = "retriever"
    HITL = "hitl"


# --- Input/Output Schemas ---

class QueryInput(BaseModel):
    """Validated input for the system."""
    query: str = Field(min_length=5, max_length=5000, description="The QA query text")
    metadata: dict = Field(default_factory=dict, description="Optional metadata")


class ClassificationOutput(BaseModel):
    """Output from the classifier agent."""
    category: QueryCategory
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    suggested_agent: AgentName


class TriageOutput(BaseModel):
    """Output from the triage agent."""
    priority: Priority
    root_cause_hypothesis: str
    recommended_actions: list[str]
    affected_components: list[str]
    estimated_effort: str


class AutomationOutput(BaseModel):
    """Output from the automation agent."""
    test_approach: str
    framework_recommendation: str
    sample_test_outline: str
    automation_feasibility: str
    estimated_coverage_impact: str


class RetrievalOutput(BaseModel):
    """Output from the RAG retriever agent."""
    answer: str
    source_documents: list[str]
    relevance_score: float = Field(ge=0.0, le=1.0)


class OrchestratorOutput(BaseModel):
    """Final output from the supervisor orchestrator."""
    query: str
    classification: ClassificationOutput
    agent_response: str
    sources: list[str] = Field(default_factory=list)
    escalated_to_human: bool = False
    guardrails_applied: list[str] = Field(default_factory=list)
