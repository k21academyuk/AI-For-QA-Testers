"""
Intent Classification Agent — classifies incoming QA queries
into categories and routes them to the appropriate specialist agent.
"""

import json
from langchain_core.messages import SystemMessage, HumanMessage
from guardrails.validator import QueryCategory, AgentName, ClassificationOutput
from utils.llm_factory import get_llm


CLASSIFIER_SYSTEM_PROMPT = """You are an expert QA/STLC intent classifier. Your job is to classify
incoming quality engineering queries into exactly one category and suggest the best agent to handle it.

Categories:
- bug_triage: Bug reports, defect analysis, severity assessment, root cause analysis, bug lifecycle questions
- test_automation: Test script writing, framework setup, automation feasibility, Selenium/Playwright/pytest questions
- regression: Regression test selection, impact analysis, regression suite management, change-based testing
- performance: Load testing, stress testing, performance benchmarks, response time optimization, JMeter/k6/Locust
- ci_cd: Pipeline testing, quality gates, deployment testing, CI/CD tool integration, flaky test management
- test_strategy: Test planning, STLC methodology, test estimation, risk-based testing, test metrics
- general_qa: General QA concepts, career advice, process questions, terminology clarification

Agent routing:
- bug_triage -> triage agent
- test_automation -> automation agent
- regression, performance, ci_cd, test_strategy, general_qa -> retriever agent (RAG-based)

Respond ONLY with valid JSON in this exact format:
{
    "category": "<one of the categories above>",
    "confidence": <float between 0.0 and 1.0>,
    "reasoning": "<brief explanation of why this category>",
    "suggested_agent": "<classifier|triage|automation|retriever>"
}"""


def classify_query(query: str) -> ClassificationOutput:
    """Classify a QA query and determine routing."""
    llm = get_llm(temperature=0.0)

    messages = [
        SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
        HumanMessage(content=f"Classify this query:\n\n{query}"),
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    # Parse JSON from response (handle markdown code blocks)
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    parsed = json.loads(content)

    return ClassificationOutput(
        category=QueryCategory(parsed["category"]),
        confidence=parsed["confidence"],
        reasoning=parsed["reasoning"],
        suggested_agent=AgentName(parsed["suggested_agent"]),
    )
