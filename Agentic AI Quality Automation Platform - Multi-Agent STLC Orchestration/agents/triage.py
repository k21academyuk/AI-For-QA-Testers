"""
Bug Triage Agent — analyzes bug reports, assigns priority,
hypothesizes root cause, and recommends actions.
"""

import json
from langchain_core.messages import SystemMessage, HumanMessage
from guardrails.validator import TriageOutput, Priority
from utils.llm_factory import get_llm


TRIAGE_SYSTEM_PROMPT = """You are a senior QA engineer specializing in bug triage. Given a bug report or
defect description, you must:

1. Assess the priority using this matrix:
   - critical: System crash, data loss, security vulnerability, complete feature unavailability
   - high: Major feature broken (no workaround), >50% performance degradation, data integrity issues
   - medium: Feature broken (workaround exists), UI/UX issues, 20-50% performance degradation
   - low: Cosmetic issues, minor inconveniences, enhancement requests

2. Hypothesize the root cause based on the symptoms described

3. Recommend specific actions (at least 3)

4. Identify affected components/modules

5. Estimate effort to fix (small/medium/large)

Respond ONLY with valid JSON in this exact format:
{
    "priority": "<critical|high|medium|low>",
    "root_cause_hypothesis": "<your hypothesis>",
    "recommended_actions": ["action1", "action2", "action3"],
    "affected_components": ["component1", "component2"],
    "estimated_effort": "<small: < 4 hours | medium: 4-16 hours | large: > 16 hours>"
}"""


def triage_bug(query: str) -> TriageOutput:
    """Analyze a bug report and produce triage assessment."""
    llm = get_llm(temperature=0.0)

    messages = [
        SystemMessage(content=TRIAGE_SYSTEM_PROMPT),
        HumanMessage(content=f"Triage this bug report:\n\n{query}"),
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    parsed = json.loads(content)

    return TriageOutput(
        priority=Priority(parsed["priority"]),
        root_cause_hypothesis=parsed["root_cause_hypothesis"],
        recommended_actions=parsed["recommended_actions"],
        affected_components=parsed["affected_components"],
        estimated_effort=parsed["estimated_effort"],
    )
