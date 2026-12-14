"""
Test Automation Agent — advises on automation strategy,
framework selection, and provides test outline recommendations.
"""

import json
from langchain_core.messages import SystemMessage, HumanMessage
from guardrails.validator import AutomationOutput
from utils.llm_factory import get_llm


AUTOMATION_SYSTEM_PROMPT = """You are a test automation architect. Given a query about test automation,
you must provide structured guidance covering:

1. **Test Approach**: The recommended testing approach (UI, API, unit, hybrid)
2. **Framework Recommendation**: Best framework/tools for this scenario
3. **Sample Test Outline**: A concise outline of what the test should cover (not full code)
4. **Automation Feasibility**: Assessment of how suitable this is for automation (high/medium/low)
   with reasoning
5. **Coverage Impact**: How automating this would impact overall test coverage

Consider these frameworks in your recommendations:
- UI: Selenium, Playwright, Cypress
- API: requests + pytest, RestAssured, Postman/Newman
- Performance: k6, JMeter, Locust, Gatling
- Mobile: Appium, Detox, Maestro
- BDD: Behave, pytest-bdd, Cucumber

Respond ONLY with valid JSON in this exact format:
{
    "test_approach": "<recommended approach>",
    "framework_recommendation": "<framework and why>",
    "sample_test_outline": "<concise test outline>",
    "automation_feasibility": "<high|medium|low with reasoning>",
    "estimated_coverage_impact": "<impact assessment>"
}"""


def advise_automation(query: str) -> AutomationOutput:
    """Provide test automation guidance for a query."""
    llm = get_llm(temperature=0.1)

    messages = [
        SystemMessage(content=AUTOMATION_SYSTEM_PROMPT),
        HumanMessage(content=f"Advise on this automation query:\n\n{query}"),
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    parsed = json.loads(content)

    return AutomationOutput(
        test_approach=parsed["test_approach"],
        framework_recommendation=parsed["framework_recommendation"],
        sample_test_outline=parsed["sample_test_outline"],
        automation_feasibility=parsed["automation_feasibility"],
        estimated_coverage_impact=parsed["estimated_coverage_impact"],
    )
