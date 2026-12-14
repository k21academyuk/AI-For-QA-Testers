# Agentic AI Quality Automation Platform

**Multi-Agent STLC Orchestration System**

An AI-powered platform that intelligently classifies, routes, and resolves quality engineering queries using a multi-agent architecture built on LangGraph. It applies the same architectural patterns used in GenAI-powered test automation: intent classification, agent routing, RAG retrieval, and human-in-the-loop escalation.

---

## Architecture

```
User Query
    |
    v
[PII Redaction Guardrail]
    |
    v
[Intent Classifier Agent]  -->  confidence score
    |                                |
    |  (high confidence)         (low confidence)
    v                                v
[Route to Specialist]        [HITL Escalation]
    |
    +---> Bug Triage Agent (bug reports, defects)
    +---> Test Automation Agent (framework advice, automation strategy)
    +---> RAG Retriever Agent (regression, performance, CI/CD, strategy, general QA)
    |
    v
[Pydantic Schema Validation]
    |
    v
[Final Output with Sources + Guardrails Log]
```

**Stack:** LangGraph (supervisor-agent), LangChain, FAISS, OpenAI Embeddings, GPT-4o-mini / Claude, Pydantic, LangSmith (optional), Python 3.11+

---

## Prerequisites

Before you begin, make sure you have:

1. **Python 3.11 or higher** installed
   - Check: `python --version` or `python3 --version`
   - Download: https://www.python.org/downloads/

2. **pip** (Python package manager, comes with Python)
   - Check: `pip --version` or `pip3 --version`

3. **An OpenAI API key** (required for embeddings, and as LLM if you choose OpenAI)
   - Get one at: https://platform.openai.com/api-keys
   - You need a funded account (even a few dollars works for testing)

4. **(Optional) An Anthropic API key** (if you want to use Claude as the LLM)
   - Get one at: https://console.anthropic.com/

5. **(Optional) A LangSmith API key** (for tracing and observability)
   - Sign up at: https://smith.langchain.com/

---

## Step-by-Step Setup Guide

### Step 1: Download/Clone the Project

Download the project folder `agentic-qa-platform` and place it wherever you like.

```bash
cd agentic-qa-platform
```

### Step 2: Create a Virtual Environment

This keeps dependencies isolated from your system Python.

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows (Command Prompt):**
```bash
python -m venv venv
venv\Scripts\activate
```

**On Windows (PowerShell):**
```bash
python -m venv venv
venv\Scripts\Activate.ps1
```

You should see `(venv)` at the start of your terminal prompt.

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs: LangChain, LangGraph, FAISS, OpenAI, Anthropic, Pydantic, Rich, and other dependencies. Takes about 1-2 minutes.

### Step 4: Configure Environment Variables

```bash
cp .env.example .env
```

Now open `.env` in VS Code (or any editor) and fill in your keys:

```env
# REQUIRED: Set your LLM provider
LLM_PROVIDER=openai          # or "anthropic"

# REQUIRED: Your OpenAI key (needed for embeddings even with Anthropic)
OPENAI_API_KEY=sk-your-actual-key-here

# OPTIONAL: If using Anthropic as LLM
ANTHROPIC_API_KEY=sk-ant-your-key-here

# OPTIONAL: LangSmith tracing
LANGSMITH_API_KEY=ls-your-key-here
LANGCHAIN_TRACING_V2=true     # set to true to enable

# HITL mode
HITL_MODE=console             # "console" for interactive, "log" for non-blocking
```

**Important:** The `OPENAI_API_KEY` is always required because FAISS embeddings use OpenAI's embedding model, regardless of which LLM provider you pick.

### Step 5: Build the Knowledge Base Index

This reads the sample STLC documents and creates a FAISS vector store index:

```bash
python main.py --ingest
```

You should see:
```
Loading documents from: .../knowledge_base/docs
Loaded 6 documents
Split into ~XX chunks
FAISS index saved to: .../knowledge_base/faiss_index
Ingestion complete.
```

### Step 6: Run the Platform

**Interactive Mode (recommended to start):**
```bash
python main.py
```

Type a query and press Enter. Try these:

```
Query> Login page returns 500 error when submitting valid credentials
Query> How do I set up Playwright for a React app?
Query> What tests should I run after upgrading Python?
Query> How to set up quality gates in a CI/CD pipeline?
```

**Single Query Mode:**
```bash
python main.py --query "Our API p95 latency jumped to 1200ms after the last deploy"
```

**Run the Test Suite (100+ scenarios):**
```bash
python main.py --test
```

This runs all 105 test queries through the pipeline and reports classification precision.

### Step 7: Run Unit Tests

```bash
pytest tests/ -v
```

This validates PII redaction, confidence scoring, and schema validation without calling any LLM APIs (no cost).

---

## Project Structure

```
agentic-qa-platform/
|
|-- main.py                      # Entry point (interactive, single query, test suite)
|-- config.py                    # Configuration from .env
|-- requirements.txt             # Python dependencies
|-- .env.example                 # Template for environment variables
|
|-- agents/
|   |-- supervisor.py            # LangGraph orchestrator (the brain)
|   |-- classifier.py            # Intent classification agent
|   |-- triage.py                # Bug triage specialist agent
|   |-- automation.py            # Test automation advisor agent
|   |-- retriever.py             # RAG retrieval agent (FAISS + LLM)
|
|-- guardrails/
|   |-- pii_redactor.py          # PII detection and redaction
|   |-- confidence.py            # Confidence scoring and thresholding
|   |-- validator.py             # Pydantic schemas for all inputs/outputs
|
|-- knowledge_base/
|   |-- docs/                    # Markdown knowledge base documents
|   |   |-- test_plan_guide.md
|   |   |-- bug_triage_sop.md
|   |   |-- automation_framework.md
|   |   |-- regression_strategy.md
|   |   |-- ci_cd_testing.md
|   |   |-- performance_testing.md
|   |-- ingest.py                # Document chunking and FAISS indexing
|   |-- faiss_index/             # Generated FAISS index (created by --ingest)
|
|-- hitl/
|   |-- escalation.py            # Human-in-the-loop handler (console + log modes)
|
|-- utils/
|   |-- llm_factory.py           # LLM provider factory (OpenAI / Anthropic)
|   |-- tracing.py               # Optional LangSmith tracing setup
|
|-- tests/
|   |-- sample_queries.json      # 105 test scenarios with expected categories
|   |-- test_classifier.py       # Unit tests for classification schemas
|   |-- test_guardrails.py       # Unit tests for PII, confidence, validation
```

---

## How It Works

### 1. Query Enters the Pipeline
Every query first passes through **PII redaction** — emails, phone numbers, SSNs, API keys, and other sensitive data are stripped before any LLM sees the text.

### 2. Intent Classification
The **Classifier Agent** determines the query category (bug_triage, test_automation, regression, performance, ci_cd, test_strategy, general_qa) with a confidence score.

### 3. Confidence Gating
If confidence is below the threshold (default 0.7), the query is **escalated to HITL**. In console mode, a human can accept, override, or directly answer. In log mode, it is flagged and processing continues with the best guess.

### 4. Agent Routing
- **Bug reports** go to the **Triage Agent** (priority, root cause, actions)
- **Automation questions** go to the **Automation Agent** (framework, feasibility, test outline)
- **Everything else** goes to the **RAG Retriever Agent** (searches the knowledge base via FAISS similarity)

### 5. Output
Every response includes: the classification, the agent's answer, source documents (for RAG), and a full guardrails log showing what checks were applied.

---

## Customization

### Add Your Own Knowledge Base Documents
1. Add `.md` files to `knowledge_base/docs/`
2. Run `python main.py --ingest` to rebuild the index
3. The RAG retriever will now search your new documents

### Adjust Confidence Threshold
In `.env`, change `CONFIDENCE_THRESHOLD` (0.0 to 1.0). Lower = fewer HITL escalations. Higher = more human review.

### Switch LLM Provider
Change `LLM_PROVIDER` in `.env` between `openai` and `anthropic`. Both are supported out of the box.

### Add New Agent Specializations
1. Create a new agent file in `agents/` (follow the pattern in `triage.py`)
2. Add the agent as a node in `agents/supervisor.py`
3. Update the routing logic in `route_after_confidence()`
4. Add the new category to `guardrails/validator.py`

---

## Estimated API Costs

For reference, approximate costs per query (as of late 2026):

| Provider | Model | Cost per Query |
|----------|-------|----------------|
| OpenAI | gpt-4o-mini | ~$0.001-0.003 |
| OpenAI | gpt-4o | ~$0.01-0.03 |
| Anthropic | claude-sonnet | ~$0.005-0.015 |
| OpenAI | Embeddings (text-embedding-3-small) | ~$0.0001 per query |

Running the full 105-scenario test suite with gpt-4o-mini costs approximately $0.15-0.30.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Make sure virtual environment is activated: `source venv/bin/activate` |
| `OPENAI_API_KEY not set` | Check your `.env` file has the key, and `.env` is in the project root |
| `FAISS index not found` | Run `python main.py --ingest` first |
| `Rate limit exceeded` | Wait a minute and retry, or switch to a different model |
| `JSONDecodeError` from classifier | Retry the query; LLMs occasionally produce malformed JSON |
| Tests failing with API errors | Unit tests (`pytest tests/`) do not call APIs; `--test` mode does |
