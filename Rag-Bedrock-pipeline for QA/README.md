# RAG-Based Test Knowledge & Synthetic Data Retrieval System on AWS Bedrock

**Serverless Multi-Source RAG Pipeline for QA Engineering**

---

## What This Project Is

This is a fully serverless RAG (Retrieval Augmented Generation) pipeline that answers QA and test engineering questions by searching **multiple knowledge sources simultaneously**, then synthesizing a single answer with source citations using Claude on AWS Bedrock.

It combines:
- **Internal knowledge base** (FAISS vector store with Titan Embeddings) — your test plans, defect analysis guides, automation frameworks
- **YouTube transcripts** — pulls actual video transcripts related to the query
- **Wikipedia articles** — retrieves encyclopedia-level context
- **Web search** (Tavily API) — finds current web content

The LLM (Claude on Bedrock) then reads all retrieved context and produces one coherent, **source-cited** answer.

---

## How This Is Different from Project 1 (STLC Orchestration)

![Comparison](docs/images/16_comparison.png)

| | Project 1 (STLC Orchestration) | Project 2 (This one — RAG Bedrock) |
|---|---|---|
| **Runs on** | Your local machine only | Local + AWS cloud (serverless) |
| **LLM** | OpenAI GPT / Claude via direct API | AWS Bedrock (Claude + Titan) |
| **Core pattern** | Multi-agent routing — classify query, route to specialist | RAG retrieval — search everywhere, synthesize one answer |
| **Knowledge sources** | Static FAISS docs only | FAISS + YouTube + Wikipedia + Web (live) |
| **Deployment** | `python main.py` | Lambda + API Gateway + S3 |
| **Use case** | "Route my QA question to the right agent" | "Find the best answer across all my knowledge sources" |
| **AWS services** | None | Bedrock, Lambda, API Gateway, S3 |

**Project 1** is an intelligent **router**. **Project 2** is an intelligent **searcher and synthesizer**.

---

## How the Multi-Source Retrieval Actually Works

This is the key question: **does it really pull from YouTube, Wikipedia, and the web?**

**Yes — here's exactly what happens for each source:**

### Internal FAISS Knowledge Base (always runs)
Your internal QA documents are chunked, embedded with Amazon Titan Embeddings V2, and stored in a FAISS vector index. On every query, FAISS does a similarity search and returns the top 4 most relevant chunks. **This is the enterprise-realistic core** — in production, this would be your Confluence wiki, Jira defect database, test plan repository.

### YouTube Transcripts (live — no API key needed)
The `youtube-search-python` library searches YouTube for videos matching your query. The `youtube-transcript-api` library then pulls the actual auto-generated or manual captions from those videos. What the LLM receives is the **transcript text**, not a video — it's just knowledge extracted from video content.

**Real-world equivalent:** In an enterprise, you'd replace this with an S3 bucket containing transcripts of your internal training recordings, sprint demo recordings, or knowledge-sharing sessions. The swap is a ~10 line code change (marked in the code with comments).

### Wikipedia (live — no API key needed)
The `wikipedia` Python library searches and retrieves article summaries. It's a reliable, free source of general technical knowledge.

**Real-world equivalent:** Your internal Confluence, Notion, or SharePoint wiki. Same swap pattern.

### Web Search via Tavily (live — optional, free tier available)
Tavily's API searches the web and returns clean extracted page content (not just snippets). It's purpose-built for LLM/RAG use cases. Free tier gives 1,000 searches/month.

**Real-world equivalent:** Internal documentation portal search, Elasticsearch over your docs site, or Stack Overflow for Teams.

### The Synthesis Step
After all sources return their results, the orchestrator **tags each chunk with its source** (e.g., `[Source: Internal KB: defect_analysis.md]`), merges them into one context block, and sends it to Claude on Bedrock. Claude synthesizes a single answer and **cites which source each claim comes from**.

---

## Architecture

![Architecture](docs/images/12_architecture.png)

```
User Query (via API Gateway or CLI)
         |
         v
  +------------------+
  |   Orchestrator    |  (Lambda or local main.py)
  +------------------+
         |
    +----+----+----+----+
    |    |    |    |    |
    v    v    v    v    v
  FAISS  YT  Wiki  Web     <- 4 tool agents search in parallel
  (S3)  (API) (API) (Tavily)
    |    |    |    |
    +----+----+----+        <- merge with source tags
         |
         v
  Claude on Bedrock         <- synthesize + cite sources
         |
         v
  Cited Answer + Metadata   <- JSON response
```

---

## Project Structure

![Project Structure](docs/images/13_project_structure.png)

---

## Prerequisites — What You Need

### 1. Python 3.11+
```bash
python --version    # Must be 3.11 or higher
```
Download: https://www.python.org/downloads/

### 2. AWS CLI configured with credentials

![AWS Prereqs](docs/images/01_aws_prereqs.png)

```bash
aws --version                  # Verify AWS CLI is installed
aws sts get-caller-identity    # Verify credentials work
```

**If AWS CLI is not installed:**
- macOS: `brew install awscli`
- Windows: https://aws.amazon.com/cli/ (MSI installer)
- Linux: `curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip" && unzip awscliv2.zip && sudo ./aws/install`

**If credentials are not configured:**
```bash
aws configure
# Enter: Access Key ID, Secret Access Key, Region (us-east-1), Output format (json)
```

You need an IAM user with these permissions:
- `bedrock:InvokeModel` (for Claude and Titan)
- `s3:GetObject`, `s3:PutObject` (for FAISS index storage — AWS deployment only)
- `lambda:*`, `apigateway:*`, `cloudformation:*` (for AWS deployment only)

### 3. Bedrock Model Access enabled

![Bedrock Models](docs/images/02_bedrock_models.png)

Go to: **AWS Console > Amazon Bedrock > Model access** (in your chosen region)

Enable these two models:
- **Anthropic Claude 3.5 Sonnet v2** (`anthropic.claude-3-5-sonnet-20241022-v2:0`)
- **Amazon Titan Text Embeddings V2** (`amazon.titan-embed-text-v2:0`)

**Important:** Bedrock is not available in all regions. Use `us-east-1` (N. Virginia) or `us-west-2` (Oregon) — these have the best model availability.

### 4. (Optional) Tavily API Key for web search
- Sign up at https://tavily.com/ (free tier: 1,000 searches/month, no credit card)
- YouTube and Wikipedia work without any API key

---

## Step-by-Step Setup Guide

### Step 1: Download and open in VS Code

1. Download `rag-bedrock-pipeline.zip` and extract it
2. Open VS Code > File > Open Folder > select `rag-bedrock-pipeline`
3. Open the terminal: `Ctrl+`` ` (Windows/Linux) or `Cmd+`` ` (macOS)

### Step 2: Create Virtual Environment

![Virtual Env](docs/images/03_virtual_env.png)

**macOS/Linux:**
```bash
cd rag-bedrock-pipeline
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
cd rag-bedrock-pipeline
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies

![Install Deps](docs/images/04_install_deps.png)

```bash
pip install -r requirements.txt
```

**Key packages installed:**

| Package | Purpose |
|---------|---------|
| `boto3` | AWS SDK for Python |
| `langchain-aws` | LangChain integration for Bedrock |
| `faiss-cpu` | Vector similarity search |
| `wikipedia` | Wikipedia article retrieval |
| `youtube-search-python` | YouTube video search |
| `youtube-transcript-api` | YouTube caption extraction |
| `tavily-python` | Web search API client |
| `pydantic` | Schema validation |
| `rich` | Beautiful terminal output |

### Step 4: Configure .env

![Configure .env](docs/images/05_env_config.png)

```bash
cp .env.example .env
```

Open `.env` and set:

```env
# REQUIRED
AWS_REGION=us-east-1
AWS_PROFILE=default

# Bedrock models (these are the defaults — change only if needed)
BEDROCK_LLM_MODEL_ID=anthropic.claude-3-5-sonnet-20241022-v2:0
BEDROCK_EMBEDDING_MODEL_ID=amazon.titan-embed-text-v2:0

# OPTIONAL — web search (free 1000/month at tavily.com)
TAVILY_API_KEY=tvly-your-key-here

# These work without any API key
YOUTUBE_ENABLED=true
WIKIPEDIA_ENABLED=true
```

### Step 5: Build the FAISS Knowledge Base Index

![Ingest](docs/images/06_ingest.png)

```bash
python main.py --ingest
```

This reads the 5 QA knowledge documents, generates embedding vectors via Bedrock Titan, and saves a FAISS index to disk. Run this once (or whenever you add new documents).

### Step 6: Run the Platform

![Interactive Mode](docs/images/07_interactive.png)

**Interactive mode:**
```bash
python main.py
```

Try these queries:

```
Query> How to generate synthetic test data for a payment gateway?
Query> What is boundary value analysis with examples?
Query> How to do root cause analysis for intermittent failures?
Query> What tools exist for API load testing?
Query> How to test AI/ML models in production?
```

### Step 7: See the Output

![Sample Output](docs/images/08_sample_output.png)

Every response shows:
- **Sources table** — which source types were searched and how many results each returned
- **Synthesized answer** — combines all sources with `[Source: ...]` citations
- **Sources list** — every document and URL that contributed to the answer

### Step 8: Run Unit Tests (zero AWS cost)

![Unit Tests](docs/images/09_unit_tests.png)

```bash
pytest tests/ -v
```

12 tests covering schema validation, context building, and result models. No AWS or LLM calls — runs in under 1 second, costs nothing.

### Step 9: Deploy to AWS (Optional)

![AWS Deploy](docs/images/10_aws_deploy.png)

**Prerequisites for deployment:**
- An S3 bucket (create one: `aws s3 mb s3://my-rag-bucket --region us-east-1`)
- AWS SAM CLI installed (`pip install aws-sam-cli`)

**Deploy:**
```bash
cd lambda_deploy
chmod +x deploy.sh
./deploy.sh my-rag-bucket us-east-1
```

This uploads the FAISS index to S3, packages the Lambda function, and creates the API Gateway endpoint.

### Step 10: Test the Deployed API

![Test API](docs/images/11_test_api.png)

```bash
curl -X POST https://YOUR-API-ID.execute-api.us-east-1.amazonaws.com/prod/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "What is boundary value analysis?"}'
```

---

## API Keys — Full Reference

| Key | Required? | What it does | Cost | Where to get it |
|-----|-----------|-------------|------|-----------------|
| AWS credentials | **Yes** | Access Bedrock, S3, Lambda | Pay-per-use | `aws configure` |
| `TAVILY_API_KEY` | No | Web search | Free 1K/month | https://tavily.com/ |
| YouTube | No key needed | Video transcript search | Free | Built-in |
| Wikipedia | No key needed | Article search | Free | Built-in |

### AWS Bedrock Pricing (approximate)

| Service | Cost |
|---------|------|
| Claude 3.5 Sonnet (input) | $3.00 / 1M tokens |
| Claude 3.5 Sonnet (output) | $15.00 / 1M tokens |
| Titan Embeddings V2 | $0.02 / 1M tokens |
| **Per query (typical)** | **~$0.005-0.02** |
| Build FAISS index (42 chunks) | ~$0.001 |
| Lambda (128MB, 10s) | ~$0.00002 per request |

---

## Troubleshooting

### Error: AWS credentials not configured

![AWS Error](docs/images/14_error_aws.png)

**Fix:** Run `aws configure` and enter your Access Key ID, Secret Access Key, and region. Or set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in your `.env` file.

---

### Error: Bedrock AccessDeniedException

![Bedrock Error](docs/images/15_error_bedrock.png)

**Fix:**
1. Go to AWS Console > Amazon Bedrock > Model access
2. Click "Manage model access"
3. Enable "Anthropic Claude 3.5 Sonnet v2" and "Amazon Titan Embeddings V2"
4. Wait 1-5 minutes for access to be granted
5. Make sure you're in the same region as your `.env` (`AWS_REGION`)

---

### Error: No .env file found

**Fix:** `cp .env.example .env` then edit it.

---

### Error: FAISS index not found

**Fix:** Run `python main.py --ingest` to build it.

---

### Error: ModuleNotFoundError

**Fix:** Activate your virtual environment (`source venv/bin/activate`) and run `pip install -r requirements.txt`.

---

### YouTube returns empty results

**Possible causes:**
- YouTube is rate-limiting your IP (wait 5 minutes)
- The query doesn't match any videos with transcripts
- Some regions block YouTube API access

**Fix:** This is non-critical. The pipeline continues with other sources. Set `YOUTUBE_ENABLED=false` in `.env` to skip YouTube entirely.

---

### Web search returns empty results

**Fix:** Set `TAVILY_API_KEY` in `.env`. Without it, web search is silently disabled (the pipeline uses internal KB + YouTube + Wikipedia).

---

## Customization

### Add Your Own Documents
1. Add `.md` files to `knowledge_base/docs/`
2. Run `python main.py --ingest`
3. The FAISS retriever will now search your new documents

### Swap YouTube for Internal Video Transcripts
In `agents/youtube_agent.py`, replace the YouTube search with an S3/filesystem search over your `.txt` transcript files. The function signature stays the same — just change the data source.

### Swap Wikipedia for Confluence
In `agents/wikipedia_agent.py`, replace the Wikipedia API calls with Confluence REST API calls. Same pattern: search, retrieve content, return structured results.

### Change the Bedrock Model
In `.env`, change `BEDROCK_LLM_MODEL_ID` to any Bedrock-supported model:
- `anthropic.claude-3-5-sonnet-20241022-v2:0` (recommended)
- `anthropic.claude-3-haiku-20240307-v1:0` (cheaper, faster)
- `amazon.titan-text-premier-v1:0` (AWS native)

### Disable Sources You Don't Need
In `.env`:
```env
YOUTUBE_ENABLED=false       # Skip YouTube
WIKIPEDIA_ENABLED=false     # Skip Wikipedia
TAVILY_API_KEY=             # Skip web search (leave blank)
```

The internal FAISS knowledge base always runs.
