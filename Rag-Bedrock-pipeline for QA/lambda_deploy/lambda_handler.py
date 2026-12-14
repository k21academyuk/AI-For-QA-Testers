"""
AWS Lambda handler — serverless entry point for the RAG pipeline.
Receives queries via API Gateway, runs the orchestrator, returns JSON.
"""

import json
import sys
import os
import boto3
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["RUN_MODE"] = "lambda"

from agents.orchestrator import run_query


def download_faiss_index():
    """Download FAISS index from S3 to /tmp on Lambda cold start."""
    bucket = os.environ.get("S3_BUCKET_NAME", "")
    prefix = os.environ.get("S3_INDEX_PREFIX", "rag-bedrock/faiss-index")
    local_dir = "/tmp/faiss_index"

    if not bucket:
        print("WARNING: S3_BUCKET_NAME not set. FAISS index not available.")
        return

    if Path(local_dir).exists() and (Path(local_dir) / "index.faiss").exists():
        return  # Already downloaded (warm Lambda)

    Path(local_dir).mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3")

    for filename in ["index.faiss", "index.pkl"]:
        s3_key = f"{prefix}/{filename}"
        local_path = f"{local_dir}/{filename}"
        try:
            s3.download_file(bucket, s3_key, local_path)
            print(f"Downloaded s3://{bucket}/{s3_key} -> {local_path}")
        except Exception as e:
            print(f"Error downloading {s3_key}: {e}")

    # Point config to /tmp
    from config import settings
    settings.FAISS_INDEX_DIR = Path(local_dir)


def handler(event, context):
    """Lambda entry point."""
    # Download FAISS index on cold start
    download_faiss_index()

    # Parse request
    try:
        if isinstance(event.get("body"), str):
            body = json.loads(event["body"])
        else:
            body = event.get("body", event)

        query = body.get("query", "")
        if not query:
            return {
                "statusCode": 400,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({"error": "Missing 'query' field in request body"}),
            }
    except (json.JSONDecodeError, AttributeError):
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": "Invalid JSON in request body"}),
        }

    # Run the RAG pipeline
    try:
        result = run_query(query)
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "query": result.query,
                "answer": result.answer,
                "sources_used": result.sources_used,
                "source_count": result.source_count,
            }),
        }
    except Exception as e:
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(e)}),
        }
