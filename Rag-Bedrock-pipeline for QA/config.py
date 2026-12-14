"""
Centralized configuration — loads from .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(_env_path)


class Settings:
    # AWS
    AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")
    AWS_PROFILE: str = os.getenv("AWS_PROFILE", "default")

    # Bedrock Models
    BEDROCK_LLM_MODEL_ID: str = os.getenv(
        "BEDROCK_LLM_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0"
    )
    BEDROCK_EMBEDDING_MODEL_ID: str = os.getenv(
        "BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0"
    )

    # Tool Agents
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
    YOUTUBE_ENABLED: bool = os.getenv("YOUTUBE_ENABLED", "true").lower() == "true"
    WIKIPEDIA_ENABLED: bool = os.getenv("WIKIPEDIA_ENABLED", "true").lower() == "true"

    # Run Mode
    RUN_MODE: str = os.getenv("RUN_MODE", "local").lower()

    # S3
    S3_BUCKET_NAME: str = os.getenv("S3_BUCKET_NAME", "")
    S3_INDEX_PREFIX: str = os.getenv("S3_INDEX_PREFIX", "rag-bedrock/faiss-index")

    # Retrieval
    RETRIEVAL_CONFIDENCE_THRESHOLD: float = float(
        os.getenv("RETRIEVAL_CONFIDENCE_THRESHOLD", "0.6")
    )

    # Paths
    PROJECT_ROOT: Path = Path(__file__).resolve().parent
    KNOWLEDGE_BASE_DIR: Path = PROJECT_ROOT / "knowledge_base" / "docs"
    FAISS_INDEX_DIR: Path = PROJECT_ROOT / "knowledge_base" / "faiss_index"


settings = Settings()
