"""
AWS Bedrock client factory — creates LLM and Embeddings instances.
Uses langchain-aws (the official AWS LangChain integration).
"""

import boto3
from langchain_aws import ChatBedrock, BedrockEmbeddings
from config import settings


def _get_bedrock_runtime():
    """Create a Bedrock Runtime client."""
    session = boto3.Session(
        region_name=settings.AWS_REGION,
        profile_name=settings.AWS_PROFILE if settings.RUN_MODE == "local" else None,
    )
    return session.client("bedrock-runtime")


def get_llm(temperature: float = 0.0):
    """Return a ChatBedrock LLM instance (Claude on Bedrock)."""
    client = _get_bedrock_runtime()
    return ChatBedrock(
        client=client,
        model_id=settings.BEDROCK_LLM_MODEL_ID,
        model_kwargs={
            "temperature": temperature,
            "max_tokens": 4096,
        },
    )


def get_embeddings():
    """Return Bedrock Titan Embeddings instance."""
    client = _get_bedrock_runtime()
    return BedrockEmbeddings(
        client=client,
        model_id=settings.BEDROCK_EMBEDDING_MODEL_ID,
    )
