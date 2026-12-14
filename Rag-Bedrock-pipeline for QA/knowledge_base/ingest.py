"""
Document Ingestion — loads QA knowledge base docs into FAISS with Bedrock Titan Embeddings.
Run once: python -m knowledge_base.ingest
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from config import settings
from utils.bedrock_client import get_embeddings


def ingest_documents() -> FAISS:
    """Load markdown docs, chunk them, embed with Titan, and save FAISS index."""
    docs_dir = str(settings.KNOWLEDGE_BASE_DIR)
    print(f"Loading documents from: {docs_dir}")

    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # Embed with Bedrock Titan and build FAISS index
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    index_dir = str(settings.FAISS_INDEX_DIR)
    vectorstore.save_local(index_dir)
    print(f"FAISS index saved to: {index_dir}")

    return vectorstore


def load_vectorstore() -> FAISS:
    """Load existing FAISS index or build if missing."""
    index_dir = str(settings.FAISS_INDEX_DIR)
    index_file = Path(index_dir) / "index.faiss"

    if index_file.exists():
        print("Loading existing FAISS index...")
        embeddings = get_embeddings()
        return FAISS.load_local(
            index_dir, embeddings, allow_dangerous_deserialization=True
        )

    print("No existing index found. Building from documents...")
    return ingest_documents()


if __name__ == "__main__":
    ingest_documents()
    print("Ingestion complete.")
