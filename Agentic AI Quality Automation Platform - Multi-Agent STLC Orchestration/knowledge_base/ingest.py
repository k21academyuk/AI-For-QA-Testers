"""
Document Ingestion — loads markdown docs into FAISS vector store.
Run this once to build the index, or whenever docs are updated.
"""

import sys
from pathlib import Path

# Allow running as a script from the knowledge_base directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from config import settings
from utils.llm_factory import get_embeddings


def ingest_documents() -> FAISS:
    """Load all markdown docs, chunk them, and build a FAISS index."""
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

    # Chunk documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # Build FAISS index
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Save to disk
    index_dir = str(settings.FAISS_INDEX_DIR)
    vectorstore.save_local(index_dir)
    print(f"FAISS index saved to: {index_dir}")

    return vectorstore


def load_vectorstore() -> FAISS:
    """Load an existing FAISS index from disk, or build one if missing."""
    index_dir = str(settings.FAISS_INDEX_DIR)

    if Path(index_dir).exists() and (Path(index_dir) / "index.faiss").exists():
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
