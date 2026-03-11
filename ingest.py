#!/usr/bin/env python3
"""Ingest knowledge base documents into ChromaDB."""

import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "customer_service_kb"


def chunk_text(text: str) -> list[str]:
    """Split text into chunks on paragraph boundaries."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def ingest_documents() -> None:
    """Load .txt files from data/ and store embeddings in ChromaDB."""
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    documents, metadatas, ids = [], [], []
    for filepath in sorted(DATA_DIR.glob("*.txt")):
        source = filepath.stem
        chunks = chunk_text(filepath.read_text(encoding="utf-8"))
        print(f"  {filepath.name}: {len(chunks)} chunks")
        for i, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({"source": source})
            ids.append(f"{source}_{i}")

    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"\nIndexed {len(documents)} chunks into '{CHROMA_DIR}'")


if __name__ == "__main__":
    print("Ingesting knowledge base documents...\n")
    ingest_documents()
    print("Done! Run `python chat.py` to start chatting.")
