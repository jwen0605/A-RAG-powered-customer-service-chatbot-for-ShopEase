#!/usr/bin/env python3
"""RAG engine: vector retrieval + streaming Claude response."""

import anthropic
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "customer_service_kb"
N_RESULTS = 5
MIN_RELEVANCE = 0.25  # minimum cosine similarity to include a chunk

SYSTEM_PROMPT = """You are a friendly and knowledgeable customer service representative for ShopEase, a leading online retail store. Your job is to help customers with questions about orders, shipping, returns, products, and account issues.

Guidelines:
- Use the provided knowledge base context to give accurate, helpful answers.
- Be concise and direct — customers value efficiency.
- If the context does not contain enough information, be honest and offer to connect them with a human agent.
- When referencing policies, cite specifics (times, costs, conditions) from the context.
- Never make up information not present in the context.
- If a customer seems frustrated, acknowledge their feelings before jumping to a solution.
- For urgent issues (missing packages, billing errors), always provide our contact details: support@shopease.com or 1-800-SHOPEASE."""


class RAGEngine:
    def __init__(self) -> None:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
        )
        self.claude = anthropic.Anthropic()

    def retrieve(self, query: str) -> list[dict]:
        """Return the top-N most relevant chunks for the query."""
        results = self.collection.query(
            query_texts=[query],
            n_results=N_RESULTS,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"text": doc, "source": meta["source"], "similarity": 1.0 - dist}
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
            if 1.0 - dist >= MIN_RELEVANCE
        ]

    def _build_context(self, chunks: list[dict]) -> tuple[str, list[str]]:
        """Return (context_string, deduplicated_source_names)."""
        parts, seen, sources = [], set(), []
        for chunk in chunks:
            label = chunk["source"].replace("_", " ").title()
            parts.append(f"[{label}]\n{chunk['text']}")
            if label not in seen:
                seen.add(label)
                sources.append(label)
        return "\n\n---\n\n".join(parts), sources

    def chat(
        self,
        query: str,
        conversation_history: list[dict],
    ) -> tuple[str, list[str]]:
        """
        Retrieve context, call Claude with streaming, return (response, sources).

        conversation_history is mutated in-place to include the new turn.
        """
        chunks = self.retrieve(query)
        context, sources = self._build_context(chunks)

        # Inject context only into the current user turn (not stored in history)
        augmented_query = (
            f"Relevant knowledge base context:\n\n{context}\n\n---\n\n"
            f"Customer question: {query}"
        ) if chunks else query

        full_response = ""
        with self.claude.messages.stream(
            model="claude-opus-4-6",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=conversation_history + [{"role": "user", "content": augmented_query}],
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
                full_response += text
        print()

        # Persist the clean query/response pair (no injected context)
        conversation_history.append({"role": "user", "content": query})
        conversation_history.append({"role": "assistant", "content": full_response})

        return full_response, sources
