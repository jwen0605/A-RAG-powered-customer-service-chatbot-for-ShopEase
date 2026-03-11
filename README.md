# AskEase

A RAG-powered customer service chatbot for ShopEase, built with Claude and ChromaDB.

## How it works

```
User question
     │
     ▼
Embed question (all-MiniLM-L6-v2)
     │
     ▼
Search ChromaDB → top 5 relevant chunks
     │
     ▼
Inject chunks as context → Claude (claude-opus-4-6)
     │
     ▼
Streamed response + source attribution
```

## Project structure

```
AskEase/
├── ingest.py          # Index knowledge base into ChromaDB (run once)
├── rag.py             # Retrieval + Claude generation
├── chat.py            # Interactive CLI
└── data/
    ├── faqs.txt
    ├── shipping_policy.txt
    ├── return_policy.txt
    └── products.txt
```

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add API key
cp .env.example .env
# Edit .env → ANTHROPIC_API_KEY=sk-ant-...

# 3. Build the knowledge base
python ingest.py

# 4. Start chatting
python chat.py
```

## Adding your own knowledge base

Drop any `.txt` files into `data/` and re-run `python ingest.py`. Each file becomes a named source shown after every response.

## Stack

| Component | Library |
|-----------|---------|
| LLM | Claude (`claude-opus-4-6`) via Anthropic API |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers |
| Vector store | ChromaDB (local, persistent) |
