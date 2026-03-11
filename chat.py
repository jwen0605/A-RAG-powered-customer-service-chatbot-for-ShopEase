#!/usr/bin/env python3
"""Interactive customer service chatbot CLI."""

import sys
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    print("ShopEase Customer Service — type 'quit' to exit\n")

    try:
        from rag import RAGEngine
        engine = RAGEngine()
    except Exception as e:
        print(f"Failed to load knowledge base: {e}")
        print("Run `python ingest.py` first.")
        sys.exit(1)

    conversation_history: list[dict] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            break

        print("\nAgent: ", end="", flush=True)
        try:
            _, sources = engine.chat(user_input, conversation_history)
        except Exception as e:
            print(f"\nError: {e}\n")
            continue

        if sources:
            print(f"  [Sources: {', '.join(sources)}]\n")
        else:
            print()


if __name__ == "__main__":
    main()
