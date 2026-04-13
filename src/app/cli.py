from __future__ import annotations

from src.rag.retriever import Retriever
from src.rag.prompt import build_rag_prompt
from src.rag.generator import generate_with_ollama


def main() -> None:
    print("Loading retriever...")
    retriever = Retriever()

    print("Baseline RAG chatbot ready.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        results = retriever.search(question, top_k=4)

        if not results:
            print("Assistant: I could not find relevant context.\n")
            continue

        prompt = build_rag_prompt(question, results)
        answer = generate_with_ollama(prompt)

        print("\nRetrieved chunks:")
        for i, r in enumerate(results, start=1):
            print(f"  {i}. {r['source']} | score={r['score']:.4f}")

        print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    main()