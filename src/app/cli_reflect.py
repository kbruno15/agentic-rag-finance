from __future__ import annotations

from src.rag.retriever import Retriever
from src.rag.prompt import build_rag_prompt
from src.rag.generator import generate_with_ollama
from src.rag.reflection import run_reflection_cycle


def main() -> None:
    print("Loading retriever...")
    retriever = Retriever()

    print("Agentic RAG chatbot with reflection ready.")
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

        draft_prompt = build_rag_prompt(question, results)
        draft_answer = generate_with_ollama(draft_prompt)

        reflection_result = run_reflection_cycle(question, draft_answer, results)
        critique = reflection_result["critique"]
        revised_answer = reflection_result["revised_answer"]

        print("\nRetrieved chunks:")
        for i, r in enumerate(results, start=1):
            print(f"  {i}. {r['source']} | score={r['score']:.4f}")

        print(f"\nDraft Answer:\n{draft_answer}\n")
        print(f"Critique:\n{critique}\n")
        print(f"Final Revised Answer:\n{revised_answer}\n")


if __name__ == "__main__":
    main()