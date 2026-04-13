from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict

from src.rag.retriever import Retriever
from src.rag.prompt import build_rag_prompt
from src.rag.generator import generate_with_ollama
from src.rag.reflection import run_reflection_cycle


PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = PROJECT_ROOT / "src" / "evaluation" / "test_questions.json"
OUTPUT_PATH = PROJECT_ROOT / "src" / "evaluation" / "comparison_results.json"


def load_questions(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    retriever = Retriever()
    questions = load_questions(QUESTIONS_PATH)

    all_results: List[Dict] = []

    for i, question in enumerate(questions, start=1):
        print(f"\n[{i}/{len(questions)}] Question: {question}")

        retrieved_chunks = retriever.search(question, top_k=4)

        if not retrieved_chunks:
            result = {
                "question": question,
                "retrieved_chunks": [],
                "baseline_answer": "No relevant context found.",
                "draft_answer": "",
                "critique": "",
                "revised_answer": ""
            }
            all_results.append(result)
            continue

        # Baseline RAG
        baseline_prompt = build_rag_prompt(question, retrieved_chunks)
        baseline_answer = generate_with_ollama(baseline_prompt)

        # Agentic draft
        draft_prompt = build_rag_prompt(question, retrieved_chunks)
        draft_answer = generate_with_ollama(draft_prompt)

        # Reflection cycle
        reflection_result = run_reflection_cycle(question, draft_answer, retrieved_chunks)

        result = {
            "question": question,
            "retrieved_chunks": retrieved_chunks,
            "baseline_answer": baseline_answer,
            "draft_answer": draft_answer,
            "critique": reflection_result["critique"],
            "revised_answer": reflection_result["revised_answer"]
        }

        all_results.append(result)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved comparison results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()