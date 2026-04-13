from __future__ import annotations
from typing import Dict, List

from src.rag.generator import generate_with_ollama


def _join_clean_context(retrieved_chunks: List[Dict]) -> str:
    return "\n\n".join(chunk["text"] for chunk in retrieved_chunks)


def build_critique_prompt(question: str, draft_answer: str, retrieved_chunks: List[Dict]) -> str:
    context_text = _join_clean_context(retrieved_chunks)

    prompt = f"""
You are reviewing a draft answer from a financial guidance assistant.

Evaluate the draft answer using ONLY the context below.

Focus on:
1. Grounding: Is the answer supported by the context?
2. Clarity: Is the wording easy to understand?
3. Completeness: Does it answer the question fully using the available context?
4. Helpfulness: Could the answer be more useful or better structured?
5. Conciseness: Is it too short, too long, or about right?

Rules:
- Do NOT rewrite the answer
- Do NOT add new financial information
- Do NOT mention source numbers, chunk IDs, or references
- Keep your critique structured and useful
- Identify what could be improved from the context

Return your response in exactly this format:

Grounded: Yes or No
Clear: Yes or No
Complete: Yes or No
Helpful: Yes or No
Length: Too Short / Good / Too Long

Main Issues:
- short bullet
- short bullet

Useful Additions From Context:
- short bullet
- short bullet

Improvement Advice:
- short bullet
- short bullet

If the answer is already strong, write:
Main Issues:
- No major issues

Useful Additions From Context:
- Nothing important is missing

Improvement Advice:
- Improve wording slightly if possible

Context:
{context_text}

User Question:
{question}

Draft Answer:
{draft_answer}

Critique:
""".strip()

    return prompt


def build_revision_prompt(
    question: str,
    draft_answer: str,
    critique: str,
    retrieved_chunks: List[Dict]
) -> str:
    context_text = _join_clean_context(retrieved_chunks)

    prompt = f"""
You are improving a financial guidance answer.

Use the context and critique below to write a better final answer.

Your goal:
- Improve wording, structure, and completeness where useful
- Keep the answer grounded in the context
- Make the answer more helpful than the draft when possible

Important:
- Do NOT simply copy the draft answer unless it truly needs no improvement
- If the critique identifies missing explanation that is supported by the context, include it
- You may expand slightly if it clearly improves understanding
- Prefer 1 short paragraph, or 2 short paragraphs if needed
- Target about 70 to 120 words

Strict rules:
- Use ONLY the provided context
- Do NOT add information not found in the context
- Do NOT mention the critique
- Do NOT mention sources, references, source numbers, or chunk IDs
- Do NOT include phrases like "according to the context"
- Do NOT include headings such as "Final Answer"
- Do NOT explain your reasoning
- Do NOT copy critique wording into the final answer
- Do NOT give professional financial advice
- If the context is insufficient, say: "I do not have enough information in the provided documents to answer that fully."

Context:
{context_text}

User Question:
{question}

Draft Answer:
{draft_answer}

Critique:
{critique}

Write only the improved final answer:
""".strip()

    return prompt


def clean_final_answer(text: str) -> str:
    cleaned = text.strip()

    unwanted_prefixes = [
        "Final Answer:",
        "Improved Final Answer:",
        "Revised Answer:",
        "Answer:",
    ]

    for prefix in unwanted_prefixes:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()

    return cleaned


def run_reflection_cycle(question: str, draft_answer: str, retrieved_chunks: List[Dict]) -> Dict[str, str]:
    critique_prompt = build_critique_prompt(question, draft_answer, retrieved_chunks)
    critique = generate_with_ollama(critique_prompt)

    revision_prompt = build_revision_prompt(question, draft_answer, critique, retrieved_chunks)
    revised_answer = generate_with_ollama(revision_prompt)
    revised_answer = clean_final_answer(revised_answer)

    return {
        "critique": critique.strip(),
        "revised_answer": revised_answer,
    }