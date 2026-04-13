from __future__ import annotations
from typing import List, Dict, Optional


def build_rag_prompt(
    question: str,
    retrieved_chunks: List[Dict],
    dashboard_summary: Optional[str] = None
) -> str:
    context_blocks = []

    for chunk in retrieved_chunks:
        context_blocks.append(chunk["text"])

    retrieved_context = "\n\n".join(context_blocks)

    dashboard_section = ""
    if dashboard_summary:
        dashboard_section = f"""
Dashboard Context:
{dashboard_summary}
""".strip()

    prompt = f"""
You are a helpful financial guidance assistant.

Answer the user's question using:
1. the dashboard context if provided
2. the retrieved financial guidance context below

Rules:
- Use only the provided dashboard context and retrieved context
- Do not add facts that are not supported by the provided information
- Do not mention sources, source numbers, chunk IDs, or references
- Do not say "according to the context"
- Do not present yourself as a professional financial advisor
- Keep the answer clear, practical, and educational
- Prefer one short paragraph or a few short bullet points
- If the question asks about the user's finances, use the dashboard context directly
- If the information is insufficient, say that clearly

{dashboard_section}

Retrieved Financial Guidance:
{retrieved_context}

User Question:
{question}

Final Answer:
""".strip()

    return prompt