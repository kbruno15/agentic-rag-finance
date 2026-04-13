from __future__ import annotations

from typing import List, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.rag.retriever import Retriever
from src.rag.prompt import build_rag_prompt
from src.rag.generator import generate_with_ollama
from src.rag.reflection import run_reflection_cycle
from src.rag.dashboard_context import build_dashboard_summary


app = FastAPI(title="Agentic RAG Financial Guidance API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = Retriever()


class Transaction(BaseModel):
    amount: float
    category: str
    type: Literal["income", "expense"]


class AskRequest(BaseModel):
    question: str
    transactions: List[Transaction] = []


class AskResponse(BaseModel):
    answer: str


@app.get("/")
def root():
    return {"message": "FastAPI backend is running."}


@app.post("/ask-baseline", response_model=AskResponse)
def ask_baseline(request: AskRequest):
    question = request.question.strip()

    if not question:
        return AskResponse(answer="Please enter a valid question.")

    retrieved_chunks = retriever.search(question, top_k=4)
    dashboard_summary = build_dashboard_summary([t.model_dump() for t in request.transactions])

    prompt = build_rag_prompt(
        question=question,
        retrieved_chunks=retrieved_chunks,
        dashboard_summary=dashboard_summary
    )
    answer = generate_with_ollama(prompt)

    return AskResponse(answer=answer)


@app.post("/ask-agentic", response_model=AskResponse)
def ask_agentic(request: AskRequest):
    question = request.question.strip()

    if not question:
        return AskResponse(answer="Please enter a valid question.")

    retrieved_chunks = retriever.search(question, top_k=4)
    dashboard_summary = build_dashboard_summary([t.model_dump() for t in request.transactions])

    prompt = build_rag_prompt(
        question=question,
        retrieved_chunks=retrieved_chunks,
        dashboard_summary=dashboard_summary
    )
    draft_answer = generate_with_ollama(prompt)

    reflection_result = run_reflection_cycle(question, draft_answer, retrieved_chunks)
    revised_answer = reflection_result["revised_answer"]

    return AskResponse(answer=revised_answer)