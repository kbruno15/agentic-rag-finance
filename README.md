# Agentic RAG Finance Assistant

A web-based financial guidance system using Retrieval-Augmented Generation (RAG) with an agentic reflection workflow.

## Overview

This project implements and compares two approaches:

- **Baseline RAG** – retrieves relevant financial knowledge and generates answers.
- **Agentic RAG** – extends baseline with a reflection loop (draft → critique → revise) to improve answer quality.

The system also includes a **dashboard interface** that allows users to input financial transactions and receive contextual financial advice.

---

## Features

- Retrieval-based question answering (RAG)
- Agentic reflection workflow
- Financial knowledge base (trusted sources)
- Evaluation framework (baseline vs agentic)
- Web dashboard (Vue.js)
- FastAPI backend
- Local LLM via Ollama

---

## Tech Stack

### Backend
- Python
- FastAPI
- Ollama (local LLM)

### Frontend
- Vue.js
- HTML/CSS

### Data & Processing
- Custom financial dataset (MoneyHelper, CFPB, OECD)
- Vector search (RAG pipeline)

---

## Project Structure
agentic-rag-finance/
│
├── src/
│ ├── rag/ # RAG pipeline (retriever, generator, reflection)
│ ├── ingest/ # Data ingestion & chunking
│ ├── evaluation/ # Evaluation scripts and results
│ ├── api/ # FastAPI backend
│ └── app/ # CLI interfaces
│
├── data/raw/ # Financial dataset
├── frontend/ # Vue.js UI
├── requirements.txt
└── README.md


---

## How to Run

### 1. Clone the repository

git clone https://github.com/kbruno15/agentic-rag-finance.git

cd agentic-rag-finance


### 2. Create virtual environment

python -m venv .venv
..venv\Scripts\activate


### 3. Install dependencies

pip install -r requirements.txt


### 4. Run backend

uvicorn src.api.main:app --reload


Backend runs at:

http://127.0.0.1:8000


### 5. Open frontend
Open:

frontend/index.html


---

## Running the RAG System (CLI)

### Baseline

python -m src.app.cli


### Agentic (with reflection)

python -m src.app.cli_reflect


---

## Evaluation

Evaluation compares:
- Grounding
- Clarity
- Completeness

Results stored in:

src/evaluation/evaluation_scores.csv


---

## Dataset Sources

- MoneyHelper (UK financial guidance)
- Consumer Financial Protection Bureau (CFPB)
- OECD Financial Literacy resources

All data is used for educational and research purposes.

---

## Key Concept: Agentic RAG

The agentic system improves responses through:

1. Draft generation  
2. Self-critique  
3. Revision  

This mimics human reasoning and improves reliability.

---

## Author

Bruno Kwizera  
BSc Computer Science (Systems Engineering)  
Middlesex University Mauritius  

---

## Notes

- `.venv` is excluded from version control
- Ollama must be installed and running locally
- Model used: `llama3.2:1b` (configurable)

---

## Future Work

- Improve reflection accuracy
- Add real financial datasets (numerical)
- Enhance UI/UX
- Deploy system online

---