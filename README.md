# Financial Reports RAG Assistant

## Overview
This project, **AlphaQuery**, is a Retrieval-Augmented Generation system for answering questions over public investment outlook reports. It builds a document pipeline from PDFs to page-level extraction, chunks, vector retrieval, hybrid retrieval, grounded answer generation, citations, and evaluation.

## Features
- PDF ingestion into Bronze page-level JSON
- Silver chunking with document and page metadata
- Chroma-based vector indexing
- Baseline dense retrieval
- Enhanced hybrid retrieval using dense search, BM25, Reciprocal Rank Fusion, and lexical reranking
- Grounded LLM prompting with source citations
- Streamlit interface
- Gold-set evaluation and metrics
- Tests for retrieval and evaluation utilities

## Project structure
```text
app/              Streamlit app
configs/          Config-driven settings
src/ingestion/    Bronze, Silver, and Gold builders
src/rag/          Retrieval, prompts, generation, citations
src/evaluation/   Evaluation utilities
tests/            Unit tests
data/documents/   Source PDFs
data/bronze/      Extracted page-level data
data/silver/      Chunked data
data/evaluation/  Gold set and evaluation outputs
docs/             Architecture, report, demo log, AI-use statement
```

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Add your API key to `.env`:
```bash
GROQ_API_KEY=your_api_key_here
```

## Usage
Build the pipeline:
```bash
make init
make ingest
make silver
make gold
```

Run the app:
```bash
make run
```

Run all setup/build/app steps:
```bash
make run-all
```

Run tests:
```bash
pytest
```

## Technologies used
Python, Streamlit, LangChain, ChromaDB, BM25-style keyword retrieval, MLflow, pytest, pandas, PyMuPDF, Groq/OpenAI-compatible LLM APIs.

## Security note
A real API key was present in the uploaded `.env` and original README. This cleaned version removes it and keeps only `.env.example`. Rotate that key before making any repository public.

## Suggested portfolio improvement
Add a screenshot of the Streamlit app and a short demo video showing baseline versus enhanced retrieval on one gold-set question.
