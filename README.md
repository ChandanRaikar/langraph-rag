# LangGraph Document RAG

A starter Retrieval-Augmented Generation (RAG) application using LangGraph, OpenAI embeddings/chat models, and ChromaDB.

## Features

- Ingest PDF, DOCX, and TXT files from `documents/`
- Split documents into overlapping chunks
- Embed and persist chunks in ChromaDB
- Retrieve relevant chunks for a question
- Generate grounded answers with source filenames and page metadata
- Simple command-line interface

## Requirements

- Python 3.10+
- An OpenAI API key

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API key.

## Add documents

Place `.pdf`, `.docx`, and `.txt` files in the `documents/` folder. PDF page metadata is preserved by the PDF loader.

## Run

```bash
python -m app.main
```

Choose `1` to ingest documents, then choose `2` to ask questions.

## Project structure

```text
langgraph-rag/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── graph.py
│   └── main.py
├── documents/
├── vectorstore/
├── .env.example
├── .gitignore
└── requirements.txt
```

## Notes

- This is a starter implementation, not a hardened production service.
- Re-ingesting unchanged files uses deterministic chunk IDs. If you substantially change chunking settings or want a clean rebuild, remove the contents of `vectorstore/` and ingest again.
- For production, add authentication, tenant-aware metadata filters, document deletion/versioning, upload validation, rate limits, observability, and retrieval/answer evaluation.
- Never commit your `.env` file or API key.
