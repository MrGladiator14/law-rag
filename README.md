# Law RAG

A Retrieval-Augmented Generation system for legal documents. Ingests PDFs from a `knowledgebase/` directory and serves a FastAPI endpoint for hybrid search (vector + BM25) over legal text using NVIDIA AI Foundation Models.

## Prerequisites

- Python 3.12+
- [NVIDIA API key](https://build.nvidia.com/) set as `NVIDIA_API_KEY` in `.env`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Start the API server:

```bash
uvicorn app.main:app --reload
```

Place PDF documents in `knowledgebase/`. On startup, the server automatically parses, chunks, embeds, and indexes them into a Chroma vector store.

### API Endpoints

| Method | Path         | Description                        |
|--------|--------------|------------------------------------|
| GET    | `/health`    | Service status and index summary   |
| POST   | `/query`     | Submit a question (see schema below) |
| POST   | `/reindex`   | Clear and rebuild the index        |

### Query Example

```json
{
  "question": "What are the requirements for a valid contract?",
  "top_k": 5
}
```

## Project Structure

```
law-rag/
├── app/
│   ├── main.py          # FastAPI application and routes
│   ├── config.py        # Configuration and constants
│   ├── ingest.py        # PDF loading and chunking
│   ├── rag.py           # RAG orchestration (retrieve + generate)
│   ├── retriever.py     # Hybrid retriever (vector + BM25)
│   └── vector_store.py  # Chroma vector store interface
├── chroma_db/           # Persisted vector store
├── knowledgebase/       # Place PDFs here
└── cache/               # Serialized chunk cache
```
