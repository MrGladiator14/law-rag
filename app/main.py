from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import NVIDIA_API_KEY
from app.ingest import load_and_chunk_pdfs, load_chunks_cache, save_chunks_cache
from app.rag import RAGEngine


app = FastAPI(title="Law RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine()


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class StatusResponse(BaseModel):
    status: str
    indexed_chunks: int
    pdfs_found: int


@app.on_event("startup")
def startup():
    if not NVIDIA_API_KEY:
        print("WARNING: NVIDIA_API_KEY not set. Set it to use the RAG pipeline.")
        return
    try:
        from app.vector_store import collection_count
        cached = load_chunks_cache()
        if cached is not None and collection_count() > 0:
            engine.warm_index(cached)
            print(f"Loaded {len(cached)} chunks from cache (skipped PDF parsing and embedding)")
        else:
            docs = load_and_chunk_pdfs()
            engine.rebuild_index(docs)
            save_chunks_cache(docs)
            print(f"Indexed {len(docs)} chunks from {len(set(d.metadata['source'] for d in docs))} PDFs")
    except FileNotFoundError as e:
        print(f"WARNING: {e}")


@app.get("/health", response_model=StatusResponse)
def health():
    if not NVIDIA_API_KEY:
        raise HTTPException(503, "NVIDIA_API_KEY not configured")
    try:
        docs = load_and_chunk_pdfs()
        pdfs = len(set(d.metadata["source"] for d in docs))
        return StatusResponse(status="ok", indexed_chunks=len(docs), pdfs_found=pdfs)
    except Exception as e:
        return StatusResponse(status=f"no pdfs: {e}", indexed_chunks=0, pdfs_found=0)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not NVIDIA_API_KEY:
        raise HTTPException(503, "NVIDIA_API_KEY not set")
    if not req.question.strip():
        raise HTTPException(400, "question cannot be empty")
    return engine.query(req.question, top_k=req.top_k)


@app.post("/reindex")
def reindex():
    if not NVIDIA_API_KEY:
        raise HTTPException(503, "NVIDIA_API_KEY not set")
    from app.vector_store import reset_collection
    reset_collection()
    engine.retriever.reset()
    docs = load_and_chunk_pdfs()
    engine.rebuild_index(docs)
    save_chunks_cache(docs)
    return {"status": "ok", "indexed_chunks": len(docs)}
