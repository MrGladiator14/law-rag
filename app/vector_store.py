import os
import sys

import pysqlite3
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

from langchain_chroma import Chroma
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from app.config import (
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    EMBED_MODEL,
    CHROMA_PERSIST_DIR,
)

COLLECTION_NAME = "law_docs"


def get_embedder() -> NVIDIAEmbeddings:
    return NVIDIAEmbeddings(
        model=EMBED_MODEL,
        api_key=NVIDIA_API_KEY,
        base_url=NVIDIA_BASE_URL,
        truncate="END",
    )


def get_vector_store(embedder: NVIDIAEmbeddings) -> Chroma:
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedder,
        persist_directory=CHROMA_PERSIST_DIR,
    )


def collection_count(embedder: NVIDIAEmbeddings | None = None) -> int:
    embedder = embedder or get_embedder()
    vector_store = get_vector_store(embedder)
    try:
        return vector_store._collection.count()
    except Exception:
        return 0


def reset_collection():
    import shutil
    if os.path.exists(CHROMA_PERSIST_DIR):
        shutil.rmtree(CHROMA_PERSIST_DIR)
