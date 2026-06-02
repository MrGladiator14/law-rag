import os
import glob
import hashlib
import pickle

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import KNOWLEDGEBASE_DIR, CHUNKS_CACHE_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def _pdfs_hash() -> str:
    pattern = os.path.join(KNOWLEDGEBASE_DIR, "*.pdf")
    pdf_files = sorted(glob.glob(pattern))
    hasher = hashlib.sha256()
    for path in pdf_files:
        stat = os.stat(path)
        hasher.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return hasher.hexdigest()


def save_chunks_cache(chunks: list[Document]):
    os.makedirs(CHUNKS_CACHE_DIR, exist_ok=True)
    with open(os.path.join(CHUNKS_CACHE_DIR, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)
    with open(os.path.join(CHUNKS_CACHE_DIR, "pdfs_hash.txt"), "w") as f:
        f.write(_pdfs_hash())


def load_chunks_cache() -> list[Document] | None:
    hash_file = os.path.join(CHUNKS_CACHE_DIR, "pdfs_hash.txt")
    chunks_file = os.path.join(CHUNKS_CACHE_DIR, "chunks.pkl")
    if not os.path.exists(hash_file) or not os.path.exists(chunks_file):
        return None
    with open(hash_file) as f:
        saved_hash = f.read().strip()
    if saved_hash != _pdfs_hash():
        return None
    with open(chunks_file, "rb") as f:
        return pickle.load(f)


def load_and_chunk_pdfs() -> list[Document]:
    pattern = os.path.join(KNOWLEDGEBASE_DIR, "*.pdf")
    pdf_files = sorted(glob.glob(pattern))

    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {KNOWLEDGEBASE_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_docs = []
    for path in pdf_files:
        source_name = os.path.splitext(os.path.basename(path))[0]
        reader = PdfReader(path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages.append(Document(page_content=text, metadata={"source": source_name, "page": i + 1, "file": path}))
        chunks = splitter.split_documents(pages)
        all_docs.extend(chunks)

    return all_docs
