import os
from dotenv import load_dotenv

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

EMBED_MODEL = "nvidia/nv-embed-v1"
LLM_MODEL = "meta/llama-3.3-70b-instruct"
LLM_MAX_TOKENS = 1024

CHROMA_PERSIST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "chroma_db"
)
KNOWLEDGEBASE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "knowledgebase"
)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5

CHUNKS_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "cache"
)

HYBRID_WEIGHTS = {
    "vector": 0.6,
    "bm25": 0.4,
}
