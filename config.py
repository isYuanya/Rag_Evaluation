import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── LLM ──────────────────────────────────────────
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# ── Paths ────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

INDEX_PATH = DATA_DIR / "knowledge.index"
CHUNKS_PATH = DATA_DIR / "chunks.pkl"

# ── HuggingFace 镜像 (国内必配) ──────────────────
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")

# ── Embedding ────────────────────────────────────
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# ── RAG ──────────────────────────────────────────
CHUNK_SIZE = 300        # characters per chunk
CHUNK_OVERLAP = 50      # overlap between chunks
TOP_K = 3               # default retrieved chunks

# ── Evaluation ───────────────────────────────────
TEST_QA_COUNT = 10      # auto-generated test questions