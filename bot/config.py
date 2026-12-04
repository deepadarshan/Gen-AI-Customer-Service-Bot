import os
from pathlib import Path
from dotenv import load_dotenv

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
INDEX_DIR = PROJECT_ROOT / "faiss_index"

# Load .env (override with explicit values from .env if present)
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Dataset path resolution (support data/faq_dataset.csv or root faq_dataset.csv)
DEFAULT_CSV = DATA_DIR / "faq_dataset.csv"
if not DEFAULT_CSV.exists():
    ALT_CSV = PROJECT_ROOT / "faq_dataset.csv"
    CSV_PATH = ALT_CSV if ALT_CSV.exists() else DEFAULT_CSV
else:
    CSV_PATH = DEFAULT_CSV

# LLM Providers: Groq (default/recommended) and OpenAI
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

if GROQ_API_KEY and not GROQ_API_KEY.startswith("your_"):
    LLM_PROVIDER = "groq"
    ACTIVE_API_KEY = GROQ_API_KEY
    ACTIVE_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
    CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen/qwen3.8-27b").strip()
    IS_ONLINE = True
elif OPENAI_API_KEY and not OPENAI_API_KEY.startswith("your_"):
    LLM_PROVIDER = "openai"
    ACTIVE_API_KEY = OPENAI_API_KEY
    ACTIVE_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip() or None
    CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini").strip()
    IS_ONLINE = True
else:
    LLM_PROVIDER = "offline"
    ACTIVE_API_KEY = ""
    ACTIVE_BASE_URL = None
    CHAT_MODEL = "Offline (Rule-based)"
    IS_ONLINE = False

HAS_OPENAI_EMBEDDINGS = bool(OPENAI_API_KEY and not OPENAI_API_KEY.startswith("your_"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "local-dense-lsa" if not HAS_OPENAI_EMBEDDINGS else "text-embedding-3-small").strip()

# Hyperparameters
try:
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.28"))
except ValueError:
    SIMILARITY_THRESHOLD = 0.28

try:
    TOP_K = int(os.getenv("TOP_K", "4"))
except ValueError:
    TOP_K = 4

try:
    MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
except ValueError:
    MAX_HISTORY_TURNS = 6

# User input security limit
MAX_INPUT_CHARS = 500
API_MAX_RETRIES = 3
