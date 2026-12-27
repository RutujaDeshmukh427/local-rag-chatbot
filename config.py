"""Central configuration for the local RAG assistant."""

QDRANT_URL = None
QDRANT_PATH = "qdrant_data"
COLLECTION_NAME = "ai_docs"

# Local embedding model (Sentence-Transformers)
EMBED_MODEL = "intfloat/multilingual-e5-small"

# Local open-source LLM (< 4B parameters) served via Ollama
LLM_MODEL = "qwen2.5:1.5b"

# Chunking parameters (in words)
CHUNK_SIZE = 150
CHUNK_OVERLAP = 40

# Retrieval parameters
TOP_K = 4
MIN_SCORE = 0.79

# Default 157-page public document (AICTE Model Curriculum for B.Tech CSE AI & DS)
DEFAULT_PDF = "data/aicte_aids_curriculum.pdf"
