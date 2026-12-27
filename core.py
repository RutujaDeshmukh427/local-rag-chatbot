"""Shared resources: embedding model and Qdrant client (loaded once)."""
from functools import lru_cache

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

import config


@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def get_client():
    if config.QDRANT_URL:
        return QdrantClient(url=config.QDRANT_URL)
    return QdrantClient(path=config.QDRANT_PATH)


def embed_passages(texts):
    # E5 models expect the "passage: " prefix for indexed documents
    return get_embedder().encode(
        [f"passage: {t}" for t in texts],
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def embed_query(text):
    # E5 models expect the "query: " prefix for search queries
    return get_embedder().encode(f"query: {text}", normalize_embeddings=True).tolist()
