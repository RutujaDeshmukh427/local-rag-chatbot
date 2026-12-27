"""Index a PDF into Qdrant.

Usage: python ingest.py [path/to/document.pdf] [--chunk-size 150] [--chunk-overlap 40]
"""
import argparse
import re
import uuid
from pathlib import Path

from pypdf import PdfReader
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

import config
from core import embed_passages, get_client


def chunk_pages(pages, size, overlap):
    """Split extracted pages into word chunks that can span page boundaries."""
    words, word_pages = [], []
    for page_no, text in pages:
        for w in text.split():
            words.append(w)
            word_pages.append(page_no)

    step = max(size - overlap, 1)
    chunks = []
    for i in range(0, len(words), step):
        piece = words[i:i + size]
        if len(piece) < 30 and chunks:
            break
        chunks.append({
            "text": " ".join(piece),
            "page": word_pages[i],
            "page_end": word_pages[i + len(piece) - 1],
        })
    return chunks


def extract_pages(pdf_source):
    """Extract text per page while skipping dotted Table of Contents pages."""
    reader = PdfReader(pdf_source)
    pages = []
    for n, page in enumerate(reader.pages, start=1):
        raw = (page.extract_text() or "").strip()
        if len(re.findall(r"(?:\.\s*){5,}", raw)) >= 5:
            continue
        if raw:
            pages.append((n, raw))
    return pages


def ensure_collection(client, size):
    if not client.collection_exists(config.COLLECTION_NAME):
        client.create_collection(
            collection_name=config.COLLECTION_NAME,
            vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        )


def reset_collection():
    client = get_client()
    if client.collection_exists(config.COLLECTION_NAME):
        client.delete_collection(config.COLLECTION_NAME)


def ingest_pdf(
    pdf_source,
    source_name,
    chunk_size=config.CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
):
    """Index a PDF (file path or file-like object) and return the number of chunks."""
    client = get_client()

    pages = extract_pages(pdf_source)
    chunks = [
        {**c, "source": source_name}
        for c in chunk_pages(pages, chunk_size, chunk_overlap)
    ]

    if not chunks:
        raise ValueError(
            "No text extracted. The PDF may be scanned images (OCR would be required)."
        )

    vectors = embed_passages([c["text"] for c in chunks])
    ensure_collection(client, vectors.shape[1])

    # Avoid duplicates when re-indexing the same file
    client.delete(
        collection_name=config.COLLECTION_NAME,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=source_name))])
        ),
    )

    points = [
        PointStruct(id=str(uuid.uuid4()), vector=v.tolist(), payload=c)
        for c, v in zip(chunks, vectors)
    ]
    client.upsert(collection_name=config.COLLECTION_NAME, points=points)
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index a PDF into local Qdrant.")
    parser.add_argument("pdf_path", nargs="?", default=config.DEFAULT_PDF, help="Path to PDF file")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    args = parser.parse_args()

    n = ingest_pdf(
        args.pdf_path,
        Path(args.pdf_path).name,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"Indexed {n} passages from {Path(args.pdf_path).name}")
