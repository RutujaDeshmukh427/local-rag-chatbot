"""Qdrant retrieval + local Ollama answer generation.

Usage: python rag.py "How many total credits are in the B.Tech AI & DS curriculum?"
"""
import sys
import time

import ollama

import config
from core import embed_query, get_client

NOT_FOUND = "I could not find the answer in the provided document."

SYSTEM_PROMPT = f"""You are a strictly grounded assistant that answers questions using ONLY the provided document context.
Rules:
- Use only facts explicitly stated in the context below.
- Do not introduce external facts, course codes, numbers, or examples not present in the context.
- Keep answers concise, clear, and factual.
- If the context does not contain the answer, respond with exactly: "{NOT_FOUND}"
"""


def page_label(source):
    if source["page"] == source["page_end"]:
        return f"p. {source['page']}"
    return f"p. {source['page']}-{source['page_end']}"


def retrieve(question, top_k=config.TOP_K, min_score=config.MIN_SCORE):
    """Return the most relevant passages (with source file, page range, and score)."""
    client = get_client()
    if not client.collection_exists(config.COLLECTION_NAME):
        return []
    res = client.query_points(
        collection_name=config.COLLECTION_NAME,
        query=embed_query(question),
        limit=top_k,
        score_threshold=min_score,
        with_payload=True,
    )
    return [
        {
            "text": p.payload["text"],
            "source": p.payload.get("source", "?"),
            "page": p.payload.get("page"),
            "page_end": p.payload.get("page_end", p.payload.get("page")),
            "score": p.score,
        }
        for p in res.points
    ]


def build_messages(question, sources):
    context = "\n\n".join(
        f"[Source {i} | {s['source']}, {page_label(s)}]\n{s['text']}"
        for i, s in enumerate(sources, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def rag_stream(
    question,
    top_k=config.TOP_K,
    min_score=config.MIN_SCORE,
    model=config.LLM_MODEL,
):
    """Return (sources, text_stream). Returns NOT_FOUND if no passage meets min_score."""
    sources = retrieve(question, top_k=top_k, min_score=min_score)
    if not sources:
        return [], iter([NOT_FOUND])

    stream = ollama.chat(
        model=model,
        messages=build_messages(question, sources),
        options={"temperature": 0, "num_ctx": 2048},
        stream=True,
    )

    def generator():
        for chunk in stream:
            yield chunk["message"]["content"]

    return sources, generator()


def rag_query(
    question,
    top_k=config.TOP_K,
    min_score=config.MIN_SCORE,
    model=config.LLM_MODEL,
):
    """Non-streaming query: returns (answer, sources)."""
    sources, gen = rag_stream(question, top_k=top_k, min_score=min_score, model=model)
    return "".join(gen), sources


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How many total credits are proposed for the B.Tech AI and Data Science program?"
    t0 = time.perf_counter()
    answer, srcs = rag_query(q)
    elapsed = time.perf_counter() - t0
    print(f"\nAnswer ({elapsed:.2f}s):\n{answer}\n")
    if srcs:
        print("Sources used:")
        for i, s in enumerate(srcs, start=1):
            print(f"  [{i}] {s['source']}, {page_label(s)} (score {s['score']:.3f})")
            print(f"      Passage: {s['text']}\n")
