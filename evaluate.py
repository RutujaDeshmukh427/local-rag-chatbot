"""Evaluate retrieval + end-to-end local RAG quality, latency, memory, and hallucinations.

Usage:
  python evaluate.py                          # Run 25-question evaluation with current config
  python evaluate.py --compare                # Run Baseline vs Experiment (before/after table)
  python evaluate.py --retrieval-only         # Test retrieval only (no Ollama required)
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import psutil

import config
from ingest import ingest_pdf, reset_collection
from rag import NOT_FOUND, page_label, rag_query, retrieve


def is_hit(result, q):
    if not q.get("expected_pages"):
        return False
    if "source" in q and q["source"] != result["source"]:
        return False
    return any(
        result["page"] <= end and result["page_end"] >= start
        for start, end in q["expected_pages"]
    )


def score_answer(answer, q):
    """Score accuracy (0 or 1) and hallucination (0 or 1) for a single question."""
    ans_lower = answer.lower()
    refused = NOT_FOUND.lower() in ans_lower or "could not find" in ans_lower or "not mentioned" in ans_lower

    if q["category"] == "not_in_doc":
        accurate = 1 if refused else 0
        hallucinated = 0 if refused else 1
        return accurate, hallucinated

    if refused:
        return 0, 0

    keywords = q.get("expected_keywords", [])
    if not keywords:
        return 1, 0
    matched = sum(1 for kw in keywords if kw.lower() in ans_lower)
    # Require at least half of the key facts (rounded up) to count as accurate
    accurate = 1 if matched >= max(1, (len(keywords) + 1) // 2) else 0
    hallucinated = 1 if matched == 0 else 0
    return accurate, hallucinated


def run_evaluation(
    questions,
    retrieval_only=False,
    top_k=config.TOP_K,
    min_score=config.MIN_SCORE,
    model=config.LLM_MODEL,
):
    process = psutil.Process(os.getpid())
    peak_mem_mb = process.memory_info().rss / (1024 * 1024)

    rows = []
    latencies = []
    retrieval_hits = 0
    retrieval_top1 = 0
    in_doc_count = sum(1 for q in questions if q["category"] != "not_in_doc")

    for q in questions:
        t0 = time.perf_counter()
        if retrieval_only:
            srcs = retrieve(q["question"], top_k=top_k, min_score=min_score)
            answer = "[retrieval-only mode]"
        else:
            answer, srcs = rag_query(q["question"], top_k=top_k, min_score=min_score, model=model)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        mem_mb = process.memory_info().rss / (1024 * 1024)
        peak_mem_mb = max(peak_mem_mb, mem_mb)

        if q["category"] != "not_in_doc":
            hit = any(is_hit(r, q) for r in srcs)
            top1 = bool(srcs) and is_hit(srcs[0], q)
            retrieval_hits += int(hit)
            retrieval_top1 += int(top1)

        if retrieval_only:
            if q["category"] == "not_in_doc":
                accurate = 1 if not srcs else 0
                hallucinated = 1 if srcs else 0
            else:
                accurate = 1 if any(is_hit(r, q) for r in srcs) else 0
                hallucinated = 0
        else:
            accurate, hallucinated = score_answer(answer, q)

        pages_str = ", ".join(page_label(r) for r in srcs) if srcs else "None"
        rows.append({
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "model_answer": answer.replace("\n", " ").strip(),
            "sources_pages": pages_str,
            "latency_sec": round(elapsed, 2),
            "accurate": accurate,
            "hallucinated": hallucinated,
        })

    total = len(questions)
    accuracy = sum(r["accurate"] for r in rows) / total
    hallucination_rate = sum(r["hallucinated"] for r in rows) / total
    avg_latency = sum(latencies) / total

    summary = {
        "total_questions": total,
        "accuracy_pct": round(accuracy * 100, 1),
        "accurate_count": sum(r["accurate"] for r in rows),
        "hallucination_pct": round(hallucination_rate * 100, 1),
        "hallucination_count": sum(r["hallucinated"] for r in rows),
        "avg_response_time_sec": round(avg_latency, 2),
        "peak_memory_mb": round(peak_mem_mb, 1),
        "retrieval_topk_pct": round((retrieval_hits / in_doc_count) * 100, 1) if in_doc_count else 0.0,
        "retrieval_top1_pct": round((retrieval_top1 / in_doc_count) * 100, 1) if in_doc_count else 0.0,
    }
    return rows, summary


def save_csv(rows, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the local RAG assistant.")
    parser.add_argument("questions_file", nargs="?", default="questions.json")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip Ollama generation")
    parser.add_argument("--compare", action="store_true", help="Run Baseline vs Experiment (chunk size 150 -> 250)")
    args = parser.parse_args()

    with open(args.questions_file, encoding="utf-8") as f:
        questions = json.load(f)

    if not args.compare:
        rows, summary = run_evaluation(questions, retrieval_only=args.retrieval_only)
        save_csv(rows, "evaluation/evaluation_sheet.csv")
        print("\n=== Evaluation Summary ===")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print("\nSaved 25-question results to evaluation/evaluation_sheet.csv")
        return

    # Before vs After experiment: change chunk size from 150 to 250 (one controlled variable)
    pdf_path = Path(config.DEFAULT_PDF)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Default PDF not found at {pdf_path}")

    print("Running Baseline (chunk_size=150, chunk_overlap=40)...")
    reset_collection()
    ingest_pdf(str(pdf_path), pdf_path.name, chunk_size=150, chunk_overlap=40)
    base_rows, base_sum = run_evaluation(questions, retrieval_only=args.retrieval_only)
    save_csv(base_rows, "evaluation/evaluation_sheet_baseline.csv")

    print("Running Experiment (chunk_size=250, chunk_overlap=40)...")
    reset_collection()
    ingest_pdf(str(pdf_path), pdf_path.name, chunk_size=250, chunk_overlap=40)
    exp_rows, exp_sum = run_evaluation(questions, retrieval_only=args.retrieval_only)
    save_csv(exp_rows, "evaluation/evaluation_sheet.csv")

    print("\n=== Before vs After Comparison (Chunk Size 150 -> 250) ===")
    print(f"| Metric | Baseline (150 words) | Experiment (250 words) |")
    print(f"|---|---|---|")
    print(f"| Accuracy | {base_sum['accuracy_pct']}% ({base_sum['accurate_count']}/25) | {exp_sum['accuracy_pct']}% ({exp_sum['accurate_count']}/25) |")
    print(f"| Hallucination Rate | {base_sum['hallucination_pct']}% ({base_sum['hallucination_count']}/25) | {exp_sum['hallucination_pct']}% ({exp_sum['hallucination_count']}/25) |")
    print(f"| Avg Response Time | {base_sum['avg_response_time_sec']}s | {exp_sum['avg_response_time_sec']}s |")
    print(f"| Peak Memory Used | {base_sum['peak_memory_mb']} MB | {exp_sum['peak_memory_mb']} MB |")
    print(f"| Retrieval Top-{config.TOP_K} Hit | {base_sum['retrieval_topk_pct']}% | {exp_sum['retrieval_topk_pct']}% |")


if __name__ == "__main__":
    main()
