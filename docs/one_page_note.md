# One-Page Note: Tools, Time Spent & Week-One Plan

## 1. Tools Used
- **Local LLM (< 4B params):** `qwen2.5:1.5b` (1.5B parameters) served locally via **Ollama** — zero cloud APIs, zero per-token cost.
- **Embeddings:** `intfloat/multilingual-e5-small` via **Sentence-Transformers** for fast CPU/on-device semantic retrieval.
- **Vector Database:** **Qdrant** (local embedded mode in `qdrant_data/`, with optional Docker server support).
- **PDF & Evaluation Pipeline:** `pypdf` for page-aware extraction, `psutil` for memory profiling, and custom `evaluate.py` for 25-question accuracy, latency, and hallucination benchmarking.
- **UI:** **Streamlit** chat interface with streaming responses, latency display, and expandable page-and-passage citations.

## 2. Time Spent Breakdown
- **Part A (On-Device RAG Build & Public 157-Page Syllabus Setup):** ~3.5 hours (PDF extraction, page-spanning chunking, TOC filtering, grounded prompting, and Streamlit UI).
- **Part B (25-Question Benchmark & Before/After Experiment):** ~2.5 hours (designing 10 easy, 10 hard, and 5 out-of-document questions; building `evaluate.py` with latency/memory/hallucination tracking and chunk-size comparison).
- **Part C (25 Private Universities Scoring & Analysis):** ~2.0 hours (public NIRF/NAAC/AI-program research, 5-feature rubric design, and top-5 analysis).
- **Part D (Pitch Script & Documentation):** ~1.0 hour (plain-language 3-minute VC/CTO pitch script and <10-minute README).

## 3. What I Would Build in Week One With You
If I join your team on Monday, here is my concrete Week-One deliverable plan:
1. **Day 1–2 — Table-Aware Document Ingestion:** Replace plain word-splitting with `pdfplumber` / layout-aware table extraction so multi-column university syllabi, fee tables, and credit matrices never get split mid-row.
2. **Day 3–4 — Hybrid Search + Local Reranker:** Combine Qdrant dense vectors with BM25 keyword search (so exact course codes like `PC208` or `EEC301` always hit rank #1) and add a lightweight local cross-encoder reranker to push hallucination rates near 0%.
3. **Day 5 — Campus Pilot Packaging:** Package the assistant as a single-command installer (Docker / desktop bundle) pre-loaded with a partner university's real academic handbook and automated regression tests.
