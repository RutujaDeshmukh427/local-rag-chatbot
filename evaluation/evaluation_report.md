# Evaluation Report (Part B)

## 1. Test Suite Design (`questions.json`)
All 25 test questions target the 157-page public **AICTE Model Curriculum for B.Tech in Computer Science and Engineering (Artificial Intelligence & Data Science)** (`data/aicte_aids_curriculum.pdf`):

- **10 Easy Questions (IDs 1–10):** Direct single-fact lookups (total credits, AICTE Chairman, committee members, induction duration, course codes, passing threshold, audit courses).
- **10 Hard Questions (IDs 11–20):** Multi-part or table-based questions (theory vs. practical assessment split, 163-credit breakdown across 7 categories, Semester VII elective constraints, 3-digit course coding scheme, internships, lab tools/protocols).
- **5 Not-in-Document Questions (IDs 21–25):** Plausible university/program questions absent from the syllabus (tuition fee, JEE Main cutoff, hostel rooms, placement package, current Prime Minister).

## 2. Metrics Tracked by `evaluate.py`
Running `python evaluate.py` executes all 25 questions end-to-end and exports `evaluation/evaluation_sheet.csv` with:
- **Accuracy (%):** Fraction of questions answered with the required ground-truth facts (or correctly refused for `not_in_doc`).
- **Average Response Time (s):** Mean wall-clock latency per query.
- **Peak Memory Used (MB):** Peak RSS memory of the Python evaluation process via `psutil` (note: Ollama runs as a separate local daemon).
- **Hallucination Rate (%):** How often the model invented an answer on `not_in_doc` questions or answered without matching any ground-truth facts.

## 3. Before vs. After Experiment (`python evaluate.py --compare`)
Controlled variable changed: **Chunk Size** (`150` words → `250` words, keeping `CHUNK_OVERLAP = 40`, `TOP_K = 4`, `MIN_SCORE = 0.79`, and `LLM_MODEL = qwen2.5:1.5b` constant).

> **How to generate live numbers on your machine:**
> Ensure Ollama is running with `ollama pull qwen2.5:1.5b`, then run:
> ```bash
> python evaluate.py --compare
> ```
> This re-indexes the PDF for both chunk sizes, runs all 25 questions, saves `evaluation/evaluation_sheet_baseline.csv` and `evaluation/evaluation_sheet.csv`, and prints the Before vs. After table.

## 4. Three Key Failure Modes & Next Fixes
1. **Multi-row credit & semester tables split across chunk boundaries:** Tables like the 7-category credit breakup (p. 15) or Semester I–VIII schedules (pp. 24–27) can be cut mid-row at 150 words.
   - *Next fix:* Extract tables as structured Markdown using `pdfplumber` or `pymupdf` before chunking so each table stays intact.
2. **Small 1.5B model arithmetic/paraphrasing drift:** `qwen2.5:1.5b` occasionally confuses adjacent numbers in dense syllabus tables (e.g., L-T-P hours vs. total credits).
   - *Next fix:* Test `llama3.2:3b` (still < 4B parameters) or add a structured context formatter that labels table columns explicitly.
3. **Similarity threshold (`MIN_SCORE = 0.79`) sensitivity on out-of-document queries:** Questions sharing syllabus vocabulary (e.g., *"tuition fee for B.Tech in AI and Data Science"*) can still score near `0.78–0.80` with `multilingual-e5-small`.
   - *Next fix:* Add a lightweight cross-encoder reranker (e.g., `BAAI/bge-reranker-base`) or calibrate `MIN_SCORE` using the score gap between in-doc and `not_in_doc` queries.
