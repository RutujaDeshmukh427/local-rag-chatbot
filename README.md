# 🤖 Local On-Device AI Assistant (RAG)

Ask questions about a 157-page public curriculum PDF and get **page-and-passage-cited answers**, running **100% offline on your own laptop**: no paid API, no cloud model, and no data leaves your machine.

Built with **Ollama** (`qwen2.5:1.5b`, 1.5B parameters < 4B limit), **Qdrant** (local vector database), **Sentence-Transformers** (`intfloat/multilingual-e5-small`), and **Streamlit**.

![Local RAG Chatbot](docs/thumbnail.png)

---

## Run in Under 10 Minutes

**Prerequisites:** Python 3.10+ and [Ollama](https://ollama.com/).

```bash
# 1. Clone the repository
git clone https://github.com/RutujaDeshmukh427/local-rag-chatbot.git
cd local-rag-chatbot

# 2. Create a virtual environment and install dependencies
python -m venv venv
# Mac/Linux: source venv/bin/activate
# Windows:   venv\Scripts\activate
pip install -r requirements.txt

# 3. Pull the local <4B open-source model
ollama pull qwen2.5:1.5b

# 4. Index the included 157-page AICTE B.Tech AI & Data Science curriculum PDF
python ingest.py data/aicte_aids_curriculum.pdf

# 5. Launch the chat interface
python -m streamlit run ui.py
```

Or ask a question directly from the command line:

```bash
python rag.py "How many total credits are proposed for B.Tech AI and Data Science?"
```

> **Local Qdrant note:** Embedded Qdrant (`qdrant_data/`) allows one process at a time. Stop Streamlit before running `ingest.py` or `evaluate.py`.

---

## Project Deliverables (Assignment 1)

| Part | Deliverable | Location |
|---|---|---|
| **Part A: Build** | On-device RAG assistant (`qwen2.5:1.5b`, <4B params) over 157-page AICTE B.Tech AI & DS syllabus with page & passage citations | [rag.py](rag.py), [ingest.py](ingest.py), [ui.py](ui.py), [data/aicte_aids_curriculum.pdf](data/aicte_aids_curriculum.pdf) |
| **Part B: Measure** | 25 test questions (10 easy, 10 hard, 5 not-in-doc), accuracy/latency/memory/hallucination evaluation, Before/After experiment & failure analysis | [questions.json](questions.json), [evaluate.py](evaluate.py), [evaluation/evaluation_report.md](evaluation/evaluation_report.md) |
| **Part C: Data** | Scored list of 25 private universities in India for an AI-enabled campus (public data only) + feature rubric & top-5 analysis | [deliverables/university_scoring.csv](deliverables/university_scoring.csv), [deliverables/university_analysis.md](deliverables/university_analysis.md) |
| **Part D: Pitch** | 3-minute demo & pitch script for a University Vice Chancellor / Enterprise CTO | [docs/pitch_script.md](docs/pitch_script.md) |
| **One-Page Note** | Tools used, time spent, and Week-One build plan | [docs/one_page_note.md](docs/one_page_note.md) |

---

## Evaluation & Before/After Experiment

Run the 25-question benchmark and export `evaluation/evaluation_sheet.csv`:

```bash
python evaluate.py
```

Run the controlled **Before vs. After** experiment (changing `CHUNK_SIZE` from `150` to `250` words) and print the comparison table:

```bash
python evaluate.py --compare
```

To test retrieval only without Ollama running:

```bash
python evaluate.py --retrieval-only
```

---

## Configuration

All settings live in `config.py`:

| Setting | Default | Description |
|---|---|---|
| `LLM_MODEL` | `qwen2.5:1.5b` | Local Ollama model (< 4B parameters) |
| `EMBED_MODEL` | `intfloat/multilingual-e5-small` | Local Sentence-Transformer embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `150` / `40` | Passage size and overlap (words) |
| `TOP_K` | `4` | Passages retrieved per query |
| `MIN_SCORE` | `0.79` | Cosine similarity threshold; below this, the bot refuses to guess |
| `DEFAULT_PDF` | `data/aicte_aids_curriculum.pdf` | 157-page public AICTE B.Tech AI & DS curriculum |

---

## Tech Stack

Python · Ollama (`qwen2.5:1.5b`) · Qdrant · Sentence-Transformers · PyPDF · Streamlit · psutil
