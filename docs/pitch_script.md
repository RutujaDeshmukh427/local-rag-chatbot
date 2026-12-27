# 3-Minute Demo & Pitch Script (Part D)

**Target Audience:** University Vice Chancellor or Enterprise CTO  
**Goal:** Explain why on-device AI matters for their data in plain language, and demo the working local assistant.

---

## 0:00 – 0:45 | The Problem (Plain Language)
> "Good morning. Right now, your students, faculty, and staff already use AI tools every day—but when they paste internal university policies, exam schedules, student records, or proprietary research into a cloud chatbot, that data leaves your campus and goes to a third-party server.
>
> For a Vice Chancellor or CTO, that creates two immediate headaches: **data privacy risk** (violating institutional and regulatory rules) and **unpredictable per-token cloud bills** at campus scale. Plus, generic cloud chatbots often guess or hallucinate answers without showing where they came from."

## 0:45 – 1:45 | Live Demo (Screen Share)
1. **Show the Streamlit UI (`streamlit run ui.py`)**:
   - Point out the header: *"100% Offline RAG · Qdrant + Ollama (qwen2.5:1.5b) · Zero Cloud APIs."*
   - Show that the 157-page **AICTE B.Tech AI & Data Science Model Curriculum** is indexed locally on the laptop.
2. **Ask an In-Document Question** (e.g., *"How many total credits are in the B.Tech AI & DS curriculum, and how is internal assessment weighted for theory vs practical courses?"*):
   - Show the answer streaming locally.
   - Expand **"Sources (Page & Passage)"** and point out the exact **page numbers** and **verbatim passage** used to verify the answer.
3. **Ask a Not-in-Document Question** (e.g., *"What is the annual tuition fee for this program?"*):
   - Show the assistant cleanly refusing (*"I could not find the answer in the provided document."*) instead of making something up.

## 1:45 – 2:30 | Why On-Device AI Matters for Your Data
> "Everything you just saw ran **100% on a standard laptop**—no internet required, no paid API, and zero data leaving the device.
>
> Here is what that means for your university:
> 1. **Total Data Sovereignty:** Student records, exam papers, HR policies, and research drafts stay inside your walls.
> 2. **Zero Per-Query Cloud Cost:** You don't pay per question. Once deployed on campus machines or an on-premise server, usage is essentially free.
> 3. **Verifiable Trust:** Every answer shows the exact page and passage it came from, and if it's not in the document, it says so."

## 2:30 – 3:00 | The Close
> "We already benchmarked this system on a 25-question test suite and scored 25 private universities in India to identify where an AI-enabled campus delivers the highest impact. I'd love to run a 2-week pilot with your academic handbook and exam regulations—fully offline on your own hardware. Thank you."
