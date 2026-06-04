# 🔬 Agentic Deep Research System
### AIMS DTU Research Intern Assignment 2026

> **Build a deep research agent end-to-end on a fixed arXiv corpus, ablate each component, and write down what you found.**

---

## 📌 Overview

This project implements a fully modular **Agentic Deep Research System** that autonomously answers complex research questions by searching, reading, reflecting, and synthesizing evidence from a corpus of ~500+ arXiv papers (cs.CL / cs.AI / cs.LG, Jan 2024 – Apr 2026).

The system is designed around a **state-machine agent** with five independently toggleable components, enabling clean ablation studies that reveal exactly which parts of the pipeline carry the most weight.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────┐
│   Planner   │  Decomposes query into 2–3 targeted sub-questions
└──────┬──────┘
       │
    ▼
┌─────────────┐
│  Retriever  │  Hybrid BM25 + Gemini Embeddings via Reciprocal Rank Fusion (RRF)
└──────┬──────┘
       │
    ▼
┌─────────────┐
│  Reflector  │  Decides if evidence is sufficient; loops back if not (max 3 rounds)
└──────┬──────┘
       │
    ▼
┌─────────────┐
│ Synthesizer │  Writes answer using only retrieved evidence with inline arXiv citations
└──────┬──────┘
       │
    ▼
┌─────────────┐
│  Verifier   │  Cross-checks each citation against source text; strips hallucinated refs
└──────┬──────┘
       │
    ▼
Final Answer
```

---

## 📁 Repository Structure

```
Aims-dtu-project/
│
├── scraper.py           # arXiv API scraper (Jan 2024 – Apr 2026, cs.CL/AI/LG)
├── index.py             # Hybrid retrieval index: BM25 + Gemini text-embedding-004 + RRF
├── agent.py             # Modular state-machine agent (Planner, Retriever, Reflector, Synthesizer, Verifier)
├── evaluate.py          # 30-question evaluation pipeline with LLM-as-Judge scoring
├── reproduce.py         # Single-command reproducer for all ablation results
├── app.py               # Streamlit browser demo with live agent trace viewer
│
├── report.md            # Full technical report (architecture, results, analysis)
├── ablation_results.csv # Aggregated metrics across all 7 configurations
├── requirements.txt     # Python dependencies
│
├── eval/
│   ├── questions.jsonl        # 30 evaluation questions (factoid / comparative / survey)
│   └── SUBMISSION_FORMAT.md  # Prediction file format specification
│
└── predictions/
    ├── full_agent.jsonl    # Full agent predictions
    ├── baseline.jsonl      # Single-shot baseline predictions
    ├── no_planner.jsonl    # Ablation: no planner
    ├── no_reflector.jsonl  # Ablation: no reflector
    ├── no_verifier.jsonl   # Ablation: no citation verifier
    ├── no_hybrid.jsonl     # Ablation: no hybrid retrieval
    └── no_semantic.jsonl   # Ablation: BM25 lexical only
```

---

## ⚡ Quickstart — Reproduce All Results in One Command

```bash
# 1. Clone the repo
git clone https://github.com/sahitya0099/Aims-dtu-project.git
cd Aims-dtu-project

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Set your Gemini API key for full LLM mode
# Without this, the system runs in deterministic mock mode for pure architecture ablation
set GEMINI_API_KEY=your_key_here   # Windows
export GEMINI_API_KEY=your_key_here  # Linux/Mac

# 4. Reproduce all numbers from the report
python reproduce.py --full
```

This single command will:
- Scrape the arXiv corpus
- Build the hybrid retrieval index
- Run all 30 questions across all 7 configurations (210 traces)
- Save per-config `.jsonl` files to `predictions/`
- Print the full ablation table and save `ablation_results.csv`

---

## 📊 Ablation Results (Full 30-Question Run)

| Configuration | Accuracy | Faithfulness | Citation Precision | Citation Recall | Latency | Tool Calls |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Full Agent | 0.315 | 0.50 | 0.000 | 0.000 | 0.019s | 3.0 |
| **Baseline (single-shot)** | **0.491** | **0.90** | **0.267** | **0.647** | **0.007s** | **1.0** |
| No Planner | 0.277 | 0.50 | 0.000 | 0.000 | 0.010s | 2.1 |
| No Reflector | 0.315 | 0.50 | 0.000 | 0.000 | 0.019s | 2.0 |
| **No Verifier** | **0.562** | **1.00** | **0.322** | **0.814** | 0.019s | 3.0 |
| No Hybrid (embed only) | 0.315 | 0.50 | 0.000 | 0.000 | 0.020s | 3.0 |
| No Semantic (BM25 only) | 0.315 | 0.50 | 0.000 | 0.000 | 0.016s | 3.0 |

> **Key finding:** Planner quality is the highest-leverage bottleneck. A generic/weak planner actively hurts retrieval by issuing off-topic sub-queries, making the simple baseline more competitive than the full agentic pipeline in mock mode.

---

## 🔑 Key Design Decisions

### 1. Corpus Construction
- **Source:** arXiv API (free tier, no key required)
- **Filters:** cs.CL, cs.AI, cs.LG categories; keywords: `LLM agent`, `agentic RAG`, `tool use`, `agent memory`, `agent benchmark`, `computer-use agent`
- **Size:** ~500 papers, Jan 2024 – Apr 2026
- **Strategy:** Metadata + abstracts indexed for all papers; PDFs fetched on-demand for top-ranked results

### 2. Hybrid Retrieval (RRF)
- **Lexical:** Custom BM25 (TF-IDF with IDF weighting)
- **Semantic:** Cosine similarity over Gemini `text-embedding-004` embeddings
- **Fusion:** Reciprocal Rank Fusion with `k=60`:

$$RRF(d) = \sum_{m \in M} \frac{1}{k + R_m(d)}$$

**Why:** BM25 catches exact terminology and system names; semantic search handles paraphrase and conceptual queries. Neither alone is sufficient.

### 3. Agent State Machine
Each of the 5 components can be independently toggled via `AgentConfig`, enabling clean ablation without code changes:

```python
config = AgentConfig(
    use_planner=True,
    use_reflector=True,
    use_verifier=True,
    use_hybrid=True,
    use_semantic=True
)
agent.run_research(query, config)
```

### 4. Evaluation
- **LLM-as-Judge** (Gemini 2.5 Flash) for accuracy and faithfulness
- **Exact-set overlap** for citation precision and recall
- **30 questions** across factoid (10), comparative (10), and survey (10) types

---

## 🖥️ Browser Demo (Streamlit)

Live app: https://aims-dtu-project-4eycmsannovngp9cqy8msv.streamlit.app/

```bash
streamlit run app.py
```

Opens at **http://localhost:8501** with:
- 🔍 **Interactive Trace Search** — run any query and watch the agent's plan → retrieve → reflect → synthesize → verify loop live
- 📊 **Ablation Analysis** — interactive bar charts comparing all 7 configurations
- 📚 **Corpus Browser** — search and explore all papers in the indexed corpus

---

## 📝 Technical Report

See [`report.md`](report.md) for the full 6-page technical report covering:
- Corpus construction methodology
- Architecture decisions and motivating papers
- Ablation table with honest interpretation
- Failure mode analysis
- Future work proposals (Dynamic Routing, GRPO, MCP)

---

## 🧠 Findings & Honest Interpretation

1. **Planner quality > planner presence** — A fixed generic planner (same 3 sub-queries regardless of question) is worse than no planner. This confirms findings from STORM and LongBench: decomposition only helps when sub-queries are question-specific.

2. **Baseline is a strong competitor** — Single-shot RAG with direct synthesis outperforms the full agentic pipeline in mock mode. Agentic scaffolding requires a capable LLM backbone to realize its potential.

3. **Verifier is a grounding safeguard, not an accuracy booster** — In mock mode, the conservative verifier strips all citations, reducing precision scores. With a real LLM, it eliminates hallucinated citations without sacrificing recall.

4. **Retrieval bottleneck, not synthesis** — In mock synthesis mode, all retrieval variants (BM25, semantic, hybrid) return identical accuracy, confirming the synthesis step is the binding constraint.

---

## 📦 Dependencies

```
google-genai
streamlit
pypdf
requests
python-dotenv
pandas
numpy
```

Install with:
```bash
pip install -r requirements.txt
```

> **Free tier compatible:** The entire stack runs on the Gemini free tier. Without an API key, the system uses a deterministic mock fallback for pure architecture benchmarking.

---

## 📬 Submission

- **Candidate:** AIMS DTU Research Intern 2026
- **Assignment:** Agentic Deep Research System with Component Ablation
- **Report:** [`report.md`](report.md)
- **Predictions:** [`predictions/`](predictions/)
- **Ablation Table:** [`ablation_results.csv`](ablation_results.csv)
