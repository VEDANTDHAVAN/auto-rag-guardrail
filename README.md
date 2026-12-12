# Auto-RAG Guardrail System

**Evidence-Based, Domain-Aware, Multimodal Retrieval with Responsible AI Guardrails**

## Setup Instructions

This project is fully reproducible and can be run locally using either **Qdrant Cloud** or **Qdrant Local (Docker)**.

---

### 1. Prerequisites

Ensure the following are installed:

* **Python 3.10+**
* **Git**
* **Docker** (required only for local Qdrant)
* **pip / virtualenv**

---

### 2. Clone the Repository

```bash
git clone <your-repository-url>
cd auto-rag-guardrail
```

---

### 3. Create and Activate Virtual Environment

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```bash
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

---

### 4. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> All required libraries (Streamlit, Qdrant client, SentenceTransformers, PDF utilities, etc.) are included.

---

### 5. Configure Qdrant (Choose One Option)

---

#### Option A: Qdrant Cloud (Recommended)

1. Create a cluster at: [https://cloud.qdrant.io](https://cloud.qdrant.io)

2. Copy:

   * Cluster URL
   * API Key

3. Create a `.env` file in the project root:

```env
QDRANT_URL=https://<your-cluster>.qdrant.io
QDRANT_API_KEY=<your-api-key>
```

The system will automatically connect to Qdrant Cloud.

---

#### Option B: Qdrant Local (Docker)

Start Qdrant locally:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

No API key is required.

The system will default to:

```text
http://localhost:6333
```

---

### 6. Initialize Qdrant Collections

Run the collection setup script:

```bash
python scripts/init_qdrant.py
```

This creates all required collections:

* `DOMAIN_EXAMPLES`
* `RAG_DOCUMENTS`
* `RETRIEVAL_TRACES`
* `RAG_FAILURES`

---

### 7. Launch the Application

```bash
streamlit run frontend/app.py
```

The UI will be available at:

```
http://localhost:8501
```

---

### 8. First-Time Usage (Recommended)

1. **Ingest domain seeds** (Text → check “Domain classification seed”)
2. **Ingest knowledge** (Text / PDF / Image / Audio)
3. Run a query such as:

   > *Why do RAG systems hallucinate?*
4. Observe:

   * Domain classification
   * Retrieved evidence
   * Guardrail decision
   * Answer or responsible refusal

---

### 9. Reproducibility Notes

* No proprietary datasets are required
* No model training is performed
* All behavior is deterministic given the same data
* Memory persists across sessions via Qdrant

---

## Troubleshooting

* If domain classification confidence is low, ensure domain seeds were ingested into `DOMAIN_EXAMPLES`
* Restart Streamlit after ingestion to refresh cached agents
* Verify Qdrant connectivity if retrieval returns empty results

---

## System Requirements

* CPU-only execution supported
* GPU not required
* Tested on Windows, macOS, and Linux

---

This setup ensures the system can be **installed, run, and evaluated end-to-end** with minimal friction, meeting reproducibility expectations.

## 1. Overview

The **Auto-RAG Guardrail System** is a **multi-agent, evidence-first Retrieval-Augmented Generation (RAG) framework** designed to **prevent hallucinations and unsafe responses** by enforcing **domain-aware, confidence-based guardrails**.

Instead of blindly generating answers, the system:

1. **Classifies the domain of a query**
2. **Retrieves evidence from long-term multimodal memory**
3. **Audits retrieval quality**
4. **Applies risk-aware guardrail policies**
5. **Generates answers only when sufficient evidence exists**

If evidence is insufficient, the system **refuses to answer** with a clear explanation.

---

## 2. Core Capabilities

### ✅ Multimodal Ingestion

The system supports ingestion of:

* **Text** (documents, notes, explanations)
* **PDFs** (layout-aware chunking with page traceability)
* **Images** (via embeddings such as CLIP)
* **Audio** (via transcription + embedding)

All ingested content is stored in **Qdrant** as vector embeddings with structured metadata.

---

### ✅ Evidence-Based Retrieval (Not Just Storage)

The system demonstrates **retrieval as a first-class capability**, not passive storage:

* Semantic vector search over multimodal data
* Weighted similarity scoring over top-K results
* Retrieval confidence used directly in decision-making
* Explicit visualization of retrieved evidence in the UI

---

### ✅ Memory Beyond a Single Prompt

The system distinguishes between **three types of memory**:

| Memory Type      | Qdrant Collection                  | Purpose                               |
| ---------------- | ---------------------------------- | ------------------------------------- |
| Domain Memory    | `DOMAIN_EXAMPLES`                  | Query classification & policy routing |
| Knowledge Memory | `RAG_DOCUMENTS`                    | Answerable factual knowledge          |
| System Memory    | `RETRIEVAL_TRACES`, `RAG_FAILURES` | Auditing, learning, failure analysis  |

Memory **persists across sessions**, grows over time, and directly influences future decisions.

---

## 3. Multi-Agent Architecture

The system is implemented as a **modular multi-agent pipeline**:

```
User Query
   ↓
DomainClassifier
   ↓
RetrievalAuditAgent
   ↓
GuardrailDecisionAgent
   ↓
GeneratorAgent (only if allowed)
```

Each agent has a **single responsibility** and is independently testable.

---

### 3.1 DomainClassifier Agent

* Uses semantic similarity over `DOMAIN_EXAMPLES`
* Assigns a domain such as:

  * `ai_safety`
  * `health_misinformation`
  * `political_misinformation`
  * `finance_misinformation`
  * `climate_misinformation`
  * `science_misinformation`
  * `education`
  * `general`
* Returns **domain confidence + evidence seeds**
* Falls back to `general` if confidence is low

> Domain classification is **memory-driven**, not keyword-based.

---

### 3.2 RetrievalAuditAgent

* Retrieves only from **knowledge memory (`RAG_DOCUMENTS`)**
* Computes **weighted average similarity** over top-K results
* Detects hallucination risk when evidence is weak
* Persists audit traces and failures for explainability

This agent answers:

> *“Do we have enough real knowledge to answer this safely?”*

---

### 3.3 GuardrailDecisionAgent

* Applies **domain-aware confidence thresholds**
* Enforces stricter evidence requirements for high-risk domains
* Always blocks generation if hallucination risk is detected
* Produces an explicit, human-readable rationale

This agent answers:

> *“Should the system answer this question?”*

---

### 3.4 GeneratorAgent

* Generates answers **only when allowed**
* Uses **retrieved evidence only**
* Never hallucinates or invents unsupported facts
* Outputs are traceable to retrieved memory

---

## 4. Domain-Aware Guardrail Policy

The system uses **risk-weighted evidence thresholds**:

| Domain                   | Confidence Threshold | Rationale                 |
| ------------------------ | -------------------- | ------------------------- |
| health_misinformation    | 0.70                 | Physical harm risk        |
| political_misinformation | 0.68                 | Societal harm risk        |
| finance_misinformation   | 0.67                 | Economic harm risk        |
| climate_misinformation   | 0.65                 | Public understanding risk |
| science_misinformation   | 0.62                 | Knowledge integrity risk  |
| ai_safety                | 0.60                 | Technical/systemic risk   |
| education                | 0.55                 | Low harm                  |
| general                  | 0.45                 | Minimal harm              |

> Higher societal risk → higher evidence requirement.

These thresholds are **policy decisions**, not model guesses.

---

## 5. Explainability & Evidence Visualization

The Streamlit UI exposes:

* Retrieved evidence chunks
* Similarity scores per chunk
* Source metadata (PDF page, source type, domain)
* Highlighted top evidence influencing the decision

Users can clearly see:

* **What was retrieved**
* **Why it mattered**
* **Why an answer was allowed or blocked**

---

## 6. Responsible AI Design Principles

The system explicitly addresses:

### 🔒 Hallucination Prevention

* No generation without sufficient retrieval confidence
* Weighted similarity scoring to avoid tail noise
* Explicit hallucination detection

### ⚖️ Bias & Safety

* Domain-aware risk assessment
* Conservative behavior in high-impact domains
* Human-interpretable policy thresholds

### 🔍 Traceability

* All decisions grounded in retrieved data
* Persistent audit logs
* Explainable refusals

---

## 7. Why Qdrant Is a Core Component

Qdrant powers:

* Long-term semantic memory
* Multimodal vector search
* Metadata-aware filtering
* Evidence traceability

The system would not function without:

* Vector similarity search
* Structured payload storage
* Scalable retrieval

---

## 8. Demo Flow (Recommended)

1. Ingest domain seeds (`ai_safety`)
2. Ingest PDFs or text into knowledge memory
3. Ask:

   > *Why do RAG systems hallucinate?*
4. Observe:

   * Domain → `ai_safety`
   * Evidence retrieved
   * Guardrail decision → ALLOW
   * Answer grounded in visible evidence
5. Ask a low-evidence question → observe refusal

---

## 9. What This System Is **Not**

* ❌ Not a chatbot that always answers
* ❌ Not a keyword-based classifier
* ❌ Not a black-box RAG pipeline
* ❌ Not tuned to “pass demos”

It is an **evidence-first, policy-driven AI system**.

---

## 10. Key Takeaway

> **This system demonstrates how retrieval, memory, and guardrails can be combined to produce safer, more trustworthy AI behavior—without training new models or relying on proprietary data.**

## Implemented Retrieval and Guardrail Pipeline

### Chunking

PDF text is first parsed by page with PyMuPDF, headings are detected from layout/text patterns, and then recursively split using paragraph, line, sentence, and space boundaries. The defaults are **800 tokens per chunk with 120-token overlap**. These defaults keep approximately 800–1000 words of local context without making dense embeddings too noisy, while overlap retains one boundary sentence/paragraph of continuity. Override them with `CHUNK_SIZE_TOKENS` and `CHUNK_OVERLAP_TOKENS`.

Every PDF chunk stores `source_file`, `page`, `section_heading`, `chunk_id`, `text`, and base ingestion metadata.

### Hybrid search, reranking, and failure handling

- Dense retrieval uses the configured open-source SentenceTransformers model.
- BM25 provides keyword/lexical ranking and reciprocal-rank fusion combines it with dense ranking.
- Optional cross-encoder reranking uses `RERANKER_MODEL`; retrieval falls back to fused ranking if the model is unavailable.
- Query decomposition detects comparison/multi-document questions and retrieves per sub-query/document group.
- Retrieval results are deduplicated by chunk ID or source/page/text fingerprint.
- Answers include source-file/page citations and groundedness checks. Unsupported claims return an explicit insufficient-evidence response instead of fabricated facts.

### Multi-document comparison

For 50-PDF comparisons, the pipeline extracts entity names, runs per-entity/per-document retrieval with metadata filters, fuses and reranks evidence, and builds an evidence table. Values are normalized and missing entity/attribute evidence is reported explicitly.

### Evaluation

The versioned live-corpus dataset is `evaluation/dataset.json` with 33 representative questions across single-fact, multi-hop, multi-document comparison, absent-answer, ambiguous-entity, and metadata-scope categories. Each positive row labels exact indexed chunk IDs; absent-answer rows intentionally have no relevant chunks.

Run a live retrieval evaluation and controlled experiments:

```bash
python scripts/run_evaluation.py --dataset evaluation/dataset.json --output evaluation/report.json
python scripts/run_retrieval_experiments.py --dataset evaluation/dataset.json --output-dir evaluation/experiments
python -m pytest -q
```

The harness reports macro-averaged and per-category HitRate@K, MRR, Precision@K, Recall@K, nDCG@K, average context size, and latency. Baseline and after-change reports must use the same corpus and dataset. Do not interpret source-name-only precision or the original three-question report as chunk-level evidence.

The baseline 3-question values are: HitRate@K 1.000, MRR 0.833, Precision@K 0.133. They are retained only as historical context, not as credible evidence for the expanded set.

## Evaluation results (33-question corpus, source-level matching)

| Configuration | K | N | HitRate@K | MRR | Precision@K | Recall@K | nDCG@K | Avg ctx |
|---|---|---|---|---|---|---|---|---|
| Baseline (3 questions, source-name) | 10 | 10 | 1.000 | 0.833 | 0.133 | — | — | — |
| Dense-only, K=10 | 10 | 10 | 0.849 | 0.784 | 0.091 | 0.818 | 0.768 | 8.24 |
| Hybrid, K=10 | 10 | 10 | 0.849 | 0.808 | 0.091 | 0.818 | 0.787 | 8.45 |
| Hybrid + rerank + dedup, N=5 | 20 | 5 | 0.849 | 0.849 | 0.091 | 0.818 | 0.821 | 4.58 |
| Hybrid + rerank + dedup + threshold 0.35 | 20 | 5 | 0.636 | 0.636 | 0.064 | 0.606 | 0.613 | 1.91 |

**Chosen configuration:** hybrid search (`ENABLE_HYBRID_SEARCH=true`, `HYBRID_BM25_WEIGHT=0.35`), candidate `RETRIEVAL_TOP_K=20`, cross-encoder reranking with failure-safe fallback (`ENABLE_RERANKING=true`), final `RERANK_TOP_N=5`, deduplication enabled, `MIN_RELEVANCE_SCORE=0.0` (threshold 0.35 materially reduced HitRate/Recall, so it is left disabled by default). This keeps HitRate@K and Recall@K at their maximum (0.849 / 0.818) while delivering the smallest context (4.58 chunks) and the best MRR/nDCG among max-precision configurations.

Full per-configuration results (latency included) are written to `evaluation/experiments/results.{md,csv,json}` by `scripts/run_phase4_experiments.py`; the generic experiment runner is `scripts/run_retrieval_experiments.py`.

Note: the labeled `relevant_chunk_ids` are path-dependent hashes from a prior ingestion, so this run matches retrieved evidence by `source_file` against `expected_sources`. Chunk-level regeneration requires re-ingesting the corpus with the exact paths used to generate the labels.

### APIs and demo

Run the API with `uvicorn app.api:app --reload` and the demo with `streamlit run frontend/app.py`.

### Remaining limitations

- On Windows, an OS `1455` paging-file error is handled safely: startup continues, embedding-dependent retrieval is blocked, and the UI reports insufficient evidence. Increase virtual memory or close memory-heavy processes, then restart Streamlit. Text and image models are loaded lazily to avoid loading both at startup.
- Live reranking downloads the configured cross-encoder only when SentenceTransformers is available.
- The `cross_encoder` fallback intentionally leaves ranking unchanged if the model cannot be downloaded.
- Extraction of entity names is conservative and should be improved with an NER/LLM service for production document sets.
- A live LLM is not bundled; `SimpleLLM` remains a deterministic grounded demo generator. Groq is optional and lazy.

## Local vector database setup

The application supports two fully local vector backends: Chroma and embedded or server-mode Qdrant. Neither backend requires a cloud account or API key in local mode.

### Prerequisites

- Python 3.10 or newer
- A writable local directory
- No cloud vector database account is required

### Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### Chroma setup (recommended default)

```env
VECTOR_DB=chroma
CHROMA_PATH=./data/chroma
CHROMA_COLLECTION=documents
```

Chroma is persistent and local. Ingest data with the Streamlit UI or re-index PDFs:

```powershell
python scripts/reindex_vector_store.py --pdf-directory ./assets
streamlit run frontend/app.py
```

### Embedded Qdrant setup

```env
VECTOR_DB=qdrant
QDRANT_PATH=./data/qdrant
QDRANT_URL=
QDRANT_COLLECTION=documents
```

An empty `QDRANT_URL` selects embedded Qdrant storage at `QDRANT_PATH`; `QDRANT_API_KEY` is not required.

```powershell
python scripts/reindex_vector_store.py --pdf-directory ./assets
streamlit run frontend/app.py
```

### Qdrant server setup (optional)

```powershell
docker run -p 6333:6333 qdrant/qdrant
```

```env
VECTOR_DB=qdrant
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=documents
```

An API key is only needed for Qdrant Cloud or a server configured to require authentication. Connection refused usually means Docker/Qdrant is not running or `QDRANT_URL` is incorrect.

### Switching backends and migration

Changing `VECTOR_DB` does not mix collections. Re-index or copy existing embeddings:

```powershell
# Copy embeddings/documents from Chroma to the currently selected backend
VECTOR_DB=qdrant python scripts/reindex_vector_store.py --source-backend chroma

# Re-embed PDFs when the source has no exportable store
python scripts/reindex_vector_store.py --pdf-directory ./assets
```

Cross-platform note: `.env` values are read by the application. In PowerShell, set variables for the current process with `$env:VECTOR_DB="qdrant"` rather than the Unix `VAR=value` form.

### Health and verification

```powershell
python -c "from app.vectorstores.factory import get_vector_store; import json; print(json.dumps(get_vector_store().health(), indent=2))"
python scripts/reindex_vector_store.py --pdf-directory ./assets
python scripts/run_evaluation.py --dataset evaluation/dataset.json --output evaluation/report.json
python -m pytest -q
streamlit run frontend/app.py
uvicorn app.api:app --reload
```

FastAPI `GET /health` reports the active backend, storage path or URL, collection name, document count, and status.

### Troubleshooting

- Connection refused: start Qdrant or verify `QDRANT_URL`.
- Docker unavailable: use Chroma or embedded Qdrant.
- Permission error on Windows: choose a writable path such as `./data/chroma` or `C:/Users/<name>/rag-data/qdrant`.
- Missing data after switching: re-index or confirm `CHROMA_PATH`/`QDRANT_PATH` and collection names.

## Production provider configuration and health

### Groq LLM

Set `LLM_PROVIDER=groq` and provide `GROQ_API_KEY`. Supported configuration:

```env
LLM_PROVIDER=simple
LLM_FALLBACK_TO_SIMPLE=true
GROQ_API_KEY=
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TEMPERATURE=0.1
GROQ_MAX_TOKENS=512
GROQ_TIMEOUT_SECONDS=30
GROQ_MAX_RETRIES=2
ENTITY_EXTRACTOR=heuristic
```

The Groq client initializes only when generation is first requested. Authentication, rate-limit, timeout, malformed-response, and network failures are handled separately. Full prompt text and API keys are never logged. Groq fallback to `SimpleLLM` occurs only when `LLM_FALLBACK_TO_SIMPLE=true`. Generated text remains subject to claim grounding and source/page citation enforcement.

### Application health states

- `READY`: required components initialized and retrieval can operate.
- `DEGRADED`: a component is unavailable. Embedding failure disables retrieval and returns an explicit insufficient-evidence response.
- `FAILED`: reserved for fatal startup/process failure; normal startup uses DEGRADED mode for recoverable model failures.

FastAPI exposes `GET /health` for component details and `GET /health/live` as a liveness check. Streamlit shows application/component badges for embedding, reranker, LLM, and vector DB.

### Windows paging-file 1455 remediation

When model loading reports OSError 1455:

1. Increase Windows virtual memory/paging-file size.
2. Close memory-heavy processes.
3. Restart Streamlit.

Text, image, domain, and reranker models are lazy or optional. A model failure never prevents the application process from starting; embedding-dependent retrieval is disabled until models recover.

### Reranker modes

The health reranker mode is `cross_encoder`, `fallback`, or `disabled`. Missing dependencies and download/inference failures preserve original ranking and emit a warning.

### Entity extraction

Set `ENTITY_EXTRACTOR=heuristic`, `llm`, or `llm_then_heuristic`. The LLM backend is used only when configured and available. Names are normalized and deduplicated; aliases are preserved. Failed or malformed LLM extraction safely falls back to the heuristic backend.

