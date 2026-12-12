# Auto-RAG Guardrail — Retrieval Pipeline Audit (PHASE 1)

**Repo:** `auto-rag-guardrail`  
**Baseline (committed `HEAD`):** 3 questions, source-name relevance (`expected_sources`/`expected_passages`), no chunk-ID labels.  
**Current evaluation (committed `baseline_report.json`):** HitRate@K 1.000, MRR 0.833, Precision@K 0.133, dataset_size 3.  
**Working-tree dataset:** 33 questions across 6 categories with exact `relevant_chunk_ids` labels (see `evaluation/dataset.json`).

---

## Pipeline parameters in effect

| Parameter | Value | Source |
|---|---|---|
| `RETRIEVAL_TOP_K` (candidate set) | 20 | `app/config.py`, `.env` |
| `RERANK_TOP_N` (final context) | 5 | `app/config.py`, `.env` |
| Evaluation `k` (per dataset row) | 10 | `evaluation/dataset.json` (`k` field) |
| Chunk size / overlap | 800 / 120 tokens | `app/chunking.py`, `CHUNK_SIZE_TOKENS`/`CHUNK_OVERLAP_TOKENS` |
| Chunk metadata | `text`, `content_preview`, `source_file`, `page`, `section_heading`, `chunk_id` | `app/chunking.py` `Chunk.to_payload()` |
| Dense model | `sentence-transformers/all-MiniLM-L6-v2` | `EMBEDDING_MODEL` |
| Hybrid fusion | dense 65% + BM25 35% (weighted score fusion) | `HYBRID_BM25_WEIGHT=0.35`, `weighted_score_fusion` |
| Reranker | cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, failure-safe fallback | `RERANKER_MODEL`, `app/reranker.py` |
| Relevance threshold | 0.0 (disabled) | `MIN_RELEVANCE_SCORE` |
| Metadata filtering | scope inference only; falls back to unfiltered if empty | `infer_metadata_scope` / `apply_metadata_scope` |

---

## Audit table

| # | Issue | Evidence | Impact | Proposed fix |
|---|---|---|---|---|
| 1 | Retrieval K vs evaluation K mismatch | Agent returns `candidate_top_k=20`, reranks to `final_top_n=5`, but every dataset row evaluates at `k=10` (`evaluation/dataset.json`). Precision denominator is 10 regardless of actual context size (5). | Precision@K is not comparable to the retrieved context; tail slots are padded with non-evidence. | Make retrieval candidates (`RETRIEVAL_TOP_K`), final context (`RERANK_TOP_N`), and evaluation `k` independently configurable; evaluate at the actual final-N used at serving time. |
| 2 | Dense-only baseline path | `retrieval_audit_agent.audit()` calls `store.search()` (dense) first; hybrid is optional via `ENABLE_HYBRID_SEARCH`. Committed baseline had no hybrid params in `.env.example`. | Weak lexical/keyword recall; noisy tail context reaches the LLM; low Precision@K. | Enable hybrid by default: combine BM25 + dense, normalize scores, fuse with configurable weights (weighted or RRF). |
| 3 | No reranking stage in baseline | Committed `.env.example`/`config.py` lacked `RERANK_TOP_N`, `ENABLE_RERANKING`, `RERANKER_MODEL`. | Ranking noise reaches the LLM; no cross-encoder refinement. | Add lazy cross-encoder reranker with failure-safe fallback; log active reranker mode (`cross_encoder`/`fallback`/`disabled`). |
| 4 | Duplicate / near-duplicate chunks consume context | `deduplicate`/`deduplicate_near` exist in `app/retrieval.py` but were not applied in the baseline audit path; overlapping 800-token chunks (120 overlap) repeat evidence across adjacent chunks. | Near-identical chunks waste context slots and dilute precision; duplicate hits inflate apparent recall. | Apply exact-dedup (chunk_id / content hash) + near-dup collapse (SequenceMatcher/cosine ≥ threshold), preferring richest metadata. |
| 5 | No metadata filtering by scope | `infer_metadata_scope`/`apply_metadata_scope` exist but the baseline did not filter; queries naming a PDF/page/section could retrieve other sources. | Wrong-source retrieval; queries scoped to one document return chunks from another. | Infer source_file/page/section from query; apply `where` filter; if filter removes all evidence, fall back gracefully and surface "insufficient evidence" rather than noisy unrelated chunks. |
| 6 | No relevance threshold | `MIN_RELEVANCE_SCORE=0.0` in baseline; `filter_by_relevance` exists but unused at threshold 0. | Low-score / irrelevant chunks passed to LLM, causing hallucination risk and low precision. | Add configurable `MIN_RELEVANCE_SCORE`; drop below-threshold chunks; if none remain, return explicit "insufficient evidence" instead of noisy context. |
| 7 | Relevance labels not chunk-level | Committed 3-question set used `expected_sources`/`expected_passages` (source-name match), not chunk IDs. `evaluation.py` falls back to sources when chunk IDs absent. | Precision@K = 0.133 at K=10 is a source-name proxy, not a true chunk-level precision signal; not comparable to dense retrieval. | Label every question with exact indexed `relevant_chunk_ids`; evaluate chunk-ID intersection; keep source fallback only for labeling convenience. |
| 8 | Tiny, non-representative evaluation set | Committed set: 3 questions, all answerable, all `rag_halucination`/`qdrant.pdf`, no absent-answer, no multi-hop, no ambiguous entity. | HitRate 1.0 / MRR 0.833 / Precision 0.133 is not credible or generalizable. | Expand to 30–50 questions: single-fact, multi-hop, multi-document comparison, absent-answer, ambiguous-entity, metadata-scope; store in versioned `evaluation/dataset.json`. |
| 9 | Precision averaging unclear | Original 3-question script macro-averaged over 3 queries but matched sources, not chunk IDs. `evaluation.py` macro-averages per-query metrics over `n`. | No per-category breakdown; cannot tell where precision fails. | Report macro-averaged AND per-category HitRate@K, MRR, Precision@K, Recall@K, nDCG@K plus per-query rows. |

---

## Precision problem diagnosis

Precision@K is low because:
1. **No hybrid/lexical signal** — dense-only returns semantically adjacent but topically thin chunks.
2. **No reranking** — the top-5 final context is raw vector order, not cross-encoder-refined.
3. **No relevance threshold** — all 5 (or 20) candidates are passed regardless of score.
4. **No deduplication** — overlapping chunks repeat the same evidence, consuming precision slots.
5. **Source-name proxy labels** — the old 0.133 Precision@K measured source match, not chunk relevance.

## Chosen direction

Retrieve a wider candidate set (`RETRIEVAL_TOP_K=20`), fuse BM25+dense with normalized weighted fusion, deduplicate, rerank with a failure-safe cross-encoder, keep `RERANK_TOP_N=5`, apply `MIN_RELEVANCE_SCORE`, and return "insufficient evidence" when nothing passes. Evaluate chunk-ID labels at the serving `k`, macro + per-category.
