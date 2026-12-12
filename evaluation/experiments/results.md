# Phase 4 Retrieval Experiments

Dataset size: 33 questions (33). Metrics at dataset cutoff k=10.
Evidence matched by source_file (labeled chunk IDs are path-dependent and not reproducible here).

| Configuration | K | N | HitRate@K | MRR | Precision@K | Recall@K | nDCG@K | Avg ctx | Latency |
|---|---|---|---|---|---|---|---|---|---|
| dense-only-K5 | 5 | 5 | 0.818 | 0.780 | 0.085 | 0.773 | 0.752 | 4.73 | 2.94s |
| dense-only-K10 | 10 | 10 | 0.849 | 0.784 | 0.091 | 0.818 | 0.768 | 8.24 | 0.61s |
| dense-only-K20 | 20 | 20 | 0.849 | 0.784 | 0.091 | 0.818 | 0.768 | 15.09 | 0.62s |
| hybrid-K5 | 5 | 5 | 0.849 | 0.808 | 0.091 | 0.818 | 0.790 | 4.55 | 0.86s |
| hybrid-K10 | 10 | 10 | 0.849 | 0.808 | 0.091 | 0.818 | 0.787 | 8.45 | 0.87s |
| hybrid-K20 | 20 | 20 | 0.849 | 0.823 | 0.091 | 0.818 | 0.800 | 15.09 | 0.89s |
| hybrid-rerank-N3 | 20 | 3 | 0.849 | 0.849 | 0.088 | 0.803 | 0.813 | 2.82 | 58.56s |
| hybrid-rerank-N5 | 20 | 5 | 0.849 | 0.849 | 0.091 | 0.818 | 0.821 | 4.58 | 54.91s |
| hybrid-rerank-N8 | 20 | 8 | 0.849 | 0.849 | 0.091 | 0.818 | 0.821 | 7.21 | 53.86s |
| hybrid-rerank-dedup-threshold | 20 | 5 | 0.636 | 0.636 | 0.064 | 0.606 | 0.613 | 1.91 | 52.54s |

## Notes
- Reranking falls back to original ranking when the cross-encoder is unavailable (offline env).
- Chunk-level labels are path-dependent; this run uses source-level matching against expected_sources.