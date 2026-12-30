# Retrieval evaluation: BM25, vectors, fusion and reranking

[![ci](https://github.com/VasilenData/rag-retrieval-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/VasilenData/rag-retrieval-eval/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Measured retrieval comparisons show which RAG search methods rank best, and at what query-time cost.**

[SQuAD v1.1 dev set](https://rajpurkar.github.io/SQuAD-explorer/) · [Full evidence](docs/DETAILS.md)

## Result

- On the 2,000-question sample, hybrid + rerank top 20 led: recall@1 **86.3%** (95% CI **84.8 to 87.8**), recall@10 **98.4%**, MRR@10 **0.911**, at **99 ms/query**.
- BM25 beat dense search at recall@1, **76.3% vs 69.4%**, with latency **2 ms vs 3 ms/query**.
- Hybrid lifted recall@10 from **94.4% to 97.3%**; its recall@1 gain was **0.7 percentage points**, but historical aggregates cannot support paired uncertainty.
- Local document search: four AI-authored smoke queries found the expected document among the top five chunks in a four-document knowledge base across four formats. This is a small smoke result, not a quality benchmark.

```mermaid
flowchart LR
  Q[Question] --> B[BM25 keyword search]
  Q --> D[Embedding model -> Qdrant vector search]
  B --> F[Reciprocal Rank Fusion]
  D --> F
  F --> R[Cross-encoder reranker<br/>top 20]
  R --> A[Top 10 paragraphs]
```

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m ragkit.evaluate --n 2000 --out results/local-eval
pytest -q
```

## Decisions

1. **Keep BM25 as a baseline.** Paragraph-in-view questions favor lexical overlap, so vector search is not assumed to win; results remain dataset-specific.
2. **Fuse, then rerank top 20.** RRF raises recall@10; reranking had the strongest observed recall@1, but latency was 99 ms vs 5 ms for hybrid.
3. **Use atomic SQLite sync.** A failed update preserves the last searchable snapshot; scope is one local index, with live source writers coordinated externally.

## Limits

- SQuAD v1.1 dev set (CC BY-SA 4.0): 2,067 paragraphs from 48 Wikipedia articles and 10,570 questions; fixed-seed sample of 2,000. Questions were written with the paragraph in view, favoring keywords; scores are dataset-specific.
- The BM25 tokenizer keeps ASCII letters and digits only, so accented words split ("café" becomes "caf"); the recorded results use that tokenizer, and a test pins the behavior until the benchmark is rerun with a Unicode tokenizer.
- Retrieval only: no language model, answer-quality or hallucination evaluation. Query embeddings were batched, so dense/hybrid latencies amortize that step; a single live query costs more. Timings are from a cloud VM on CPU and vary by hardware. The in-memory index rebuilds each run (about 26 seconds); production would persist it.
- Historical intervals resample questions, not articles, so within-article correlation is unaccounted for; aggregate results lack paired uncertainty and were not rerun by tests. New article-cluster intervals are exploratory, unadjusted for multiple comparisons; they do not establish generalization, production accuracy, or a calibrated winner. No new full-model benchmark is claimed.
- Local evidence covers a real four-document knowledge base in four formats, with four AI-authored, source-informed smoke queries. Not blind or independently assessed; the update/delete/interruption drill is synthetic. One local SQLite index only: no PDF/OCR, remote crawling, authorization, semantic embeddings, or distributed durability. Live writers need external coordination. No paid API calls; FTS5 scores are rankings, not confidence probabilities.

More: [Full evidence](docs/DETAILS.md) · [Historical metrics](results/metrics.json) · [Lifecycle evidence](results/document-lifecycle.json)

**Stack:** BM25 (`rank-bm25`), Qdrant, fastembed (ONNX, CPU), Reciprocal Rank Fusion, cross-encoder reranking, SQLite, FTS5.

License: [MIT](LICENSE).
