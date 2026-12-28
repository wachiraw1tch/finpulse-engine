# FinPulse Engine

**Real-Time Financial Intelligence & Hybrid Retrieval Engine** built from scratch with a **C++20 core (BM25 + HNSW + Reciprocal Rank Fusion)** exposed via `pybind11`, backed by a **Redpanda + DuckDB** streaming pipeline, **OLS Event-Study / EWMA Volatility** quantitative analytics, and a **citation-verified LangGraph agent**.

---

## System Architecture

```text
[Yahoo Finance / News & OHLCV]
              │
              ▼
    Redpanda (Kafka Topics: news.raw, prices.raw)
              │
              ▼
   Stream Consumer + ONNX Embedder (BAAI/bge-small-en-v1.5, 384d)
        │                              │
        ▼                              ▼
  DuckDB Store                 C++20 HybridIndex
  (News + Embeddings +         (Inverted-Index BM25 +
   Market OHLCV Bars)           Multi-Layer HNSW + RRF)
        │                              │
        └──────────────┬───────────────┘
                       ▼
        LangGraph Grounded Multi-Agent
  [Router] ─► [C++20 Retrieve] ─► [OLS Event Study] ─► [Synthesize] ─► [Citation Verifier]
                       │
                       ▼
             Streamlit Dashboard
```

---

## Key Engineering Highlights

1. **C++20 Hybrid Search Engine from Scratch (`cpp_core/`):**
   - **BM25Index:** Custom ASCII tokenizer, inverted index, `std::partial_sort` top-K selection, and GIL-free query execution.
   - **HNSWIndex:** Multi-layer skip-list graph with flat contiguous `std::vector<float>` memory layout, L2-normalized cosine distance, Algorithm 4 diversity heuristic neighbor selection, and zero-allocation `thread_local` visited-tag tracking.
   - **HybridIndex:** Atomic dual-index insertion and Reciprocal Rank Fusion (RRF) returning explainable per-rank breakdowns (`bm25_rank`, `vector_rank`, `rrf_score`).
2. **Real-Time Streaming & Fast Hydration (`pipeline/`):**
   - Kafka-compatible **Redpanda** broker + Console (`docker-compose.yml`) decoupling ingestion from embedding/indexing.
   - **DuckDB** persists raw articles, OHLCV bars, and 384d ONNX embeddings for sub-second cold-start hydration directly into C++20 memory.
3. **Quantitative Market Event Study (`quant_ds/`):**
   - Non-overlapping estimation window OLS Market Model ($R_{i,t} = \alpha_i + \beta_i R_{\text{SPY},t} + \varepsilon_{i,t}$) to prevent data leakage when computing Abnormal Returns (AR), Cumulative Abnormal Returns (CAR), $t$-statistics, and RiskMetrics EWMA Volatility ($\lambda = 0.94$).
4. **Zero-Hallucination Grounded Agent (`agent/`):**
   - 5-node **LangGraph** workflow combining live C++20 retrieval and Quant statistics with a deterministic **Citation Verifier** that rejects hallucinated `[DOC:<id>]` tags and computes Faithfulness & Coverage scores.
   - Supports **Gemini API** (`GEMINI_API_KEY`), **Local OpenAI-compatible LLM** (`LOCAL_LLM_URL`), and deterministic offline extractive synthesis.

---

## Benchmarks & Empirical Results

### 1. C++20 Core Engine vs Python / NumPy (`10,000 docs x 128d`, 100 queries)

| Engine | p50 (ms) | p95 (ms) | p99 (ms) | Recall@10 |
|---|---:|---:|---:|---:|
| Python BM25 (inverted idx) | 2.391 | 3.008 | 4.137 | - |
| **C++20 BM25** | **0.235** | **0.279** | **0.353** | - |
| NumPy Brute-Force Cosine | 0.127 | 0.169 | 0.263 | 1.0000 |
| C++20 HNSW (`ef=32`) | 0.072 | 0.104 | 0.133 | 1.0000 |
| **C++20 HNSW (`ef=64`)** | **0.053** | **0.065** | **0.070** | **1.0000** |
| C++20 HNSW (`ef=128`) | 0.102 | 0.127 | 0.134 | 1.0000 |
| **C++20 Hybrid (RRF, `ef=64`)** | **0.308** | **0.353** | **0.420** | N/A (fused) |

- **10.2x faster** BM25 vs pure Python inverted index at p50.
- **2.4x faster** at p50 and **3.8x faster** at p99 vs NumPy BLAS brute-force at `Recall@10 = 1.0000`.
- Full Hybrid RRF stays strictly **sub-millisecond (`p99 = 0.420 ms`)**.

### 2. RAG Retrieval Ablation (`quant_ds/rag_eval.py`)

Evaluated across 15 curated financial queries spanning exact SEC/ticker lexical lookups, semantic paraphrases, and multi-hop hybrid queries:

| Retrieval Mode | Recall@5 | MRR | nDCG@5 | p50 Latency (ms) |
|---|---:|---:|---:|---:|
| BM25 Only | 0.6667 | 0.6667 | 0.6585 | 0.015 |
| HNSW Vector Only | 0.9667 | 0.9333 | 0.9292 | 0.031 |
| Hybrid RRF (1:1 baseline) | 0.9333 | 0.8133 | 0.8333 | 0.035 |

> **Engineering Takeaway:** Unweighted 1:1 RRF degraded MRR on pure semantic-paraphrase queries where lexical BM25 returned noisy candidates. Informed by this ablation, the production agent defaults to asymmetric RRF weighting (`bm25_weight=0.35`, `vector_weight=1.0`), tunable live in the dashboard.

### 3. Event-Driven Abnormal Return Study (`NVDA vs SPY`, 6M Window)

| Event Date | Beta | Day-0 AR | CAR (0,+1) | t-stat | p-value | EWMA Vol | Sig (5%) |
|---|---:|---:|---:|---:|---:|---:|---|
| 2026-11-09 | 1.79 | -8.30% | -13.01% | -5.71 | 0.0000 | 54.7% | YES |
| 2026-11-23 | 1.92 | +19.37% | +15.11% | +4.41 | 0.0001 | 128.7% | YES |
| 2026-11-20 | 1.46 | -8.97% | +12.39% | +4.14 | 0.0002 | 130.6% | YES |
| 2026-11-04 | 2.01 | -6.43% | -7.02% | -3.80 | 0.0005 | 50.7% | YES |
| 2026-11-19 | 1.50 | +0.30% | -8.53% | -2.83 | 0.0070 | 78.0% | YES |

---

## Quickstart

### 1. Build C++20 Extension & Run Test Suite
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cmake -S cpp_core -B build
cmake --build build --config Release
pytest
python -m benchmarks.bench_search
```

### 2. Start Redpanda Streaming Pipeline
```powershell
docker compose up -d
docker exec finpulse-redpanda rpk topic create news.raw prices.raw

python -m pipeline.producer
python -m pipeline.consumer --drain 4
```
Redpanda Console is available at `http://localhost:8080`.

### 3. Run Quant Analytics, Agent & Dashboard
```powershell
python -m quant_ds.event_study --ticker NVDA
python -m quant_ds.rag_eval

# Optional: enable Gemini synthesis (otherwise uses deterministic grounded synthesis)
# $env:GEMINI_API_KEY="your-api-key"
streamlit run app.py
```

---

## Project Structure

```text
finpulse-engine/
├── cpp_core/
│   ├── CMakeLists.txt
│   ├── include/
│   │   ├── bm25.hpp          # C++20 BM25 inverted index
│   │   ├── hnsw.hpp          # C++20 multi-layer HNSW with diversity heuristic
│   │   └── hybrid.hpp        # Atomic BM25 + HNSW + RRF engine
│   └── src/bindings.cpp      # pybind11 NumPy zero-copy & GIL-free bindings
├── pipeline/                 # Redpanda producer, consumer, ONNX embedder, DuckDB store
├── quant_ds/                 # OLS Event Study, EWMA Volatility, RAG Ablation suite
├── agent/                    # LangGraph 5-node multi-agent & citation verifier
├── benchmarks/               # p50/p95/p99 & Recall@10 benchmark harness
├── tests/                    # 15 pytest suites across C++, DuckDB, Quant DS, and Agent
├── app.py                    # Interactive Streamlit dashboard
└── docker-compose.yml        # Redpanda + Redpanda Console
```
