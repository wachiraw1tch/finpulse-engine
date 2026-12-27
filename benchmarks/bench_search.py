import math
import re
import time
from collections import Counter, defaultdict
import numpy as np
import finpulse_core as fc


def py_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class PyBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_lens = []
        self.inv = defaultdict(list)
        total = 0
        for doc_id, text in enumerate(docs):
            tokens = py_tokenize(text)
            self.doc_lens.append(len(tokens))
            total += len(tokens)
            for term, tf in Counter(tokens).items():
                self.inv[term].append((doc_id, tf))
        self.avgdl = total / self.n

    def search(self, query: str, top_k: int = 10):
        scores = defaultdict(float)
        for term in py_tokenize(query):
            postings = self.inv.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for doc_id, tf in postings:
                dl = self.doc_lens[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_id] += idf * (tf * (self.k1 + 1.0) / denom)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]


def stats(latencies_ms: list[float]) -> tuple[float, float, float]:
    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    return float(p50), float(p95), float(p99)


def main():
    rng = np.random.default_rng(42)
    n_docs, dim, n_clusters, n_queries, k = 10_000, 128, 100, 100, 10

    tickers = ["NVDA", "AAPL", "MSFT", "TSLA", "AMZN", "META", "GOOGL", "AMD"]
    topics = ["earnings", "guidance", "datacenter", "margin", "dividend", "buyback", "regulation", "inflation"]
    docs = [
        f"{tickers[i % len(tickers)]} Q{(i % 4) + 1} {topics[(i * 3) % len(topics)]} {topics[(i * 7 + 1) % len(topics)]} note {i}"
        for i in range(n_docs)
    ]
    queries_text = [
        f"{tickers[i % len(tickers)]} {topics[(i * 5) % len(topics)]} guidance"
        for i in range(n_queries)
    ]

    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    noise_scale = 0.5 / np.sqrt(dim)
    vecs = centers[rng.integers(0, n_clusters, size=n_docs)] + noise_scale * rng.standard_normal((n_docs, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q_vecs = centers[rng.integers(0, n_clusters, size=n_queries)] + noise_scale * rng.standard_normal((n_queries, dim)).astype(np.float32)
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)

    # Exact vector ground truth for Recall@10
    gt = np.argsort(-(q_vecs @ vecs.T), axis=1)[:, :k]

    py_bm25 = PyBM25(docs)
    hybrid = fc.HybridIndex(dim=dim, hnsw_m=16, ef_construction=150, ef_search=64, seed=42)
    t0 = time.perf_counter()
    for i in range(n_docs):
        hybrid.add_document(i, docs[i], vecs[i])
    build_s = time.perf_counter() - t0

    rows = []

    # 1. Pure Python Inverted-Index BM25
    lat = []
    for q in queries_text:
        t = time.perf_counter()
        py_bm25.search(q, k)
        lat.append((time.perf_counter() - t) * 1000.0)
    rows.append(("Python BM25 (inverted idx)", *stats(lat), "-"))

    # 2. C++20 BM25
    lat = []
    for q in queries_text:
        t = time.perf_counter()
        hybrid.search_bm25(q, k)
        lat.append((time.perf_counter() - t) * 1000.0)
    rows.append(("C++20 BM25", *stats(lat), "-"))

    # 3. NumPy Brute-Force Cosine
    lat = []
    for qv in q_vecs:
        t = time.perf_counter()
        sims = vecs @ qv
        np.argpartition(-sims, k)[:k]
        lat.append((time.perf_counter() - t) * 1000.0)
    rows.append(("NumPy Brute-Force Cosine", *stats(lat), "1.0000"))

    # 4. C++20 HNSW (ef_search sweep)
    for ef in (32, 64, 128):
        lat = []
        hits = 0
        for idx_q, qv in enumerate(q_vecs):
            t = time.perf_counter()
            res = hybrid.search_vector(qv, k, ef)
            lat.append((time.perf_counter() - t) * 1000.0)
            hits += len({r.doc_id for r in res} & set(gt[idx_q]))
        rows.append((f"C++20 HNSW (ef={ef})", *stats(lat), f"{hits / (n_queries * k):.4f}"))

    # 5. C++20 Hybrid (BM25 + HNSW + RRF)
    lat = []
    for qt, qv in zip(queries_text, q_vecs):
        t = time.perf_counter()
        hybrid.search(qt, qv, top_k=k, candidate_k=50, ef_search=64)
        lat.append((time.perf_counter() - t) * 1000.0)
    rows.append(("C++20 Hybrid (RRF, ef=64)", *stats(lat), "N/A (fused)"))

    print(f"\nDataset: {n_docs:,} docs x {dim}d | Queries: {n_queries} | Build time: {build_s:.2f}s | max_level: {hybrid.max_level()}\n")
    print("| Engine | p50 (ms) | p95 (ms) | p99 (ms) | Recall@10 |")
    print("|---|---:|---:|---:|---:|")
    for name, p50, p95, p99, recall in rows:
        print(f"| {name} | {p50:.3f} | {p95:.3f} | {p99:.3f} | {recall} |")


if __name__ == "__main__":
    main()
