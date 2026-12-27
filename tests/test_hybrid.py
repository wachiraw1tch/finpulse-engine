import time
import numpy as np
import pytest
import finpulse_core as fc


def test_hybrid_rrf_exact_math_and_fusion():
    idx = fc.HybridIndex(dim=3, hnsw_m=8, ef_construction=50, ef_search=20)
    # Query text: "NVDA Q4 guidance", Query vec: [1, 0, 0]
    # Doc 1: matches both keyword and semantic vector
    idx.add_document(1, "NVDA Q4 guidance beats consensus", [0.95, 0.05, 0.0])
    # Doc 2: semantic match only (no exact ticker keyword)
    idx.add_document(2, "Chipmaker raises quarterly outlook sharply", [0.99, 0.01, 0.0])
    # Doc 3: keyword match only (orthogonal vector)
    idx.add_document(3, "NVDA Q4 guidance filing footnote regulatory appendix", [0.0, 1.0, 0.0])
    # Doc 4: unrelated
    idx.add_document(4, "Fed holds policy rate steady", [-1.0, 0.0, 0.0])

    q_text = "NVDA Q4 guidance"
    q_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    bm25_hits = idx.search_bm25(q_text, top_k=10)
    vec_hits = idx.search_vector(q_vec, top_k=10)

    rrf_k = 60.0
    expected_rrf = {}
    for rank, h in enumerate(bm25_hits, start=1):
        expected_rrf[h.doc_id] = expected_rrf.get(h.doc_id, 0.0) + 1.0 / (rrf_k + rank)
    for rank, h in enumerate(vec_hits, start=1):
        expected_rrf[h.doc_id] = expected_rrf.get(h.doc_id, 0.0) + 1.0 / (rrf_k + rank)

    hits = idx.search(q_text, q_vec, top_k=4, candidate_k=10, rrf_k=rrf_k)
    assert hits[0].doc_id == 1  # both-signal doc rises to #1
    for h in hits:
        assert h.rrf_score == pytest.approx(expected_rrf[h.doc_id], rel=1e-9, abs=1e-9)

    # Doc 2 has no BM25 rank; Doc 3 has vector rank 3
    by_id = {h.doc_id: h for h in hits}
    assert by_id[2].bm25_rank == 0 and by_id[2].vector_rank == 1
    assert by_id[3].bm25_rank > 0 and by_id[3].vector_rank == 3


def test_hybrid_atomic_insert_and_validation():
    idx = fc.HybridIndex(dim=3)
    idx.add_document(1, "AAPL earnings beat", [1.0, 0.0, 0.0])

    # Zero-norm vector must fail BEFORE mutating BM25
    with pytest.raises(ValueError):
        idx.add_document(2, "TSLA zero norm test", [0.0, 0.0, 0.0])

    assert idx.size() == 1
    assert idx.search_bm25("TSLA", top_k=5) == []

    # Same doc_id 2 can still be inserted cleanly with a valid vector
    idx.add_document(2, "TSLA delivery beat", [0.0, 1.0, 0.0])
    assert idx.size() == 2

    with pytest.raises(ValueError):
        idx.search("AAPL", [1.0, 0.0], top_k=5)  # dim mismatch
    with pytest.raises(ValueError):
        idx.search("AAPL", [1.0, 0.0, 0.0], rrf_k=0.0)
    with pytest.raises(ValueError):
        idx.search("AAPL", [1.0, 0.0, 0.0], bm25_weight=-1.0)


def test_hybrid_weight_ablation():
    idx = fc.HybridIndex(dim=2)
    idx.add_document(1, "NVDA chip revenue", [0.0, 1.0])
    idx.add_document(2, "Bond yield curve", [1.0, 0.0])

    bm25_only = idx.search("NVDA", [1.0, 0.0], top_k=2, bm25_weight=1.0, vector_weight=0.0)
    assert len(bm25_only) == 1 and bm25_only[0].doc_id == 1
    assert bm25_only[0].vector_rank == 0

    vec_only = idx.search("NVDA", [1.0, 0.0], top_k=2, bm25_weight=0.0, vector_weight=1.0)
    assert vec_only[0].doc_id == 2
    assert vec_only[0].bm25_rank == 0


def test_hybrid_latency_10k_128d():
    rng = np.random.default_rng(7)
    n_docs, dim = 10_000, 128
    tickers = ["NVDA", "AAPL", "MSFT", "TSLA", "AMZN", "META", "GOOGL", "AMD"]
    topics = ["earnings", "guidance", "datacenter", "margin", "dividend", "buyback", "regulation", "inflation"]

    vecs = rng.standard_normal((n_docs, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    idx = fc.HybridIndex(dim=dim, hnsw_m=16, ef_construction=120, ef_search=64, seed=7)
    for i in range(n_docs):
        text = f"{tickers[i % len(tickers)]} Q{(i % 4) + 1} {topics[(i * 3) % len(topics)]} report {i}"
        idx.add_document(i, text, vecs[i])

    q_vec = vecs[0]
    t0 = time.perf_counter()
    hits = idx.search("NVDA earnings guidance", q_vec, top_k=10, candidate_k=50, ef_search=64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(hits) == 10
    print(f"\n[Hybrid 10k x {dim}d] Query latency: {elapsed_ms:.3f} ms | Top hit: {hits[0]}")
    assert elapsed_ms < 10.0
