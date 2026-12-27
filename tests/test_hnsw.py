import time
import numpy as np
import pytest
import finpulse_core as fc


def test_hnsw_exact_cosine_scores():
    idx = fc.HNSWIndex(dim=3, m=8, ef_construction=50, ef_search=20)
    idx.add_document(10, [2.0, 0.0, 0.0])  # unnormalized -> [1, 0, 0]
    idx.add_document(20, [1.0, 1.0, 0.0])  # sim to [1,0,0] = 1/sqrt(2)
    idx.add_document(30, [0.0, 1.0, 0.0])  # orthogonal -> sim = 0
    idx.add_document(40, [-1.0, 0.0, 0.0]) # opposite -> sim = -1

    res = idx.search([5.0, 0.0, 0.0], top_k=4)
    assert [r.doc_id for r in res] == [10, 20, 30, 40]
    assert res[0].score == pytest.approx(1.0, abs=1e-5)
    assert res[1].score == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-5)
    assert res[2].score == pytest.approx(0.0, abs=1e-5)
    assert res[3].score == pytest.approx(-1.0, abs=1e-5)


def test_hnsw_validation_errors():
    idx = fc.HNSWIndex(dim=3)
    idx.add_document(1, [1.0, 0.0, 0.0])

    with pytest.raises(ValueError):
        idx.add_document(1, [0.0, 1.0, 0.0])  # duplicate id

    with pytest.raises(ValueError):
        idx.add_document(2, [1.0, 0.0])       # wrong dim

    with pytest.raises(ValueError):
        idx.add_document(2, [0.0, 0.0, 0.0])  # zero norm

    with pytest.raises(ValueError):
        idx.add_document(2, np.zeros((2, 3), dtype=np.float32))  # not 1D


def test_hnsw_recall_and_latency_10k_128d():
    rng = np.random.default_rng(42)
    n_docs, dim, n_clusters, n_queries, k = 10_000, 128, 100, 50, 10

    # Clustered unit vectors simulate realistic topic-grouped news embeddings
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    cluster_ids = rng.integers(0, n_clusters, size=n_docs)
    noise_scale = 0.5 / np.sqrt(dim)
    vecs = centers[cluster_ids] + noise_scale * rng.standard_normal((n_docs, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    q_clusters = rng.integers(0, n_clusters, size=n_queries)
    queries = centers[q_clusters] + noise_scale * rng.standard_normal((n_queries, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    # Brute-force exact top-k with NumPy
    t_bf = time.perf_counter()
    sims = queries @ vecs.T
    gt = np.argsort(-sims, axis=1)[:, :k]
    bf_ms = (time.perf_counter() - t_bf) * 1000.0 / n_queries

    idx = fc.HNSWIndex(dim=dim, m=16, ef_construction=150, ef_search=64, seed=42)
    t_build = time.perf_counter()
    for i in range(n_docs):
        idx.add_document(i, vecs[i])
    build_s = time.perf_counter() - t_build

    print(f"\n[HNSW 10k x {dim}d] Build: {build_s:.2f}s | max_level={idx.max_level()} | Brute-force: {bf_ms:.3f} ms/query")

    for ef in (32, 64, 128):
        hits = 0
        t0 = time.perf_counter()
        for q_idx in range(n_queries):
            res = idx.search(queries[q_idx], top_k=k, ef_search=ef)
            got = {r.doc_id for r in res}
            hits += len(got & set(gt[q_idx]))
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_queries
        recall = hits / (n_queries * k)
        print(f"  ef_search={ef:3d} -> Recall@{k}: {recall:.4f} | Latency: {avg_ms:.3f} ms/query")
        if ef == 64:
            assert recall >= 0.95
            assert avg_ms < 5.0
