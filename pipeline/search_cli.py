import argparse
import time
from pipeline.embedder import FinPulseEmbedder
from pipeline.storage import FinPulseStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Query FinPulse Live C++20 Hybrid Index")
    parser.add_argument("query", help="Financial search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db", default="data/finpulse.duckdb")
    args = parser.parse_args()

    store = FinPulseStore(db_path=args.db)
    embedder = FinPulseEmbedder()

    t_hyd = time.perf_counter()
    idx = store.hydrate_hybrid_index(dim=embedder.dim)
    hyd_ms = (time.perf_counter() - t_hyd) * 1000.0

    t_emb = time.perf_counter()
    q_vec = embedder.embed_one(args.query)
    emb_ms = (time.perf_counter() - t_emb) * 1000.0

    t_q = time.perf_counter()
    hits = idx.search(args.query, q_vec, top_k=args.top_k, candidate_k=50, ef_search=64)
    search_ms = (time.perf_counter() - t_q) * 1000.0

    meta = store.get_news_by_ids([h.doc_id for h in hits])
    print(
        f"\nDocs: {idx.size()} | Hydrate: {hyd_ms:.2f} ms | "
        f"Embed: {emb_ms:.2f} ms | C++20 Hybrid Search: {search_ms:.3f} ms\n"
    )
    for rank, h in enumerate(hits, start=1):
        info = meta.get(h.doc_id, {})
        print(
            f"{rank}. [{info.get('ticker', '?')}] {info.get('title', '')}\n"
            f"   rrf={h.rrf_score:.5f} | bm25_rank={h.bm25_rank} ({h.bm25_score:.2f}) | "
            f"vec_rank={h.vector_rank} ({h.vector_score:.3f}) | source={info.get('source', '')}"
        )
    store.close()


if __name__ == "__main__":
    main()
