import math
import time
from dataclasses import dataclass
import numpy as np
import finpulse_core as fc
from pipeline.embedder import FinPulseEmbedder


@dataclass
class EvalCase:
    query: str
    category: str
    relevant_ids: set[int]


def recall_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int = 5) -> float:
    if not relevant_ids:
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def mrr_score(ranked_ids: list[int], relevant_ids: set[int]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int = 5) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


# Curated financial corpus testing exact ticker/metric queries, semantic paraphrases, and hybrid cases
FINANCE_CORPUS: dict[int, str] = {
    1: "NVDA Q4 FY2026 datacenter revenue surged 78 percent to 35.6B on Blackwell rack shipments",
    2: "Nvidia supplier TSMC expands CoWoS advanced packaging lines for next-gen AI accelerators",
    3: "AMD MI350 Instinct accelerators gain cloud hyperscaler traction against rival GPUs",
    4: "US Commerce Department tightens export controls restricting high-bandwidth AI chips to China",
    5: "AAPL Form 10-K highlights gross margin expansion in Services to 74.1 percent",
    6: "Apple faces EU Digital Markets Act antitrust scrutiny over App Store fee structure",
    7: "MSFT Azure cloud growth accelerates to 34 percent driven by enterprise AI copilot seats",
    8: "Microsoft commits 80 billion capital expenditure for global datacenter power infrastructure",
    9: "TSLA Q3 automotive gross margin excluding regulatory credits slipped to 16.4 percent",
    10: "Tesla unveils autonomous robotaxi fleet pilot and FSD v14 neural planner update",
    11: "Federal Reserve FOMC holds benchmark interest rate at 4.25-4.50 percent citing sticky core PCE",
    12: "US 10-year Treasury yield jumps 18 bps after hotter-than-expected CPI inflation print",
    13: "META raises full-year infrastructure capex guidance to fund Llama frontier model training",
    14: "GOOGL Search and YouTube ad revenue beat consensus while Waymo paid rides double",
    15: "SEC filing Form 8-K discloses sudden CFO resignation and accounting restatement review",
    16: "Crude oil Brent futures rally 6 percent on Middle East shipping lane disruption fears",
    17: "JPMorgan reports net interest income resilience despite inverted yield curve pressures",
    18: "Semiconductor equipment maker ASML warns of delayed EUV lithography tool orders in 2027",
    19: "S&P 500 implied volatility VIX spikes above 28 following surprise sovereign debt downgrade",
    20: "Bitcoin spot ETFs record 1.4 billion net institutional inflows during risk-on rally",
}

EVAL_CASES: list[EvalCase] = [
    EvalCase("Form 10-K 74.1 percent gross margin AAPL", "exact_lexical", {5}),
    EvalCase("Form 8-K CFO resignation accounting restatement", "exact_lexical", {15}),
    EvalCase("FOMC 4.25-4.50 core PCE benchmark rate", "exact_lexical", {11}),
    EvalCase("MI350 Instinct cloud hyperscaler AMD", "exact_lexical", {3}),
    EvalCase("TSLA 16.4 percent excluding regulatory credits", "exact_lexical", {9}),
    EvalCase("self-driving cab launch and neural driving software", "semantic_paraphrase", {10}),
    EvalCase("government curbs blocking advanced graphics processors overseas", "semantic_paraphrase", {4}),
    EvalCase("bond borrowing costs surge on stubborn consumer price data", "semantic_paraphrase", {12}),
    EvalCase("equity fear gauge jumps after government credit rating cut", "semantic_paraphrase", {19}),
    EvalCase("energy commodity prices climb due to maritime transit risks", "semantic_paraphrase", {16}),
    EvalCase("NVDA Blackwell datacenter packaging supply chain growth", "hybrid", {1, 2}),
    EvalCase("Big Tech cloud AI infrastructure capital spending surge", "hybrid", {8, 13}),
    EvalCase("European regulator probe into smartphone software marketplace fees", "hybrid", {6}),
    EvalCase("lithography machine booking slowdown for chipmakers", "hybrid", {18}),
    EvalCase("MSFT enterprise AI software boosting cloud platform revenue", "hybrid", {7}),
]


def run_ablation(k: int = 5) -> list[dict]:
    embedder = FinPulseEmbedder()
    doc_ids = list(FINANCE_CORPUS.keys())
    doc_texts = [FINANCE_CORPUS[i] for i in doc_ids]
    doc_vecs = embedder.embed_texts(doc_texts)

    idx = fc.HybridIndex(dim=embedder.dim, hnsw_m=16, ef_construction=150, ef_search=64, seed=42)
    for doc_id, text, vec in zip(doc_ids, doc_texts, doc_vecs):
        idx.add_document(doc_id, text, vec)

    q_vecs = embedder.embed_texts([c.query for c in EVAL_CASES])

    modes = [
        ("BM25 Only", 1.0, 0.0),
        ("HNSW Vector Only", 0.0, 1.0),
        ("Hybrid RRF (1:1)", 1.0, 1.0),
    ]

    summary = []
    for name, w_bm25, w_vec in modes:
        recalls, mrrs, ndcgs, lats = [], [], [], []
        for case, qv in zip(EVAL_CASES, q_vecs):
            t0 = time.perf_counter()
            hits = idx.search(
                case.query,
                qv,
                top_k=k,
                candidate_k=20,
                ef_search=64,
                bm25_weight=w_bm25,
                vector_weight=w_vec,
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
            ranked = [h.doc_id for h in hits]
            recalls.append(recall_at_k(ranked, case.relevant_ids, k))
            mrrs.append(mrr_score(ranked, case.relevant_ids))
            ndcgs.append(ndcg_at_k(ranked, case.relevant_ids, k))

        summary.append(
            {
                "mode": name,
                "recall_at_k": float(np.mean(recalls)),
                "mrr": float(np.mean(mrrs)),
                "ndcg_at_k": float(np.mean(ndcgs)),
                "p50_ms": float(np.percentile(lats, 50)),
            }
        )
    return summary


def main() -> None:
    k = 5
    rows = run_ablation(k=k)
    print(f"\n[RAG Retrieval Ablation] {len(EVAL_CASES)} Financial Queries (Lexical + Paraphrase + Hybrid)\n")
    print(f"| Retrieval Mode | Recall@{k} | MRR | nDCG@{k} | p50 Latency (ms) |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['mode']} | {r['recall_at_k']:.4f} | {r['mrr']:.4f} | "
            f"{r['ndcg_at_k']:.4f} | {r['p50_ms']:.3f} |"
        )


if __name__ == "__main__":
    main()
