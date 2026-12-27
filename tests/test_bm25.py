import math
import re
import time
from collections import Counter
import pytest
import finpulse_core as fc


def py_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def py_bm25_scores(docs: dict[int, str], query: str, k1: float = 1.5, b: float = 0.75):
    tokenized = {doc_id: py_tokenize(text) for doc_id, text in docs.items()}
    n = len(docs)
    avgdl = sum(len(t) for t in tokenized.values()) / n
    df = Counter()
    for tokens in tokenized.values():
        for term in set(tokens):
            df[term] += 1

    scores = {}
    for term in py_tokenize(query):
        if df[term] == 0:
            continue
        idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for doc_id, tokens in tokenized.items():
            tf = tokens.count(term)
            if tf == 0:
                continue
            dl = len(tokens)
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (k1 + 1.0) / denom)

    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def test_bm25_matches_python_reference():
    docs = {
        101: "$NVDA beats Q4 revenue estimates on strong AI datacenter demand",
        102: "Federal Reserve holds interest rates steady at 5.25 percent",
        103: "NVDA announces next-gen Blackwell GPU architecture for AI training",
        104: "AAPL reports modest iPhone sales growth in Q4 earnings release",
    }
    idx = fc.BM25Index(k1=1.5, b=0.75)
    for doc_id, text in docs.items():
        idx.add_document(doc_id, text)

    query = "$NVDA Q4 AI revenue"
    cpp_res = idx.search(query, top_k=4)
    py_res = py_bm25_scores(docs, query)

    assert len(cpp_res) == len(py_res)
    for r_cpp, (py_id, py_score) in zip(cpp_res, py_res):
        assert r_cpp.doc_id == py_id
        assert r_cpp.score == pytest.approx(py_score, rel=1e-9, abs=1e-9)


def test_bm25_duplicate_doc_id_raises():
    idx = fc.BM25Index()
    idx.add_document(1, "TSLA delivery report")
    with pytest.raises(ValueError):
        idx.add_document(1, "Duplicate document")


def test_bm25_latency_10k_docs():
    idx = fc.BM25Index()
    tickers = ["NVDA", "AAPL", "MSFT", "TSLA", "AMZN", "META", "GOOGL", "AMD"]
    topics = ["earnings", "guidance", "datacenter", "margin", "dividend", "buyback", "regulation", "inflation"]

    for i in range(10_000):
        t = tickers[i % len(tickers)]
        a = topics[(i * 3) % len(topics)]
        b = topics[(i * 7 + 1) % len(topics)]
        idx.add_document(i, f"{t} Q{(i % 4) + 1} report highlights {a} and {b} outlook doc {i}")

    t0 = time.perf_counter()
    res = idx.search("NVDA datacenter guidance", top_k=10)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(res) == 10
    print(f"\n[BM25 10k docs] Query latency: {elapsed_ms:.3f} ms | Top hit: {res[0]}")
    assert elapsed_ms < 10.0
