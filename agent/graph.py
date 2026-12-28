import json
import os
import re
import time
import urllib.request
from typing import Any, TypedDict
import numpy as np
from langgraph.graph import END, StateGraph

from pipeline.embedder import FinPulseEmbedder
from pipeline.storage import FinPulseStore
from quant_ds.event_study import MarketEventStudy

KNOWN_TICKERS = {"NVDA", "AAPL", "MSFT", "TSLA", "AMD", "GOOGL", "META", "SPY"}


class AgentState(TypedDict, total=False):
    query: str
    ticker: str
    top_k: int
    bm25_weight: float
    vector_weight: float
    ef_search: int
    search_ms: float
    retrieved_docs: list[dict[str, Any]]
    quant_summary: dict[str, Any]
    draft_answer: str
    llm_backend: str
    faithfulness: dict[str, Any]


def extract_ticker(query: str, fallback: str = "NVDA") -> str:
    tokens = re.findall(r"\b[A-Z]{2,5}\b", query.upper())
    for tok in tokens:
        if tok in KNOWN_TICKERS:
            return tok
    lower = query.lower()
    aliases = {
        "nvidia": "NVDA",
        "apple": "AAPL",
        "microsoft": "MSFT",
        "tesla": "TSLA",
        "google": "GOOGL",
        "alphabet": "GOOGL",
        "facebook": "META",
    }
    for name, tk in aliases.items():
        if name in lower:
            return tk
    return fallback


def verify_citations(answer: str, valid_doc_ids: set[int]) -> dict[str, Any]:
    cited_raw = [int(x) for x in re.findall(r"\[DOC:(\d+)\]", answer)]
    cited_unique = sorted(set(cited_raw))
    valid_cited = [d for d in cited_unique if d in valid_doc_ids]
    invalid_cited = [d for d in cited_unique if d not in valid_doc_ids]

    claim_lines = [
        ln.strip()
        for ln in answer.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and len(ln.strip()) > 20
    ]
    grounded_lines = [
        ln for ln in claim_lines if re.search(r"(\[DOC:\d+\]|\[QUANT\])", ln)
    ]
    coverage = (len(grounded_lines) / len(claim_lines)) if claim_lines else 0.0

    # Strict penalty if any hallucinated DOC ID appears
    precision = (len(valid_cited) / len(cited_unique)) if cited_unique else 0.0
    score = 0.0 if invalid_cited else (0.5 * precision + 0.5 * coverage)

    return {
        "valid_citations": valid_cited,
        "invalid_citations": invalid_cited,
        "citation_coverage": round(coverage, 4),
        "citation_precision": round(precision, 4),
        "faithfulness_score": round(score, 4),
        "passed": (len(invalid_cited) == 0 and len(valid_cited) > 0 and coverage >= 0.6),
    }


class FinPulseAgent:
    def __init__(self, db_path: str = "data/finpulse.duckdb"):
        self.db_path = db_path
        self.store = FinPulseStore(db_path=db_path)
        self.embedder = FinPulseEmbedder()
        self.hybrid_idx = self.store.hydrate_hybrid_index(dim=self.embedder.dim)
        self.graph = self._build_graph()

    def _query_quant_from_conn(self, ticker: str, benchmark: str = "SPY") -> dict[str, Any]:
        rows = self.store.conn.execute(
            """
            WITH s AS (
                SELECT CAST(ts AS DATE) AS dt, close
                FROM market_prices
                WHERE ticker = ?
            ),
            m AS (
                SELECT CAST(ts AS DATE) AS dt, close
                FROM market_prices
                WHERE ticker = ?
            )
            SELECT s.dt, s.close, m.close
            FROM s
            INNER JOIN m ON s.dt = m.dt
            ORDER BY s.dt ASC
            """,
            [ticker.upper(), benchmark.upper()],
        ).fetchall()

        if len(rows) < 25:
            return {"available": False, "ticker": ticker.upper(), "reason": "insufficient price history"}

        dates = [r[0] for r in rows[1:]]
        s_close = np.array([r[1] for r in rows], dtype=np.float64)
        m_close = np.array([r[2] for r in rows], dtype=np.float64)
        s_ret = np.diff(np.log(s_close))
        m_ret = np.diff(np.log(m_close))

        latest = MarketEventStudy.compute_event_impact(
            ticker=ticker,
            benchmark=benchmark,
            dates=dates,
            stock_returns=s_ret,
            market_returns=m_ret,
            event_date=dates[-1],
            est_window=min(60, len(dates) - 5),
            pre_days=0,
            post_days=0,
        )

        shocks = []
        est_w = min(45, len(dates) - 5)
        for i in range(est_w + 2, len(dates)):
            r = MarketEventStudy.compute_event_impact(
                ticker, benchmark, dates, s_ret, m_ret, dates[i], est_window=est_w, pre_days=0, post_days=1
            )
            shocks.append(r)
        shocks.sort(key=lambda x: abs(x.t_stat), reverse=True)

        return {
            "available": True,
            "ticker": ticker.upper(),
            "benchmark": benchmark.upper(),
            "latest_date": str(dates[-1]),
            "latest_close": round(float(s_close[-1]), 2),
            "beta": round(latest.beta, 2),
            "ewma_ann_vol_pct": round(latest.ewma_ann_vol * 100.0, 1),
            "top_shocks": [
                {
                    "event_date": str(s.event_date),
                    "ar_day0_pct": round(s.ar_day0 * 100.0, 2),
                    "car_pct": round(s.car * 100.0, 2),
                    "t_stat": round(s.t_stat, 2),
                    "p_value": round(s.p_value, 4),
                    "significant_5pct": s.significant_5pct,
                }
                for s in shocks[:3]
            ],
        }

    def _router_node(self, state: AgentState) -> AgentState:
        query = state["query"]
        ticker = state.get("ticker") or extract_ticker(query, fallback="")
        return {"ticker": ticker}

    def _retrieve_node(self, state: AgentState) -> AgentState:
        query = state["query"]
        top_k = state.get("top_k", 5)
        w_bm25 = state.get("bm25_weight", 0.35)
        w_vec = state.get("vector_weight", 1.0)
        ef = state.get("ef_search", 64)

        q_vec = self.embedder.embed_one(query)
        t0 = time.perf_counter()
        hits = self.hybrid_idx.search(
            query,
            q_vec,
            top_k=top_k,
            candidate_k=50,
            ef_search=ef,
            bm25_weight=w_bm25,
            vector_weight=w_vec,
        )
        search_ms = (time.perf_counter() - t0) * 1000.0

        meta = self.store.get_news_by_ids([h.doc_id for h in hits])
        docs = []
        for h in hits:
            info = meta.get(h.doc_id, {})
            docs.append(
                {
                    "doc_id": h.doc_id,
                    "ticker": info.get("ticker", "N/A"),
                    "title": info.get("title", ""),
                    "summary": info.get("summary", ""),
                    "source": info.get("source", ""),
                    "published_at": str(info.get("published_at", "")),
                    "rrf_score": round(h.rrf_score, 5),
                    "bm25_rank": h.bm25_rank,
                    "bm25_score": round(h.bm25_score, 3),
                    "vector_rank": h.vector_rank,
                    "vector_score": round(h.vector_score, 4),
                }
            )

        ticker = state.get("ticker") or (docs[0]["ticker"] if docs else "NVDA")
        return {"retrieved_docs": docs, "search_ms": round(search_ms, 3), "ticker": ticker}

    def _quant_node(self, state: AgentState) -> AgentState:
        ticker = state.get("ticker", "NVDA")
        if ticker == "SPY":
            return {"quant_summary": {"available": False, "ticker": "SPY", "reason": "benchmark ticker"}}
        return {"quant_summary": self._query_quant_from_conn(ticker)}

    def _call_llm(self, prompt: str) -> tuple[str | None, str]:
        # Option 1: Gemini API
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            try:
                from google import genai

                client = genai.Client(api_key=api_key)
                model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
                resp = client.models.generate_content(model=model_name, contents=prompt)
                if resp.text:
                    return resp.text.strip(), f"gemini:{model_name}"
            except Exception as exc:
                print(f"[agent][warn] Gemini call failed, falling back: {exc}")

        # Option 2: Local OpenAI-compatible server (e.g. mini-llm-engine v2 / Ollama)
        local_url = os.getenv("LOCAL_LLM_URL")
        if local_url:
            try:
                payload = json.dumps(
                    {
                        "model": os.getenv("LOCAL_LLM_MODEL", "qwen2.5-0.5b"),
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    local_url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text = data["choices"][0]["message"]["content"].strip()
                    if text:
                        return text, f"local:{local_url}"
            except Exception as exc:
                print(f"[agent][warn] Local LLM call failed, falling back: {exc}")

        return None, "extractive-grounded"

    def _synthesize_node(self, state: AgentState) -> AgentState:
        docs = state.get("retrieved_docs", [])
        quant = state.get("quant_summary", {})
        query = state["query"]

        evidence_lines = [
            f"[DOC:{d['doc_id']}] ({d['ticker']} | {d['source']}) {d['title']}. {d['summary']}"
            for d in docs
        ]
        quant_block = json.dumps(quant, indent=2)

        prompt = (
            "You are FinPulse, a strict quantitative research analyst.\n"
            "Answer the user query using ONLY the retrieved news evidence and quant statistics below.\n"
            "RULES:\n"
            "1. Every factual bullet referencing a news item MUST end with its exact [DOC:<id>] tag.\n"
            "2. Every bullet referencing market beta, volatility, or abnormal returns MUST end with [QUANT].\n"
            "3. Never invent doc IDs or numbers not present in the context.\n\n"
            f"USER QUERY: {query}\n\n"
            "NEWS EVIDENCE:\n" + "\n".join(evidence_lines) + "\n\n"
            f"QUANT CONTEXT:\n{quant_block}\n\n"
            "Write a concise 4-6 bullet grounded brief:"
        )

        llm_text, backend = self._call_llm(prompt)
        if llm_text:
            return {"draft_answer": llm_text, "llm_backend": backend}

        # Deterministic offline grounded synthesis (100% reproducible, zero hallucination)
        lines = [f"### Grounded Financial Brief: {state.get('ticker', 'MARKET')}"]
        for d in docs[:4]:
            raw = (d["summary"] or d["title"]).strip(); snippet = (raw[:160].rsplit(" ", 1)[0] + "...") if len(raw) > 160 else raw
            lines.append(
                f"- **{d['title']}** ({d['source']}): {snippet} [DOC:{d['doc_id']}]"
            )
        if quant.get("available"):
            top_s = quant["top_shocks"][0] if quant.get("top_shocks") else None
            shock_str = (
                f"Largest recent abnormal return shock was {top_s['ar_day0_pct']:+.2f}% "
                f"on {top_s['event_date']} (t={top_s['t_stat']:+.2f}, p={top_s['p_value']:.4f})."
                if top_s
                else ""
            )
            lines.append(
                f"- **Quant Risk Profile ({quant['ticker']} vs {quant['benchmark']}):** "
                f"Latest close ${quant['latest_close']}, OLS Beta = {quant['beta']}, "
                f"EWMA Annualized Volatility = {quant['ewma_ann_vol_pct']}%. {shock_str} [QUANT]"
            )
        return {"draft_answer": "\n".join(lines), "llm_backend": backend}

    def _verify_node(self, state: AgentState) -> AgentState:
        valid_ids = {d["doc_id"] for d in state.get("retrieved_docs", [])}
        report = verify_citations(state.get("draft_answer", ""), valid_ids)
        return {"faithfulness": report}

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("router", self._router_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("quant", self._quant_node)
        builder.add_node("synthesize", self._synthesize_node)
        builder.add_node("verify", self._verify_node)

        builder.set_entry_point("router")
        builder.add_edge("router", "retrieve")
        builder.add_edge("retrieve", "quant")
        builder.add_edge("quant", "synthesize")
        builder.add_edge("synthesize", "verify")
        builder.add_edge("verify", END)
        return builder.compile()

    def ask(
        self,
        query: str,
        ticker: str = "",
        top_k: int = 5,
        bm25_weight: float = 0.35,
        vector_weight: float = 1.0,
        ef_search: int = 64,
    ) -> AgentState:
        return self.graph.invoke(
            {
                "query": query,
                "ticker": ticker,
                "top_k": top_k,
                "bm25_weight": bm25_weight,
                "vector_weight": vector_weight,
                "ef_search": ef_search,
            }
        )

    def close(self) -> None:
        self.store.close()


if __name__ == "__main__":
    agent = FinPulseAgent()
    res = agent.ask("NVDA AI chip earnings and export risk outlook")
    print(f"\n[Backend: {res['llm_backend']} | C++20 Search: {res['search_ms']} ms]")
    print(res["draft_answer"])
    print("\n[Faithfulness Verifier]", res["faithfulness"])
    agent.close()


