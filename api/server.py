from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent.graph import FinPulseAgent
from quant_ds.event_study import MarketEventStudy

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=50, ge=5, le=200)
    ef_search: int = Field(default=64, ge=8, le=512)
    bm25_weight: float = Field(default=0.35, ge=0.0, le=5.0)
    vector_weight: float = Field(default=1.0, ge=0.0, le=5.0)


class AgentRequest(BaseModel):
    query: str = Field(..., min_length=1)
    ticker: str = ""
    top_k: int = Field(default=5, ge=1, le=15)
    ef_search: int = Field(default=64, ge=8, le=512)
    bm25_weight: float = Field(default=0.35, ge=0.0, le=5.0)
    vector_weight: float = Field(default=1.0, ge=0.0, le=5.0)


def _ewma_series(dates: list[str], closes: np.ndarray, lam: float = 0.94) -> list[dict[str, Any]]:
    if len(closes) < 3:
        return []
    rets = np.diff(np.log(closes))
    init_n = min(20, len(rets))
    var = float(np.var(rets[:init_n], ddof=1)) if init_n > 1 else float(rets[0] ** 2)
    out = []
    for dt, r in zip(dates[1:], rets):
        var = lam * var + (1.0 - lam) * float(r * r)
        out.append({"time": dt, "value": round(float(np.sqrt(max(var, 0.0) * 252.0) * 100.0), 2)})
    return out


def _build_quant_bundle(conn, ticker: str, benchmark: str = "SPY", max_shocks: int = 5) -> dict[str, Any]:
    tk = ticker.upper().strip()
    bm = benchmark.upper().strip()

    rows = conn.execute(
        """
        SELECT CAST(ts AS DATE) AS dt, open, high, low, close, volume
        FROM market_prices
        WHERE ticker = ?
        QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST(ts AS DATE) ORDER BY ts DESC) = 1
        ORDER BY dt ASC
        """,
        [tk],
    ).fetchall()

    if not rows:
        return {"found": False}

    dates_str = [str(r[0]) for r in rows]
    closes = np.array([float(r[4]) for r in rows], dtype=np.float64)
    latest_close = float(closes[-1])
    change_1d_pct = (
        round(float(((closes[-1] / closes[-2]) - 1.0) * 100.0), 2)
        if len(closes) >= 2 and closes[-2] > 0
        else 0.0
    )

    candles = [
        {
            "time": str(r[0]),
            "open": round(float(r[1]), 4),
            "high": round(float(r[2]), 4),
            "low": round(float(r[3]), 4),
            "close": round(float(r[4]), 4),
            "volume": float(r[5]),
        }
        for r in rows
    ]
    ewma_pts = _ewma_series(dates_str, closes)

    aligned = conn.execute(
        """
        WITH s AS (
            SELECT CAST(ts AS DATE) AS dt, close
            FROM market_prices
            WHERE ticker = ?
            QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST(ts AS DATE) ORDER BY ts DESC) = 1
        ),
        m AS (
            SELECT CAST(ts AS DATE) AS dt, close
            FROM market_prices
            WHERE ticker = ?
            QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST(ts AS DATE) ORDER BY ts DESC) = 1
        )
        SELECT s.dt, s.close, m.close
        FROM s
        INNER JOIN m ON s.dt = m.dt
        ORDER BY s.dt ASC
        """,
        [tk, bm],
    ).fetchall()

    relative_perf = []
    if len(aligned) >= 2:
        s0 = float(aligned[0][1])
        m0 = float(aligned[0][2])
        if s0 > 0 and m0 > 0:
            relative_perf = [
                {
                    "time": str(r[0]),
                    "stock_pct": round(((float(r[1]) / s0) - 1.0) * 100.0, 2),
                    "spy_pct": round(((float(r[2]) / m0) - 1.0) * 100.0, 2),
                }
                for r in aligned
            ]

    quant_summary: dict[str, Any] = {
        "available": False,
        "ticker": tk,
        "benchmark": bm,
        "latest_close": round(latest_close, 2),
        "change_1d_pct": change_1d_pct,
    }

    if tk != bm and len(aligned) >= 25:
        al_dates = [r[0] for r in aligned[1:]]
        s_arr = np.array([float(r[1]) for r in aligned], dtype=np.float64)
        m_arr = np.array([float(r[2]) for r in aligned], dtype=np.float64)
        s_ret = np.diff(np.log(s_arr))
        m_ret = np.diff(np.log(m_arr))

        latest = MarketEventStudy.compute_event_impact(
            ticker=tk,
            benchmark=bm,
            dates=al_dates,
            stock_returns=s_ret,
            market_returns=m_ret,
            event_date=al_dates[-1],
            est_window=min(60, len(al_dates) - 5),
            pre_days=0,
            post_days=0,
        )

        shocks = []
        est_w = min(45, len(al_dates) - 5)
        for i in range(est_w + 2, len(al_dates)):
            r = MarketEventStudy.compute_event_impact(
                tk, bm, al_dates, s_ret, m_ret, al_dates[i], est_window=est_w, pre_days=0, post_days=1
            )
            shocks.append(r)
        shocks.sort(key=lambda x: abs(x.t_stat), reverse=True)

        quant_summary = {
            "available": True,
            "ticker": tk,
            "benchmark": bm,
            "latest_date": str(al_dates[-1]),
            "latest_close": round(latest_close, 2),
            "change_1d_pct": change_1d_pct,
            "beta": round(latest.beta, 2),
            "r_squared": round(latest.r_squared, 3),
            "alpha_ann_pct": round(latest.alpha * 252.0 * 100.0, 1),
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
                for s in shocks[:max_shocks]
            ],
        }

    return {
        "found": True,
        "ticker": tk,
        "quant_summary": quant_summary,
        "candles": candles,
        "relative_perf": relative_perf,
        "ewma_series": ewma_pts,
        "sparkline": [round(float(x), 2) for x in closes[-30:]],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = os.getenv("FINPULSE_DB_PATH", "data/finpulse.duckdb")
    agent = FinPulseAgent(db_path=db_path)
    app.state.agent = agent
    app.state.lock = threading.Lock()
    try:
        yield
    finally:
        agent.close()


app = FastAPI(
    title="FinPulse Engine API",
    description="C++20 Hybrid Search (BM25 + HNSW + RRF) + Quant Event Study + Grounded LangGraph Agent",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def serve_terminal():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    agent: FinPulseAgent = app.state.agent
    with app.state.lock:
        tickers = [
            r[0]
            for r in agent.store.conn.execute(
                "SELECT DISTINCT ticker FROM market_prices WHERE ticker != 'SPY' ORDER BY ticker"
            ).fetchall()
        ]
    return {
        "status": "online",
        "indexed_docs": agent.hybrid_idx.size(),
        "vocab_size": agent.hybrid_idx.vocab_size(),
        "max_level": agent.hybrid_idx.max_level(),
        "dim": agent.hybrid_idx.dim(),
        "tickers": tickers,
    }


@app.get("/api/watchlist")
def get_watchlist() -> dict[str, Any]:
    agent: FinPulseAgent = app.state.agent
    with app.state.lock:
        tickers = [
            r[0]
            for r in agent.store.conn.execute(
                "SELECT DISTINCT ticker FROM market_prices WHERE ticker != 'SPY' ORDER BY ticker"
            ).fetchall()
        ]
        news_counts = dict(
            agent.store.conn.execute(
                "SELECT ticker, COUNT(*) FROM news_articles GROUP BY ticker"
            ).fetchall()
        )
        items = []
        for tk in tickers:
            bundle = _build_quant_bundle(agent.store.conn, tk, max_shocks=1)
            if not bundle["found"]:
                continue
            q = bundle["quant_summary"]
            top_shock = q["top_shocks"][0] if q.get("top_shocks") else None
            items.append(
                {
                    "ticker": tk,
                    "latest_close": q.get("latest_close", 0.0),
                    "change_1d_pct": q.get("change_1d_pct", 0.0),
                    "beta": q.get("beta"),
                    "r_squared": q.get("r_squared"),
                    "ewma_ann_vol_pct": q.get("ewma_ann_vol_pct"),
                    "max_shock_t": top_shock["t_stat"] if top_shock else None,
                    "max_shock_ar_pct": top_shock["ar_day0_pct"] if top_shock else None,
                    "max_shock_date": top_shock["event_date"] if top_shock else None,
                    "news_count": int(news_counts.get(tk, 0)),
                    "sparkline": bundle["sparkline"],
                }
            )
    return {"items": items}


@app.post("/api/search")
def hybrid_search(req: SearchRequest) -> dict[str, Any]:
    agent: FinPulseAgent = app.state.agent

    t_emb = time.perf_counter()
    q_vec = agent.embedder.embed_one(req.query)
    embed_ms = (time.perf_counter() - t_emb) * 1000.0

    t_s = time.perf_counter()
    hits = agent.hybrid_idx.search(
        req.query,
        q_vec,
        top_k=req.top_k,
        candidate_k=req.candidate_k,
        ef_search=req.ef_search,
        bm25_weight=req.bm25_weight,
        vector_weight=req.vector_weight,
    )
    search_ms = (time.perf_counter() - t_s) * 1000.0

    with app.state.lock:
        meta = agent.store.get_news_by_ids([h.doc_id for h in hits])

    results = []
    for h in hits:
        info = meta.get(h.doc_id, {})
        results.append(
            {
                "doc_id": h.doc_id,
                "ticker": info.get("ticker", "N/A"),
                "title": info.get("title", ""),
                "summary": info.get("summary", ""),
                "source": info.get("source", ""),
                "url": info.get("url", ""),
                "published_at": str(info.get("published_at", "")),
                "rrf_score": round(h.rrf_score, 5),
                "bm25_rank": h.bm25_rank,
                "bm25_score": round(h.bm25_score, 3),
                "vector_rank": h.vector_rank,
                "vector_score": round(h.vector_score, 4),
            }
        )

    return {
        "query": req.query,
        "embed_ms": round(embed_ms, 3),
        "search_ms": round(search_ms, 3),
        "results": results,
    }


@app.post("/api/agent")
def run_agent(req: AgentRequest) -> dict[str, Any]:
    agent: FinPulseAgent = app.state.agent
    t0 = time.perf_counter()
    with app.state.lock:
        res = agent.ask(
            query=req.query,
            ticker=req.ticker,
            top_k=req.top_k,
            bm25_weight=req.bm25_weight,
            vector_weight=req.vector_weight,
            ef_search=req.ef_search,
        )
        docs = res["retrieved_docs"]
        meta = agent.store.get_news_by_ids([d["doc_id"] for d in docs])
        for d in docs:
            d["url"] = meta.get(d["doc_id"], {}).get("url", "")
    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "query": res["query"],
        "ticker": res["ticker"],
        "search_ms": res["search_ms"],
        "total_ms": round(total_ms, 2),
        "llm_backend": res["llm_backend"],
        "draft_answer": res["draft_answer"],
        "faithfulness": res["faithfulness"],
        "quant_summary": res["quant_summary"],
        "retrieved_docs": docs,
    }


@app.get("/api/quant/{ticker}")
def get_quant(ticker: str) -> dict[str, Any]:
    tk = ticker.upper().strip()
    agent: FinPulseAgent = app.state.agent
    with app.state.lock:
        bundle = _build_quant_bundle(agent.store.conn, tk, max_shocks=5)

    if not bundle["found"]:
        raise HTTPException(status_code=404, detail=f"No price data found for ticker {tk}")

    return {
        "ticker": bundle["ticker"],
        "quant_summary": bundle["quant_summary"],
        "candles": bundle["candles"],
        "relative_perf": bundle["relative_perf"],
        "ewma_series": bundle["ewma_series"],
    }
