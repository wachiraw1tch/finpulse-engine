import time
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from agent.graph import FinPulseAgent
from quant_ds.event_study import MarketEventStudy

st.set_page_config(page_title="FinPulse Engine", layout="wide")
st.title("FinPulse Engine: C++20 Hybrid Search + Quant Event Study + Grounded Agent")


@st.cache_resource
def load_agent() -> FinPulseAgent:
    return FinPulseAgent(db_path="data/finpulse.duckdb")


agent = load_agent()

with st.sidebar:
    st.header("C++20 Engine Controls")
    st.metric("Indexed News Docs", agent.hybrid_idx.size())
    st.metric("BM25 Vocabulary", agent.hybrid_idx.vocab_size())
    st.metric("HNSW Max Layer", agent.hybrid_idx.max_level())
    st.divider()
    bm25_w = st.slider("BM25 Weight", 0.0, 2.0, 0.35, 0.05)
    vec_w = st.slider("HNSW Vector Weight", 0.0, 2.0, 1.0, 0.05)
    ef_search = st.select_slider("HNSW ef_search", options=[16, 32, 64, 128], value=64)
    top_k = st.slider("Top-K Evidence", 3, 10, 5)

tab_agent, tab_quant, tab_ablation = st.tabs(
    ["Grounded Multi-Agent", "Quant Event Study & Volatility", "Live Engine Diagnostics"]
)

with tab_agent:
    query = st.text_input(
        "Ask a financial research question:",
        value="NVDA AI chip demand, export curbs, and recent volatility",
    )
    if st.button("Run FinPulse Agent", type="primary"):
        res = agent.ask(
            query=query,
            top_k=top_k,
            bm25_weight=bm25_w,
            vector_weight=vec_w,
            ef_search=ef_search,
        )
        faith = res["faithfulness"]
        quant = res["quant_summary"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("C++20 Hybrid Latency", f"{res['search_ms']:.3f} ms")
        c2.metric("Faithfulness Score", f"{faith['faithfulness_score']:.2f}")
        c3.metric("Citation Coverage", f"{faith['citation_coverage'] * 100:.0f}%")
        c4.metric(
            f"{res['ticker']} Beta / EWMA Vol",
            f"{quant['beta']} / {quant['ewma_ann_vol_pct']}%" if quant.get("available") else "N/A",
        )

        st.caption(f"Synthesizer Backend: `{res['llm_backend']}` | Guardrail Passed: `{faith['passed']}`")
        st.markdown(res["draft_answer"])

        with st.expander("Retrieved Evidence & C++20 RRF Breakdown", expanded=True):
            for d in res["retrieved_docs"]:
                st.markdown(
                    f"**[DOC:{d['doc_id']}] [{d['ticker']}] {d['title']}**  \n"
                    f"`RRF={d['rrf_score']}` | `BM25 rank={d['bm25_rank']} ({d['bm25_score']})` | "
                    f"`HNSW rank={d['vector_rank']} ({d['vector_score']})` | Source: *{d['source']}*"
                )

with tab_quant:
    tickers = [
        r[0]
        for r in agent.store.conn.execute(
            "SELECT DISTINCT ticker FROM market_prices WHERE ticker != 'SPY' ORDER BY ticker"
        ).fetchall()
    ]
    selected_ticker = st.selectbox("Select Ticker (vs SPY Market Model)", tickers or ["NVDA"])
    quant_info = agent._query_quant_from_conn(selected_ticker)

    if quant_info.get("available"):
        m1, m2, m3 = st.columns(3)
        m1.metric("Latest Close", f"${quant_info['latest_close']}")
        m2.metric("OLS Beta (vs SPY)", f"{quant_info['beta']}")
        m3.metric("EWMA Annualized Vol", f"{quant_info['ewma_ann_vol_pct']}%")

        rows = agent.store.conn.execute(
            "SELECT CAST(ts AS DATE) AS dt, close FROM market_prices WHERE ticker = ? ORDER BY dt ASC",
            [selected_ticker],
        ).fetchall()
        dates = [r[0] for r in rows]
        closes = [r[1] for r in rows]

        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(dates, closes, linewidth=1.8)
        ax.set_title(f"{selected_ticker} Daily Close (6M Window)")
        ax.set_ylabel("Price (USD)")
        ax.grid(alpha=0.3)
        st.pyplot(fig)

        st.subheader("Top Statistically Significant Abnormal Return Shocks")
        st.dataframe(quant_info["top_shocks"], width="stretch")
    else:
        st.warning("Insufficient price data in DuckDB for this ticker.")

with tab_ablation:
    diag_query = st.text_input("Compare Retrieval Modes on Live Index:", value="NVDA AI export curbs")
    if diag_query:
        qv = agent.embedder.embed_one(diag_query)
        cols = st.columns(3)
        modes = [
            ("BM25 Only", 1.0, 0.0),
            ("HNSW Vector Only", 0.0, 1.0),
            (f"Hybrid RRF ({bm25_w}:{vec_w})", bm25_w, vec_w),
        ]
        for col, (label, wb, wv) in zip(cols, modes):
            t0 = time.perf_counter()
            hits = agent.hybrid_idx.search(
                diag_query, qv, top_k=5, candidate_k=50, ef_search=ef_search, bm25_weight=wb, vector_weight=wv
            )
            ms = (time.perf_counter() - t0) * 1000.0
            meta = agent.store.get_news_by_ids([h.doc_id for h in hits])
            with col:
                st.subheader(label)
                st.caption(f"C++20 Latency: `{ms:.3f} ms`")
                for rank, h in enumerate(hits, start=1):
                    info = meta.get(h.doc_id, {})
                    st.markdown(f"{rank}. **[{info.get('ticker', '?')}]** {info.get('title', '')}")


