from datetime import datetime, timedelta, timezone
import numpy as np
from agent.graph import FinPulseAgent, verify_citations
from pipeline.schemas import NewsEvent, PriceBarEvent
from pipeline.storage import FinPulseStore


def test_citation_verifier_flags_hallucinated_doc_id():
    good = "- NVDA beat revenue guidance [DOC:101]\n- Beta is 1.8 [QUANT]"
    res_good = verify_citations(good, {101, 102})
    assert res_good["passed"] is True
    assert res_good["invalid_citations"] == []

    bad = "- Fake news claim [DOC:999]\n- Real claim [DOC:101]"
    res_bad = verify_citations(bad, {101})
    assert res_bad["passed"] is False
    assert res_bad["invalid_citations"] == [999]
    assert res_bad["faithfulness_score"] == 0.0


def test_langgraph_agent_end_to_end(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_LLM_URL", raising=False)

    db_file = str(tmp_path / "agent_test.duckdb")
    store = FinPulseStore(db_path=db_file)

    rng = np.random.default_rng(7)
    base_vec = rng.standard_normal(384).astype(np.float32)
    base_vec /= np.linalg.norm(base_vec)

    store.upsert_news(
        NewsEvent(
            doc_id=501,
            ticker="NVDA",
            title="NVDA beats Q4 AI datacenter earnings expectations",
            summary="Blackwell demand drives record revenue growth.",
            source="Reuters",
            published_at=datetime(2026, 12, 20, tzinfo=timezone.utc),
        ),
        base_vec,
    )

    # Seed 60 aligned price bars for NVDA and SPY
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    bars = []
    nvda_p, spy_p = 120.0, 550.0
    for i in range(60):
        dt = start + timedelta(days=i)
        spy_r = float(rng.normal(0.0005, 0.01))
        nvda_r = 1.6 * spy_r + float(rng.normal(0.0, 0.012))
        spy_p *= np.exp(spy_r)
        nvda_p *= np.exp(nvda_r)
        bars.append(PriceBarEvent(ticker="SPY", ts=dt, open=spy_p, high=spy_p, low=spy_p, close=spy_p, volume=1e7))
        bars.append(PriceBarEvent(ticker="NVDA", ts=dt, open=nvda_p, high=nvda_p, low=nvda_p, close=nvda_p, volume=2e7))
    store.upsert_prices(bars)
    store.close()

    agent = FinPulseAgent(db_path=db_file)
    result = agent.ask("NVDA Q4 AI datacenter earnings")
    agent.close()

    assert result["ticker"] == "NVDA"
    assert len(result["retrieved_docs"]) == 1
    assert result["quant_summary"]["available"] is True
    assert result["faithfulness"]["passed"] is True
    assert "[DOC:501]" in result["draft_answer"]
    assert "[QUANT]" in result["draft_answer"]
