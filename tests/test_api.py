from datetime import datetime, timedelta, timezone
import numpy as np
from fastapi.testclient import TestClient

from api.server import app
from pipeline.schemas import NewsEvent, PriceBarEvent
from pipeline.storage import FinPulseStore


def test_fastapi_endpoints_end_to_end(tmp_path, monkeypatch):
    db_file = str(tmp_path / "api_test.duckdb")
    monkeypatch.setenv("FINPULSE_DB_PATH", db_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_LLM_URL", raising=False)

    store = FinPulseStore(db_path=db_file)
    rng = np.random.default_rng(11)
    vec = rng.standard_normal(384).astype(np.float32)
    vec /= np.linalg.norm(vec)

    store.upsert_news(
        NewsEvent(
            doc_id=701,
            ticker="NVDA",
            title="NVDA posts record AI datacenter revenue",
            summary="Blackwell shipments accelerate margin expansion.",
            source="Reuters",
            published_at=datetime(2026, 12, 20, tzinfo=timezone.utc),
        ),
        vec,
    )

    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    bars = []
    nvda_p, spy_p = 125.0, 560.0
    for i in range(60):
        dt = start + timedelta(days=i)
        spy_r = float(rng.normal(0.0004, 0.01))
        nvda_r = 1.5 * spy_r + float(rng.normal(0.0, 0.01))
        spy_p *= np.exp(spy_r)
        nvda_p *= np.exp(nvda_r)
        bars.append(PriceBarEvent(ticker="SPY", ts=dt, open=spy_p, high=spy_p * 1.01, low=spy_p * 0.99, close=spy_p, volume=1e7))
        bars.append(PriceBarEvent(ticker="NVDA", ts=dt, open=nvda_p, high=nvda_p * 1.01, low=nvda_p * 0.99, close=nvda_p, volume=2e7))
    store.upsert_prices(bars)
    store.close()

    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "FinPulse" in r_home.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        assert r_status.json()["indexed_docs"] == 1

        r_search = client.post("/api/search", json={"query": "NVDA AI datacenter", "top_k": 3})
        assert r_search.status_code == 200
        assert r_search.json()["results"][0]["doc_id"] == 701

        r_agent = client.post("/api/agent", json={"query": "NVDA AI datacenter revenue"})
        assert r_agent.status_code == 200
        data = r_agent.json()
        assert data["faithfulness"]["passed"] is True
        assert "[DOC:701]" in data["draft_answer"]

        r_quant = client.get("/api/quant/NVDA")
        assert r_quant.status_code == 200
        qdata = r_quant.json()
        assert len(qdata["candles"]) == 60
        assert qdata["quant_summary"]["available"] is True
