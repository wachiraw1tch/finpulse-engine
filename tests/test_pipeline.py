from datetime import datetime, timezone
import numpy as np
from pipeline.schemas import NewsEvent, PriceBarEvent
from pipeline.storage import FinPulseStore


def test_duckdb_store_and_cpp_hydration(tmp_path):
    db_file = str(tmp_path / "test_finpulse.duckdb")
    store = FinPulseStore(db_path=db_file)

    ev1 = NewsEvent(
        doc_id=1001,
        ticker="NVDA",
        title="NVDA beats Q4 datacenter revenue guidance",
        summary="Strong Blackwell GPU demand pushes margins higher.",
        source="Reuters",
        published_at=datetime(2026, 12, 20, 14, 0, tzinfo=timezone.utc),
    )
    ev2 = NewsEvent(
        doc_id=1002,
        ticker="AAPL",
        title="Apple expands services revenue in holiday quarter",
        summary="Installed base hits all-time high.",
        source="Bloomberg",
        published_at=datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc),
    )

    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    assert store.upsert_news(ev1, v1) is True
    assert store.upsert_news(ev1, v1) is False  # idempotent duplicate check
    assert store.upsert_news(ev2, v2) is True

    n_bars = store.upsert_prices(
        [
            PriceBarEvent(
                ticker="NVDA",
                ts=datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc),
                open=130.0,
                high=135.0,
                low=129.0,
                close=134.5,
                volume=50_000_000.0,
            )
        ]
    )
    assert n_bars == 1

    # Re-open from disk and hydrate directly into C++20 HybridIndex
    store.close()
    reopened = FinPulseStore(db_path=db_file)
    idx = reopened.hydrate_hybrid_index(dim=4)
    assert idx.size() == 2

    hits = idx.search("NVDA GPU guidance", np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert hits[0].doc_id == 1001
    reopened.close()
