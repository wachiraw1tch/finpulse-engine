from datetime import date, timedelta
import numpy as np
import pytest
from quant_ds.event_study import MarketEventStudy
from quant_ds.rag_eval import mrr_score, ndcg_at_k, recall_at_k


def test_event_study_detects_known_abnormal_shock():
    rng = np.random.default_rng(123)
    n = 90
    start = date(2026, 6, 1)
    dates = [start + timedelta(days=i) for i in range(n)]

    # True market model: alpha = 0.0005, beta = 1.5, daily noise = 0.5%
    m_ret = rng.normal(0.0004, 0.01, size=n)
    noise = rng.normal(0.0, 0.005, size=n)
    s_ret = 0.0005 + 1.5 * m_ret + noise

    # Inject a +6.0% firm-specific earnings shock on day 75
    shock_idx = 75
    s_ret[shock_idx] += 0.06

    res = MarketEventStudy.compute_event_impact(
        ticker="NVDA",
        benchmark="SPY",
        dates=dates,
        stock_returns=s_ret,
        market_returns=m_ret,
        event_date=dates[shock_idx],
        est_window=60,
        pre_days=0,
        post_days=1,
    )

    assert res.beta == pytest.approx(1.5, abs=0.25)
    assert res.ar_day0 == pytest.approx(0.06, abs=0.015)
    assert res.t_stat > 5.0
    assert res.p_value < 0.001
    assert res.significant_5pct is True
    assert res.ewma_ann_vol > res.pre_ann_vol


def test_ir_metrics_exact():
    ranked = [10, 20, 30, 40, 50]
    rel = {20, 40}
    assert recall_at_k(ranked, rel, k=5) == pytest.approx(1.0)
    assert recall_at_k(ranked, rel, k=3) == pytest.approx(0.5)
    assert mrr_score(ranked, rel) == pytest.approx(0.5)
    expected_ndcg = (1.0 / np.log2(3) + 1.0 / np.log2(5)) / (1.0 / np.log2(2) + 1.0 / np.log2(3))
    assert ndcg_at_k(ranked, rel, k=5) == pytest.approx(expected_ndcg, rel=1e-9)
