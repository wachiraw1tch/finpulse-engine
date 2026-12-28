import argparse
from dataclasses import dataclass
from datetime import date
import duckdb
import numpy as np
from scipy import stats


@dataclass
class EventImpactResult:
    ticker: str
    benchmark: str
    event_date: date
    alpha: float
    beta: float
    r_squared: float
    ar_day0: float
    car: float
    t_stat: float
    p_value: float
    window_days: int
    pre_ann_vol: float
    ewma_ann_vol: float
    vol_ratio: float
    significant_5pct: bool


class MarketEventStudy:
    def __init__(self, db_path: str = "data/finpulse.duckdb"):
        self.db_path = db_path

    def _load_aligned_returns(
        self, ticker: str, benchmark: str = "SPY"
    ) -> tuple[list[date], np.ndarray, np.ndarray]:
        conn = duckdb.connect(self.db_path, read_only=True)
        try:
            rows = conn.execute(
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
                SELECT s.dt, s.close AS s_close, m.close AS m_close
                FROM s
                INNER JOIN m ON s.dt = m.dt
                ORDER BY s.dt ASC
                """,
                [ticker.upper(), benchmark.upper()],
            ).fetchall()
        finally:
            conn.close()

        if len(rows) < 25:
            raise ValueError(
                f"Insufficient overlapping price bars for {ticker} vs {benchmark} (found {len(rows)})"
            )

        dates = [r[0] for r in rows[1:]]
        s_close = np.array([r[1] for r in rows], dtype=np.float64)
        m_close = np.array([r[2] for r in rows], dtype=np.float64)
        s_ret = np.diff(np.log(s_close))
        m_ret = np.diff(np.log(m_close))
        return dates, s_ret, m_ret

    @staticmethod
    def ewma_volatility(returns: np.ndarray, lam: float = 0.94) -> float:
        """RiskMetrics annualized EWMA volatility forecast."""
        if len(returns) < 2:
            return 0.0
        var = float(np.var(returns[: min(20, len(returns))], ddof=1))
        for r in returns:
            var = lam * var + (1.0 - lam) * float(r * r)
        return float(np.sqrt(max(var, 0.0) * 252.0))

    @staticmethod
    def compute_event_impact(
        ticker: str,
        benchmark: str,
        dates: list[date],
        stock_returns: np.ndarray,
        market_returns: np.ndarray,
        event_date: date,
        est_window: int = 60,
        pre_days: int = 1,
        post_days: int = 3,
    ) -> EventImpactResult:
        # Align event_date to first trading day >= event_date, else latest trading day
        idx = next((i for i, d in enumerate(dates) if d >= event_date), len(dates) - 1)
        win_start = max(0, idx - pre_days)
        win_end = min(len(dates) - 1, idx + post_days)

        # Non-overlapping estimation window strictly before win_start
        est_end = win_start
        est_start = max(0, est_end - est_window)
        if est_end - est_start < 15:
            raise ValueError(
                f"Estimation window too short ({est_end - est_start} bars) for event {event_date}"
            )

        x = market_returns[est_start:est_end]
        y = stock_returns[est_start:est_end]

        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        var_x = float(np.sum((x - x_mean) ** 2))
        if var_x <= 1e-12:
            beta = 0.0
            alpha = y_mean
        else:
            beta = float(np.sum((x - x_mean) * (y - y_mean)) / var_x)
            alpha = y_mean - beta * x_mean

        y_hat = alpha + beta * x
        residuals = y - y_hat
        dof = len(y) - 2
        sigma = float(np.sqrt(np.sum(residuals ** 2) / dof))
        ss_tot = float(np.sum((y - y_mean) ** 2))
        r_squared = 1.0 - (float(np.sum(residuals ** 2)) / ss_tot) if ss_tot > 1e-12 else 0.0

        # Abnormal returns over event window
        ev_x = market_returns[win_start : win_end + 1]
        ev_y = stock_returns[win_start : win_end + 1]
        ar = ev_y - (alpha + beta * ev_x)
        ar_day0 = float(ar[idx - win_start])
        car = float(np.sum(ar))
        win_len = len(ar)

        se_car = sigma * np.sqrt(win_len)
        t_stat = float(car / se_car) if se_car > 1e-12 else 0.0
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df=dof))

        pre_ann_vol = float(np.std(y, ddof=1) * np.sqrt(252.0))
        ewma_vol = MarketEventStudy.ewma_volatility(stock_returns[: win_end + 1])
        vol_ratio = (ewma_vol / pre_ann_vol) if pre_ann_vol > 1e-12 else 1.0

        return EventImpactResult(
            ticker=ticker.upper(),
            benchmark=benchmark.upper(),
            event_date=dates[idx],
            alpha=alpha,
            beta=beta,
            r_squared=r_squared,
            ar_day0=ar_day0,
            car=car,
            t_stat=t_stat,
            p_value=p_value,
            window_days=win_len,
            pre_ann_vol=pre_ann_vol,
            ewma_ann_vol=ewma_vol,
            vol_ratio=vol_ratio,
            significant_5pct=(p_value < 0.05),
        )

    def analyze_ticker_date(
        self, ticker: str, event_date: date, benchmark: str = "SPY"
    ) -> EventImpactResult:
        dates, s_ret, m_ret = self._load_aligned_returns(ticker, benchmark)
        return self.compute_event_impact(ticker, benchmark, dates, s_ret, m_ret, event_date)

    def scan_top_shocks(
        self, ticker: str, benchmark: str = "SPY", top_n: int = 5, est_window: int = 45
    ) -> list[EventImpactResult]:
        dates, s_ret, m_ret = self._load_aligned_returns(ticker, benchmark)
        results: list[EventImpactResult] = []
        for i in range(est_window + 2, len(dates)):
            res = self.compute_event_impact(
                ticker,
                benchmark,
                dates,
                s_ret,
                m_ret,
                dates[i],
                est_window=est_window,
                pre_days=0,
                post_days=1,
            )
            results.append(res)
        results.sort(key=lambda r: abs(r.t_stat), reverse=True)
        return results[:top_n]


def main() -> None:
    parser = argparse.ArgumentParser(description="FinPulse Market Model Event Study & Volatility")
    parser.add_argument("--ticker", default="NVDA")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--db", default="data/finpulse.duckdb")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    study = MarketEventStudy(db_path=args.db)
    shocks = study.scan_top_shocks(args.ticker, benchmark=args.benchmark, top_n=args.top)

    print(f"\n[Event Study] Top {len(shocks)} Abnormal Return Shocks for {args.ticker.upper()} vs {args.benchmark.upper()}\n")
    print("| Event Date | Beta | Day-0 AR | CAR (0,+1) | t-stat | p-value | EWMA Vol | Sig (5%) |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in shocks:
        sig = "YES" if r.significant_5pct else "no"
        print(
            f"| {r.event_date} | {r.beta:.2f} | {r.ar_day0 * 100:+.2f}% | "
            f"{r.car * 100:+.2f}% | {r.t_stat:+.2f} | {r.p_value:.4f} | "
            f"{r.ewma_ann_vol * 100:.1f}% | {sig} |"
        )


if __name__ == "__main__":
    main()
