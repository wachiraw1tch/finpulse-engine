import argparse
import time
import zlib
from datetime import datetime, timezone
import yfinance as yf
from confluent_kafka import Producer
from pipeline.schemas import NewsEvent, PriceBarEvent

DEFAULT_TICKERS = ["NVDA", "AAPL", "MSFT", "TSLA", "AMD", "GOOGL", "META", "SPY"]


def make_doc_id(ticker: str, title: str) -> int:
    raw = f"{ticker.upper()}:{title.strip()}".encode("utf-8")
    return zlib.crc32(raw) & 0x7FFFFFFF


def parse_yf_news(ticker: str, items: list[dict]) -> list[NewsEvent]:
    events: list[NewsEvent] = []
    for item in items or []:
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = (content.get("title") or "").strip()
        if not title:
            continue

        summary = (content.get("summary") or content.get("description") or "").strip()

        provider = content.get("provider")
        if isinstance(provider, dict):
            source = provider.get("displayName") or "yahoo_finance"
        else:
            source = content.get("publisher") or "yahoo_finance"

        canonical = content.get("canonicalUrl")
        if isinstance(canonical, dict):
            url = canonical.get("url") or ""
        else:
            url = content.get("link") or ""

        pub_raw = content.get("pubDate") or content.get("providerPublishTime")
        if isinstance(pub_raw, (int, float)):
            published_at = datetime.fromtimestamp(pub_raw, tz=timezone.utc)
        elif isinstance(pub_raw, str):
            published_at = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
        else:
            published_at = datetime.now(timezone.utc)

        events.append(
            NewsEvent(
                doc_id=make_doc_id(ticker, title),
                ticker=ticker.upper(),
                title=title,
                summary=summary,
                source=source,
                url=url,
                published_at=published_at,
            )
        )
    return events


def fetch_price_bars(ticker: str, period: str = "6mo") -> list[PriceBarEvent]:
    df = yf.Ticker(ticker).history(period=period, interval="1d")
    if df is None or df.empty:
        return []
    bars: list[PriceBarEvent] = []
    for ts, row in df.iterrows():
        dt = ts.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        bars.append(
            PriceBarEvent(
                ticker=ticker.upper(),
                ts=dt,
                open=float(row["Open"]),
                high=float(row["High"]),
                low=float(row["Low"]),
                close=float(row["Close"]),
                volume=float(row["Volume"]),
            )
        )
    return bars


def produce_once(producer: Producer, tickers: list[str], period: str = "6mo") -> tuple[int, int]:
    news_count = 0
    price_count = 0

    for ticker in tickers:
        tk = yf.Ticker(ticker)
        try:
            news_events = parse_yf_news(ticker, tk.news)
        except Exception as exc:
            print(f"[warn] news fetch failed for {ticker}: {exc}")
            news_events = []

        for ev in news_events:
            producer.produce(
                topic="news.raw",
                key=ev.ticker.encode("utf-8"),
                value=ev.model_dump_json().encode("utf-8"),
            )
            news_count += 1

        try:
            bars = fetch_price_bars(ticker, period=period)
        except Exception as exc:
            print(f"[warn] price fetch failed for {ticker}: {exc}")
            bars = []

        for bar in bars:
            producer.produce(
                topic="prices.raw",
                key=bar.ticker.encode("utf-8"),
                value=bar.model_dump_json().encode("utf-8"),
            )
            price_count += 1

        producer.poll(0)

    producer.flush()
    return news_count, price_count


def main() -> None:
    parser = argparse.ArgumentParser(description="FinPulse Redpanda Producer")
    parser.add_argument("--brokers", default="localhost:19092")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--period", default="6mo")
    parser.add_argument("--loop", action="store_true", help="Continuously poll market data")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between polls")
    args = parser.parse_args()

    producer = Producer({"bootstrap.servers": args.brokers})
    while True:
        t0 = time.perf_counter()
        n_news, n_prices = produce_once(producer, args.tickers, period=args.period)
        dt = time.perf_counter() - t0
        print(f"[producer] Published {n_news} news + {n_prices} price bars in {dt:.2f}s")
        if not args.loop:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
