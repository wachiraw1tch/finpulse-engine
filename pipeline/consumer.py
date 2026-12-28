import argparse
import time
from confluent_kafka import Consumer, KafkaError
from pipeline.embedder import FinPulseEmbedder
from pipeline.schemas import NewsEvent, PriceBarEvent
from pipeline.storage import FinPulseStore


def run_consumer(brokers: str, db_path: str, group_id: str, drain_idle_s: float | None) -> None:
    store = FinPulseStore(db_path=db_path)
    embedder = FinPulseEmbedder()

    t_hyd = time.perf_counter()
    hybrid_idx = store.hydrate_hybrid_index(dim=embedder.dim)
    print(
        f"[consumer] Hydrated C++20 HybridIndex with {hybrid_idx.size()} docs "
        f"in {(time.perf_counter() - t_hyd) * 1000:.2f} ms"
    )

    consumer = Consumer(
        {
            "bootstrap.servers": brokers,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
        }
    )
    consumer.subscribe(["news.raw", "prices.raw"])

    new_news = 0
    skipped_news = 0
    price_buf: list[PriceBarEvent] = []
    total_prices = 0
    last_msg_time = time.perf_counter()

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                if price_buf:
                    total_prices += store.upsert_prices(price_buf)
                    price_buf.clear()
                if drain_idle_s is not None and (time.perf_counter() - last_msg_time) >= drain_idle_s:
                    break
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                print(f"[consumer][error] {msg.error()}")
                continue

            last_msg_time = time.perf_counter()
            topic = msg.topic()
            payload = msg.value().decode("utf-8")

            if topic == "news.raw":
                ev = NewsEvent.model_validate_json(payload)
                exists = store.conn.execute(
                    "SELECT 1 FROM news_articles WHERE doc_id = ?", [ev.doc_id]
                ).fetchone()
                if exists:
                    skipped_news += 1
                    continue

                vec = embedder.embed_one(ev.full_text)
                if store.upsert_news(ev, vec):
                    hybrid_idx.add_document(ev.doc_id, ev.full_text, vec)
                    new_news += 1

            elif topic == "prices.raw":
                bar = PriceBarEvent.model_validate_json(payload)
                price_buf.append(bar)
                if len(price_buf) >= 200:
                    total_prices += store.upsert_prices(price_buf)
                    price_buf.clear()

        if price_buf:
            total_prices += store.upsert_prices(price_buf)
            price_buf.clear()
    except KeyboardInterrupt:
        print("\n[consumer] Stopped by user.")
    finally:
        consumer.close()
        print(
            f"[consumer] Done | new_news={new_news}, skipped_dups={skipped_news}, "
            f"price_bars_upserted={total_prices}, total_indexed_docs={hybrid_idx.size()}"
        )
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="FinPulse Redpanda Consumer -> DuckDB + C++20 Index")
    parser.add_argument("--brokers", default="localhost:19092")
    parser.add_argument("--db", default="data/finpulse.duckdb")
    parser.add_argument("--group", default="finpulse-indexer")
    parser.add_argument(
        "--drain",
        type=float,
        default=None,
        help="Exit after N idle seconds with no new messages (e.g. --drain 4)",
    )
    args = parser.parse_args()
    run_consumer(args.brokers, args.db, args.group, args.drain)


if __name__ == "__main__":
    main()
