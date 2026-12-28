from pathlib import Path
import duckdb
import numpy as np
import finpulse_core as fc
from pipeline.schemas import NewsEvent, PriceBarEvent


class FinPulseStore:
    def __init__(self, db_path: str = "data/finpulse.duckdb"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.conn = duckdb.connect(db_path)
        self._init_tables()

    def _init_tables(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS news_articles (
                doc_id INTEGER PRIMARY KEY,
                ticker VARCHAR NOT NULL,
                title VARCHAR NOT NULL,
                summary VARCHAR,
                source VARCHAR,
                url VARCHAR,
                published_at TIMESTAMPTZ NOT NULL,
                ingested_at TIMESTAMPTZ NOT NULL,
                embedding FLOAT[]
            );
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS market_prices (
                ticker VARCHAR NOT NULL,
                ts TIMESTAMPTZ NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume DOUBLE,
                PRIMARY KEY (ticker, ts)
            );
        """)

    def upsert_news(self, event: NewsEvent, embedding: list[float] | np.ndarray) -> bool:
        """Insert news article if doc_id does not exist. Returns True if newly inserted."""
        exists = self.conn.execute(
            "SELECT 1 FROM news_articles WHERE doc_id = ?", [event.doc_id]
        ).fetchone()
        if exists:
            return False

        vec = embedding.tolist() if isinstance(embedding, np.ndarray) else list(embedding)
        self.conn.execute(
            """
            INSERT INTO news_articles
                (doc_id, ticker, title, summary, source, url, published_at, ingested_at, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                event.doc_id,
                event.ticker,
                event.title,
                event.summary,
                event.source,
                event.url,
                event.published_at,
                event.ingested_at,
                vec,
            ],
        )
        return True

    def upsert_prices(self, bars: list[PriceBarEvent]) -> int:
        if not bars:
            return 0
        rows = [
            (b.ticker, b.ts, b.open, b.high, b.low, b.close, b.volume)
            for b in bars
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices
                (ticker, ts, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def hydrate_hybrid_index(self, dim: int = 384) -> fc.HybridIndex:
        """Rebuild in-memory C++ HybridIndex directly from persisted DuckDB embeddings."""
        idx = fc.HybridIndex(dim=dim, hnsw_m=16, ef_construction=150, ef_search=64)
        rows = self.conn.execute(
            "SELECT doc_id, ticker, title, summary, embedding FROM news_articles WHERE embedding IS NOT NULL"
        ).fetchall()
        for doc_id, ticker, title, summary, emb in rows:
            text = f"{ticker} | {title}. {summary or ''}".strip()
            idx.add_document(int(doc_id), text, np.asarray(emb, dtype=np.float32))
        return idx

    def get_news_by_ids(self, doc_ids: list[int]) -> dict[int, dict]:
        if not doc_ids:
            return {}
        placeholders = ",".join(["?"] * len(doc_ids))
        rows = self.conn.execute(
            f"""
            SELECT doc_id, ticker, title, summary, source, url, published_at
            FROM news_articles
            WHERE doc_id IN ({placeholders})
            """,
            doc_ids,
        ).fetchall()
        return {
            r[0]: {
                "doc_id": r[0],
                "ticker": r[1],
                "title": r[2],
                "summary": r[3],
                "source": r[4],
                "url": r[5],
                "published_at": r[6],
            }
            for r in rows
        }

    def close(self) -> None:
        self.conn.close()
