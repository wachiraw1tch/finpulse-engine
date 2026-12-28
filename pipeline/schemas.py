from datetime import datetime, timezone
from pydantic import BaseModel, Field


class NewsEvent(BaseModel):
    doc_id: int
    ticker: str
    title: str
    summary: str = ""
    source: str = "unknown"
    url: str = ""
    published_at: datetime
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def full_text(self) -> str:
        return f"{self.ticker} | {self.title}. {self.summary}".strip()


class PriceBarEvent(BaseModel):
    ticker: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
