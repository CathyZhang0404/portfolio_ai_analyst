"""News + sentiment placeholder.

The first prototype does not call a paid news API; this module defines the
shape of the data the rest of the system expects, plus stub adapters for
**Finnhub**, **Polygon**, and **Alpha Vantage**.  Drop in an API key and
swap ``DEFAULT_PROVIDER`` to enable real fetching.

If no provider is configured we fall back to ``yfinance``'s free
``Ticker.news`` feed (headlines only) and return a *neutral* sentiment so
the scoring layer does not get a false signal.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional

from .sources import Metric, make_metric

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER = os.environ.get("PORTFOLIO_AI_NEWS_PROVIDER", "yfinance").lower()


@dataclass
class NewsItem:
    """A single news article relevant to a ticker."""

    headline: str
    url: Optional[str] = None
    publisher: Optional[str] = None
    published_at: Optional[str] = None
    sentiment: Optional[float] = None  # -1..+1, None = unknown / neutral
    raw: dict = field(default_factory=dict)


@dataclass
class NewsBundle:
    """All news + aggregate sentiment for one ticker."""

    ticker: str
    items: list[NewsItem]
    aggregate_sentiment: Optional[float]
    sentiment_label: str  # "positive" | "neutral" | "negative" | "unknown"
    source_name: str
    api_name: Optional[str]
    source_url: Optional[str]
    retrieval_date: str

    def to_metric(self) -> Metric:
        return make_metric(
            name="news_sentiment",
            value={
                "score": self.aggregate_sentiment,
                "label": self.sentiment_label,
                "n_articles": len(self.items),
            },
            source_name=self.source_name,
            source_url=self.source_url,
            api_name=self.api_name,
            notes="Placeholder pipeline. Wire a real provider via PORTFOLIO_AI_NEWS_PROVIDER.",
        )


def get_news_sentiment(
    ticker: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    lookback_days: int = 14,
    max_items: int = 20,
) -> NewsBundle:
    """Return a :class:`NewsBundle` for ``ticker``.

    Provider resolution order:
      1. Explicit ``provider`` arg.
      2. ``PORTFOLIO_AI_NEWS_PROVIDER`` env var.
      3. ``"yfinance"`` (free, headlines-only fallback).

    Supported providers: ``finnhub``, ``polygon``, ``alphavantage``, ``yfinance``.
    """
    provider = (provider or DEFAULT_PROVIDER).lower()
    try:
        if provider == "finnhub":
            return _finnhub(ticker, api_key, lookback_days, max_items)
        if provider == "polygon":
            return _polygon(ticker, api_key, lookback_days, max_items)
        if provider in {"alphavantage", "alpha_vantage", "av"}:
            return _alpha_vantage(ticker, api_key, lookback_days, max_items)
        return _yfinance_news(ticker, max_items)
    except Exception as exc:  # pragma: no cover - graceful fallback
        logger.warning("News provider %s failed for %s: %s", provider, ticker, exc)
        return _empty_bundle(ticker, provider, reason=str(exc))


# ---------------------------------------------------------------------------
# Provider stubs
# ---------------------------------------------------------------------------

def _finnhub(ticker: str, api_key: Optional[str], lookback_days: int, max_items: int) -> NewsBundle:
    """Finnhub adapter (https://finnhub.io/docs/api/company-news)."""
    api_key = api_key or os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        return _empty_bundle(
            ticker,
            "finnhub",
            reason="FINNHUB_API_KEY not set; using neutral placeholder.",
        )
    import requests

    today = datetime.now(timezone.utc).date()
    start = today.replace(day=max(1, today.day))
    # NOTE: simple +/- delta; production code should use proper date math.
    from datetime import timedelta

    start = today - timedelta(days=lookback_days)
    url = "https://finnhub.io/api/v1/company-news"
    resp = requests.get(
        url,
        params={"symbol": ticker, "from": start.isoformat(), "to": today.isoformat(), "token": api_key},
        timeout=20,
    )
    resp.raise_for_status()
    raw_items = resp.json() or []
    items: list[NewsItem] = []
    for r in raw_items[:max_items]:
        items.append(
            NewsItem(
                headline=r.get("headline", ""),
                url=r.get("url"),
                publisher=r.get("source"),
                published_at=_to_iso(r.get("datetime")),
                sentiment=None,  # Finnhub free tier doesn't include polarity
                raw=r,
            )
        )
    return _bundle(
        ticker=ticker,
        items=items,
        source_name="Finnhub Company News",
        api_name="finnhub",
        source_url="https://finnhub.io/docs/api/company-news",
    )


def _polygon(ticker: str, api_key: Optional[str], lookback_days: int, max_items: int) -> NewsBundle:
    """Polygon.io adapter (https://polygon.io/docs/stocks/get_v2_reference_news)."""
    api_key = api_key or os.environ.get("POLYGON_API_KEY")
    if not api_key:
        return _empty_bundle(
            ticker,
            "polygon",
            reason="POLYGON_API_KEY not set; using neutral placeholder.",
        )
    import requests

    url = "https://api.polygon.io/v2/reference/news"
    resp = requests.get(
        url,
        params={"ticker": ticker, "limit": max_items, "apiKey": api_key},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json() or {}
    raw_items = payload.get("results", [])
    items: list[NewsItem] = []
    for r in raw_items[:max_items]:
        insights = r.get("insights") or []
        sentiments = [
            _polygon_sentiment_to_float(i.get("sentiment")) for i in insights if ticker in (i.get("ticker"), "")
        ]
        sentiments = [s for s in sentiments if s is not None]
        score = sum(sentiments) / len(sentiments) if sentiments else None
        items.append(
            NewsItem(
                headline=r.get("title", ""),
                url=r.get("article_url"),
                publisher=(r.get("publisher") or {}).get("name"),
                published_at=r.get("published_utc"),
                sentiment=score,
                raw=r,
            )
        )
    return _bundle(
        ticker=ticker,
        items=items,
        source_name="Polygon.io Reference News",
        api_name="polygon",
        source_url="https://polygon.io/docs/stocks/get_v2_reference_news",
    )


def _alpha_vantage(ticker: str, api_key: Optional[str], lookback_days: int, max_items: int) -> NewsBundle:
    """Alpha Vantage News & Sentiment adapter."""
    api_key = api_key or os.environ.get("ALPHAVANTAGE_API_KEY")
    if not api_key:
        return _empty_bundle(
            ticker,
            "alphavantage",
            reason="ALPHAVANTAGE_API_KEY not set; using neutral placeholder.",
        )
    import requests

    url = "https://www.alphavantage.co/query"
    resp = requests.get(
        url,
        params={
            "function": "NEWS_SENTIMENT",
            "tickers": ticker,
            "limit": max_items,
            "apikey": api_key,
        },
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json() or {}
    raw_items = payload.get("feed", [])
    items: list[NewsItem] = []
    for r in raw_items[:max_items]:
        ts = r.get("ticker_sentiment", [])
        score = None
        for entry in ts:
            if entry.get("ticker") == ticker:
                try:
                    score = float(entry.get("ticker_sentiment_score"))
                except (TypeError, ValueError):
                    score = None
                break
        items.append(
            NewsItem(
                headline=r.get("title", ""),
                url=r.get("url"),
                publisher=r.get("source"),
                published_at=r.get("time_published"),
                sentiment=score,
                raw=r,
            )
        )
    return _bundle(
        ticker=ticker,
        items=items,
        source_name="Alpha Vantage News & Sentiment",
        api_name="alphavantage",
        source_url="https://www.alphavantage.co/documentation/#news-sentiment",
    )


def _yfinance_news(ticker: str, max_items: int) -> NewsBundle:
    """Free fallback: pull headlines from ``yfinance.Ticker(...).news``."""
    try:
        import yfinance as yf  # type: ignore
    except ImportError:
        return _empty_bundle(ticker, "yfinance", reason="yfinance not installed.")

    try:
        raw_items = yf.Ticker(ticker).news or []
    except Exception as exc:  # pragma: no cover
        return _empty_bundle(ticker, "yfinance", reason=f"yfinance.news failed: {exc}")

    items: list[NewsItem] = []
    for r in raw_items[:max_items]:
        ts = r.get("providerPublishTime")
        items.append(
            NewsItem(
                headline=r.get("title", ""),
                url=r.get("link"),
                publisher=r.get("publisher"),
                published_at=_to_iso(ts),
                sentiment=None,  # No sentiment from yfinance.
                raw=r,
            )
        )
    return _bundle(
        ticker=ticker,
        items=items,
        source_name="Yahoo Finance Headlines (placeholder)",
        api_name="yfinance",
        source_url=f"https://finance.yahoo.com/quote/{ticker}/news",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _polygon_sentiment_to_float(label: Optional[str]) -> Optional[float]:
    if not label:
        return None
    return {"positive": 0.5, "neutral": 0.0, "negative": -0.5}.get(label.lower())


def _to_iso(ts) -> Optional[str]:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat(timespec="seconds")
    except (TypeError, ValueError, OSError):
        return str(ts)


def _bundle(
    ticker: str,
    items: list[NewsItem],
    source_name: str,
    api_name: str,
    source_url: str,
) -> NewsBundle:
    sentiments = [it.sentiment for it in items if it.sentiment is not None]
    if sentiments:
        avg = float(sum(sentiments) / len(sentiments))
        label = _label_for(avg)
    else:
        avg = None
        label = "unknown" if not items else "neutral"
    return NewsBundle(
        ticker=ticker,
        items=items,
        aggregate_sentiment=avg,
        sentiment_label=label,
        source_name=source_name,
        api_name=api_name,
        source_url=source_url,
        retrieval_date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def _empty_bundle(ticker: str, provider: str, reason: str) -> NewsBundle:
    return NewsBundle(
        ticker=ticker,
        items=[],
        aggregate_sentiment=None,
        sentiment_label="unknown",
        source_name=f"placeholder ({provider})",
        api_name=provider,
        source_url=None,
        retrieval_date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def _label_for(score: float) -> str:
    if score > 0.15:
        return "positive"
    if score < -0.15:
        return "negative"
    return "neutral"


def headlines(items: Iterable[NewsItem], n: int = 5) -> list[str]:
    """Return the first ``n`` non-empty headlines."""
    return [it.headline for it in list(items)[:n] if it.headline]
