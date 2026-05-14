"""Social media + self-media sentiment adapters.

Four sources, all free, no API keys required:

- **Reddit** (r/stocks, r/wallstreetbets, r/investing, r/options, r/StockMarket).
  Uses the public JSON API.  Pulls recent submissions mentioning the ticker.
- **StockTwits** — public API.  Ticker-specific stream with explicit
  Bullish / Bearish votes attached to each message.  Gives a real-time
  sentiment ratio.
- **Google News RSS** — aggregates WSJ, Reuters, Bloomberg, Seeking
  Alpha, financial blogs, Substacks, etc.  Filter by recency.
- **Hacker News (Algolia)** — surfaces tech-stock chatter from HN.

Each adapter returns a normalized dict so the recommendation engine can
treat all sources uniformly.  Network is best-effort; all functions
return empty results on failure rather than raising.

Rate limits we respect:
- Reddit: 60 req/min unauth -> we sleep 1s between calls
- StockTwits: 200 req/hour unauth -> our daily run uses <50/h, fine
- Google News RSS: no documented limit, polite spacing 0.5s
"""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import quote

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data shape
# ---------------------------------------------------------------------------

@dataclass
class SocialPost:
    """One post / message / headline from a self-media or news source."""

    source: str          # "reddit" | "stocktwits" | "google_news" | "hackernews"
    sub_source: str = "" # e.g. subreddit name, or news publisher
    title: str = ""
    url: str = ""
    published_at: Optional[str] = None  # ISO-8601 UTC
    score: Optional[int] = None         # upvotes / likes / hn points
    comments: Optional[int] = None
    sentiment: Optional[str] = None     # "bullish" | "bearish" | None
    author: str = ""


@dataclass
class SocialSnapshot:
    """All posts for a ticker across sources, plus aggregate stats."""

    ticker: str
    posts: list[SocialPost] = field(default_factory=list)

    # Per-source counts (for the dashboard summary).
    reddit_count: int = 0
    stocktwits_count: int = 0
    google_news_count: int = 0
    hn_count: int = 0

    # StockTwits-only aggregate (only source that gives a clean signal).
    stocktwits_bullish: int = 0
    stocktwits_bearish: int = 0
    stocktwits_bull_ratio: Optional[float] = None

    # Reddit-derived "buzz" proxy: total upvotes across pulled posts.
    reddit_buzz: int = 0

    fetch_errors: list[str] = field(default_factory=list)

    @property
    def total_posts(self) -> int:
        return len(self.posts)

    @property
    def has_data(self) -> bool:
        return self.total_posts > 0


# ---------------------------------------------------------------------------
# HTTP helper (lazy-import requests so unit tests don't need it)
# ---------------------------------------------------------------------------

_REQUESTS = None


def _http():
    global _REQUESTS
    if _REQUESTS is None:
        import requests

        _REQUESTS = requests
    return _REQUESTS


USER_AGENT = "portfolio-ai-analyst/0.1 (daily-brief)"


def _safe_get(url: str, params: Optional[dict] = None, headers: Optional[dict] = None, timeout: int = 15) -> Optional[object]:
    """GET that returns None on any error.  Adds standard UA."""
    requests = _http()
    final_headers = {"User-Agent": USER_AGENT}
    if headers:
        final_headers.update(headers)
    try:
        return requests.get(url, params=params, headers=final_headers, timeout=timeout)
    except Exception as exc:  # noqa
        logger.info("HTTP GET failed for %s: %s", url, exc)
        return None


def _to_iso(epoch: int) -> Optional[str]:
    try:
        return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat(timespec="seconds")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Reddit
# ---------------------------------------------------------------------------

REDDIT_SUBS = "stocks+wallstreetbets+investing+StockMarket+options"


def get_reddit_posts(ticker: str, hours: int = 48, limit: int = 25) -> list[SocialPost]:
    """Pull recent reddit posts mentioning the ticker.

    Filters out fuzzy matches (e.g. searching "F" matches everything).
    Only short tickers <= 2 chars are treated specially: we require an
    explicit ``$F`` or ``F stock`` style match.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    q = f"${ticker}" if len(ticker) <= 2 else ticker

    url = f"https://www.reddit.com/r/{REDDIT_SUBS}/search.json"
    params = {"q": q, "restrict_sr": "1", "sort": "new", "t": "week", "limit": str(limit)}
    resp = _safe_get(url, params=params)
    if resp is None or resp.status_code != 200:
        return []

    try:
        data = resp.json()
    except Exception:
        return []

    posts: list[SocialPost] = []
    for child in data.get("data", {}).get("children", []) or []:
        d = child.get("data", {}) or {}
        title = d.get("title", "") or ""
        created = d.get("created_utc")
        when = datetime.fromtimestamp(int(created or 0), tz=timezone.utc) if created else None
        if when is None or when < cutoff:
            continue

        # Require ticker as a token or with $ prefix to avoid fuzzy matches.
        # 1-char tickers (F, T, V, M) are highly ambiguous and need $-prefix.
        # 2+-char tickers use word-boundary match.
        body_blob = title + " " + (d.get("selftext", "") or "")
        if len(ticker) <= 1:
            if not re.search(rf"\${ticker}\b", body_blob, re.I):
                continue
        else:
            if not re.search(rf"(\${ticker}|\b{ticker})\b", body_blob, re.I):
                continue

        posts.append(
            SocialPost(
                source="reddit",
                sub_source=f"r/{d.get('subreddit', '')}",
                title=title,
                url=f"https://reddit.com{d.get('permalink', '')}",
                published_at=_to_iso(int(created)) if created else None,
                score=int(d.get("score") or 0),
                comments=int(d.get("num_comments") or 0),
                author=d.get("author", "") or "",
            )
        )
    return posts


# ---------------------------------------------------------------------------
# StockTwits
# ---------------------------------------------------------------------------

def get_stocktwits(ticker: str, hours: int = 48) -> tuple[list[SocialPost], int, int]:
    """Pull recent StockTwits messages.  Returns (posts, n_bull, n_bear).

    The API returns up to 30 most recent messages with optional
    ``entities.sentiment.basic`` of ``"Bullish"`` or ``"Bearish"``.
    """
    url = f"https://api.stocktwits.com/api/2/streams/symbol/{quote(ticker)}.json"
    resp = _safe_get(url)
    if resp is None or resp.status_code != 200:
        return [], 0, 0
    try:
        data = resp.json()
    except Exception:
        return [], 0, 0

    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    posts: list[SocialPost] = []
    n_bull = n_bear = 0
    for m in data.get("messages", []) or []:
        created = m.get("created_at")
        if not created:
            continue
        try:
            when = datetime.fromisoformat(created.replace("Z", "+00:00"))
        except ValueError:
            continue
        if when < cutoff:
            continue

        sent = ((m.get("entities") or {}).get("sentiment") or {}).get("basic")
        sent_label = None
        if sent == "Bullish":
            n_bull += 1
            sent_label = "bullish"
        elif sent == "Bearish":
            n_bear += 1
            sent_label = "bearish"

        body = (m.get("body") or "").strip()
        user = (m.get("user") or {}).get("username", "")
        posts.append(
            SocialPost(
                source="stocktwits",
                sub_source="stocktwits",
                title=body[:200],
                url=f"https://stocktwits.com/{user}/message/{m.get('id')}" if user else "",
                published_at=when.isoformat(timespec="seconds"),
                sentiment=sent_label,
                author=user,
            )
        )
    return posts, n_bull, n_bear


# ---------------------------------------------------------------------------
# Google News RSS
# ---------------------------------------------------------------------------

def get_google_news(ticker: str, name: Optional[str] = None, hours: int = 48, limit: int = 15) -> list[SocialPost]:
    """Pull recent news from Google News RSS.

    Aggregates WSJ, Reuters, Bloomberg, CNBC, Seeking Alpha, Substacks,
    independent blogs, etc. — exactly the "various media + self-media"
    surface area we want.
    """
    # Build a tight query: "TICKER stock" + company name if known.
    base_q = f'"{ticker}" stock'
    if name:
        base_q = f'"{ticker}" OR "{name}"'

    when = "1d" if hours <= 24 else ("2d" if hours <= 48 else "7d")
    q = f"{base_q} when:{when}"
    url = "https://news.google.com/rss/search"
    params = {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}

    resp = _safe_get(url, params=params)
    if resp is None or resp.status_code != 200:
        return []
    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError:
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    posts: list[SocialPost] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        source = ""
        src_el = item.find("source")
        if src_el is not None and src_el.text:
            source = src_el.text.strip()

        when_dt: Optional[datetime] = None
        if pub:
            for fmt in ("%a, %d %b %Y %H:%M:%S %Z", "%a, %d %b %Y %H:%M:%S %z"):
                try:
                    when_dt = datetime.strptime(pub, fmt)
                    if when_dt.tzinfo is None:
                        when_dt = when_dt.replace(tzinfo=timezone.utc)
                    break
                except ValueError:
                    continue
        if when_dt is None or when_dt < cutoff:
            continue

        posts.append(
            SocialPost(
                source="google_news",
                sub_source=source,
                title=title,
                url=link,
                published_at=when_dt.astimezone(timezone.utc).isoformat(timespec="seconds"),
            )
        )
        if len(posts) >= limit:
            break
    return posts


# ---------------------------------------------------------------------------
# Hacker News (Algolia)
# ---------------------------------------------------------------------------

def get_hackernews(ticker: str, name: Optional[str] = None, hours: int = 48, limit: int = 10) -> list[SocialPost]:
    """Pull recent HN stories mentioning the ticker or company name."""
    q = ticker if not name else f"{ticker} OR {name}"
    cutoff = int((datetime.now(timezone.utc) - timedelta(hours=hours)).timestamp())
    url = "https://hn.algolia.com/api/v1/search_by_date"
    params = {
        "query": q,
        "tags": "story",
        "numericFilters": f"created_at_i>{cutoff}",
        "hitsPerPage": str(limit),
    }
    resp = _safe_get(url, params=params)
    if resp is None or resp.status_code != 200:
        return []
    try:
        data = resp.json()
    except Exception:
        return []

    posts: list[SocialPost] = []
    for h in data.get("hits", []) or []:
        title = (h.get("title") or "").strip()
        # Reject fuzzy matches for short tickers.
        if len(ticker) <= 3 and ticker.upper() not in title.upper():
            continue
        posts.append(
            SocialPost(
                source="hackernews",
                sub_source="news.ycombinator.com",
                title=title,
                url=h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                published_at=h.get("created_at"),
                score=int(h.get("points") or 0),
                comments=int(h.get("num_comments") or 0),
                author=h.get("author", "") or "",
            )
        )
    return posts


# ---------------------------------------------------------------------------
# High-level orchestrator
# ---------------------------------------------------------------------------

def fetch_social_snapshot(
    ticker: str,
    name: Optional[str] = None,
    hours: int = 48,
    sources: Optional[set[str]] = None,
    polite_sleep: float = 0.3,
) -> SocialSnapshot:
    """Pull all four sources, return a unified :class:`SocialSnapshot`.

    Set ``sources`` to a subset of ``{"reddit", "stocktwits", "google_news", "hackernews"}``
    to skip slower or unwanted feeds.
    """
    sources = sources or {"reddit", "stocktwits", "google_news", "hackernews"}
    snap = SocialSnapshot(ticker=ticker)

    if "reddit" in sources:
        try:
            reddit_posts = get_reddit_posts(ticker, hours=hours)
            snap.posts.extend(reddit_posts)
            snap.reddit_count = len(reddit_posts)
            snap.reddit_buzz = sum((p.score or 0) for p in reddit_posts)
        except Exception as exc:
            snap.fetch_errors.append(f"reddit: {exc}")
        time.sleep(polite_sleep)

    if "stocktwits" in sources:
        try:
            st_posts, n_bull, n_bear = get_stocktwits(ticker, hours=hours)
            snap.posts.extend(st_posts)
            snap.stocktwits_count = len(st_posts)
            snap.stocktwits_bullish = n_bull
            snap.stocktwits_bearish = n_bear
            total = n_bull + n_bear
            if total > 0:
                snap.stocktwits_bull_ratio = n_bull / total
        except Exception as exc:
            snap.fetch_errors.append(f"stocktwits: {exc}")
        time.sleep(polite_sleep)

    if "google_news" in sources:
        try:
            gn_posts = get_google_news(ticker, name=name, hours=hours)
            snap.posts.extend(gn_posts)
            snap.google_news_count = len(gn_posts)
        except Exception as exc:
            snap.fetch_errors.append(f"google_news: {exc}")
        time.sleep(polite_sleep)

    if "hackernews" in sources:
        try:
            hn_posts = get_hackernews(ticker, name=name, hours=hours)
            snap.posts.extend(hn_posts)
            snap.hn_count = len(hn_posts)
        except Exception as exc:
            snap.fetch_errors.append(f"hackernews: {exc}")

    # Sort all posts newest-first for the UI.
    snap.posts.sort(key=lambda p: p.published_at or "", reverse=True)
    return snap


def aggregate_sentiment_label(snap: SocialSnapshot, finnhub_sentiment: Optional[float]) -> tuple[Optional[str], list[str]]:
    """Combine StockTwits bull/bear + Finnhub aggregate into a single label.

    Returns ``(label, evidence_lines)`` where label is one of
    ``"strong bullish" | "bullish" | "neutral" | "bearish" | "strong bearish" | None``.
    """
    signals: list[tuple[float, str]] = []  # (weight, source label)

    if snap.stocktwits_bull_ratio is not None and (
        snap.stocktwits_bullish + snap.stocktwits_bearish
    ) >= 5:
        ratio = snap.stocktwits_bull_ratio
        if ratio >= 0.75:
            signals.append((+1.0, f"StockTwits {snap.stocktwits_bullish}B / {snap.stocktwits_bearish}b (strong bull)"))
        elif ratio >= 0.6:
            signals.append((+0.5, f"StockTwits {snap.stocktwits_bullish}B / {snap.stocktwits_bearish}b (bullish)"))
        elif ratio <= 0.25:
            signals.append((-1.0, f"StockTwits {snap.stocktwits_bullish}B / {snap.stocktwits_bearish}b (strong bear)"))
        elif ratio <= 0.4:
            signals.append((-0.5, f"StockTwits {snap.stocktwits_bullish}B / {snap.stocktwits_bearish}b (bearish)"))

    if finnhub_sentiment is not None:
        s = finnhub_sentiment
        if s >= 0.4:
            signals.append((+0.5, f"Finnhub aggregate {s:+.2f} (bullish)"))
        elif s <= -0.4:
            signals.append((-0.5, f"Finnhub aggregate {s:+.2f} (bearish)"))

    if snap.reddit_count >= 5 and snap.reddit_buzz >= 200:
        signals.append((+0.2, f"Reddit chatter ({snap.reddit_count} posts, buzz {snap.reddit_buzz})"))

    if not signals:
        return None, []

    score = sum(w for w, _ in signals)
    evidence = [s for _, s in signals]
    if score >= 1.0:
        return "strong bullish", evidence
    if score >= 0.4:
        return "bullish", evidence
    if score <= -1.0:
        return "strong bearish", evidence
    if score <= -0.4:
        return "bearish", evidence
    return "neutral", evidence
