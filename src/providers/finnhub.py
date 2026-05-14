"""Finnhub.io provider.

Free tier: 60 calls/min, no commercial use.  Sign up at https://finnhub.io
and ``export FINNHUB_API_KEY=...`` (or pass to ``Client(api_key=...)``).

Endpoints used:
* ``/quote``                  - last price + previous close + day high/low
* ``/stock/metric``           - basic financials (PE, margins, ROE, growth)
* ``/stock/profile2``         - sector / industry / market cap / company name
* ``/company-news``           - headlines for a date range
* ``/news-sentiment``         - aggregate company-level sentiment (free tier
                                might be 403 for non-premium accounts)
* ``/stock/candle``           - OHLCV history (legacy free tier; some accounts
                                receive 403, in which case we just skip price
                                history from Finnhub and rely on yfinance/stooq)
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from .base import (
    FundamentalsSnapshot,
    PriceQuote,
    ProviderError,
    ProviderUnavailable,
    canonical_ticker,
)

logger = logging.getLogger(__name__)

PROVIDER = "finnhub"
BASE_URL = "https://finnhub.io/api/v1"
DEFAULT_RATE_LIMIT_PER_MIN = 55  # leave headroom under the 60/min cap


class FinnhubClient:
    """Tiny rate-limited Finnhub client.

    Token-bucket-ish: keeps a deque of timestamps and sleeps when we'd
    exceed the per-minute cap.  Good enough for a 66-ticker batch.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        rate_limit_per_min: int = DEFAULT_RATE_LIMIT_PER_MIN,
    ):
        self.api_key = api_key or os.environ.get("FINNHUB_API_KEY")
        if not self.api_key:
            raise ProviderUnavailable(
                "FINNHUB_API_KEY not set. Get a free key at https://finnhub.io/register"
            )
        self.rate_limit_per_min = rate_limit_per_min
        self._calls: list[float] = []
        try:
            import requests  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ProviderUnavailable("requests required for finnhub provider") from exc

    # ---------------------------- low-level ----------------------------

    def _wait_for_slot(self) -> None:
        """Sleep just enough to stay under the per-minute cap."""
        now = time.monotonic()
        cutoff = now - 60.0
        self._calls = [t for t in self._calls if t > cutoff]
        if len(self._calls) >= self.rate_limit_per_min:
            sleep_for = 60.0 - (now - self._calls[0]) + 0.1
            if sleep_for > 0:
                logger.debug("finnhub: sleeping %.1fs for rate limit", sleep_for)
                time.sleep(sleep_for)
                now = time.monotonic()
                cutoff = now - 60.0
                self._calls = [t for t in self._calls if t > cutoff]
        self._calls.append(now)

    def _get(self, path: str, params: dict) -> dict:
        import requests

        self._wait_for_slot()
        params = dict(params)
        params["token"] = self.api_key
        url = f"{BASE_URL}{path}"
        try:
            resp = requests.get(
                url,
                params=params,
                timeout=20,
                headers={"User-Agent": "portfolio-ai-analyst/0.1"},
            )
        except requests.exceptions.ProxyError as exc:
            raise ProviderUnavailable(f"finnhub blocked by network proxy: {exc}") from exc
        except requests.exceptions.RequestException as exc:
            raise ProviderError(f"finnhub request failed: {exc}") from exc

        if resp.status_code == 429:
            # Burst-rate exceeded; sleep then retry once.
            logger.warning("finnhub 429 on %s, sleeping 5s then retrying", path)
            time.sleep(5)
            resp = requests.get(url, params=params, timeout=20)
        if resp.status_code == 401:
            raise ProviderUnavailable("finnhub: 401 unauthorized (bad API key)")
        if resp.status_code == 403:
            raise ProviderError(f"finnhub: 403 forbidden on {path} (free tier limit?)")
        if resp.status_code != 200:
            raise ProviderError(f"finnhub HTTP {resp.status_code} on {path}: {resp.text[:200]}")
        try:
            return resp.json() or {}
        except Exception as exc:  # pragma: no cover
            raise ProviderError(f"finnhub JSON parse failed on {path}: {exc}") from exc

    # ---------------------------- high-level ----------------------------

    def get_quote(self, ticker: str) -> PriceQuote:
        t = canonical_ticker(ticker)
        data = self._get("/quote", {"symbol": t})
        price = data.get("c")  # current price
        ts = data.get("t")
        as_of = (
            datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat(timespec="seconds")
            if ts
            else None
        )
        return PriceQuote(
            ticker=t,
            price=float(price) if price else None,
            as_of=as_of,
            provider=PROVIDER,
            source_url=f"https://finnhub.io/api/v1/quote?symbol={t}",
            raw=data,
        )

    def get_fundamentals(self, ticker: str) -> FundamentalsSnapshot:
        t = canonical_ticker(ticker)
        metrics_resp = self._get("/stock/metric", {"symbol": t, "metric": "all"})
        m = (metrics_resp or {}).get("metric") or {}

        try:
            profile = self._get("/stock/profile2", {"symbol": t})
        except ProviderError:
            profile = {}

        values: dict = {}

        def _set(key: str, *finnhub_keys: str, scale: float = 1.0) -> None:
            for k in finnhub_keys:
                v = m.get(k)
                if v is None:
                    continue
                try:
                    values[key] = float(v) * scale
                    return
                except (TypeError, ValueError):
                    continue

        _set("trailing_pe", "peTTM", "peBasicExclExtraTTM", "peNormalizedAnnual")
        _set("forward_pe", "peExclExtraAnnual")
        _set("peg_ratio", "pegRatioTTM", "pegRatio5Y")
        _set("price_to_sales", "psTTM", "psAnnual")
        _set("price_to_book", "pbAnnual", "pbQuarterly")
        _set("ev_to_ebitda", "currentEv/freeCashFlowTTM")
        _set("revenue_growth", "revenueGrowthTTMYoy", scale=0.01)
        _set("earnings_growth", "epsGrowthTTMYoy", "epsGrowth5Y", scale=0.01)
        _set("gross_margin", "grossMarginTTM", "grossMarginAnnual", scale=0.01)
        _set("operating_margin", "operatingMarginTTM", "operatingMarginAnnual", scale=0.01)
        _set("profit_margin", "netProfitMarginTTM", "netProfitMarginAnnual", scale=0.01)
        _set("return_on_equity", "roeTTM", "roeRfy", scale=0.01)
        _set("return_on_assets", "roaTTM", "roaRfy", scale=0.01)
        _set("debt_to_equity", "totalDebt/totalEquityAnnual", "totalDebt/totalEquityQuarterly")
        _set("current_ratio", "currentRatioAnnual", "currentRatioQuarterly")
        _set("free_cash_flow", "freeCashFlowTTM", "freeCashFlowAnnual")
        _set("operating_cash_flow", "operatingCashFlowTTM")
        _set("market_cap", "marketCapitalization", scale=1_000_000.0)  # finnhub returns in $M
        _set("beta", "beta")
        _set("dividend_yield", "currentDividendYieldTTM", "dividendYield5Y", scale=0.01)

        if profile:
            values.setdefault("sector", profile.get("finnhubIndustry"))
            values.setdefault("industry", profile.get("finnhubIndustry"))
            values.setdefault("short_name", profile.get("name"))
            if "market_cap" not in values and profile.get("marketCapitalization"):
                values["market_cap"] = float(profile["marketCapitalization"]) * 1_000_000.0

        return FundamentalsSnapshot(
            ticker=t,
            provider=PROVIDER,
            values=values,
            source_url=f"https://finnhub.io/api/v1/stock/metric?symbol={t}",
        )

    def get_news_sentiment(self, ticker: str) -> dict:
        """Aggregate company-level sentiment.

        Returns a dict with keys ``buzz``, ``sentiment_score``,
        ``bullish_ratio``, ``bearish_ratio``, plus a list of headlines.
        Falls back gracefully if the endpoint is gated.
        """
        t = canonical_ticker(ticker)
        out: dict = {
            "ticker": t,
            "provider": PROVIDER,
            "sentiment_score": None,
            "bullish_ratio": None,
            "bearish_ratio": None,
            "buzz": None,
            "headlines": [],
        }
        # /news-sentiment can 403 on free tier — handle gracefully.
        try:
            ns = self._get("/news-sentiment", {"symbol": t})
            score = ns.get("companyNewsScore") or ns.get("sentiment", {}).get("bearishPercent")
            if score is not None:
                out["sentiment_score"] = float(score)
            sentiment = ns.get("sentiment") or {}
            if "bullishPercent" in sentiment:
                out["bullish_ratio"] = float(sentiment["bullishPercent"])
            if "bearishPercent" in sentiment:
                out["bearish_ratio"] = float(sentiment["bearishPercent"])
            if "buzz" in ns:
                out["buzz"] = ns["buzz"]
        except ProviderError as exc:
            logger.info("finnhub news-sentiment unavailable for %s: %s", t, exc)

        # Always try /company-news for headlines.
        try:
            today = datetime.now(timezone.utc).date()
            start = today - timedelta(days=14)
            news = self._get(
                "/company-news",
                {"symbol": t, "from": start.isoformat(), "to": today.isoformat()},
            )
            if isinstance(news, list):
                for item in news[:20]:
                    out["headlines"].append(
                        {
                            "headline": item.get("headline", ""),
                            "url": item.get("url"),
                            "publisher": item.get("source"),
                            "published_at": datetime.fromtimestamp(
                                int(item.get("datetime") or 0), tz=timezone.utc
                            ).isoformat(timespec="seconds")
                            if item.get("datetime")
                            else None,
                        }
                    )
        except ProviderError as exc:
            logger.info("finnhub company-news unavailable for %s: %s", t, exc)

        return out

    def get_price_history(
        self,
        ticker: str,
        period: str = "2y",
        resolution: str = "D",
    ) -> pd.DataFrame:
        """Daily OHLCV bars. Free tier may 403 here; caller should fall back."""
        t = canonical_ticker(ticker)
        days = _period_to_days(period)
        to_ts = int(time.time())
        from_ts = to_ts - int(days * 86400 * 1.1)
        data = self._get(
            "/stock/candle",
            {"symbol": t, "resolution": resolution, "from": from_ts, "to": to_ts},
        )
        if not data or data.get("s") != "ok":
            return pd.DataFrame()
        idx = pd.to_datetime(data.get("t", []), unit="s")
        df = pd.DataFrame(
            {
                "open": data.get("o", []),
                "high": data.get("h", []),
                "low": data.get("l", []),
                "close": data.get("c", []),
                "volume": data.get("v", []),
            },
            index=idx,
        )
        df.index.name = "date"
        return df


def _period_to_days(period: str) -> int:
    import re

    m = re.match(r"^(\d+)\s*(mo|d|w|m|y)$", (period or "2y").strip().lower())
    if not m:
        return 2 * 365
    n = int(m.group(1))
    return n * {"d": 1, "w": 7, "mo": 30, "m": 30, "y": 365}[m.group(2)]
