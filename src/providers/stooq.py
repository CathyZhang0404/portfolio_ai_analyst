"""Stooq.com price data provider.

Stooq is a free, no-key endpoint that returns daily OHLCV bars as CSV.
We only use it for *price* cross-validation — no fundamentals.

Endpoint:
    https://stooq.com/q/d/l/?s=aapl.us&i=d
        s = symbol  (US tickers are suffixed ".us"; OTCs use ".us" too)
        i = interval (d=daily, w=weekly, m=monthly)

Stooq is the cheapest sanity check we have for the LITE +1346% / MU +777%
type of yfinance bug — if Stooq disagrees by >2%, we surface a warning.
"""

from __future__ import annotations

import io
import logging
from typing import Optional

import pandas as pd

from .base import PriceQuote, ProviderError, ProviderUnavailable, canonical_ticker

logger = logging.getLogger(__name__)

PROVIDER = "stooq"
BASE_URL = "https://stooq.com/q/d/l/"


def _stooq_symbol(ticker: str) -> str:
    """Map a ticker to Stooq's symbol convention.

    US tickers => lowercase + ".us".  Stooq uses ``.`` for class shares
    (``brk-b`` becomes ``brk-b.us``).  Indexes and ETFs are also ``.us``.
    """
    t = canonical_ticker(ticker).lower()
    # Stooq uses '-' instead of '.' for share classes (e.g. BRK.B -> brk-b.us).
    t = t.replace(".", "-")
    return f"{t}.us"


def _http_get(url: str, params: dict) -> bytes:
    """HTTP GET that lazy-imports requests + raises ``ProviderUnavailable`` on block."""
    try:
        import requests
    except ImportError as exc:  # pragma: no cover
        raise ProviderUnavailable("requests is required for stooq provider") from exc

    try:
        resp = requests.get(
            url,
            params=params,
            timeout=15,
            headers={"User-Agent": "portfolio-ai-analyst/0.1"},
        )
    except requests.exceptions.ProxyError as exc:
        raise ProviderUnavailable(f"stooq blocked by network proxy: {exc}") from exc
    except requests.exceptions.RequestException as exc:
        raise ProviderError(f"stooq request failed: {exc}") from exc

    if resp.status_code != 200:
        raise ProviderError(f"stooq returned HTTP {resp.status_code}")
    return resp.content


def get_price_history(
    ticker: str,
    period: str = "2y",
    interval: str = "d",
) -> pd.DataFrame:
    """Return daily OHLCV history. Columns: open, high, low, close, volume.

    ``period`` accepts the same strings as yfinance (``"6mo"``, ``"1y"``,
    ``"2y"``, ``"5y"``, ``"max"``).  Stooq itself doesn't take a period -
    it returns the full history, so we slice client-side.
    """
    symbol = _stooq_symbol(ticker)
    raw = _http_get(BASE_URL, {"s": symbol, "i": interval[0]})
    if raw.startswith(b"<") or len(raw) < 50:
        # Stooq returns a tiny HTML body for unknown tickers.
        logger.debug("stooq: no history for %s", ticker)
        return pd.DataFrame()

    # Stooq occasionally prepends a notice line (e.g. "Limit exceeded" or a
    # blank line) before the CSV header.  Find the header line and slice
    # the body from there so pandas doesn't get confused.
    try:
        text = raw.decode("utf-8", errors="replace")
    except Exception:  # pragma: no cover
        text = raw.decode("latin-1", errors="replace")

    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines[:10]):
        low = line.strip().lower()
        if low.startswith("date,") and "close" in low:
            header_idx = i
            break

    if header_idx is None:
        preview = " | ".join(lines[:5])[:200]
        logger.debug("stooq: no CSV header for %s; first lines: %s", ticker, preview)
        return pd.DataFrame()

    csv_body = "\n".join(lines[header_idx:])

    try:
        df = pd.read_csv(io.StringIO(csv_body), engine="python", on_bad_lines="skip")
    except Exception as exc:  # pragma: no cover
        raise ProviderError(
            f"stooq CSV parse failed for {ticker}: {exc}; "
            f"first lines were: {' | '.join(lines[:5])[:200]}"
        ) from exc

    if df.empty or "Date" not in df.columns:
        return pd.DataFrame()

    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    df = df.rename(columns={"vol.": "volume"})
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    df = df[keep]

    df = _slice_by_period(df, period)
    return df


def _slice_by_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    if df.empty or period in (None, "max"):
        return df
    period = period.strip().lower()
    end = df.index.max()
    units = {
        "d": 1,
        "w": 7,
        "mo": 30,
        "m": 30,
        "y": 365,
    }
    # Pull out the trailing number + unit, e.g. "2y", "6mo", "10d".
    import re

    m = re.match(r"^(\d+)\s*(mo|d|w|m|y)$", period)
    if not m:
        return df
    n = int(m.group(1))
    unit = m.group(2)
    days = n * units.get(unit, 365)
    start = end - pd.Timedelta(days=days)
    return df[df.index >= start]


def get_quote(ticker: str) -> PriceQuote:
    """Return the most recent close from Stooq as a ``PriceQuote``.

    We don't have a separate quote endpoint that works without a paywall,
    so we lift the last row of the daily history.
    """
    hist = get_price_history(ticker, period="1mo")
    price: Optional[float]
    as_of: Optional[str]
    if hist.empty:
        price = None
        as_of = None
    else:
        last = hist.iloc[-1]
        price = float(last["close"])
        as_of = hist.index[-1].isoformat()
    return PriceQuote(
        ticker=canonical_ticker(ticker),
        price=price,
        as_of=as_of,
        provider=PROVIDER,
        source_url=f"https://stooq.com/q/?s={_stooq_symbol(ticker)}",
    )
