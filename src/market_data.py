"""Fetch current and historical market data via ``yfinance``.

This module is the single chokepoint for *price* data so we can later swap
in another provider (Polygon, Alpha Vantage, Tiingo) without touching the
rest of the project.
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .sources import Metric, make_metric

logger = logging.getLogger(__name__)

YF_SOURCE_NAME = "Yahoo Finance (via yfinance)"
YF_API_NAME = "yfinance"
YF_BASE_URL = "https://finance.yahoo.com/quote/{ticker}"


def _yf():
    """Lazy-import yfinance so unit tests can run without it installed."""
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "yfinance is required for market_data. Install with `pip install yfinance`."
        ) from exc
    return yf


def get_current_price(ticker: str) -> Metric:
    """Return the most recent close price as a ``Metric``.

    Falls back across `fast_info`, `info`, and the last 1d close.
    """
    yf = _yf()
    t = yf.Ticker(ticker)
    price: Optional[float] = None

    try:
        fast = getattr(t, "fast_info", None)
        if fast is not None:
            price = fast.get("last_price") or fast.get("lastPrice")
    except Exception:  # pragma: no cover - upstream flakiness
        price = None

    if price is None:
        try:
            hist = t.history(period="5d", auto_adjust=False)
            if not hist.empty:
                price = float(hist["Close"].dropna().iloc[-1])
        except Exception:  # pragma: no cover
            price = None

    return make_metric(
        name="current_price",
        value=float(price) if price is not None else None,
        source_name=YF_SOURCE_NAME,
        source_url=YF_BASE_URL.format(ticker=ticker),
        api_name=YF_API_NAME,
        notes="Most recent trade/last close.",
    )


def get_price_history(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Return a DataFrame of historical OHLCV data.

    Parameters
    ----------
    ticker: stock symbol.
    period: yfinance period string (e.g. ``"1mo"``, ``"6mo"``, ``"1y"``, ``"5y"``).
    interval: bar interval (default daily).
    """
    yf = _yf()
    t = yf.Ticker(ticker)
    try:
        hist = t.history(period=period, interval=interval, auto_adjust=False)
    except Exception as exc:  # pragma: no cover - upstream flakiness
        logger.warning("Price history fetch failed for %s: %s", ticker, exc)
        return pd.DataFrame()

    if hist is None or hist.empty:
        return pd.DataFrame()

    hist = hist.rename(columns=str.lower)
    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    return hist


def get_benchmark_history(
    benchmark: str = "SPY",
    period: str = "2y",
) -> pd.DataFrame:
    """Convenience wrapper that returns the benchmark's price history."""
    return get_price_history(benchmark, period=period)


def compute_technical_metrics(history: pd.DataFrame) -> dict[str, Metric]:
    """Compute a small set of technical-momentum metrics from a price history.

    Returns dict with ``return_1m``, ``return_3m``, ``return_6m``, ``return_12m``,
    ``volatility_1y``, ``sma_50_vs_200``, ``rsi_14``.  Values are ``None`` when
    there is insufficient history.
    """
    metrics: dict[str, Metric] = {}
    if history is None or history.empty or "close" not in history.columns:
        return metrics

    close = history["close"].dropna()

    def _pct_change_lookback(days: int) -> Optional[float]:
        if len(close) <= days:
            return None
        return float(close.iloc[-1] / close.iloc[-days - 1] - 1.0)

    horizons = {"return_1m": 21, "return_3m": 63, "return_6m": 126, "return_12m": 252}
    for name, n in horizons.items():
        metrics[name] = make_metric(
            name=name,
            value=_pct_change_lookback(n),
            source_name=YF_SOURCE_NAME,
            api_name=YF_API_NAME,
            notes=f"Trailing total return over ~{n} trading days.",
        )

    if len(close) > 30:
        daily_ret = close.pct_change().dropna()
        vol = float(daily_ret.tail(252).std() * np.sqrt(252)) if len(daily_ret) else None
    else:
        vol = None
    metrics["volatility_1y"] = make_metric(
        name="volatility_1y",
        value=vol,
        source_name=YF_SOURCE_NAME,
        api_name=YF_API_NAME,
        notes="Annualized stdev of daily returns over the trailing year.",
    )

    sma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else None
    sma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None
    sma_ratio: Optional[float]
    if sma50 is not None and sma200 is not None and sma200 != 0:
        sma_ratio = float(sma50 / sma200 - 1.0)
    else:
        sma_ratio = None
    metrics["sma_50_vs_200"] = make_metric(
        name="sma_50_vs_200",
        value=sma_ratio,
        source_name=YF_SOURCE_NAME,
        api_name=YF_API_NAME,
        notes="50-day SMA / 200-day SMA - 1. Positive = uptrend.",
    )

    rsi = _rsi(close, period=14)
    metrics["rsi_14"] = make_metric(
        name="rsi_14",
        value=float(rsi) if rsi is not None else None,
        source_name=YF_SOURCE_NAME,
        api_name=YF_API_NAME,
        notes="Relative Strength Index, 14-day.",
    )

    return metrics


def _rsi(close: pd.Series, period: int = 14) -> Optional[float]:
    """Standard Wilder RSI; returns the latest value or None."""
    if len(close) <= period:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace({0: np.nan})
    rsi = 100 - (100 / (1 + rs))
    val = rsi.dropna()
    if val.empty:
        return None
    return float(val.iloc[-1])


def benchmark_relative_performance(
    history: pd.DataFrame,
    benchmark_history: pd.DataFrame,
) -> dict[str, Metric]:
    """Compute relative-return-vs-benchmark metrics."""
    metrics: dict[str, Metric] = {}
    if history.empty or benchmark_history.empty:
        return metrics

    horizons = {"alpha_1m": 21, "alpha_3m": 63, "alpha_6m": 126, "alpha_12m": 252}
    for name, n in horizons.items():
        ticker_ret = _trailing_return(history["close"], n)
        bench_ret = _trailing_return(benchmark_history["close"], n)
        alpha = (
            float(ticker_ret - bench_ret)
            if ticker_ret is not None and bench_ret is not None
            else None
        )
        metrics[name] = make_metric(
            name=name,
            value=alpha,
            source_name=YF_SOURCE_NAME,
            api_name=YF_API_NAME,
            notes=f"Excess return vs benchmark over ~{n} trading days.",
        )
    return metrics


def _trailing_return(close: pd.Series, days: int) -> Optional[float]:
    close = close.dropna()
    if len(close) <= days:
        return None
    return float(close.iloc[-1] / close.iloc[-days - 1] - 1.0)


def fetch_many_histories(
    tickers: Iterable[str],
    period: str = "2y",
) -> dict[str, pd.DataFrame]:
    """Bulk-fetch histories for a list of tickers."""
    out: dict[str, pd.DataFrame] = {}
    for tk in tickers:
        out[tk] = get_price_history(tk, period=period)
    return out
