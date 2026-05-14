"""Compare a ticker's *current* valuation against its *historical* range.

The first prototype only has access to the latest fundamentals plus daily
prices, so we do the cleanest thing we can:

* If the data provider gives us a multi-year P/E or P/S series, use it.
* Otherwise we approximate the historical valuation envelope by walking
  daily prices and (when available) trailing EPS / revenue per share that
  yfinance exposes through quarterly statements.

When neither is available we still return a structured result that the
report can show as ``"insufficient history"`` rather than crashing.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from .sources import Metric, make_metric

logger = logging.getLogger(__name__)

YF_SOURCE_NAME = "Yahoo Finance (via yfinance)"
YF_API_NAME = "yfinance"


def _yf():
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("yfinance is required for valuation history.") from exc
    return yf


def historical_pe_series(
    ticker: str,
    price_history: pd.DataFrame,
    lookback_years: int = 5,
) -> Optional[pd.Series]:
    """Best-effort historical *trailing* P/E series.

    For each daily close we divide by the most recent reported TTM EPS as
    of that date.  Yahoo only gives us a few quarters of EPS through
    yfinance, so this is approximate but useful as a band.

    Returns ``None`` if we can't build at least 60 datapoints.
    """
    if price_history is None or price_history.empty or "close" not in price_history:
        return None

    yf = _yf()
    t = yf.Ticker(ticker)

    eps_series = _build_ttm_eps_series(t)
    if eps_series is None or eps_series.empty:
        return None

    close = price_history["close"].dropna()
    cutoff = close.index.max() - pd.Timedelta(days=int(365.25 * lookback_years))
    close = close[close.index >= cutoff]

    eps_aligned = eps_series.reindex(close.index, method="ffill")
    pe = close / eps_aligned.replace({0: np.nan})
    pe = pe.replace([np.inf, -np.inf], np.nan).dropna()

    if len(pe) < 60:
        return None
    return pe


def _build_ttm_eps_series(ticker_obj) -> Optional[pd.Series]:
    """Build a trailing-12-month EPS series from quarterly financials.

    Returns a Series indexed by quarter-end date, value = TTM diluted EPS.
    """
    try:
        income = ticker_obj.quarterly_income_stmt
    except Exception:  # pragma: no cover
        income = None

    if income is None or getattr(income, "empty", True):
        return None

    rows = {str(idx).strip().lower(): idx for idx in income.index}
    ni_key = (
        rows.get("net income")
        or rows.get("net income common stockholders")
        or rows.get("net income from continuing operations")
    )
    if ni_key is None:
        return None
    ni = income.loc[ni_key].dropna().sort_index()

    shares = None
    try:
        info = ticker_obj.info or {}
        shares = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
    except Exception:  # pragma: no cover
        shares = None
    if not shares:
        return None
    shares = float(shares)

    eps_q = ni / shares
    if len(eps_q) < 4:
        return None
    ttm = eps_q.rolling(4).sum().dropna()
    ttm.index = pd.to_datetime(ttm.index).tz_localize(None)
    return ttm


def compare_to_history(
    ticker: str,
    current_pe: Optional[float],
    price_history: pd.DataFrame,
    lookback_years: int = 5,
) -> dict[str, Metric]:
    """Return ``current_vs_history`` summary metrics.

    Output keys:
        pe_history_median, pe_history_p25, pe_history_p75,
        pe_percentile_today, pe_zscore_today, valuation_signal
    """
    out: dict[str, Metric] = {}

    pe_series = historical_pe_series(ticker, price_history, lookback_years=lookback_years)
    if pe_series is None or current_pe is None or current_pe <= 0:
        out["valuation_signal"] = make_metric(
            name="valuation_signal",
            value="insufficient_history",
            source_name=YF_SOURCE_NAME,
            api_name=YF_API_NAME,
            notes="Not enough historical EPS / price data to build a valuation band.",
        )
        return out

    median = float(pe_series.median())
    p25 = float(pe_series.quantile(0.25))
    p75 = float(pe_series.quantile(0.75))
    pct = float((pe_series <= current_pe).mean())  # 0..1
    std = float(pe_series.std()) or float("nan")
    z = float((current_pe - median) / std) if std and not np.isnan(std) else None

    if pct <= 0.25:
        signal = "cheap_vs_history"
    elif pct <= 0.50:
        signal = "below_average"
    elif pct <= 0.75:
        signal = "above_average"
    else:
        signal = "expensive_vs_history"

    common = dict(
        source_name=YF_SOURCE_NAME,
        api_name=YF_API_NAME,
        notes=f"Trailing P/E history over ~{lookback_years}y derived from yfinance quarterly EPS.",
    )

    out["pe_history_median"] = make_metric("pe_history_median", median, **common)
    out["pe_history_p25"] = make_metric("pe_history_p25", p25, **common)
    out["pe_history_p75"] = make_metric("pe_history_p75", p75, **common)
    out["pe_percentile_today"] = make_metric(
        "pe_percentile_today",
        pct,
        **common,
    )
    out["pe_zscore_today"] = make_metric(
        "pe_zscore_today",
        z,
        **common,
    )
    out["valuation_signal"] = make_metric(
        "valuation_signal",
        signal,
        **common,
    )
    return out
