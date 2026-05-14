"""Fetch / structure valuation and quality fundamentals.

Today's prototype reads from ``yfinance``'s ``Ticker.info`` (and a couple
of related endpoints).  Every value is wrapped in a :class:`Metric` so the
provenance shows up in the final report and the Streamlit app.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .sources import Metric, make_metric

logger = logging.getLogger(__name__)

YF_SOURCE_NAME = "Yahoo Finance (via yfinance)"
YF_API_NAME = "yfinance"
YF_BASE_URL = "https://finance.yahoo.com/quote/{ticker}"


def _yf():
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "yfinance is required for fundamentals. `pip install yfinance`."
        ) from exc
    return yf


def _safe_get(info: dict, *keys: str) -> Any:
    """Return the first non-None / non-NaN value among keys."""
    for k in keys:
        if k not in info:
            continue
        v = info.get(k)
        if v is None:
            continue
        # yfinance sometimes returns "Infinity" or NaN-like strings
        if isinstance(v, float) and (v != v):  # NaN check
            continue
        return v
    return None


# Canonical metric name -> list of yfinance ``info`` keys to try, plus notes.
_METRIC_MAP: dict[str, dict[str, Any]] = {
    "trailing_pe": {
        "keys": ["trailingPE"],
        "notes": "Price / trailing 12-month EPS.",
    },
    "forward_pe": {
        "keys": ["forwardPE"],
        "notes": "Price / forward 12-month EPS estimate.",
    },
    "peg_ratio": {
        "keys": ["pegRatio", "trailingPegRatio"],
        "notes": "PE / EPS growth.  <1 ~ cheap relative to growth.",
    },
    "price_to_sales": {
        "keys": ["priceToSalesTrailing12Months"],
        "notes": "Price / TTM revenue.",
    },
    "price_to_book": {
        "keys": ["priceToBook"],
        "notes": "Price / book value per share.",
    },
    "ev_to_ebitda": {
        "keys": ["enterpriseToEbitda"],
        "notes": "Enterprise Value / EBITDA.",
    },
    "ev_to_revenue": {
        "keys": ["enterpriseToRevenue"],
        "notes": "Enterprise Value / TTM revenue.",
    },
    "revenue_growth": {
        "keys": ["revenueGrowth"],
        "notes": "Most recent YoY revenue growth (decimal, 0.10 = 10%).",
    },
    "earnings_growth": {
        "keys": ["earningsGrowth", "earningsQuarterlyGrowth"],
        "notes": "EPS growth (decimal).",
    },
    "gross_margin": {
        "keys": ["grossMargins"],
        "notes": "Gross profit / revenue (decimal).",
    },
    "operating_margin": {
        "keys": ["operatingMargins"],
        "notes": "Operating income / revenue (decimal).",
    },
    "profit_margin": {
        "keys": ["profitMargins"],
        "notes": "Net income / revenue (decimal).",
    },
    "return_on_equity": {
        "keys": ["returnOnEquity"],
        "notes": "Net income / shareholders' equity (decimal).",
    },
    "return_on_assets": {
        "keys": ["returnOnAssets"],
        "notes": "Net income / total assets (decimal).",
    },
    "debt_to_equity": {
        "keys": ["debtToEquity"],
        "notes": "Total debt / shareholders' equity. yfinance reports as %.",
    },
    "current_ratio": {
        "keys": ["currentRatio"],
        "notes": "Current assets / current liabilities.",
    },
    "free_cash_flow": {
        "keys": ["freeCashflow"],
        "notes": "TTM free cash flow in reporting currency.",
    },
    "operating_cash_flow": {
        "keys": ["operatingCashflow"],
        "notes": "TTM cash from operations.",
    },
    "market_cap": {
        "keys": ["marketCap"],
        "notes": "Market capitalization.",
    },
    "beta": {
        "keys": ["beta"],
        "notes": "5Y monthly beta vs market.",
    },
    "dividend_yield": {
        "keys": ["dividendYield", "trailingAnnualDividendYield"],
        "notes": "Trailing dividend yield (decimal).",
    },
}


def fetch_info(ticker: str) -> dict:
    """Return the raw ``yfinance.Ticker(ticker).info`` dict (best-effort)."""
    yf = _yf()
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception as exc:  # pragma: no cover
        logger.warning("yfinance .info failed for %s: %s", ticker, exc)
        info = {}
    return info


def get_fundamentals(ticker: str, info: Optional[dict] = None) -> dict[str, Metric]:
    """Return a dict of canonical fundamentals as ``Metric`` objects.

    Pass an existing ``info`` dict if you've already fetched it (avoids a
    second network round-trip).
    """
    if info is None:
        info = fetch_info(ticker)

    url = YF_BASE_URL.format(ticker=ticker)
    out: dict[str, Metric] = {}

    for name, spec in _METRIC_MAP.items():
        raw = _safe_get(info, *spec["keys"])
        out[name] = make_metric(
            name=name,
            value=_normalize_value(name, raw),
            source_name=YF_SOURCE_NAME,
            source_url=url,
            api_name=YF_API_NAME,
            notes=spec.get("notes"),
        )

    out["sector"] = make_metric(
        name="sector",
        value=_safe_get(info, "sector"),
        source_name=YF_SOURCE_NAME,
        source_url=url,
        api_name=YF_API_NAME,
    )
    out["industry"] = make_metric(
        name="industry",
        value=_safe_get(info, "industry"),
        source_name=YF_SOURCE_NAME,
        source_url=url,
        api_name=YF_API_NAME,
    )
    out["short_name"] = make_metric(
        name="short_name",
        value=_safe_get(info, "shortName", "longName"),
        source_name=YF_SOURCE_NAME,
        source_url=url,
        api_name=YF_API_NAME,
    )
    return out


def _normalize_value(name: str, raw: Any) -> Any:
    """Light type normalization for a few yfinance quirks."""
    if raw is None:
        return None
    # yfinance reports debt/equity as a percentage (e.g. 120 for 1.2x).
    # Normalize to a ratio for easier comparison.
    if name == "debt_to_equity":
        try:
            return float(raw) / 100.0
        except (TypeError, ValueError):
            return None
    if isinstance(raw, (int, float)):
        return float(raw)
    return raw


def fundamental_quality_inputs(metrics: dict[str, Metric]) -> dict[str, float]:
    """Pull the *raw numeric* fundamental values out of a Metric dict.

    Used by ``scoring.py`` so the scoring layer doesn't need to know how
    Metric is structured.
    """
    keys = (
        "trailing_pe",
        "forward_pe",
        "peg_ratio",
        "price_to_sales",
        "ev_to_ebitda",
        "revenue_growth",
        "earnings_growth",
        "gross_margin",
        "operating_margin",
        "profit_margin",
        "return_on_equity",
        "return_on_assets",
        "debt_to_equity",
        "current_ratio",
        "free_cash_flow",
        "beta",
        "market_cap",
    )
    out: dict[str, float] = {}
    for k in keys:
        m = metrics.get(k)
        if m is not None and isinstance(m.value, (int, float)):
            out[k] = float(m.value)
    return out
