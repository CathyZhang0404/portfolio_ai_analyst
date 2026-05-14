"""SEC EDGAR provider.

Pulls authoritative quarterly figures straight from companies' XBRL
filings.  Free, no key, but requires a polite ``User-Agent`` header per
SEC's fair-use policy (https://www.sec.gov/os/accessing-edgar-data).

We use two endpoints:

* ``https://www.sec.gov/files/company_tickers.json``
    Mapping of ticker -> CIK.  Cached on disk in ``data/.cache/``.
* ``https://data.sec.gov/api/xbrl/companyfacts/CIK<10-digit-padded>.json``
    Every concept (Revenues, NetIncomeLoss, etc.) the company has ever
    reported.

Coverage notes:

* US-listed only.  ADRs and foreign filers are spotty (e.g. NIO, IQ, MGA
  don't always have EDGAR coverage).
* ETFs (QQQ/SPY/TLT/ARKG) have no fundamentals here — we just skip.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .base import (
    FundamentalsSnapshot,
    ProviderError,
    ProviderUnavailable,
    canonical_ticker,
)

logger = logging.getLogger(__name__)

PROVIDER = "sec_edgar"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
DEFAULT_USER_AGENT = (
    "portfolio-ai-analyst/0.1 (research; "
    + os.environ.get("SEC_EDGAR_CONTACT", "contact@example.com")
    + ")"
)

# SEC asks for max 10 req/sec; we go conservative.
_MIN_INTERVAL_S = 0.2
_last_call_at: float = 0.0


def _http_get_json(url: str) -> dict:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover
        raise ProviderUnavailable("requests required for sec_edgar provider") from exc

    global _last_call_at
    delta = time.monotonic() - _last_call_at
    if delta < _MIN_INTERVAL_S:
        time.sleep(_MIN_INTERVAL_S - delta)
    _last_call_at = time.monotonic()

    try:
        resp = requests.get(
            url,
            timeout=20,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "application/json",
            },
        )
    except requests.exceptions.ProxyError as exc:
        raise ProviderUnavailable(f"SEC EDGAR blocked by proxy: {exc}") from exc
    except requests.exceptions.RequestException as exc:
        raise ProviderError(f"SEC EDGAR request failed: {exc}") from exc

    if resp.status_code == 403:
        raise ProviderUnavailable(
            "SEC EDGAR returned 403 - did you set a real contact in "
            "SEC_EDGAR_CONTACT env var? SEC requires a real email/UA."
        )
    if resp.status_code == 404:
        # ETFs and non-US filers don't have a CIK mapping. Quiet to keep
        # the log clean — cross_check.safe_fetch will downgrade further.
        raise ProviderUnavailable(
            "SEC EDGAR: ticker not in CIK map (ETF or non-US filer)"
        )
    if resp.status_code != 200:
        raise ProviderError(f"SEC EDGAR HTTP {resp.status_code}")
    try:
        return resp.json()
    except Exception as exc:  # pragma: no cover
        raise ProviderError(f"SEC EDGAR JSON parse failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Ticker -> CIK mapping (cached on disk so we only download once a week).
# ---------------------------------------------------------------------------

def _cache_dir() -> Path:
    root = Path(__file__).resolve().parent.parent.parent / "data" / ".cache"
    root.mkdir(parents=True, exist_ok=True)
    return root


_TICKER_MAP_CACHE: Optional[dict[str, int]] = None


def _load_ticker_to_cik() -> dict[str, int]:
    global _TICKER_MAP_CACHE
    if _TICKER_MAP_CACHE is not None:
        return _TICKER_MAP_CACHE

    cache_path = _cache_dir() / "sec_ticker_to_cik.json"
    if cache_path.exists():
        age_days = (time.time() - cache_path.stat().st_mtime) / 86400.0
        if age_days < 7:
            with cache_path.open() as f:
                _TICKER_MAP_CACHE = {k: int(v) for k, v in json.load(f).items()}
                return _TICKER_MAP_CACHE

    data = _http_get_json(TICKER_MAP_URL)
    # company_tickers.json is dict keyed by row index, each value has cik_str + ticker.
    mapping: dict[str, int] = {}
    if isinstance(data, dict):
        rows = data.values()
    else:
        rows = data
    for row in rows:
        try:
            t = str(row["ticker"]).upper()
            cik = int(row["cik_str"])
            mapping[t] = cik
        except (KeyError, TypeError, ValueError):
            continue
    with cache_path.open("w") as f:
        json.dump(mapping, f)
    _TICKER_MAP_CACHE = mapping
    return mapping


# ---------------------------------------------------------------------------
# Concept extraction
# ---------------------------------------------------------------------------

# Concepts to pull. Most are US-GAAP; some companies use IFRS variants.
_CONCEPTS = {
    "revenues": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss",),
    "operating_income": ("OperatingIncomeLoss",),
    "gross_profit": ("GrossProfit",),
    "eps_basic": ("EarningsPerShareBasic",),
    "eps_diluted": ("EarningsPerShareDiluted",),
    "total_assets": ("Assets",),
    "total_equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "total_debt": ("LongTermDebt", "LongTermDebtNoncurrent"),
    "cash_from_ops": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
}


def _latest_annual_value(facts: dict, tags: tuple[str, ...]) -> Optional[tuple[float, str]]:
    """Return (value, fiscal_year_end_date) for the most recent 10-K filing."""
    us_gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    for tag in tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        units = node.get("units") or {}
        # Try USD first, then any unit (some companies report in JPY/EUR).
        for unit in ("USD", "shares", "USD/shares", *list(units.keys())):
            if unit not in units:
                continue
            entries = units[unit]
            # 10-K with fy reported
            annuals = [e for e in entries if e.get("form") == "10-K" and e.get("fp") == "FY"]
            annuals.sort(key=lambda e: e.get("end", ""), reverse=True)
            if annuals:
                return float(annuals[0]["val"]), annuals[0].get("end", "")
    return None


def _ttm_value(facts: dict, tags: tuple[str, ...]) -> Optional[tuple[float, str]]:
    """Sum of the 4 most recent quarterly values.

    For most income statement / cash flow concepts this is the TTM figure.
    """
    us_gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    for tag in tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        for unit, entries in (node.get("units") or {}).items():
            if unit not in ("USD", "shares", "USD/shares"):
                continue
            # Quarterly form is 10-Q, fp Q1/Q2/Q3/FY, frame ~3 months long.
            quarters = [
                e
                for e in entries
                if e.get("form") in ("10-Q", "10-K")
                and e.get("fp") in ("Q1", "Q2", "Q3", "FY")
            ]
            if not quarters:
                continue
            quarters.sort(key=lambda e: e.get("end", ""), reverse=True)
            # Take the 4 most recent unique quarters
            seen_ends: set[str] = set()
            chosen: list[dict] = []
            for e in quarters:
                end = e.get("end", "")
                if end in seen_ends:
                    continue
                seen_ends.add(end)
                chosen.append(e)
                if len(chosen) == 4:
                    break
            if len(chosen) < 4:
                # Fall back to latest annual
                latest = _latest_annual_value(facts, (tag,))
                if latest:
                    return latest
                continue
            total = sum(float(e["val"]) for e in chosen)
            return total, chosen[0].get("end", "")
    return None


def get_fundamentals(ticker: str) -> FundamentalsSnapshot:
    """Return a derived fundamentals snapshot from SEC filings.

    Raises ``ProviderError`` if the ticker is not found on EDGAR (e.g. ADR
    that doesn't file XBRL, ETF, foreign-only listing).
    """
    t = canonical_ticker(ticker)
    cik_map = _load_ticker_to_cik()
    if t not in cik_map:
        raise ProviderError(f"{t}: not in SEC EDGAR ticker map (non-US filer?)")
    cik = cik_map[t]

    facts = _http_get_json(FACTS_URL.format(cik=cik))

    values: dict = {}

    def _get(name: str, ttm: bool = True) -> Optional[float]:
        tags = _CONCEPTS.get(name)
        if not tags:
            return None
        res = _ttm_value(facts, tags) if ttm else _latest_annual_value(facts, tags)
        return res[0] if res else None

    revenues = _get("revenues")
    net_income = _get("net_income")
    operating_income = _get("operating_income")
    gross_profit = _get("gross_profit")
    cash_ops = _get("cash_from_ops")
    capex = _get("capex")
    total_equity = _get("total_equity", ttm=False)
    total_assets = _get("total_assets", ttm=False)
    total_debt = _get("total_debt", ttm=False)

    if revenues and gross_profit is not None:
        values["gross_margin"] = gross_profit / revenues
    if revenues and operating_income is not None:
        values["operating_margin"] = operating_income / revenues
    if revenues and net_income is not None:
        values["profit_margin"] = net_income / revenues
    if total_equity and net_income is not None and total_equity != 0:
        values["return_on_equity"] = net_income / total_equity
    if total_assets and net_income is not None and total_assets != 0:
        values["return_on_assets"] = net_income / total_assets
    if total_debt is not None and total_equity and total_equity != 0:
        values["debt_to_equity"] = total_debt / total_equity
    if cash_ops is not None:
        values["operating_cash_flow"] = cash_ops
        if capex is not None:
            values["free_cash_flow"] = cash_ops - capex

    entity = facts.get("entityName")
    if entity:
        values["short_name"] = entity
    # SIC code -> sector (rough); leave blank if unavailable.
    # (SEC company-facts JSON doesn't include SIC by default; would need a
    # second endpoint call. Skipped here.)

    return FundamentalsSnapshot(
        ticker=t,
        provider=PROVIDER,
        values=values,
        source_url=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
    )
