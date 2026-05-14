"""Common data types shared by every provider.

Keeping these light and string-typed (instead of inheriting ``Metric`` from
``sources.py``) so each provider can build its own ``Metric`` objects with
the right ``source_name`` / ``source_url`` / ``api_name``.  The cross-check
layer is what stitches them back into ``Metric`` form.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


class ProviderError(RuntimeError):
    """Generic transient/HTTP/parse failure from a provider."""


class ProviderUnavailable(ProviderError):
    """Raised when a provider can't run (missing key, sandbox block, etc.)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class PriceQuote:
    """A point-in-time quote.

    ``price`` is the most recent trade/last close that the provider knows
    about.  ``as_of`` is the timestamp from the provider, if any.
    """

    ticker: str
    price: Optional[float]
    currency: Optional[str] = "USD"
    as_of: Optional[str] = None
    provider: str = "unknown"
    source_url: Optional[str] = None
    retrieval_date: str = field(default_factory=_utc_now)
    raw: dict = field(default_factory=dict)


@dataclass
class FundamentalsSnapshot:
    """A flat dict of normalized fundamentals.

    Each provider populates whichever keys it can.  The cross-check layer
    reconciles them, so it is OK to leave most fields ``None``.

    Canonical keys (match the rest of the codebase):

    ``trailing_pe``, ``forward_pe``, ``peg_ratio``,
    ``price_to_sales``, ``price_to_book``,
    ``ev_to_ebitda``, ``ev_to_revenue``,
    ``revenue_growth``, ``earnings_growth``,
    ``gross_margin``, ``operating_margin``, ``profit_margin``,
    ``return_on_equity``, ``return_on_assets``,
    ``debt_to_equity``, ``current_ratio``,
    ``free_cash_flow``, ``operating_cash_flow``,
    ``market_cap``, ``beta``, ``dividend_yield``,
    ``sector``, ``industry``, ``short_name``.
    """

    ticker: str
    provider: str
    values: dict = field(default_factory=dict)
    source_url: Optional[str] = None
    retrieval_date: str = field(default_factory=_utc_now)

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def canonical_ticker(ticker: str) -> str:
    """Stooq / EDGAR / etc. expect different ticker formats.

    Here we just keep the basic normalization (uppercase, strip).  Each
    provider can layer extra rewrites (Stooq wants ``aapl.us``).
    """
    return ticker.strip().upper()
