"""Pluggable market-data / fundamentals providers.

Each provider exposes a subset of these capabilities:

* ``get_quote(ticker)``               -> :class:`PriceQuote`
* ``get_price_history(ticker, ...)``  -> ``pandas.DataFrame``  (cols: open/high/low/close/volume)
* ``get_fundamentals(ticker)``        -> :class:`FundamentalsSnapshot`
* ``get_news(ticker, ...)``           -> ``list[NewsItem]`` + aggregate sentiment

Providers may legitimately raise ``ProviderUnavailable`` when a key is missing,
or ``ProviderError`` for transient failures.  Callers should fall back.
"""

from .base import (
    FundamentalsSnapshot,
    PriceQuote,
    ProviderError,
    ProviderUnavailable,
    canonical_ticker,
)

__all__ = [
    "FundamentalsSnapshot",
    "PriceQuote",
    "ProviderError",
    "ProviderUnavailable",
    "canonical_ticker",
]
