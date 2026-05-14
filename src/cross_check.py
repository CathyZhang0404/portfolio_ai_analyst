"""Cross-source reconciliation.

The system pulls the same metric from several providers (yfinance,
Finnhub, SEC EDGAR, Stooq) and stores them side-by-side.  Each metric ends
up as a :class:`ConsensusMetric` which knows:

* the **chosen** value (usually median of the agreeing sources)
* every provider's raw value
* a ``disagreement_pct`` score
* a free-text ``warning`` when the providers disagreed by more than the
  per-metric tolerance (e.g. >2% on prices, >15% on PE).

The report writer surfaces these warnings.  The scoring layer treats the
chosen value the same way it did before.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Optional

import pandas as pd

from .providers.base import (
    FundamentalsSnapshot,
    PriceQuote,
    ProviderError,
    ProviderUnavailable,
)
from .sources import Metric, make_metric

logger = logging.getLogger(__name__)


# Per-metric relative tolerance.  Anything beyond this triggers a warning.
TOLERANCE_DEFAULT = 0.10
TOLERANCE: dict[str, float] = {
    "current_price": 0.02,
    "trailing_pe": 0.15,
    "forward_pe": 0.15,
    "peg_ratio": 0.25,
    "price_to_sales": 0.15,
    "price_to_book": 0.15,
    "ev_to_ebitda": 0.20,
    "revenue_growth": 0.20,
    "earnings_growth": 0.25,
    "gross_margin": 0.05,
    "operating_margin": 0.05,
    "profit_margin": 0.05,
    "return_on_equity": 0.10,
    "return_on_assets": 0.10,
    "debt_to_equity": 0.20,
    "free_cash_flow": 0.20,
    "operating_cash_flow": 0.15,
    "market_cap": 0.05,
}


@dataclass
class ConsensusMetric:
    """A metric pulled from multiple sources.

    ``per_source`` maps provider name -> raw value.  ``value`` is the
    "best" choice (median of numeric agreement; first non-null otherwise).
    ``warning`` is non-empty when the providers materially disagreed.
    """

    name: str
    value: Any
    per_source: dict[str, Any] = field(default_factory=dict)
    chosen_source: Optional[str] = None
    disagreement_pct: Optional[float] = None
    warning: Optional[str] = None
    tolerance: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def to_metric(self, source_url_map: Optional[dict[str, str]] = None) -> Metric:
        """Convert to a `Metric` for report/source tracking."""
        chosen = self.chosen_source or "consensus"
        url = (source_url_map or {}).get(chosen)
        sources_seen = ", ".join(sorted(self.per_source.keys()))
        note = f"Sources: {sources_seen}"
        if self.warning:
            note += f". WARNING: {self.warning}"
        return make_metric(
            name=self.name,
            value=self.value,
            source_name=f"consensus ({chosen})",
            api_name=chosen,
            source_url=url,
            notes=note,
        )


def reconcile(
    name: str,
    per_source: dict[str, Any],
    tolerance: Optional[float] = None,
) -> ConsensusMetric:
    """Reduce a per-source dict into a single :class:`ConsensusMetric`."""
    tol = tolerance if tolerance is not None else TOLERANCE.get(name, TOLERANCE_DEFAULT)
    # Drop None / NaN / non-finite values for numeric reconciliation.
    cleaned: dict[str, float] = {}
    string_vals: dict[str, str] = {}
    for src, raw in per_source.items():
        if raw is None:
            continue
        if isinstance(raw, (int, float)) and raw == raw and abs(raw) < 1e18:
            cleaned[src] = float(raw)
        elif isinstance(raw, str) and raw.strip():
            string_vals[src] = raw.strip()

    if cleaned:
        median = statistics.median(cleaned.values())
        # disagreement_pct = max relative deviation from median
        denom = abs(median) if abs(median) > 1e-9 else 1.0
        deviations = [abs(v - median) / denom for v in cleaned.values()]
        max_dev = max(deviations) if deviations else 0.0

        # Pick the source whose value is closest to the median.
        chosen_src = min(cleaned.keys(), key=lambda s: abs(cleaned[s] - median))
        chosen_val = cleaned[chosen_src]

        warning: Optional[str] = None
        if len(cleaned) >= 2 and max_dev > tol:
            warning = (
                f"providers disagree on {name}: "
                + ", ".join(f"{s}={v:.4g}" for s, v in cleaned.items())
                + f" (max deviation {max_dev * 100:.1f}% > tolerance {tol * 100:.1f}%)"
            )

        return ConsensusMetric(
            name=name,
            value=chosen_val,
            per_source=cleaned,
            chosen_source=chosen_src,
            disagreement_pct=max_dev,
            warning=warning,
            tolerance=tol,
        )

    if string_vals:
        # Pick the first; flag if they disagree.
        values_set = set(string_vals.values())
        warning = None
        if len(values_set) > 1:
            warning = (
                f"providers disagree on {name}: "
                + ", ".join(f"{s}={v!r}" for s, v in string_vals.items())
            )
        chosen_src, chosen_val = next(iter(string_vals.items()))
        return ConsensusMetric(
            name=name,
            value=chosen_val,
            per_source=string_vals,
            chosen_source=chosen_src,
            disagreement_pct=None,
            warning=warning,
            tolerance=tol,
        )

    return ConsensusMetric(
        name=name,
        value=None,
        per_source={},
        chosen_source=None,
        disagreement_pct=None,
        warning=None,
        tolerance=tol,
    )


# ---------------------------------------------------------------------------
# High-level orchestration
# ---------------------------------------------------------------------------

# Metrics we cross-check (the ones the scorer + report look at).
RECONCILED_FUNDAMENTAL_KEYS = (
    "trailing_pe",
    "forward_pe",
    "peg_ratio",
    "price_to_sales",
    "price_to_book",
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
    "operating_cash_flow",
    "market_cap",
    "beta",
    "dividend_yield",
    "sector",
    "industry",
    "short_name",
)


@dataclass
class CrossSourceFundamentals:
    """All fundamentals across providers + reconciled view."""

    ticker: str
    per_provider: dict[str, FundamentalsSnapshot] = field(default_factory=dict)
    reconciled: dict[str, ConsensusMetric] = field(default_factory=dict)

    @property
    def provider_status(self) -> dict[str, str]:
        return {
            p: f"{len(snap.values)} fields" for p, snap in self.per_provider.items()
        }

    def consensus_value(self, key: str) -> Any:
        cm = self.reconciled.get(key)
        return cm.value if cm else None

    def warnings(self) -> list[str]:
        return [cm.warning for cm in self.reconciled.values() if cm.warning]


def reconcile_fundamentals(
    ticker: str,
    snapshots: Iterable[FundamentalsSnapshot],
) -> CrossSourceFundamentals:
    """Build a :class:`CrossSourceFundamentals` from N provider snapshots."""
    per_provider: dict[str, FundamentalsSnapshot] = {}
    for s in snapshots:
        if s is None:
            continue
        per_provider[s.provider] = s

    reconciled: dict[str, ConsensusMetric] = {}
    for key in RECONCILED_FUNDAMENTAL_KEYS:
        per_source = {p: snap.get(key) for p, snap in per_provider.items() if snap.get(key) is not None}
        if per_source:
            reconciled[key] = reconcile(key, per_source)
    return CrossSourceFundamentals(
        ticker=ticker, per_provider=per_provider, reconciled=reconciled
    )


def reconcile_prices(
    ticker: str,
    quotes: Iterable[PriceQuote],
) -> ConsensusMetric:
    """Reduce a list of :class:`PriceQuote` to a single consensus price."""
    per_source: dict[str, float] = {}
    for q in quotes:
        if q is None or q.price is None:
            continue
        per_source[q.provider] = float(q.price)
    return reconcile("current_price", per_source)


# ---------------------------------------------------------------------------
# Provider invocation helpers (wrap try/except + ProviderUnavailable)
# ---------------------------------------------------------------------------

def safe_fetch(
    label: str,
    fn,
    *args,
    **kwargs,
):
    """Run a provider call, returning None on ``ProviderError``/``Unavailable``."""
    try:
        return fn(*args, **kwargs)
    except ProviderUnavailable as exc:
        logger.info("%s skipped: %s", label, exc)
    except ProviderError as exc:
        logger.warning("%s failed: %s", label, exc)
    except Exception as exc:  # pragma: no cover
        logger.warning("%s unexpected error: %s", label, exc, exc_info=True)
    return None
