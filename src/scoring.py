"""Composite scoring + action-label engine.

The scorer produces a 0-100 ``composite_score`` and one of these action
labels:

* ``"Core Long-Term Hold"``
* ``"Hold"``
* ``"Hold but Do Not Add"``
* ``"Trim Candidate"``
* ``"Sell Candidate"``

Six sub-scores feed in with default weights (configurable):

* ``fundamental_quality``    weight 0.20
* ``growth_outlook``         weight 0.15
* ``valuation_attractiveness`` weight 0.20
* ``news_sentiment``         weight 0.10
* ``technical_momentum``     weight 0.20
* ``concentration_risk``     weight 0.15  (lower is better, score inverted)

Every sub-score is on a 0-100 scale.  When inputs are missing we use a
neutral 50 so a single missing field doesn't dominate the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

DEFAULT_WEIGHTS: dict[str, float] = {
    "fundamental_quality": 0.20,
    "growth_outlook": 0.15,
    "valuation_attractiveness": 0.20,
    "news_sentiment": 0.10,
    "technical_momentum": 0.20,
    "concentration_risk": 0.15,
}

NEUTRAL = 50.0


@dataclass
class ScoreBreakdown:
    """Container for sub-scores + the rolled-up composite + action label."""

    ticker: str
    sub_scores: dict[str, float] = field(default_factory=dict)
    composite_score: float = 0.0
    action_label: str = "Hold"
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "sub_scores": self.sub_scores,
            "composite_score": self.composite_score,
            "action_label": self.action_label,
            "rationale": self.rationale,
        }


# ---------------------------------------------------------------------------
# Sub-score functions (each returns 0..100, higher = better)
# ---------------------------------------------------------------------------

def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def score_fundamental_quality(f: Mapping[str, float]) -> tuple[float, list[str]]:
    """Quality = margins + returns - leverage."""
    if not f:
        return NEUTRAL, ["No fundamentals available; defaulting to neutral."]
    pieces: list[float] = []
    notes: list[str] = []

    gm = f.get("gross_margin")
    if gm is not None:
        pieces.append(_clip(gm * 200))  # 50% gross margin -> 100
        notes.append(f"Gross margin {gm * 100:.1f}%.")

    om = f.get("operating_margin")
    if om is not None:
        pieces.append(_clip((om + 0.05) * 400))  # 20% op margin -> 100
        notes.append(f"Operating margin {om * 100:.1f}%.")

    roe = f.get("return_on_equity")
    if roe is not None:
        pieces.append(_clip(roe * 333))  # 30% ROE -> 100
        notes.append(f"ROE {roe * 100:.1f}%.")

    de = f.get("debt_to_equity")
    if de is not None:
        # Convert debt-to-equity into a 0..100 quality score where 0x=>100, 2x=>0.
        pieces.append(_clip(100 - de * 50))
        notes.append(f"Debt/equity {de:.2f}x.")

    fcf = f.get("free_cash_flow")
    mcap = f.get("market_cap")
    if fcf is not None and mcap and mcap > 0:
        fcf_yield = fcf / mcap
        pieces.append(_clip((fcf_yield + 0.02) * 1000))  # 8% FCF yield -> 100
        notes.append(f"FCF yield {fcf_yield * 100:.2f}%.")

    if not pieces:
        return NEUTRAL, ["No quality inputs; defaulting to neutral."]
    return sum(pieces) / len(pieces), notes


def score_growth_outlook(f: Mapping[str, float]) -> tuple[float, list[str]]:
    """Growth = revenue growth + earnings growth (forward-looking)."""
    if not f:
        return NEUTRAL, ["No growth data."]
    pieces: list[float] = []
    notes: list[str] = []

    rg = f.get("revenue_growth")
    if rg is not None:
        pieces.append(_clip((rg + 0.05) * 400))  # 20% growth -> 100
        notes.append(f"Revenue growth {rg * 100:.1f}%.")

    eg = f.get("earnings_growth")
    if eg is not None:
        pieces.append(_clip((eg + 0.05) * 333))  # 25% EPS growth -> 100
        notes.append(f"Earnings growth {eg * 100:.1f}%.")

    if not pieces:
        return NEUTRAL, ["No growth inputs."]
    return sum(pieces) / len(pieces), notes


def score_valuation_attractiveness(
    f: Mapping[str, float],
    valuation_signal: Optional[str] = None,
    pe_percentile_today: Optional[float] = None,
) -> tuple[float, list[str]]:
    """Cheaper-than-history wins.

    We blend three things when available:
      1. The ``valuation_signal`` from ``valuation.compare_to_history``.
      2. The ``pe_percentile_today`` (0..1, lower=cheaper).
      3. PEG ratio (<1 = attractive).
    """
    pieces: list[float] = []
    notes: list[str] = []

    if valuation_signal:
        sig_score = {
            "cheap_vs_history": 90,
            "below_average": 70,
            "above_average": 35,
            "expensive_vs_history": 15,
            "insufficient_history": NEUTRAL,
        }.get(valuation_signal, NEUTRAL)
        pieces.append(sig_score)
        notes.append(f"Valuation signal: {valuation_signal.replace('_', ' ')}.")

    if pe_percentile_today is not None:
        # Lower percentile (cheaper) => higher score.
        pieces.append(_clip((1 - pe_percentile_today) * 100))
        notes.append(f"PE at {pe_percentile_today * 100:.0f}th percentile of own history.")

    peg = f.get("peg_ratio")
    if peg is not None and peg > 0:
        # PEG of 1 -> 60, PEG of 0.5 -> 90, PEG of 2 -> 30.
        pieces.append(_clip(110 - peg * 50))
        notes.append(f"PEG {peg:.2f}.")

    fpe = f.get("forward_pe")
    if fpe is not None and fpe > 0:
        # 15x fwd PE => 70, 30x => 40, 50x => 10.
        pieces.append(_clip(100 - (fpe - 5) * 2))
        notes.append(f"Forward PE {fpe:.1f}.")

    if not pieces:
        return NEUTRAL, ["No valuation inputs."]
    return sum(pieces) / len(pieces), notes


def score_news_sentiment(
    aggregate_sentiment: Optional[float],
    n_articles: int,
) -> tuple[float, list[str]]:
    """Map sentiment in [-1, +1] to a 0..100 score."""
    if aggregate_sentiment is None:
        return NEUTRAL, ["No sentiment available; placeholder neutral."]
    raw = (aggregate_sentiment + 1.0) / 2.0 * 100.0
    confidence_penalty = 0
    if n_articles < 3:
        confidence_penalty = (3 - n_articles) * 5  # small penalty when thin
    return _clip(raw - confidence_penalty), [
        f"Aggregate sentiment {aggregate_sentiment:+.2f} over {n_articles} article(s)."
    ]


def score_technical_momentum(
    return_1m: Optional[float],
    return_3m: Optional[float],
    return_6m: Optional[float],
    sma_50_vs_200: Optional[float],
    rsi_14: Optional[float],
) -> tuple[float, list[str]]:
    """Trend + RSI based momentum score."""
    pieces: list[float] = []
    notes: list[str] = []

    for label, val, span in (
        ("1m", return_1m, 0.10),
        ("3m", return_3m, 0.15),
        ("6m", return_6m, 0.25),
    ):
        if val is None:
            continue
        pieces.append(_clip((val / span + 1.0) / 2.0 * 100))
        notes.append(f"{label} return {val * 100:+.1f}%.")

    if sma_50_vs_200 is not None:
        pieces.append(_clip((sma_50_vs_200 + 0.05) * 500))
        notes.append(f"50d/200d SMA delta {sma_50_vs_200 * 100:+.1f}%.")

    if rsi_14 is not None:
        # Sweet-spot RSI is 50-65: trend up, not overbought.
        if rsi_14 >= 70:
            piece = 30  # overbought
        elif rsi_14 <= 30:
            piece = 30  # oversold = momentum bad even if mean-revert is possible
        else:
            piece = 50 + (rsi_14 - 50) * 1.0
        pieces.append(_clip(piece))
        notes.append(f"RSI(14) {rsi_14:.0f}.")

    if not pieces:
        return NEUTRAL, ["No momentum data."]
    return sum(pieces) / len(pieces), notes


def score_concentration_risk(
    weight: float,
    portfolio_hhi: float,
    n_positions: int,
) -> tuple[float, list[str]]:
    """*Higher score = lower risk.*

    A position is risky when it is a large fraction of the book OR when the
    book is highly concentrated overall.
    """
    notes = []
    # Penalize the position's own weight: 5% -> 80, 15% -> 40, 30% -> 0.
    weight_score = _clip(100 - weight * 333)
    notes.append(f"Position weight {weight * 100:.1f}%.")

    # Penalize portfolio HHI: 0.10 (~10 even names) -> 80; 0.30 -> 30.
    hhi_score = _clip(100 - portfolio_hhi * 250)
    notes.append(f"Portfolio HHI {portfolio_hhi:.2f} across {n_positions} position(s).")

    return (weight_score + hhi_score) / 2.0, notes


# ---------------------------------------------------------------------------
# Composite + label
# ---------------------------------------------------------------------------

def composite_score(
    ticker: str,
    fundamentals: Mapping[str, float],
    valuation: Mapping[str, object],
    momentum: Mapping[str, Optional[float]],
    news: Mapping[str, object],
    portfolio_context: Mapping[str, float],
    weights: Optional[Mapping[str, float]] = None,
) -> ScoreBreakdown:
    """Build the full :class:`ScoreBreakdown` for one ticker.

    Parameters
    ----------
    fundamentals
        Output of ``fundamentals.fundamental_quality_inputs(...)``.
    valuation
        Dict with ``valuation_signal`` and ``pe_percentile_today`` (raw
        numeric values, not Metric objects).
    momentum
        Dict with ``return_1m``, ``return_3m``, ``return_6m``,
        ``sma_50_vs_200``, ``rsi_14``.
    news
        Dict with ``aggregate_sentiment`` and ``n_articles``.
    portfolio_context
        Dict with ``weight``, ``hhi``, ``n_positions``.
    """
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)

    fq, fq_notes = score_fundamental_quality(fundamentals)
    go, go_notes = score_growth_outlook(fundamentals)
    va, va_notes = score_valuation_attractiveness(
        fundamentals,
        valuation_signal=valuation.get("valuation_signal"),
        pe_percentile_today=valuation.get("pe_percentile_today"),
    )
    ns, ns_notes = score_news_sentiment(
        news.get("aggregate_sentiment"),
        int(news.get("n_articles") or 0),
    )
    tm, tm_notes = score_technical_momentum(
        momentum.get("return_1m"),
        momentum.get("return_3m"),
        momentum.get("return_6m"),
        momentum.get("sma_50_vs_200"),
        momentum.get("rsi_14"),
    )
    cr, cr_notes = score_concentration_risk(
        weight=float(portfolio_context.get("weight", 0.0)),
        portfolio_hhi=float(portfolio_context.get("hhi", 0.0)),
        n_positions=int(portfolio_context.get("n_positions", 1)),
    )

    sub: dict[str, float] = {
        "fundamental_quality": fq,
        "growth_outlook": go,
        "valuation_attractiveness": va,
        "news_sentiment": ns,
        "technical_momentum": tm,
        "concentration_risk": cr,
    }
    composite = sum(sub[k] * w[k] for k in sub)

    rationale: list[str] = []
    rationale.extend(fq_notes)
    rationale.extend(go_notes)
    rationale.extend(va_notes)
    rationale.extend(ns_notes)
    rationale.extend(tm_notes)
    rationale.extend(cr_notes)

    label = action_label_for(
        composite_score=composite,
        sub_scores=sub,
        portfolio_context=portfolio_context,
    )

    return ScoreBreakdown(
        ticker=ticker,
        sub_scores=sub,
        composite_score=float(composite),
        action_label=label,
        rationale=rationale,
    )


def action_label_for(
    composite_score: float,
    sub_scores: Mapping[str, float],
    portfolio_context: Mapping[str, float],
) -> str:
    """Map a composite score + sub-score gates to one of the five labels.

    Hard guardrails first, then a banded composite-score lookup.
    """
    weight = float(portfolio_context.get("weight", 0.0))

    # Guardrails that override the band.
    if (
        sub_scores.get("fundamental_quality", NEUTRAL) >= 70
        and sub_scores.get("growth_outlook", NEUTRAL) >= 60
        and sub_scores.get("valuation_attractiveness", NEUTRAL) >= 55
        and composite_score >= 70
    ):
        return "Core Long-Term Hold"

    if weight > 0.15 and composite_score < 60:
        # Concentrated AND not great => trim before adding more.
        return "Trim Candidate"

    if composite_score < 30:
        return "Sell Candidate"
    if composite_score < 45:
        return "Trim Candidate"
    if composite_score < 60:
        return "Hold but Do Not Add"
    if composite_score < 75:
        return "Hold"
    return "Core Long-Term Hold"
