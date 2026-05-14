"""Recommendation engine + alert generator for the daily brief.

Takes a :class:`daily_brief.BriefEntry` (technicals + position + news +
social) and produces a structured :class:`Recommendation` with:

- ``action`` — one of ``Strong Buy / Buy / Hold / Hold (no add) /
  Trim / Sell``
- ``confidence`` — 0-100
- ``reasons`` — bullet points explaining the call
- ``alerts`` — high-priority attention items (earnings soon, RSI extreme,
  technical breakdown, sentiment divergence, concentration risk, etc.)

The engine is intentionally rule-based and explainable.  Each rule
contributes a signed score; the final composite maps to an action label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

ACTION_LABELS = (
    "Strong Buy",
    "Buy",
    "Hold",
    "Hold (no add)",
    "Trim",
    "Sell",
)


@dataclass
class Recommendation:
    """Per-ticker recommendation with explainable reasons + alerts."""

    ticker: str
    action: str = "Hold"
    confidence: int = 50          # 0-100
    score: float = 0.0            # raw composite signal
    reasons: list[str] = field(default_factory=list)  # bullets that drove the call
    alerts: list[str] = field(default_factory=list)   # attention-required items
    sentiment_label: Optional[str] = None
    sentiment_evidence: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Rule weights
# ---------------------------------------------------------------------------

# Each rule adds to a signed score; positive = bullish, negative = bearish.
# Thresholds calibrated to give ~5 named actions across a typical book.

W_TREND_UP                   = +1.5
W_TREND_DOWN                 = -1.5
W_PRICE_ABOVE_SMA50          = +0.4
W_PRICE_BELOW_SMA50          = -0.4
W_PRICE_ABOVE_SMA200         = +0.6
W_PRICE_BELOW_SMA200         = -1.0  # below 200-DMA more punitive than above is rewarding

W_RSI_OVERBOUGHT             = -0.8  # >70 in big winner
W_RSI_OVERBOUGHT_EXTREME     = -1.5  # >80
W_RSI_OVERSOLD               = +0.7
W_RSI_OVERSOLD_EXTREME       = +1.2

W_HUGE_GAIN_OVERWEIGHT       = -1.5  # >+200% AND position >5% of book -> take some off
W_SMALL_LOSS_BIG_POSITION    = -0.5  # 10-25% loss on >3% position
W_DEEP_LOSER                 = -1.5  # >40% loss -> evaluate exit (handled separately)

W_NEAR_52W_HIGH              = -0.5  # within 3% of 52w high
W_NEAR_60D_LOW               = +0.6  # within 3% of 60d low + uptrend

W_STRONG_BULLISH_SENT        = +1.0
W_BULLISH_SENT               = +0.4
W_BEARISH_SENT               = -0.4
W_STRONG_BEARISH_SENT        = -1.0

W_NEWS_DIVERGES_DOWN         = -0.5  # bearish news while up trend (red flag)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _within_pct(value: float, target: float, pct: float = 0.03) -> bool:
    if value is None or target is None or target == 0:
        return False
    return abs(value - target) / abs(target) <= pct


def _days_until(date_iso: Optional[str]) -> Optional[int]:
    if not date_iso:
        return None
    try:
        dt = datetime.fromisoformat(date_iso[:10])
    except ValueError:
        return None
    delta = (dt - datetime.utcnow()).days
    return delta


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def recommend(
    ticker: str,
    levels: dict,                  # daily_brief TechnicalLevels as dict
    position: dict,                # quantity, average_cost, market_value, unrealized_pl, unrealized_pl_pct, weight
    earnings_date: Optional[str] = None,
    sentiment_label: Optional[str] = None,
    sentiment_evidence: Optional[list[str]] = None,
    finnhub_sentiment: Optional[float] = None,
    news_headlines: Optional[list[dict]] = None,
    portfolio_ai_pct: Optional[float] = None,
) -> Recommendation:
    """Score, label, and explain a ticker.

    All inputs are optional — missing data degrades quality gracefully.
    """
    rec = Recommendation(
        ticker=ticker,
        sentiment_label=sentiment_label,
        sentiment_evidence=sentiment_evidence or [],
    )

    score = 0.0
    reasons: list[str] = []
    alerts: list[str] = []

    px = levels.get("current_price")
    sma50 = levels.get("sma_50")
    sma200 = levels.get("sma_200")
    rsi = levels.get("rsi_14")
    trend = levels.get("trend")
    range_60d_high = levels.get("range_60d_high")
    range_60d_low = levels.get("range_60d_low")
    range_52w_high = levels.get("range_52w_high")
    weight = position.get("weight")           # 0-1 fraction
    pl_pct = position.get("unrealized_pl_pct")

    # ----- TREND -----
    if trend == "uptrend":
        score += W_TREND_UP
        reasons.append(f"Uptrend (price > SMA50 > SMA200)")
    elif trend == "downtrend":
        score += W_TREND_DOWN
        reasons.append(f"Downtrend (price < SMA50 < SMA200)")
        alerts.append("In a downtrend — historically poor odds of mean-reversion until trend stabilizes")

    # ----- SMA POSITION -----
    if px is not None:
        if sma50 is not None:
            if px > sma50:
                score += W_PRICE_ABOVE_SMA50
            else:
                score += W_PRICE_BELOW_SMA50
                reasons.append(f"Below 50-DMA ({sma50:.2f})")
        if sma200 is not None:
            if px > sma200:
                score += W_PRICE_ABOVE_SMA200
            else:
                score += W_PRICE_BELOW_SMA200
                alerts.append(f"Price BELOW 200-DMA ({sma200:.2f}) — secular trend broken")

    # ----- RSI -----
    if rsi is not None:
        if rsi >= 80:
            score += W_RSI_OVERBOUGHT_EXTREME
            reasons.append(f"RSI(14)={rsi:.0f} — extreme overbought")
            alerts.append(f"RSI {rsi:.0f}: extreme overbought, mean-reversion risk elevated")
        elif rsi >= 70:
            score += W_RSI_OVERBOUGHT
            reasons.append(f"RSI(14)={rsi:.0f} — overbought")
        elif rsi <= 20:
            score += W_RSI_OVERSOLD_EXTREME
            reasons.append(f"RSI(14)={rsi:.0f} — extreme oversold (bounce setup)")
        elif rsi <= 30:
            score += W_RSI_OVERSOLD
            reasons.append(f"RSI(14)={rsi:.0f} — oversold")

    # ----- POSITION SIZE × P/L INTERACTIONS -----
    if pl_pct is not None and weight is not None:
        if pl_pct >= 2.0 and weight >= 0.05:
            score += W_HUGE_GAIN_OVERWEIGHT
            reasons.append(
                f"Up {pl_pct * 100:.0f}% on a {weight * 100:.1f}% position — overweight a big winner"
            )
            alerts.append(f"Position is {weight * 100:.1f}% of book with {pl_pct * 100:.0f}% gain — trim candidate")
        elif -0.25 <= pl_pct <= -0.10 and weight >= 0.03:
            score += W_SMALL_LOSS_BIG_POSITION
            reasons.append(f"Down {pl_pct * 100:.0f}% on a {weight * 100:.1f}% position")
        elif pl_pct <= -0.40:
            score += W_DEEP_LOSER
            reasons.append(f"Down {pl_pct * 100:.0f}% — deep loser, reassess thesis")
            alerts.append(f"Down {pl_pct * 100:.0f}% — tax-loss harvest candidate if thesis broken")

    # ----- RANGE LOCATION -----
    if px is not None and range_52w_high is not None and _within_pct(px, range_52w_high, 0.03):
        score += W_NEAR_52W_HIGH
        reasons.append(f"Within 3% of 52-week high ({range_52w_high:.2f})")
    if (
        px is not None
        and range_60d_low is not None
        and _within_pct(px, range_60d_low, 0.03)
        and trend == "uptrend"
    ):
        score += W_NEAR_60D_LOW
        reasons.append(f"Within 3% of 60d low ({range_60d_low:.2f}) — pullback in uptrend")

    # ----- SENTIMENT -----
    label = sentiment_label
    if label == "strong bullish":
        score += W_STRONG_BULLISH_SENT
        reasons.append(f"Cross-source sentiment: strong bullish")
    elif label == "bullish":
        score += W_BULLISH_SENT
        reasons.append(f"Cross-source sentiment: bullish")
    elif label == "bearish":
        score += W_BEARISH_SENT
        reasons.append(f"Cross-source sentiment: bearish")
        if trend == "uptrend":
            score += W_NEWS_DIVERGES_DOWN
            alerts.append("Sentiment bearish while still in uptrend — watch for break")
    elif label == "strong bearish":
        score += W_STRONG_BEARISH_SENT
        reasons.append(f"Cross-source sentiment: strong bearish")
        alerts.append("Sentiment strongly bearish across sources")

    # ----- EARNINGS WINDOW -----
    days = _days_until(earnings_date)
    if days is not None and 0 <= days <= 7:
        alerts.append(
            f"Earnings in {days} day{'s' if days != 1 else ''} ({earnings_date}) — sizing risk; consider hedging or trimming"
        )

    # ----- AI CONCENTRATION OVERLAY -----
    if portfolio_ai_pct is not None and portfolio_ai_pct >= 0.5 and weight is not None and weight >= 0.05:
        # If the book is AI-heavy and this name is also AI-themed + sizable,
        # bias toward trimming further additions.
        alerts.append(
            f"Book AI exposure is {portfolio_ai_pct * 100:.0f}%; this position alone is "
            f"{weight * 100:.1f}% — incremental adds compound concentration risk"
        )

    # ----- COMPOSE FINAL LABEL -----
    rec.score = score
    rec.reasons = reasons
    rec.alerts = alerts

    # Map raw score to action label.
    if score >= 1.8:
        rec.action = "Strong Buy"
    elif score >= 0.8:
        rec.action = "Buy"
    elif score >= -0.5:
        rec.action = "Hold"
    elif score >= -1.5:
        rec.action = "Hold (no add)"
    elif score >= -2.5:
        rec.action = "Trim"
    else:
        rec.action = "Sell"

    # Confidence: how "decisive" was the signal?  Higher abs(score) -> more confident.
    rec.confidence = min(95, int(50 + abs(score) * 18))

    return rec


# ---------------------------------------------------------------------------
# Portfolio-wide alert + summary builders
# ---------------------------------------------------------------------------

def portfolio_alerts(recommendations: list[Recommendation], top_n: int = 12) -> list[dict]:
    """Collect the top-N most important alerts across the book.

    Returns a list of ``{ticker, severity, message}`` sorted by severity.
    """
    out: list[dict] = []
    for rec in recommendations:
        for a in rec.alerts:
            sev = _severity_of(a)
            out.append({"ticker": rec.ticker, "severity": sev, "message": a})
    severity_order = {"high": 0, "medium": 1, "low": 2}
    out.sort(key=lambda x: (severity_order.get(x["severity"], 2), x["ticker"]))
    return out[:top_n]


def _severity_of(message: str) -> str:
    m = message.lower()
    if any(s in m for s in ("below 200-dma", "secular trend broken", "strongly bearish", "earnings in 0", "earnings in 1")):
        return "high"
    if any(s in m for s in ("extreme overbought", "downtrend", "deep loser", "trim candidate", "earnings in")):
        return "medium"
    return "low"


def portfolio_summary(
    recommendations: list[Recommendation],
    total_mv: float,
    total_pl: float,
    ai_pct: Optional[float] = None,
) -> str:
    """Plain-English summary of the book's tactical posture."""
    if not recommendations:
        return "No holdings tracked."

    by_action: dict[str, list[str]] = {}
    for rec in recommendations:
        by_action.setdefault(rec.action, []).append(rec.ticker)

    parts: list[str] = []
    parts.append(
        f"Tracking {len(recommendations)} main positions worth ${total_mv:,.0f} "
        f"with {'+' if total_pl >= 0 else ''}${total_pl:,.0f} unrealized P/L."
    )

    if ai_pct is not None:
        if ai_pct >= 0.5:
            parts.append(
                f"AI thesis is {ai_pct * 100:.0f}% of the book — significant concentration risk."
            )
        else:
            parts.append(f"AI thesis is {ai_pct * 100:.0f}% of the book.")

    def _join_list(items: list[str], max_show: int = 6) -> str:
        if not items:
            return ""
        if len(items) <= max_show:
            return ", ".join(items)
        return ", ".join(items[:max_show]) + f", +{len(items) - max_show} more"

    if by_action.get("Sell"):
        parts.append(f"**Sell candidates ({len(by_action['Sell'])}):** {_join_list(by_action['Sell'])}.")
    if by_action.get("Trim"):
        parts.append(f"**Trim candidates ({len(by_action['Trim'])}):** {_join_list(by_action['Trim'])}.")
    if by_action.get("Strong Buy"):
        parts.append(f"**Strong buy ({len(by_action['Strong Buy'])}):** {_join_list(by_action['Strong Buy'])}.")
    if by_action.get("Buy"):
        parts.append(f"**Buy ({len(by_action['Buy'])}):** {_join_list(by_action['Buy'])}.")

    # Hold counts as the residual.
    hold_no_add = by_action.get("Hold (no add)", [])
    plain_hold = by_action.get("Hold", [])
    if hold_no_add or plain_hold:
        parts.append(
            f"Hold: {len(plain_hold)} regular, {len(hold_no_add)} 'no-add' "
            f"({_join_list(hold_no_add, 4) if hold_no_add else 'n/a'})."
        )

    return " ".join(parts)
