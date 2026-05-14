"""Daily trading-decision brief for the main holdings.

Generates a focused per-ticker brief intended for end-of-day review or
pre-market planning.  Unlike ``run_analysis.py`` (which writes a slow,
exhaustive quarterly-style report), the daily brief is fast, narrow, and
**actionable**: technical levels, pivot points, support/resistance, news
from the last N hours, and a clear add/trim/stop zone for each name.

Architecture
------------
- ``compute_levels()`` — pure-pandas, given an OHLC history dataframe;
  produces SMAs, RSI, swing high/low, pivot points, and the
  add/trim/stop zones.  Easy to unit test with synthetic data.
- ``get_market_context()`` — fetches the macro overlay (SPY, QQQ, VIX,
  10Y yield, DXY, WTI, gold) via yfinance.  Cached for the duration of
  one brief run.
- ``build_brief_entry()`` — composes one ``BriefEntry`` per ticker
  (uses ``market_data`` + the Finnhub client if available).
- ``render_brief()`` — markdown writer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

from . import market_data as MD

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure-data computations (easy to unit test)
# ---------------------------------------------------------------------------

@dataclass
class TechnicalLevels:
    """Everything we need to print one ticker's technical section.

    All fields may be ``None`` if there isn't enough history.
    """

    current_price: Optional[float] = None
    prev_close: Optional[float] = None
    day_change_pct: Optional[float] = None
    return_5d: Optional[float] = None
    return_1m: Optional[float] = None
    return_ytd: Optional[float] = None
    return_1y: Optional[float] = None

    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    rsi_14: Optional[float] = None

    range_60d_high: Optional[float] = None
    range_60d_low: Optional[float] = None
    range_52w_high: Optional[float] = None
    range_52w_low: Optional[float] = None

    # Classical pivot points (computed from yesterday's H/L/C).
    pivot_p: Optional[float] = None
    pivot_r1: Optional[float] = None
    pivot_r2: Optional[float] = None
    pivot_s1: Optional[float] = None
    pivot_s2: Optional[float] = None

    # Action zones (price ranges).
    add_zone_low: Optional[float] = None
    add_zone_high: Optional[float] = None
    trim_zone_low: Optional[float] = None
    trim_zone_high: Optional[float] = None
    stop_loss: Optional[float] = None

    trend: Optional[str] = None  # "uptrend", "downtrend", "sideways"


def compute_levels(history: pd.DataFrame) -> TechnicalLevels:
    """Derive a :class:`TechnicalLevels` from an OHLC dataframe.

    Expects lowercased columns ``open, high, low, close`` indexed by date.
    Returns an object with ``None`` fields where data is insufficient.
    """
    lv = TechnicalLevels()
    if history is None or history.empty or "close" not in history.columns:
        return lv

    close = history["close"].dropna()
    if close.empty:
        return lv

    lv.current_price = float(close.iloc[-1])
    if len(close) >= 2:
        lv.prev_close = float(close.iloc[-2])
        lv.day_change_pct = (lv.current_price / lv.prev_close - 1.0)

    def _ret(days: int) -> Optional[float]:
        if len(close) <= days:
            return None
        return float(close.iloc[-1] / close.iloc[-days - 1] - 1.0)

    lv.return_5d = _ret(5)
    lv.return_1m = _ret(21)
    lv.return_1y = _ret(252)

    # YTD = from first trading day of current calendar year.
    try:
        this_year = close.index[-1].year
        ytd_start = close[close.index.year == this_year]
        if len(ytd_start) >= 2:
            lv.return_ytd = float(close.iloc[-1] / ytd_start.iloc[0] - 1.0)
    except Exception:  # pragma: no cover
        pass

    if len(close) >= 50:
        lv.sma_50 = float(close.rolling(50).mean().iloc[-1])
    if len(close) >= 200:
        lv.sma_200 = float(close.rolling(200).mean().iloc[-1])
    lv.rsi_14 = _rsi(close, 14)

    # 60-day swing range (3 trading months).
    tail60 = close.tail(60)
    if len(tail60):
        lv.range_60d_high = float(tail60.max())
        lv.range_60d_low = float(tail60.min())

    tail252 = close.tail(252)
    if len(tail252):
        lv.range_52w_high = float(tail252.max())
        lv.range_52w_low = float(tail252.min())

    # Classical pivot points from yesterday's H/L/C.
    needed = {"high", "low", "close"}
    if needed.issubset(set(history.columns)) and len(history) >= 2:
        prev = history.iloc[-2]
        h, l, c = float(prev["high"]), float(prev["low"]), float(prev["close"])
        p = (h + l + c) / 3.0
        lv.pivot_p = p
        lv.pivot_r1 = 2 * p - l
        lv.pivot_r2 = p + (h - l)
        lv.pivot_s1 = 2 * p - h
        lv.pivot_s2 = p - (h - l)

    lv.trend = _classify_trend(lv)
    lv.add_zone_low, lv.add_zone_high = _add_zone(lv)
    lv.trim_zone_low, lv.trim_zone_high = _trim_zone(lv)
    lv.stop_loss = _stop_loss(lv)

    return lv


def _rsi(close: pd.Series, period: int = 14) -> Optional[float]:
    if len(close) <= period:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    # Standard RSI boundary handling:
    #   - avg_loss == 0 and avg_gain > 0  -> RSI = 100 (max strength)
    #   - avg_gain == 0 and avg_loss > 0  -> RSI = 0   (max weakness)
    #   - both zero                       -> indeterminate (skip)
    g_last = avg_gain.iloc[-1] if len(avg_gain) else None
    l_last = avg_loss.iloc[-1] if len(avg_loss) else None
    if g_last is None or l_last is None or (g_last != g_last) or (l_last != l_last):
        return None
    if l_last == 0 and g_last == 0:
        return None
    if l_last == 0:
        return 100.0
    if g_last == 0:
        return 0.0
    rs = g_last / l_last
    return float(100 - (100 / (1 + rs)))


def _classify_trend(lv: TechnicalLevels) -> Optional[str]:
    if lv.current_price is None or lv.sma_50 is None or lv.sma_200 is None:
        return None
    above_50 = lv.current_price > lv.sma_50
    above_200 = lv.current_price > lv.sma_200
    sma_aligned = lv.sma_50 > lv.sma_200
    if above_50 and above_200 and sma_aligned:
        return "uptrend"
    if not above_50 and not above_200 and not sma_aligned:
        return "downtrend"
    return "sideways"


def _add_zone(lv: TechnicalLevels) -> tuple[Optional[float], Optional[float]]:
    """Where to consider adding more shares.

    For uptrends: a 5-10% pullback toward 50-DMA or recent swing low.
    For sideways/downtrends: near 60-day low (mean-reversion).
    """
    px = lv.current_price
    if px is None:
        return (None, None)

    if lv.trend == "uptrend" and lv.sma_50 is not None:
        low = max(lv.sma_50, (lv.range_60d_low or 0) * 1.02)
        high = px * 0.95  # 5% below current
        if low < high:
            return (round(low, 2), round(high, 2))

    if lv.range_60d_low is not None:
        low = lv.range_60d_low
        high = lv.range_60d_low * 1.05
        return (round(low, 2), round(high, 2))

    return (round(px * 0.90, 2), round(px * 0.95, 2))


def _trim_zone(lv: TechnicalLevels) -> tuple[Optional[float], Optional[float]]:
    """Where to consider trimming.

    Combines 60-day high resistance + RSI overbought sentiment.
    """
    px = lv.current_price
    if px is None:
        return (None, None)

    candidates = []
    if lv.range_60d_high is not None:
        candidates.append(lv.range_60d_high)
    if lv.pivot_r2 is not None:
        candidates.append(lv.pivot_r2)
    if not candidates:
        candidates.append(px * 1.10)

    high = max(candidates)
    low = high * 0.98
    return (round(low, 2), round(high, 2))


def _stop_loss(lv: TechnicalLevels) -> Optional[float]:
    """Suggested hard stop.

    Uptrend  -> 200-DMA (or -10% if no 200-DMA)
    Sideways -> 60-day low - 3%
    Downtrend -> already broken; mark recent low - 3%
    """
    if lv.current_price is None:
        return None
    if lv.trend == "uptrend" and lv.sma_200 is not None:
        return round(min(lv.sma_200, lv.current_price * 0.92), 2)
    if lv.range_60d_low is not None:
        return round(lv.range_60d_low * 0.97, 2)
    return round(lv.current_price * 0.90, 2)


# ---------------------------------------------------------------------------
# Market context (macro overlay)
# ---------------------------------------------------------------------------

MACRO_TICKERS = {
    "SPY": "S&P 500 (SPY)",
    "QQQ": "Nasdaq 100 (QQQ)",
    "^VIX": "VIX",
    "^TNX": "10Y Treasury Yield",
    "DX-Y.NYB": "US Dollar Index",
    "CL=F": "WTI Crude",
    "GC=F": "Gold",
}


def get_market_context() -> dict[str, dict]:
    """Pull 1d/5d performance for the macro overlay.

    Returns ``{ticker: {name, price, day_change_pct, week_change_pct}}``.
    """
    out: dict[str, dict] = {}
    for tk, label in MACRO_TICKERS.items():
        try:
            hist = MD.get_price_history(tk, period="1mo")
            if hist.empty or "close" not in hist.columns:
                out[tk] = {"name": label, "price": None}
                continue
            close = hist["close"].dropna()
            if close.empty:
                out[tk] = {"name": label, "price": None}
                continue
            price = float(close.iloc[-1])
            d_pct = (
                float(close.iloc[-1] / close.iloc[-2] - 1.0)
                if len(close) >= 2
                else None
            )
            w_pct = (
                float(close.iloc[-1] / close.iloc[-6] - 1.0)
                if len(close) >= 6
                else None
            )
            out[tk] = {
                "name": label,
                "price": price,
                "day_change_pct": d_pct,
                "week_change_pct": w_pct,
            }
        except Exception as exc:  # pragma: no cover
            logger.warning("macro fetch failed for %s: %s", tk, exc)
            out[tk] = {"name": label, "price": None}
    return out


# ---------------------------------------------------------------------------
# Per-ticker brief entry
# ---------------------------------------------------------------------------

@dataclass
class BriefEntry:
    """One ticker's daily brief data."""

    ticker: str
    name: Optional[str] = None
    quantity: float = 0.0
    average_cost: Optional[float] = None
    market_value: Optional[float] = None
    unrealized_pl: Optional[float] = None
    unrealized_pl_pct: Optional[float] = None
    weight: Optional[float] = None
    levels: TechnicalLevels = field(default_factory=TechnicalLevels)
    # News: list of {headline, url, publisher, published_at}
    headlines: list[dict] = field(default_factory=list)
    sentiment_score: Optional[float] = None
    bullish_ratio: Optional[float] = None
    bearish_ratio: Optional[float] = None
    earnings_date: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    fetch_errors: list[str] = field(default_factory=list)

    # ---- Multi-source social/self-media + recommendation -----------------
    # ``social`` carries a SocialSnapshot from social_media.py
    # ``recommendation`` carries a Recommendation from recommendations.py
    # Kept as ``Optional`` so the brief still works without these enrichments.
    social: object = None
    recommendation: object = None
    aggregate_sentiment_label: Optional[str] = None
    aggregate_sentiment_evidence: list[str] = field(default_factory=list)


def build_brief_entry(
    ticker: str,
    position: dict,
    finnhub_client=None,
    news_hours: int = 48,
    history_period: str = "1y",
    portfolio_total_mv: Optional[float] = None,
    include_social: bool = False,
    include_recommendation: bool = False,
    social_sources: Optional[set] = None,
    portfolio_ai_pct: Optional[float] = None,
) -> BriefEntry:
    """Compose one :class:`BriefEntry` for a ticker.

    Parameters
    ----------
    ticker: stock symbol.
    position: dict with keys ``quantity, average_cost, current_price, market_value, name``.
    finnhub_client: optional FinnhubClient.  If supplied, news + sentiment
        are pulled from Finnhub; otherwise the entry's news fields stay empty.
    news_hours: how recent the headlines need to be (default 48h).
    history_period: yfinance period for the technicals (default 1y).
    portfolio_total_mv: total portfolio MV (for weight %).
    """
    entry = BriefEntry(
        ticker=ticker,
        name=position.get("name") or None,
        quantity=float(position.get("quantity") or 0.0),
        average_cost=_safe_float(position.get("average_cost")),
        market_value=_safe_float(position.get("market_value")),
    )
    if entry.average_cost and entry.quantity:
        cost_basis = entry.average_cost * entry.quantity
        if entry.market_value is not None:
            entry.unrealized_pl = entry.market_value - cost_basis
            if cost_basis > 0:
                entry.unrealized_pl_pct = entry.unrealized_pl / cost_basis
    if portfolio_total_mv and entry.market_value:
        entry.weight = entry.market_value / portfolio_total_mv

    try:
        hist = MD.get_price_history(ticker, period=history_period)
        entry.levels = compute_levels(hist)
    except Exception as exc:
        entry.fetch_errors.append(f"price history: {exc}")

    if finnhub_client is not None:
        try:
            sent = finnhub_client.get_news_sentiment(ticker)
            entry.sentiment_score = sent.get("sentiment_score")
            entry.bullish_ratio = sent.get("bullish_ratio")
            entry.bearish_ratio = sent.get("bearish_ratio")
            cutoff = datetime.now(timezone.utc) - timedelta(hours=news_hours)
            for h in sent.get("headlines", []):
                ts = h.get("published_at")
                if not ts:
                    continue
                try:
                    when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                except ValueError:
                    continue
                if when >= cutoff:
                    entry.headlines.append(h)
            entry.headlines.sort(
                key=lambda h: h.get("published_at") or "", reverse=True
            )
            entry.headlines = entry.headlines[:8]
        except Exception as exc:
            entry.fetch_errors.append(f"finnhub news: {exc}")

    try:
        info = _get_yf_info(ticker)
        entry.sector = info.get("sector")
        entry.industry = info.get("industry")
        ed = info.get("earningsDate") or info.get("earnings_timestamp_start")
        if ed:
            entry.earnings_date = _format_earnings_date(ed)
    except Exception as exc:
        entry.fetch_errors.append(f"yf info: {exc}")

    # ---- Social/self-media enrichment ----
    if include_social:
        try:
            from . import social_media as SM

            entry.social = SM.fetch_social_snapshot(
                ticker=ticker,
                name=entry.name,
                hours=news_hours,
                sources=social_sources,
            )
            label, evidence = SM.aggregate_sentiment_label(
                entry.social, entry.sentiment_score
            )
            entry.aggregate_sentiment_label = label
            entry.aggregate_sentiment_evidence = evidence
        except Exception as exc:
            entry.fetch_errors.append(f"social_media: {exc}")

    # ---- Recommendation ----
    if include_recommendation:
        try:
            from . import recommendations as REC

            pos_dict = {
                "quantity": entry.quantity,
                "average_cost": entry.average_cost,
                "market_value": entry.market_value,
                "unrealized_pl": entry.unrealized_pl,
                "unrealized_pl_pct": entry.unrealized_pl_pct,
                "weight": entry.weight,
            }
            entry.recommendation = REC.recommend(
                ticker=ticker,
                levels=entry.levels.__dict__,
                position=pos_dict,
                earnings_date=entry.earnings_date,
                sentiment_label=entry.aggregate_sentiment_label,
                sentiment_evidence=entry.aggregate_sentiment_evidence,
                finnhub_sentiment=entry.sentiment_score,
                news_headlines=entry.headlines,
                portfolio_ai_pct=portfolio_ai_pct,
            )
        except Exception as exc:
            entry.fetch_errors.append(f"recommendation: {exc}")

    return entry


def _safe_float(x) -> Optional[float]:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _get_yf_info(ticker: str) -> dict:
    try:
        import yfinance as yf  # type: ignore

        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}


def _format_earnings_date(ed) -> Optional[str]:
    """yfinance returns earnings dates in several shapes; normalize."""
    try:
        if isinstance(ed, list) and ed:
            ed = ed[0]
        if isinstance(ed, (int, float)):
            return datetime.fromtimestamp(int(ed), tz=timezone.utc).date().isoformat()
        if hasattr(ed, "isoformat"):
            return ed.isoformat()[:10]
        return str(ed)[:10]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------

def render_brief(
    entries: list[BriefEntry],
    market_ctx: dict[str, dict],
    portfolio_total_mv: Optional[float],
    portfolio_unrealized_pl: Optional[float],
    news_hours: int = 48,
) -> str:
    """Render the full daily brief as a single markdown document."""
    lines: list[str] = []
    today = datetime.now().astimezone()
    lines.append(f"# Daily Brief - {today.strftime('%Y-%m-%d %H:%M %Z')}")
    lines.append("")
    lines.append(
        "> For decision support only. Not investment advice. "
        f"News window: last **{news_hours}h**."
    )
    lines.append("")

    # ---------- Market context ----------
    lines.append("## Market Context")
    lines.append("")
    lines.append("| Indicator | Price | 1d | 5d |")
    lines.append("|---|---:|---:|---:|")
    for tk, m in market_ctx.items():
        if m.get("price") is None:
            lines.append(f"| {m['name']} | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {m['name']} | {_fmt_price(m['price'], tk)} | "
            f"{_fmt_pct(m.get('day_change_pct'))} | "
            f"{_fmt_pct(m.get('week_change_pct'))} |"
        )
    lines.append("")

    # ---------- Portfolio summary ----------
    if portfolio_total_mv is not None:
        pl_str = (
            _fmt_money(portfolio_unrealized_pl)
            if portfolio_unrealized_pl is not None
            else "n/a"
        )
        lines.append("## Portfolio Snapshot")
        lines.append("")
        lines.append(
            f"- Market value: **{_fmt_money(portfolio_total_mv)}** "
            f"({len(entries)} positions tracked in this brief)"
        )
        lines.append(f"- Unrealized P/L (book-wide): {pl_str}")
        lines.append("")

    # ---------- Overview table ----------
    lines.append("## Holdings Overview (sorted by market value)")
    lines.append("")
    lines.append(
        "| Ticker | Weight | MV | P/L $ | P/L % | Day | 5d | RSI | Trend | Sentiment |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    sorted_entries = sorted(
        entries, key=lambda e: e.market_value or 0.0, reverse=True
    )
    for e in sorted_entries:
        lines.append(
            "| "
            + " | ".join(
                [
                    e.ticker,
                    _fmt_pct(e.weight),
                    _fmt_money(e.market_value),
                    _fmt_money(e.unrealized_pl, signed=True),
                    _fmt_pct(e.unrealized_pl_pct, signed=True),
                    _fmt_pct(e.levels.day_change_pct, signed=True),
                    _fmt_pct(e.levels.return_5d, signed=True),
                    _fmt_num(e.levels.rsi_14, 0),
                    e.levels.trend or "?",
                    _fmt_num(e.sentiment_score, 2),
                ]
            )
            + " |"
        )
    lines.append("")

    # ---------- Per-ticker detail ----------
    lines.append("## Per-Ticker Brief")
    lines.append("")
    for e in sorted_entries:
        lines.append(_render_one(e, news_hours))
        lines.append("")

    return "\n".join(lines)


def _render_one(e: BriefEntry, news_hours: int) -> str:
    out: list[str] = []
    title = f"### {e.ticker}"
    if e.name:
        title += f" - {e.name}"
    out.append(title)
    out.append("")

    # Position line.
    if e.quantity:
        avg = _fmt_money(e.average_cost) if e.average_cost else "?"
        pl = (
            f"{_fmt_money(e.unrealized_pl, signed=True)} "
            f"({_fmt_pct(e.unrealized_pl_pct, signed=True)})"
            if e.unrealized_pl is not None
            else "n/a"
        )
        out.append(
            f"**Position:** {e.quantity:g} sh @ avg {avg} -> "
            f"MV {_fmt_money(e.market_value)} | P/L {pl}"
        )

    lv = e.levels
    if lv.current_price is not None:
        out.append(
            f"**Quote:** {_fmt_money(lv.current_price)} "
            f"({_fmt_pct(lv.day_change_pct, signed=True)} today, "
            f"5d {_fmt_pct(lv.return_5d, signed=True)}, "
            f"1m {_fmt_pct(lv.return_1m, signed=True)}, "
            f"YTD {_fmt_pct(lv.return_ytd, signed=True)})"
        )

    if e.sector:
        sector_line = e.sector
        if e.industry:
            sector_line += f" / {e.industry}"
        out.append(f"**Sector:** {sector_line}")

    if e.earnings_date:
        out.append(f"**Next earnings:** {e.earnings_date}")

    out.append("")
    out.append("**Technical**")
    out.append("")
    out.append(
        f"- Trend: **{lv.trend or '?'}**"
        + (
            f"  (SMA50 {_fmt_money(lv.sma_50)} / SMA200 {_fmt_money(lv.sma_200)})"
            if lv.sma_50 or lv.sma_200
            else ""
        )
    )
    out.append(f"- RSI(14): {_fmt_num(lv.rsi_14, 0)} {_rsi_label(lv.rsi_14)}")
    if lv.range_60d_low is not None:
        out.append(
            f"- 60-day range: {_fmt_money(lv.range_60d_low)} - {_fmt_money(lv.range_60d_high)}"
        )
    if lv.range_52w_low is not None:
        out.append(
            f"- 52-week range: {_fmt_money(lv.range_52w_low)} - {_fmt_money(lv.range_52w_high)}"
        )
    if lv.pivot_p is not None:
        out.append(
            f"- Pivots (today): R2 {_fmt_money(lv.pivot_r2)} / "
            f"R1 {_fmt_money(lv.pivot_r1)} / P {_fmt_money(lv.pivot_p)} / "
            f"S1 {_fmt_money(lv.pivot_s1)} / S2 {_fmt_money(lv.pivot_s2)}"
        )

    out.append("")
    out.append("**Action levels**")
    out.append("")
    out.append(
        f"- Add zone:  {_fmt_money(lv.add_zone_low)} - {_fmt_money(lv.add_zone_high)}"
    )
    out.append(
        f"- Trim zone: {_fmt_money(lv.trim_zone_low)} - {_fmt_money(lv.trim_zone_high)}"
    )
    out.append(f"- Hard stop: {_fmt_money(lv.stop_loss)}")

    # News + sentiment.
    out.append("")
    if e.sentiment_score is not None or e.headlines:
        out.append(
            f"**News (last {news_hours}h)** "
            f"- aggregate sentiment {_fmt_num(e.sentiment_score, 2)}"
            + (
                f"  (bull {_fmt_pct(e.bullish_ratio)} / bear {_fmt_pct(e.bearish_ratio)})"
                if e.bullish_ratio is not None or e.bearish_ratio is not None
                else ""
            )
        )
        out.append("")
        if not e.headlines:
            out.append(f"- (no qualifying headlines in last {news_hours}h)")
        else:
            for h in e.headlines:
                t = (h.get("published_at") or "")[:16].replace("T", " ")
                pub = h.get("publisher") or ""
                title = h.get("headline") or "(no headline)"
                url = h.get("url") or ""
                if url:
                    out.append(f"- {t} [{pub}] [{title}]({url})")
                else:
                    out.append(f"- {t} [{pub}] {title}")

    if e.fetch_errors:
        out.append("")
        out.append("**Fetch errors:**")
        for err in e.fetch_errors:
            out.append(f"- {err}")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_money(x, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    sign = "+" if signed and x >= 0 else ""
    return f"{sign}${x:,.2f}"


def _fmt_pct(x, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    sign = "+" if signed and x >= 0 else ""
    return f"{sign}{x * 100:.1f}%"


def _fmt_num(x, places: int = 2) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    return f"{x:.{places}f}"


def _fmt_price(x, ticker: str) -> str:
    if x is None:
        return "n/a"
    if ticker == "^TNX":
        return f"{x:.2f}%"
    if ticker in ("^VIX",):
        return f"{x:.2f}"
    return f"${x:,.2f}"


def _rsi_label(rsi: Optional[float]) -> str:
    if rsi is None:
        return ""
    if rsi >= 70:
        return "(overbought)"
    if rsi <= 30:
        return "(oversold)"
    if rsi >= 60:
        return "(strong)"
    if rsi <= 40:
        return "(weak)"
    return ""
