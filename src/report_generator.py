"""Markdown report generator for the whole portfolio + each ticker."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from .news_sentiment import NewsBundle
from .scoring import ScoreBreakdown
from .sources import Metric

if False:  # TYPE_CHECKING-ish; avoid runtime circular import
    from .cross_check import ConsensusMetric, CrossSourceFundamentals


def _fmt_pct(x: Optional[float], decimals: int = 1) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.{decimals}f}%"


def _fmt_money(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    if abs(x) >= 1e9:
        return f"${x / 1e9:.2f}B"
    if abs(x) >= 1e6:
        return f"${x / 1e6:.2f}M"
    return f"${x:,.2f}"


def _fmt_num(x: Optional[float], decimals: int = 2) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{decimals}f}"


def _val(metric: Optional[Metric]) -> Any:
    return metric.value if metric is not None else None


def _source_line(metric: Optional[Metric]) -> str:
    """Render a single metric's provenance line."""
    if metric is None:
        return ""
    parts = [metric.source_name]
    if metric.api_name:
        parts.append(f"api: `{metric.api_name}`")
    if metric.source_url:
        parts.append(f"[link]({metric.source_url})")
    parts.append(f"retrieved {metric.retrieval_date}")
    return " · ".join(parts)


def render_portfolio_report(
    portfolio: pd.DataFrame,
    ticker_analyses: dict[str, "TickerAnalysis"],
    summary: dict,
    benchmark: str = "SPY",
) -> str:
    """Top-level Markdown report for the entire portfolio."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    md: list[str] = []
    md.append("# Portfolio AI Analyst Report")
    md.append("")
    md.append(f"_Generated {now} (UTC)_")
    md.append("")
    md.append("> This report is for research and decision support only. "
              "It does not constitute financial advice and the system "
              "does not place trades.")
    md.append("")

    md.append("## Portfolio Summary")
    md.append("")
    md.append(f"- **Positions:** {summary['n_positions']}")
    md.append(f"- **Total market value:** {_fmt_money(summary['total_market_value'])}")
    md.append(f"- **Total cost basis:** {_fmt_money(summary['total_cost_basis'])}")
    md.append(
        f"- **Total unrealized P/L:** {_fmt_money(summary['total_unrealized_pl'])} "
        f"({summary['total_unrealized_pl_pct']:+.2f}%)"
    )
    md.append(f"- **Top position weight:** {_fmt_pct(summary['top_position_weight'])}")
    md.append(
        f"- **Concentration HHI:** {summary['hhi_concentration']:.3f} "
        f"(0 = perfectly diversified, 1 = single name)"
    )
    md.append(f"- **Benchmark used:** `{benchmark}`")
    md.append("")

    md.append("## Holdings Overview")
    md.append("")
    md.append("| Ticker | Weight | Market Value | Unrealized P/L | Composite | Action |")
    md.append("|---|---:|---:|---:|---:|---|")
    for _, row in portfolio.iterrows():
        tk = row["ticker"]
        analysis = ticker_analyses.get(tk)
        score = analysis.score.composite_score if analysis else float("nan")
        label = analysis.score.action_label if analysis else "n/a"
        md.append(
            f"| {tk} | {_fmt_pct(row['weight'])} | {_fmt_money(row['market_value'])} | "
            f"{_fmt_money(row['unrealized_pl'])} ({row['unrealized_pl_pct']:+.1f}%) | "
            f"{score:.1f} | {label} |"
        )
    md.append("")

    md.append("## Action Buckets")
    md.append("")
    buckets: dict[str, list[str]] = {}
    for tk, analysis in ticker_analyses.items():
        buckets.setdefault(analysis.score.action_label, []).append(tk)
    for bucket in (
        "Core Long-Term Hold",
        "Hold",
        "Hold but Do Not Add",
        "Trim Candidate",
        "Sell Candidate",
    ):
        names = buckets.get(bucket, [])
        md.append(f"- **{bucket}** ({len(names)}): {', '.join(names) if names else '_none_'}")
    md.append("")

    # Cross-source disagreement summary (only when something tripped a tolerance).
    flagged = [(tk, a) for tk, a in ticker_analyses.items() if a.cross_source_warnings]
    if flagged:
        md.append("## Cross-Source Disagreements")
        md.append("")
        md.append(
            "These tickers had at least one metric where the data providers "
            "(yfinance / Finnhub / SEC EDGAR / Stooq) disagreed beyond their tolerance. "
            "Treat the chosen consensus value with extra caution."
        )
        md.append("")
        md.append("| Ticker | # Warnings | First warning |")
        md.append("|---|---:|---|")
        for tk, a in flagged:
            md.append(
                f"| {tk} | {len(a.cross_source_warnings)} | "
                f"{a.cross_source_warnings[0][:120]} |"
            )
        md.append("")

    md.append("## Per-Ticker Detail")
    md.append("")
    for tk, analysis in ticker_analyses.items():
        md.append(f"### {tk} - {analysis.short_name or tk}")
        md.append("")
        md.append(_render_ticker_block(analysis))
        md.append("")

    md.append("## Sources & Provenance")
    md.append("")
    md.append("Every metric in this report carries a source. Examples:")
    md.append("")
    seen: set[tuple[str, Optional[str]]] = set()
    for analysis in ticker_analyses.values():
        for m in analysis.iter_metrics():
            key = (m.source_name, m.api_name)
            if key in seen:
                continue
            seen.add(key)
            md.append(f"- {_source_line(m)}")
    md.append("")
    md.append("---")
    md.append("")
    md.append(
        "_Disclaimer: This system is a research tool. It does not implement "
        "brokerage trading or automatic order placement, and it never stores "
        "Robinhood credentials. Use the CSV upload flow for portfolio input._"
    )
    return "\n".join(md)


def render_ticker_report(analysis: "TickerAnalysis") -> str:
    """Standalone Markdown report for a single ticker."""
    md: list[str] = []
    md.append(f"# {analysis.ticker} - {analysis.short_name or analysis.ticker}")
    md.append("")
    md.append(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} (UTC)_")
    md.append("")
    md.append(_render_ticker_block(analysis))
    return "\n".join(md)


def _render_ticker_block(analysis: "TickerAnalysis") -> str:
    f = analysis.fundamentals_metrics
    v = analysis.valuation_metrics
    m = analysis.momentum_metrics
    score = analysis.score

    parts: list[str] = []

    parts.append("**Action label:** " + score.action_label)
    parts.append("")
    parts.append(f"**Composite score:** {score.composite_score:.1f} / 100")
    parts.append("")

    parts.append("**Sub-scores:**")
    parts.append("")
    parts.append("| Component | Score |")
    parts.append("|---|---:|")
    for k, v_ in score.sub_scores.items():
        parts.append(f"| {k.replace('_', ' ').title()} | {v_:.1f} |")
    parts.append("")

    sector = _val(f.get("sector"))
    industry = _val(f.get("industry"))
    if sector or industry:
        parts.append(f"**Sector / Industry:** {sector or 'n/a'} / {industry or 'n/a'}")
        parts.append("")

    parts.append("**Position:**")
    parts.append("")
    parts.append(f"- Quantity: {analysis.quantity:,.4f}")
    parts.append(f"- Average cost: {_fmt_money(analysis.average_cost)}")
    parts.append(f"- Current price: {_fmt_money(analysis.current_price)}")
    parts.append(f"- Market value: {_fmt_money(analysis.market_value)}")
    parts.append(
        f"- Unrealized P/L: {_fmt_money(analysis.unrealized_pl)} "
        f"({_fmt_pct(analysis.unrealized_pl_pct / 100 if analysis.unrealized_pl_pct is not None else None)})"
    )
    parts.append(f"- Portfolio weight: {_fmt_pct(analysis.weight)}")
    parts.append("")

    parts.append("**Valuation:**")
    parts.append("")
    parts.append(f"- Trailing P/E: {_fmt_num(_val(f.get('trailing_pe')))}")
    parts.append(f"- Forward P/E: {_fmt_num(_val(f.get('forward_pe')))}")
    parts.append(f"- PEG: {_fmt_num(_val(f.get('peg_ratio')))}")
    parts.append(f"- P/S: {_fmt_num(_val(f.get('price_to_sales')))}")
    parts.append(f"- EV/EBITDA: {_fmt_num(_val(f.get('ev_to_ebitda')))}")
    sig = _val(v.get("valuation_signal"))
    if sig:
        parts.append(f"- vs. own history: **{sig.replace('_', ' ')}**")
    pct_today = _val(v.get("pe_percentile_today"))
    if pct_today is not None:
        parts.append(f"  (P/E at {pct_today * 100:.0f}th percentile of trailing history)")
    parts.append("")

    parts.append("**Quality / Growth:**")
    parts.append("")
    parts.append(f"- Revenue growth: {_fmt_pct(_val(f.get('revenue_growth')))}")
    parts.append(f"- Earnings growth: {_fmt_pct(_val(f.get('earnings_growth')))}")
    parts.append(f"- Gross margin: {_fmt_pct(_val(f.get('gross_margin')))}")
    parts.append(f"- Operating margin: {_fmt_pct(_val(f.get('operating_margin')))}")
    parts.append(f"- ROE: {_fmt_pct(_val(f.get('return_on_equity')))}")
    parts.append(f"- Debt/Equity: {_fmt_num(_val(f.get('debt_to_equity')))}")
    parts.append(f"- Free Cash Flow: {_fmt_money(_val(f.get('free_cash_flow')))}")
    parts.append("")

    parts.append("**Technical Momentum:**")
    parts.append("")
    parts.append(f"- 1m return: {_fmt_pct(_val(m.get('return_1m')))}")
    parts.append(f"- 3m return: {_fmt_pct(_val(m.get('return_3m')))}")
    parts.append(f"- 6m return: {_fmt_pct(_val(m.get('return_6m')))}")
    parts.append(f"- 12m return: {_fmt_pct(_val(m.get('return_12m')))}")
    parts.append(f"- 50d/200d SMA delta: {_fmt_pct(_val(m.get('sma_50_vs_200')))}")
    parts.append(f"- RSI(14): {_fmt_num(_val(m.get('rsi_14')), decimals=0)}")
    if m.get("alpha_3m") is not None:
        parts.append(f"- 3m alpha vs benchmark: {_fmt_pct(_val(m.get('alpha_3m')))}")
    if m.get("alpha_12m") is not None:
        parts.append(f"- 12m alpha vs benchmark: {_fmt_pct(_val(m.get('alpha_12m')))}")
    parts.append("")

    # Cross-source provenance + disagreements
    if analysis.cross_source_fundamentals is not None:
        providers = analysis.cross_source_fundamentals.provider_status
        if providers:
            parts.append("**Data sources used:**")
            parts.append("")
            for prov, status in providers.items():
                parts.append(f"- `{prov}` — {status}")
            parts.append("")

    if analysis.price_consensus is not None and analysis.price_consensus.per_source:
        per = analysis.price_consensus.per_source
        if len(per) >= 2:
            parts.append("**Cross-source price check:**")
            parts.append("")
            for src, px in per.items():
                parts.append(f"- `{src}`: {_fmt_money(px)}")
            if analysis.price_consensus.warning:
                parts.append(
                    f"- WARNING: {analysis.price_consensus.warning}"
                )
            parts.append("")

    if analysis.cross_source_warnings:
        parts.append("**Cross-source disagreements:**")
        parts.append("")
        for w in analysis.cross_source_warnings:
            parts.append(f"- {w}")
        parts.append("")

    if analysis.news:
        parts.append("**News & Sentiment:**")
        parts.append("")
        parts.append(
            f"- Aggregate sentiment: {analysis.news.sentiment_label} "
            f"({analysis.news.aggregate_sentiment if analysis.news.aggregate_sentiment is not None else 'n/a'})"
        )
        parts.append(
            f"- {len(analysis.news.items)} article(s) from {analysis.news.source_name}"
        )
        for item in analysis.news.items[:5]:
            line = f"  - {item.headline}"
            if item.url:
                line = f"  - [{item.headline}]({item.url})"
            parts.append(line)
        parts.append("")

    parts.append("**Rationale:**")
    parts.append("")
    for line in score.rationale:
        parts.append(f"- {line}")
    parts.append("")

    return "\n".join(parts)


def write_report(markdown: str, out_path: str | Path) -> Path:
    """Write Markdown to disk and return the path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Light data class linking everything together for the report writer.
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field  # noqa: E402  (placed here for locality)


@dataclass
class TickerAnalysis:
    """All evidence for one ticker, packaged for the report writer."""

    ticker: str
    short_name: Optional[str]
    quantity: float
    average_cost: float
    current_price: float
    market_value: float
    unrealized_pl: float
    unrealized_pl_pct: float
    weight: float
    fundamentals_metrics: dict[str, Metric] = field(default_factory=dict)
    valuation_metrics: dict[str, Metric] = field(default_factory=dict)
    momentum_metrics: dict[str, Metric] = field(default_factory=dict)
    news: Optional[NewsBundle] = None
    score: Optional[ScoreBreakdown] = None
    cross_source_fundamentals: Optional["CrossSourceFundamentals"] = None
    price_consensus: Optional["ConsensusMetric"] = None
    cross_source_warnings: list[str] = field(default_factory=list)

    def iter_metrics(self) -> Iterable[Metric]:
        """Yield every Metric for source-tracking output."""
        for d in (self.fundamentals_metrics, self.valuation_metrics, self.momentum_metrics):
            for m in d.values():
                yield m
        if self.news is not None:
            yield self.news.to_metric()
