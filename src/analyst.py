"""End-to-end pipeline: portfolio CSV -> per-ticker analysis -> report.

This is the glue layer between the individual modules.  Both the CLI
runner (``run_analysis.py``) and the Streamlit app call ``analyze_portfolio``.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from . import (
    fundamentals as F,
    market_data as MD,
    news_sentiment as NS,
    portfolio_loader as PL,
    valuation as VAL,
)
from .report_generator import TickerAnalysis
from .scoring import composite_score
from .sources import Metric

logger = logging.getLogger(__name__)


def analyze_portfolio(
    portfolio: pd.DataFrame,
    benchmark: str = "SPY",
    history_period: str = "2y",
    news_provider: Optional[str] = None,
    news_api_key: Optional[str] = None,
    progress_callback=None,
) -> tuple[dict[str, TickerAnalysis], dict, pd.DataFrame]:
    """Run the full analysis on a normalized portfolio DataFrame.

    Returns
    -------
    (per_ticker, summary, portfolio_df)
        ``per_ticker``  : dict[ticker -> :class:`TickerAnalysis`]
        ``summary``     : dict from :func:`portfolio_loader.portfolio_summary`
        ``portfolio_df``: the normalized portfolio (refreshed prices when fetched)
    """
    summary = PL.portfolio_summary(portfolio)

    benchmark_hist = MD.get_benchmark_history(benchmark, period=history_period)

    per_ticker: dict[str, TickerAnalysis] = {}
    n = len(portfolio)
    for i, row in portfolio.iterrows():
        ticker = row["ticker"]
        if progress_callback is not None:
            progress_callback(i + 1, n, ticker)

        analysis = _analyze_one(
            ticker=ticker,
            row=row,
            summary=summary,
            benchmark_hist=benchmark_hist,
            history_period=history_period,
            news_provider=news_provider,
            news_api_key=news_api_key,
        )
        per_ticker[ticker] = analysis

    return per_ticker, summary, portfolio


def _analyze_one(
    *,
    ticker: str,
    row: pd.Series,
    summary: dict,
    benchmark_hist: pd.DataFrame,
    history_period: str,
    news_provider: Optional[str],
    news_api_key: Optional[str],
) -> TickerAnalysis:
    info = F.fetch_info(ticker)
    fundamentals_metrics: dict[str, Metric] = F.get_fundamentals(ticker, info=info)
    fundamentals_raw = F.fundamental_quality_inputs(fundamentals_metrics)

    history = MD.get_price_history(ticker, period=history_period)
    technical_metrics: dict[str, Metric] = MD.compute_technical_metrics(history)
    alpha_metrics = MD.benchmark_relative_performance(history, benchmark_hist)
    momentum_metrics = {**technical_metrics, **alpha_metrics}

    current_pe_metric = fundamentals_metrics.get("trailing_pe")
    current_pe = current_pe_metric.value if current_pe_metric else None
    valuation_metrics = VAL.compare_to_history(ticker, current_pe, history)

    news_bundle = NS.get_news_sentiment(
        ticker,
        provider=news_provider,
        api_key=news_api_key,
    )

    momentum_raw = {k: m.value for k, m in momentum_metrics.items()}
    valuation_raw = {k: m.value for k, m in valuation_metrics.items()}

    score = composite_score(
        ticker=ticker,
        fundamentals=fundamentals_raw,
        valuation=valuation_raw,
        momentum=momentum_raw,
        news={
            "aggregate_sentiment": news_bundle.aggregate_sentiment,
            "n_articles": len(news_bundle.items),
        },
        portfolio_context={
            "weight": float(row.get("weight", 0.0) or 0.0),
            "hhi": float(summary.get("hhi_concentration", 0.0)),
            "n_positions": int(summary.get("n_positions", 1)),
        },
    )

    short_name_metric = fundamentals_metrics.get("short_name")
    short_name = short_name_metric.value if short_name_metric else None

    return TickerAnalysis(
        ticker=ticker,
        short_name=short_name,
        quantity=float(row["quantity"]),
        average_cost=float(row["average_cost"]),
        current_price=float(row["current_price"]),
        market_value=float(row["market_value"]),
        unrealized_pl=float(row.get("unrealized_pl") or 0.0),
        unrealized_pl_pct=float(row.get("unrealized_pl_pct") or 0.0),
        weight=float(row.get("weight") or 0.0),
        fundamentals_metrics=fundamentals_metrics,
        valuation_metrics=valuation_metrics,
        momentum_metrics=momentum_metrics,
        news=news_bundle,
        score=score,
    )
