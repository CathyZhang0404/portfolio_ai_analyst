"""CLI runner: load a portfolio CSV, analyze it, write Markdown reports.

Usage::

    python run_analysis.py data/sample_portfolio.csv \
        --reports-dir reports \
        --benchmark SPY
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src import analyst, portfolio_loader
from src.report_generator import (
    render_portfolio_report,
    render_ticker_report,
    write_report,
)

logger = logging.getLogger("portfolio_ai_analyst")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a Robinhood-style portfolio CSV and emit Markdown reports."
    )
    parser.add_argument("csv_path", help="Path to portfolio CSV")
    parser.add_argument(
        "--reports-dir",
        default="reports",
        help="Directory to write Markdown reports into (default: reports/).",
    )
    parser.add_argument(
        "--benchmark",
        default="SPY",
        help="Benchmark ticker to compute relative performance against.",
    )
    parser.add_argument(
        "--history-period",
        default="2y",
        help="yfinance period string for price history (e.g. 1y, 2y, 5y).",
    )
    parser.add_argument(
        "--news-provider",
        default=None,
        help="Optional override for news provider (finnhub|polygon|alphavantage|yfinance).",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    portfolio = portfolio_loader.load_portfolio(args.csv_path)
    logger.info("Loaded %d positions from %s", len(portfolio), args.csv_path)

    def _on_progress(i: int, n: int, ticker: str) -> None:
        print(f"[{i:>3}/{n}] {ticker}", flush=True)

    per_ticker, summary, portfolio = analyst.analyze_portfolio(
        portfolio,
        benchmark=args.benchmark,
        history_period=args.history_period,
        news_provider=args.news_provider,
        progress_callback=_on_progress,
    )

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    portfolio_md = render_portfolio_report(
        portfolio=portfolio,
        ticker_analyses=per_ticker,
        summary=summary,
        benchmark=args.benchmark,
    )
    portfolio_path = write_report(
        portfolio_md,
        reports_dir / f"portfolio_report_{stamp}.md",
    )
    print(f"\nPortfolio report:  {portfolio_path}")

    per_ticker_dir = reports_dir / f"tickers_{stamp}"
    per_ticker_dir.mkdir(exist_ok=True)
    for ticker, analysis in per_ticker.items():
        path = write_report(
            render_ticker_report(analysis),
            per_ticker_dir / f"{ticker}.md",
        )
        print(f"  {ticker}: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
