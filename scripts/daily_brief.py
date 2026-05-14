"""Generate a daily trading brief for the main portfolio holdings.

USAGE
-----
Default: include every position with MV >= $2,000 OR unrealized P/L >= 100%.
News window: 48h.  Output goes to reports/brief_<date>.md.

    set -a; source .env; set +a
    python scripts/daily_brief.py

Common flags::

    --portfolio data/my_robinhood.csv
    --min-value 3000              # raise the inclusion threshold
    --tickers MU,PLTR,GOOGL       # explicit ticker list (overrides filters)
    --top 15                      # top-N by market value
    --news-hours 24               # tighter / wider news window
    --history-period 1y           # price history depth for technicals
    --output reports/brief.md     # override default filename

The script reads the same .env as run_analysis.py (FINNHUB_API_KEY,
PORTFOLIO_AI_NEWS_PROVIDER, etc.).  Without a Finnhub key the brief still
runs (just no news + sentiment).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import daily_brief as DB  # noqa: E402
from src import portfolio_loader as PL  # noqa: E402


def _load_portfolio_file(path: Path):
    """CSV (legacy) or **robinhood_snapshot.json** (default)."""
    if path.suffix.lower() == ".json":
        df, _meta = PL.load_robinhood_snapshot(path)
        return df
    return PL.load_portfolio(path)


def _maybe_finnhub_client():
    """Build a FinnhubClient if FINNHUB_API_KEY is set, else None."""
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if not key:
        return None
    try:
        from src.providers.finnhub import FinnhubClient

        return FinnhubClient(api_key=key)
    except Exception as exc:
        print(f"WARNING: Finnhub client failed to init: {exc}", file=sys.stderr)
        return None


def _filter_tickers(
    df,
    min_value: float,
    min_gain_pct: float,
    explicit_list: list[str],
    top_n: int | None,
) -> list[str]:
    """Decide which tickers go into the brief."""
    if explicit_list:
        wanted = {t.strip().upper() for t in explicit_list if t.strip()}
        return [t for t in df["ticker"].tolist() if t.upper() in wanted]

    if top_n:
        return df.nlargest(top_n, "market_value")["ticker"].tolist()

    import pandas as pd

    mv = pd.to_numeric(df["market_value"], errors="coerce").fillna(0)
    mask = mv >= min_value
    if min_gain_pct is not None and "unrealized_pl_pct" in df.columns:
        gain = pd.to_numeric(df["unrealized_pl_pct"], errors="coerce").fillna(0)
        mask = mask | (gain >= min_gain_pct)
    return df.loc[mask, "ticker"].tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--portfolio",
        type=Path,
        default=ROOT / "data" / "robinhood_snapshot.json",
        help="Portfolio: robinhood_snapshot.json (default) or legacy .csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output markdown path (default: reports/brief_<YYYYMMDD>.md)",
    )
    parser.add_argument(
        "--min-value",
        type=float,
        default=2000.0,
        help="Include positions with MV >= this dollar amount (default: 2000)",
    )
    parser.add_argument(
        "--min-gain-pct",
        type=float,
        default=1.0,
        help="Also include positions with unrealized P/L pct >= this (default: 1.0 = +100%%)",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default="",
        help="Comma-separated explicit ticker list (overrides MV/gain filters)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Top-N positions by market value (overrides MV/gain filters)",
    )
    parser.add_argument(
        "--news-hours",
        type=int,
        default=48,
        help="Headline lookback window in hours (default: 48)",
    )
    parser.add_argument(
        "--history-period",
        type=str,
        default="1y",
        help="yfinance price-history window for technicals (default: 1y)",
    )
    parser.add_argument(
        "--no-finnhub",
        action="store_true",
        help="Skip Finnhub even if FINNHUB_API_KEY is set",
    )
    parser.add_argument(
        "--no-market-context",
        action="store_true",
        help="Skip the macro overlay (SPY/VIX/etc.)",
    )
    args = parser.parse_args()

    if not args.portfolio.exists():
        print(f"ERROR: portfolio file not found: {args.portfolio}", file=sys.stderr)
        return 1

    print(f"Loading portfolio: {args.portfolio}")
    df = _load_portfolio_file(args.portfolio)
    total_mv = float(df["market_value"].fillna(0).sum())

    explicit_list = [t for t in args.tickers.split(",") if t.strip()]
    tickers = _filter_tickers(
        df,
        min_value=args.min_value,
        min_gain_pct=args.min_gain_pct,
        explicit_list=explicit_list,
        top_n=args.top,
    )
    if not tickers:
        print("ERROR: filter excluded all tickers; nothing to brief.", file=sys.stderr)
        return 2

    print(f"Tracking {len(tickers)} tickers in brief: {', '.join(tickers)}")

    fc = None if args.no_finnhub else _maybe_finnhub_client()
    if fc is None:
        print("(no Finnhub client; news + sentiment skipped)")
    else:
        print("Finnhub client ready (news + sentiment enabled)")

    if args.no_market_context:
        market_ctx = {}
    else:
        print("Fetching market context (SPY/QQQ/VIX/...) ...")
        market_ctx = DB.get_market_context()

    portfolio_pl = (
        float(df["unrealized_pl"].fillna(0).sum())
        if "unrealized_pl" in df.columns
        else None
    )

    entries: list[DB.BriefEntry] = []
    df_indexed = df.set_index("ticker", drop=False)
    for i, tk in enumerate(tickers, 1):
        try:
            row = df_indexed.loc[tk]
        except KeyError:
            print(f"  [{i}/{len(tickers)}] {tk}: not in portfolio, skipping")
            continue
        # When duplicate tickers exist .loc returns a DataFrame; pick first.
        if hasattr(row, "iloc") and getattr(row, "ndim", 1) > 1:
            row = row.iloc[0]
        pos = {
            "name": str(row.get("name", "") or ""),
            "quantity": row.get("quantity"),
            "average_cost": row.get("average_cost"),
            "current_price": row.get("current_price"),
            "market_value": row.get("market_value"),
        }
        print(f"  [{i}/{len(tickers)}] {tk}")
        entries.append(
            DB.build_brief_entry(
                ticker=tk,
                position=pos,
                finnhub_client=fc,
                news_hours=args.news_hours,
                history_period=args.history_period,
                portfolio_total_mv=total_mv,
            )
        )

    print("Rendering markdown ...")
    md = DB.render_brief(
        entries=entries,
        market_ctx=market_ctx,
        portfolio_total_mv=total_mv,
        portfolio_unrealized_pl=portfolio_pl,
        news_hours=args.news_hours,
    )

    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = ROOT / "reports" / f"brief_{stamp}.md"
    else:
        output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(md, encoding="utf-8")
    print(f"Wrote {output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
