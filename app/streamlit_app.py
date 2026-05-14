"""Streamlit app: upload a Robinhood portfolio CSV and view the analysis.

Run with::

    streamlit run app/streamlit_app.py

The app deliberately does NOT take Robinhood credentials. Upload your
exported CSV instead.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

# Make ``src`` importable when run via ``streamlit run app/streamlit_app.py``.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import analyst, portfolio_loader
from src.report_generator import render_portfolio_report, render_ticker_report


st.set_page_config(
    page_title="Portfolio AI Analyst",
    page_icon=None,
    layout="wide",
)


def _sidebar() -> dict:
    st.sidebar.title("Portfolio AI Analyst")
    st.sidebar.caption(
        "Research + decision support for a stock portfolio. "
        "No trading. No credentials stored."
    )
    st.sidebar.markdown("---")

    benchmark = st.sidebar.text_input("Benchmark ticker", value="SPY")
    history_period = st.sidebar.selectbox(
        "Price history window",
        options=["6mo", "1y", "2y", "5y", "10y"],
        index=2,
    )

    # ---- Data source health -------------------------------------------------
    st.sidebar.subheader("Data sources")
    finnhub_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    sec_contact = os.environ.get("SEC_EDGAR_CONTACT", "").strip()
    _render_source_health(finnhub_key, sec_contact)

    enable_finnhub = st.sidebar.checkbox(
        "Use Finnhub", value=bool(finnhub_key),
        help="Cross-checks fundamentals + provides real news sentiment. Needs FINNHUB_API_KEY.",
    )
    enable_sec = st.sidebar.checkbox(
        "Use SEC EDGAR", value=True,
        help="Authoritative quarterly fundamentals for US filers. No key. Sets a polite User-Agent if SEC_EDGAR_CONTACT is set.",
    )
    enable_stooq = st.sidebar.checkbox(
        "Use Stooq", value=True,
        help="Independent price sanity-check. No key.",
    )

    provider = st.sidebar.selectbox(
        "News provider",
        options=["yfinance", "finnhub", "polygon", "alphavantage"],
        index=1 if finnhub_key else 0,
        help=(
            "Free fallback is yfinance headlines (no sentiment). "
            "For real sentiment, set the matching API key env var."
        ),
    )
    api_key = st.sidebar.text_input(
        "News API key (optional)",
        type="password",
        help="Leave blank to use the env var (FINNHUB_API_KEY / POLYGON_API_KEY / ALPHAVANTAGE_API_KEY).",
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Privacy:** Your CSV is processed in-memory and never persisted "
        "by this app. Robinhood credentials are not supported on purpose."
    )
    return {
        "benchmark": benchmark.strip().upper() or "SPY",
        "history_period": history_period,
        "provider": provider,
        "api_key": api_key or None,
        "enable_finnhub": enable_finnhub,
        "enable_sec_edgar": enable_sec,
        "enable_stooq": enable_stooq,
    }


def _render_source_health(finnhub_key: str, sec_contact: str) -> None:
    """Show a tiny status badge for each data provider."""
    yf_ok = True
    try:
        import yfinance  # noqa: F401
    except ImportError:
        yf_ok = False

    requests_ok = True
    try:
        import requests  # noqa: F401
    except ImportError:
        requests_ok = False

    def _badge(name: str, ok: bool, hint: str) -> None:
        icon = "OK " if ok else "-- "
        st.sidebar.markdown(f"`{icon}` **{name}** — {hint}")

    _badge("yfinance", yf_ok, "primary; no key" if yf_ok else "not installed")
    _badge(
        "Finnhub",
        bool(finnhub_key) and requests_ok,
        "key set" if finnhub_key else "no FINNHUB_API_KEY (skipped)",
    )
    _badge(
        "SEC EDGAR",
        requests_ok,
        f"contact: {sec_contact}" if sec_contact else "no SEC_EDGAR_CONTACT (using default UA)",
    )
    _badge("Stooq", requests_ok, "free, no key" if requests_ok else "requests missing")


def _load_uploaded(uploaded_file) -> pd.DataFrame:
    raw = uploaded_file.read()
    return portfolio_loader.load_portfolio(io.BytesIO(raw))


def _load_sample() -> pd.DataFrame:
    sample_path = ROOT / "data" / "sample_portfolio.csv"
    return portfolio_loader.load_portfolio(sample_path)


def _format_pct(x):
    if x is None or pd.isna(x):
        return "—"
    return f"{x * 100:.2f}%"


def _format_money(x):
    if x is None or pd.isna(x):
        return "—"
    return f"${x:,.2f}"


def main() -> None:
    cfg = _sidebar()
    st.title("Portfolio AI Analyst")
    st.write(
        "Upload a CSV with `ticker, quantity, average_cost, current_price, market_value` "
        "(Robinhood column names like `Symbol`, `Shares`, `Average Cost`, `Last Price`, "
        "`Equity` are accepted)."
    )

    uploaded = st.file_uploader("Upload portfolio CSV", type=["csv"])
    use_sample = st.checkbox("Use the bundled sample portfolio instead", value=not uploaded)

    if not uploaded and not use_sample:
        st.info("Awaiting upload.")
        return

    try:
        portfolio = _load_uploaded(uploaded) if uploaded else _load_sample()
    except Exception as exc:
        st.error(f"Could not load portfolio: {exc}")
        return

    summary = portfolio_loader.portfolio_summary(portfolio)

    with st.expander("Portfolio summary", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Positions", summary["n_positions"])
        c2.metric("Market Value", _format_money(summary["total_market_value"]))
        c3.metric(
            "Unrealized P/L",
            _format_money(summary["total_unrealized_pl"]),
            delta=f"{summary['total_unrealized_pl_pct']:+.2f}%",
        )
        c4.metric(
            "Top Weight",
            _format_pct(summary["top_position_weight"]),
            help="Largest single-position weight in the book.",
        )
        st.dataframe(
            portfolio[
                [
                    "ticker",
                    "quantity",
                    "average_cost",
                    "current_price",
                    "market_value",
                    "unrealized_pl",
                    "unrealized_pl_pct",
                    "weight",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    if not st.button("Run analysis", type="primary"):
        st.info("Click **Run analysis** to fetch market data, fundamentals, and news.")
        return

    progress = st.progress(0.0, text="Starting analysis…")
    status = st.empty()

    def _on_progress(i: int, n: int, ticker: str) -> None:
        progress.progress(i / max(n, 1), text=f"Analyzing {ticker} ({i}/{n})…")

    try:
        per_ticker, summary, portfolio = analyst.analyze_portfolio(
            portfolio,
            benchmark=cfg["benchmark"],
            history_period=cfg["history_period"],
            news_provider=cfg["provider"],
            news_api_key=cfg["api_key"],
            progress_callback=_on_progress,
            enable_finnhub=cfg["enable_finnhub"],
            enable_sec_edgar=cfg["enable_sec_edgar"],
            enable_stooq=cfg["enable_stooq"],
        )
    except Exception as exc:
        progress.empty()
        st.exception(exc)
        return

    progress.progress(1.0, text="Done.")
    status.success("Analysis complete.")

    overview_rows = []
    for tk, a in per_ticker.items():
        overview_rows.append(
            {
                "ticker": tk,
                "weight": a.weight,
                "market_value": a.market_value,
                "unrealized_pl_pct": a.unrealized_pl_pct,
                "composite": round(a.score.composite_score, 1),
                "action": a.score.action_label,
            }
        )
    overview_df = pd.DataFrame(overview_rows).sort_values("composite", ascending=False)

    st.subheader("Action Overview")
    st.dataframe(
        overview_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "weight": st.column_config.NumberColumn(format="%.2f%%"),
            "market_value": st.column_config.NumberColumn(format="$%.2f"),
            "unrealized_pl_pct": st.column_config.NumberColumn(format="%.2f%%"),
            "composite": st.column_config.ProgressColumn(
                format="%.0f", min_value=0, max_value=100
            ),
        },
    )

    st.subheader("Action Buckets")
    bucket_cols = st.columns(5)
    bucket_names = [
        "Core Long-Term Hold",
        "Hold",
        "Hold but Do Not Add",
        "Trim Candidate",
        "Sell Candidate",
    ]
    for col, bucket in zip(bucket_cols, bucket_names):
        names = [tk for tk, a in per_ticker.items() if a.score.action_label == bucket]
        col.metric(bucket, len(names))
        col.caption(", ".join(names) if names else "—")

    st.subheader("Per-Ticker Detail")
    tickers = list(per_ticker.keys())
    selected = st.selectbox("Pick a ticker", tickers)
    a = per_ticker[selected]

    c1, c2, c3 = st.columns(3)
    c1.metric("Composite", f"{a.score.composite_score:.1f} / 100")
    c2.metric("Action", a.score.action_label)
    c3.metric("Weight", _format_pct(a.weight))

    sub_df = pd.DataFrame(
        [{"component": k.replace("_", " ").title(), "score": v}
         for k, v in a.score.sub_scores.items()]
    )
    st.bar_chart(sub_df, x="component", y="score", height=240)

    with st.expander("Markdown report (per-ticker)"):
        st.markdown(render_ticker_report(a))

    with st.expander("Full portfolio Markdown report"):
        portfolio_md = render_portfolio_report(
            portfolio=portfolio,
            ticker_analyses=per_ticker,
            summary=summary,
            benchmark=cfg["benchmark"],
        )
        st.markdown(portfolio_md)
        st.download_button(
            "Download portfolio report (.md)",
            data=portfolio_md.encode("utf-8"),
            file_name="portfolio_report.md",
            mime="text/markdown",
        )

    flagged = {tk: a for tk, a in per_ticker.items() if a.cross_source_warnings}
    if flagged:
        st.subheader("Cross-Source Disagreements")
        st.caption(
            f"{len(flagged)} ticker(s) had at least one metric where the data "
            "providers disagreed beyond their tolerance. Treat with care."
        )
        warn_rows = []
        for tk, a in flagged.items():
            for w in a.cross_source_warnings:
                warn_rows.append({"ticker": tk, "warning": w})
        st.dataframe(
            pd.DataFrame(warn_rows), use_container_width=True, hide_index=True
        )

    with st.expander("Source provenance (every metric)"):
        rows = []
        for tk, a in per_ticker.items():
            for m in a.iter_metrics():
                rows.append(
                    {
                        "ticker": tk,
                        "metric": m.name,
                        "value": m.value,
                        "source": m.source_name,
                        "api": m.api_name,
                        "url": m.source_url,
                        "retrieved": m.retrieval_date,
                    }
                )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
