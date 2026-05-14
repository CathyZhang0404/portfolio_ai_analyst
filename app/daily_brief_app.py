"""Daily brief web dashboard.

Run with::

    cd ~/portfolio_ai_analyst
    set -a; source .env; set +a
    python scripts/pull_robinhood.py      # writes data/robinhood_snapshot.json
    streamlit run app/daily_brief_app.py

Portfolio data comes from **data/robinhood_snapshot.json** only (not from CSV).

Open http://localhost:8501 in any browser.

What you see
------------
- KPI strip: portfolio MV, unrealized P/L, AI thesis exposure, # positions
- Theme allocation pie + table
- Concentration warning (auto-shown if AI thesis >= 50% of book)
- Per-theme expandable sections with a sortable holdings table
- Per-ticker detail: live quote, technicals (SMA/RSI/range/pivots),
  add/trim/stop zones, and last-N-hours news + sentiment from Finnhub

Everything runs locally.  Data: yfinance + Finnhub (your .env key).
The page caches data for 15 minutes so re-clicking doesn't spam APIs.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import daily_brief as DB
from src import portfolio_loader as PL

# Single source of truth for the Daily Brief (see ``scripts/pull_robinhood.py``).
SNAPSHOT_PATH = ROOT / "data" / "robinhood_snapshot.json"

st.set_page_config(
    page_title="Daily Brief - Portfolio AI Analyst",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Theme classification (matches the main-holdings canvas)
# ---------------------------------------------------------------------------

THEMES: dict[str, list[str]] = {
    "AI Semis & Hardware":          ["MU", "AMD", "INTC", "NVDA", "MRVL", "LITE", "CLS", "QCOM", "CRDO"],
    "AI Software & Cloud":          ["PLTR", "GOOGL", "AMZN", "MSFT"],
    "Data Center Power & Cooling":  ["VRT", "AMSC", "CEG", "NEE", "ETN", "CARR"],
    "Industrials & Infrastructure": ["STRL", "CAT", "WLDN"],
    "Gold & Strategic Materials":   ["SSRM", "MP", "KGC", "CDE"],
    "Other Tech":                   ["TSLA", "ANET"],
    "Fintech & Financials":         ["AFRM", "UBER", "FHN"],
    "Health, Consumer, Misc":       ["UNH", "EZPW", "W", "ABBV", "ELMT"],
}


def theme_for(ticker: str) -> str:
    for name, tickers in THEMES.items():
        if ticker in tickers:
            return name
    return "Other / Unclassified"


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_robinhood_snapshot_cached(path: str, mtime: float) -> tuple[pd.DataFrame, dict]:
    """Re-loads when the snapshot file mtime changes."""
    df, acct = PL.load_robinhood_snapshot(Path(path))
    return df, acct


@st.cache_resource(show_spinner=False)
def get_finnhub_client():
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if not key:
        return None
    try:
        from src.providers.finnhub import FinnhubClient

        return FinnhubClient(api_key=key)
    except Exception as exc:
        st.warning(f"Finnhub client failed to init: {exc}")
        return None


@st.cache_data(show_spinner=False, ttl=900)  # 15-min TTL
def fetch_market_context_cached(_marker: int) -> dict:
    return DB.get_market_context()


@st.cache_data(show_spinner=False, ttl=900)
def fetch_brief_entry_cached(
    ticker: str,
    qty: float,
    avg: float,
    px: float,
    mv: float,
    name: str,
    news_hours: int,
    history_period: str,
    portfolio_total_mv: float,
    use_finnhub: bool,
    include_social: bool,
    portfolio_ai_pct: float,
    _marker: int,
) -> dict:
    """Fetch and cache one ticker's brief.  Returns a serializable dict."""
    fc = get_finnhub_client() if use_finnhub else None
    pos = {
        "name": name,
        "quantity": qty,
        "average_cost": avg,
        "current_price": px,
        "market_value": mv,
    }
    entry = DB.build_brief_entry(
        ticker=ticker,
        position=pos,
        finnhub_client=fc,
        news_hours=news_hours,
        history_period=history_period,
        portfolio_total_mv=portfolio_total_mv,
        include_social=include_social,
        include_recommendation=True,
        portfolio_ai_pct=portfolio_ai_pct,
    )

    social_dict = None
    if entry.social is not None:
        s = entry.social
        social_dict = {
            "reddit_count": s.reddit_count,
            "stocktwits_count": s.stocktwits_count,
            "google_news_count": s.google_news_count,
            "hn_count": s.hn_count,
            "stocktwits_bullish": s.stocktwits_bullish,
            "stocktwits_bearish": s.stocktwits_bearish,
            "stocktwits_bull_ratio": s.stocktwits_bull_ratio,
            "reddit_buzz": s.reddit_buzz,
            "fetch_errors": s.fetch_errors,
            "posts": [
                {
                    "source": p.source,
                    "sub_source": p.sub_source,
                    "title": p.title,
                    "url": p.url,
                    "published_at": p.published_at,
                    "score": p.score,
                    "comments": p.comments,
                    "sentiment": p.sentiment,
                    "author": p.author,
                }
                for p in s.posts
            ],
        }

    rec_dict = None
    if entry.recommendation is not None:
        r = entry.recommendation
        rec_dict = {
            "action": r.action,
            "confidence": r.confidence,
            "score": r.score,
            "reasons": r.reasons,
            "alerts": r.alerts,
            "sentiment_label": r.sentiment_label,
            "sentiment_evidence": r.sentiment_evidence,
        }

    return {
        "ticker": entry.ticker,
        "name": entry.name,
        "quantity": entry.quantity,
        "average_cost": entry.average_cost,
        "market_value": entry.market_value,
        "unrealized_pl": entry.unrealized_pl,
        "unrealized_pl_pct": entry.unrealized_pl_pct,
        "weight": entry.weight,
        "sector": entry.sector,
        "industry": entry.industry,
        "earnings_date": entry.earnings_date,
        "sentiment_score": entry.sentiment_score,
        "bullish_ratio": entry.bullish_ratio,
        "bearish_ratio": entry.bearish_ratio,
        "headlines": entry.headlines,
        "levels": entry.levels.__dict__,
        "fetch_errors": entry.fetch_errors,
        "aggregate_sentiment_label": entry.aggregate_sentiment_label,
        "aggregate_sentiment_evidence": entry.aggregate_sentiment_evidence,
        "social": social_dict,
        "recommendation": rec_dict,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_money(x, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    sign = "+" if signed and x >= 0 else ""
    return f"{sign}${x:,.2f}"


def fmt_pct(x, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    sign = "+" if signed and x >= 0 else ""
    return f"{sign}{x * 100:.1f}%"


def fmt_num(x, places: int = 2) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    return f"{x:.{places}f}"


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

def sidebar() -> dict:
    st.sidebar.title("Daily Brief")
    st.sidebar.caption("Local-only. Your data stays on this machine.")
    st.sidebar.markdown("---")
    st.sidebar.subheader("Portfolio source")
    st.sidebar.caption(
        f"**{SNAPSHOT_PATH.name}** in `data/` — refresh with:\n\n`python scripts/pull_robinhood.py`"
    )
    snap = SNAPSHOT_PATH
    st.sidebar.text_input(
        "Snapshot path (fixed)",
        value=str(snap),
        disabled=True,
        help="To use another file, edit SNAPSHOT_PATH in daily_brief_app.py or symlink this path.",
    )

    st.sidebar.subheader("Filter (which tickers get a full brief)")
    min_value = st.sidebar.number_input(
        "Min market value ($)",
        min_value=0.0,
        max_value=100_000.0,
        value=0.0,
        step=500.0,
        help="Positions below this size are skipped unless the gain rule matches. "
        "Use **0** to analyze every stock line in the snapshot (matches Robinhood pull count).",
    )
    min_gain_pct = st.sidebar.slider(
        "OR unrealized gain ≥ (× cost basis)",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.25,
        format="%.2fx",
        help="1.00× = **+100%** vs cost basis (not '1%'). Default 0 = include small winners too.",
    )
    explicit_tickers = st.sidebar.text_input(
        "Explicit ticker list (overrides filters)",
        value="",
        placeholder="MU,PLTR,GOOGL",
    )

    st.sidebar.subheader("Data")
    news_hours = st.sidebar.selectbox(
        "News window (hours)",
        options=[12, 24, 48, 72, 168],
        index=2,
    )
    history_period = st.sidebar.selectbox(
        "Price history",
        options=["6mo", "1y", "2y", "5y"],
        index=1,
    )
    use_finnhub = st.sidebar.checkbox(
        "Use Finnhub (news + sentiment)",
        value=bool(os.environ.get("FINNHUB_API_KEY", "").strip()),
        help="Requires FINNHUB_API_KEY in .env",
    )
    use_social = st.sidebar.checkbox(
        "Use social / self-media sources",
        value=True,
        help="Reddit + StockTwits + Google News + Hacker News. Adds ~30-60s to first run.",
    )
    show_macro = st.sidebar.checkbox("Show market context", value=True)

    group_by = st.sidebar.radio(
        "Group per-ticker briefs by",
        options=["Action", "Theme"],
        index=0,
        help="Action: Strong Buy -> Buy -> Hold -> Trim -> Sell. Theme: AI / cloud / fintech / etc.",
    )

    st.sidebar.markdown("---")
    if st.sidebar.button("Refresh data (clear 15-min cache)"):
        st.cache_data.clear()
        st.toast("Cleared cache. Pulling fresh data...")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Data: yfinance (no key) + Finnhub (FINNHUB_API_KEY in .env). "
        "Cached 15 min. Decision support only - not investment advice."
    )

    return {
        "min_value": min_value,
        "min_gain_pct": min_gain_pct,
        "explicit_tickers": [t.strip().upper() for t in explicit_tickers.split(",") if t.strip()],
        "news_hours": news_hours,
        "history_period": history_period,
        "use_finnhub": use_finnhub,
        "use_social": use_social,
        "show_macro": show_macro,
        "group_by": group_by,
    }


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def filter_tickers(df: pd.DataFrame, min_value: float, min_gain_pct: float, explicit: list[str]) -> list[str]:
    if explicit:
        wanted = set(explicit)
        return [t for t in df["ticker"].tolist() if t in wanted]
    mv = pd.to_numeric(df["market_value"], errors="coerce").fillna(0)
    mask = mv >= min_value
    if "unrealized_pl_pct" in df.columns:
        gain = pd.to_numeric(df["unrealized_pl_pct"], errors="coerce").fillna(0)
        mask = mask | (gain >= min_gain_pct)
    tickers = df.loc[mask, "ticker"].tolist()
    # Stable sort: same as CSV / Robinhood pull (by MV desc)
    mv_map = dict(zip(df["ticker"], mv))
    tickers.sort(key=lambda t: mv_map.get(t, 0.0), reverse=True)
    return tickers


def render_kpi_strip(
    df: pd.DataFrame,
    tracked: list[str],
    account_summary: dict | None = None,
    account_json_tried: list[str] | None = None,
) -> None:
    stocks_mv = float(df["market_value"].fillna(0).sum())
    total_pl = float(df.get("unrealized_pl", pd.Series([0])).fillna(0).sum())
    ai_tickers = (
        THEMES["AI Semis & Hardware"]
        + THEMES["AI Software & Cloud"]
        + THEMES["Data Center Power & Cooling"]
    )
    ai_mv = float(df[df["ticker"].isin(ai_tickers)]["market_value"].fillna(0).sum())
    ai_pct = ai_mv / stocks_mv if stocks_mv else 0

    # ---- Row 1: RH total vs stocks-only (cannot miss) -------------------------
    rh_total_preview = None
    if account_summary:
        te = account_summary.get("total_equity")
        if te is not None:
            rh_total_preview = float(te)
    if rh_total_preview is not None:
        r1, r2 = st.columns(2)
        r1.metric("Robinhood total equity (app)", fmt_money(rh_total_preview))
        r2.metric("Stocks only (snapshot sum)", fmt_money(stocks_mv))
        gap = rh_total_preview - stocks_mv
        if abs(gap) > 100:
            st.caption(
                "The two numbers above are both **correct**: the app total includes cash, crypto, options, "
                "margin, and other balances. Only the **stock list** in the snapshot (~middle row) sums to "
                "the left amount. **Expand the breakdown below** — the last column **Other** is chosen so "
                "everything adds to Robinhood’s total."
            )
        st.markdown("---")
    elif account_json_tried:
        with st.expander("Robinhood account totals missing from snapshot", expanded=False):
            st.code("\n".join(account_json_tried), language="text")
            st.caption("Run `python scripts/pull_robinhood.py` to refresh **robinhood_snapshot.json**.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Stocks MV", fmt_money(stocks_mv))
    c2.metric(
        "Stock Unrealized P/L",
        fmt_money(total_pl, signed=True),
        delta=fmt_pct(total_pl / (stocks_mv - total_pl) if (stocks_mv - total_pl) else 0, signed=True),
    )
    c3.metric(
        "AI thesis exposure",
        fmt_pct(ai_pct),
        delta=("Concentrated" if ai_pct >= 0.5 else "Balanced"),
        delta_color=("inverse" if ai_pct >= 0.5 else "off"),
    )
    c4.metric("In brief (filtered)", f"{len(tracked)} / {len(df)}")

    st.caption(
        f"{len(df)} stock line(s) in snapshot. The **per-ticker brief** runs on **{len(tracked)}** "
        f"after the sidebar filter. **Stocks MV** is the sum of all snapshot rows — "
        f"Robinhood **total equity** (cash / margin / options / crypto) is above when the pull included it."
    )

    # ---- Account-level breakdown if we have it -------------------------------
    # The CSV only contains stock positions.  Robinhood's app shows the FULL
    # account = stocks + cash + options + crypto.  scripts/pull_robinhood.py
    # writes a JSON sidecar with the breakdown so we can show it here.
    if account_summary:
        cash = float(account_summary.get("cash") or 0)
        options = float(account_summary.get("options_equity") or 0)
        crypto = float(account_summary.get("crypto_equity") or 0)
        rh_total = account_summary.get("total_equity")
        rh_total = float(rh_total) if rh_total is not None else None

        known_sum = stocks_mv + cash + options + crypto
        remainder = (rh_total - known_sum) if rh_total is not None else None

        st.markdown("**Full Robinhood account**")
        st.caption(
            "**TOTAL** is what Robinhood reports. **Other** is the plug so Stocks + Cash + Options + Crypto + Other = TOTAL "
            "(covers margin, unsettled funds, bonds, stock-lending, and anything this API does not line-item)."
        )
        a1, a2, a3, a4, a5, a6 = st.columns(6)
        a1.metric("Stocks", fmt_money(stocks_mv))
        a2.metric("Cash", fmt_money(cash))
        cp = account_summary.get("cash_portfolio")
        cu = account_summary.get("cash_uncleared_deposits")
        if cp is not None or cu is not None:
            a2.caption(
                f"portfolio_cash {fmt_money(float(cp or 0))} + uncleared {fmt_money(float(cu or 0))}"
            )
        a3.metric("Options", fmt_money(options))
        oa = account_summary.get("options_equity_aggregate")
        oo = account_summary.get("options_equity_open")
        if oa is not None and oo is not None and (float(oa) > 0 or float(oo) > 0):
            a3.caption(f"agg {fmt_money(float(oa))} · open {fmt_money(float(oo))}")
        a4.metric("Crypto", fmt_money(crypto))
        if remainder is not None:
            a5.metric("Other (RH)", fmt_money(remainder))
        else:
            a5.metric("Other (RH)", "n/a")
        display_total = rh_total if rh_total is not None else known_sum
        a6.metric("TOTAL (RH)", fmt_money(display_total))

        pref = account_summary.get("portfolio_securities_value_ref")
        if pref is not None:
            pref_f = float(pref)
            sec_gap = stocks_mv - pref_f
            if abs(sec_gap) > 500:
                st.warning(
                    f"**Stocks MV** (sum of snapshot rows, {fmt_money(stocks_mv)}) differs from Robinhood’s "
                    f"**portfolio market value** field in the API ({fmt_money(pref_f)}, gap {fmt_money(sec_gap, signed=True)}). "
                    "That usually means some equity lines were missing or priced with a fallback — "
                    "re-run `pull_robinhood.py` and check stderr for `(holdings)` warnings."
                )
            else:
                st.caption(
                    f"Robinhood API **portfolio market value** (securities subtotal): {fmt_money(pref_f)} — "
                    f"matches row-sum Stocks MV within ~$500."
                )

        if rh_total is not None and remainder is not None and abs(remainder) < 1.0:
            st.success("Breakdown reconciles with Robinhood’s total (within $1).")

        pulled_at = account_summary.get("pulled_at")
        if pulled_at:
            st.caption(f"_Snapshot pulled at {pulled_at}. Re-run `python scripts/pull_robinhood.py` after trades._")
    else:
        st.caption(
            "_Refresh snapshot with `python scripts/pull_robinhood.py` — "
            "account line items come from the same pull._"
        )

    if ai_pct >= 0.5:
        st.warning(
            f"**Concentration risk:** AI thesis is {ai_pct * 100:.0f}% of your stocks. "
            f"A 20% AI-sector decline = roughly {fmt_money(ai_mv * 0.2)} on paper. "
            "Gold/strategic-materials hedge is undersized."
        )


def render_market_context(market_ctx: dict) -> None:
    if not market_ctx:
        return
    st.subheader("Market Context")
    rows = []
    for tk, m in market_ctx.items():
        if m.get("price") is None:
            rows.append({"Indicator": m["name"], "Price": "n/a", "1d": "n/a", "5d": "n/a"})
            continue
        if tk == "^TNX":
            px = f"{m['price']:.2f}%"
        elif tk == "^VIX":
            px = f"{m['price']:.2f}"
        else:
            px = fmt_money(m["price"])
        rows.append(
            {
                "Indicator": m["name"],
                "Price": px,
                "1d": fmt_pct(m.get("day_change_pct"), signed=True),
                "5d": fmt_pct(m.get("week_change_pct"), signed=True),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_theme_allocation(df: pd.DataFrame, tracked: list[str]) -> None:
    tracked_df = df[df["ticker"].isin(tracked)].copy()
    tracked_df["theme"] = tracked_df["ticker"].apply(theme_for)
    theme_mv = (
        tracked_df.groupby("theme")["market_value"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    total = theme_mv["market_value"].sum()
    theme_mv["share"] = theme_mv["market_value"] / total

    st.subheader("Theme Allocation")
    col1, col2 = st.columns([1, 1])
    with col1:
        try:
            import plotly.express as px  # type: ignore

            fig = px.pie(
                theme_mv,
                values="market_value",
                names="theme",
                hole=0.45,
            )
            fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=360)
            st.plotly_chart(fig, width="stretch")
        except ImportError:
            st.bar_chart(theme_mv.set_index("theme")["market_value"])
    with col2:
        display = theme_mv.copy()
        display["market_value"] = display["market_value"].map(fmt_money)
        display["share"] = display["share"].map(lambda x: f"{x * 100:.1f}%")
        display = display.rename(columns={"theme": "Theme", "market_value": "MV", "share": "Share"})
        st.dataframe(display, width="stretch", hide_index=True)


def render_holdings_overview(df: pd.DataFrame, tracked: list[str]) -> None:
    """Sortable, color-coded overview of all tracked main holdings."""
    rows = []
    for tk in tracked:
        r = df[df["ticker"] == tk]
        if r.empty:
            continue
        row = r.iloc[0]
        avg = float(row.get("average_cost") or 0)
        px = float(row.get("current_price") or 0)
        qty = float(row.get("quantity") or 0)
        mv = float(row.get("market_value") or 0)
        pl = (px - avg) * qty if avg else 0
        pl_pct = (px - avg) / avg if avg else 0
        rows.append(
            {
                "Ticker": tk,
                "Theme": theme_for(tk),
                "Qty": qty,
                "Avg": avg,
                "Price": px,
                "MV": mv,
                "P/L $": pl,
                "P/L %": pl_pct,
            }
        )
    over = pd.DataFrame(rows).sort_values("MV", ascending=False)

    st.subheader("Holdings Overview")
    st.dataframe(
        over,
        width="stretch",
        hide_index=True,
        column_config={
            "Qty": st.column_config.NumberColumn(format="%.2f"),
            "Avg": st.column_config.NumberColumn(format="$%.2f"),
            "Price": st.column_config.NumberColumn(format="$%.2f"),
            "MV": st.column_config.NumberColumn(format="$%.0f"),
            "P/L $": st.column_config.NumberColumn(format="$%+,.0f"),
            "P/L %": st.column_config.NumberColumn(format="%+.0f%%"),
        },
    )


ACTION_BADGE_STYLE = {
    "Strong Buy":    ("success", "[STRONG BUY]"),
    "Buy":           ("success", "[BUY]"),
    "Hold":          ("info",    "[HOLD]"),
    "Hold (no add)": ("warning", "[HOLD/NO ADD]"),
    "Trim":          ("warning", "[TRIM]"),
    "Sell":          ("danger",  "[SELL]"),
}


def render_per_ticker(brief_data: dict, news_hours: int) -> None:
    """Detailed per-ticker block, given the cached dict from fetch_brief_entry_cached."""
    lv = brief_data["levels"]
    name = brief_data.get("name") or ""
    rec = brief_data.get("recommendation") or {}
    action = rec.get("action", "")
    conf = rec.get("confidence", 0)

    header = f"{brief_data['ticker']}" + (f" - {name}" if name else "")
    if action:
        header += f"   {ACTION_BADGE_STYLE.get(action, ('info', f'[{action}]'))[1]}  (conf {conf})"
    if brief_data.get("_extra_header"):
        header += brief_data["_extra_header"]

    with st.expander(header, expanded=False):
        # Recommendation card at top
        if rec:
            tone, badge = ACTION_BADGE_STYLE.get(action, ("info", f"[{action}]"))
            msg_block = (
                f"**Recommendation: {action}** &nbsp;&nbsp; confidence {conf}/100, raw score "
                f"{rec.get('score', 0):+.2f}"
            )
            if tone == "success":
                st.success(msg_block)
            elif tone == "warning":
                st.warning(msg_block)
            elif tone == "danger":
                st.error(msg_block)
            else:
                st.info(msg_block)

            if rec.get("reasons"):
                with st.expander("Why this call", expanded=False):
                    for r in rec["reasons"]:
                        st.markdown(f"- {r}")
            if rec.get("alerts"):
                with st.expander(f"Alerts ({len(rec['alerts'])})", expanded=True):
                    for a in rec["alerts"]:
                        st.warning(a)
        # Position line + quote line
        avg = brief_data.get("average_cost")
        qty = brief_data.get("quantity")
        mv = brief_data.get("market_value")
        pl = brief_data.get("unrealized_pl")
        pl_pct = brief_data.get("unrealized_pl_pct")
        pos_line = (
            f"**Position:** {qty:g} sh @ avg {fmt_money(avg)} -> MV {fmt_money(mv)}"
            f" | P/L {fmt_money(pl, signed=True)} ({fmt_pct(pl_pct, signed=True)})"
        )
        st.markdown(pos_line)
        if lv.get("current_price") is not None:
            st.markdown(
                f"**Quote:** {fmt_money(lv['current_price'])} "
                f"({fmt_pct(lv.get('day_change_pct'), signed=True)} today, "
                f"5d {fmt_pct(lv.get('return_5d'), signed=True)}, "
                f"1m {fmt_pct(lv.get('return_1m'), signed=True)}, "
                f"YTD {fmt_pct(lv.get('return_ytd'), signed=True)})"
            )

        meta_bits = []
        if brief_data.get("sector"):
            meta_bits.append(f"Sector: {brief_data['sector']}")
            if brief_data.get("industry"):
                meta_bits[-1] += f" / {brief_data['industry']}"
        if brief_data.get("earnings_date"):
            meta_bits.append(f"Next earnings: {brief_data['earnings_date']}")
        if meta_bits:
            st.caption(" | ".join(meta_bits))

        # Technical + action
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Technical**")
            st.markdown(
                f"- Trend: **{lv.get('trend') or '?'}**\n"
                f"- SMA50 {fmt_money(lv.get('sma_50'))} / SMA200 {fmt_money(lv.get('sma_200'))}\n"
                f"- RSI(14): {fmt_num(lv.get('rsi_14'), 0)}\n"
                f"- 60d range: {fmt_money(lv.get('range_60d_low'))} - {fmt_money(lv.get('range_60d_high'))}\n"
                f"- 52w range: {fmt_money(lv.get('range_52w_low'))} - {fmt_money(lv.get('range_52w_high'))}\n"
                f"- Pivots: R2 {fmt_money(lv.get('pivot_r2'))} / R1 {fmt_money(lv.get('pivot_r1'))}"
                f" / P {fmt_money(lv.get('pivot_p'))} / S1 {fmt_money(lv.get('pivot_s1'))}"
                f" / S2 {fmt_money(lv.get('pivot_s2'))}"
            )
        with c2:
            st.markdown("**Action levels**")
            st.markdown(
                f"- Add zone:  {fmt_money(lv.get('add_zone_low'))} - {fmt_money(lv.get('add_zone_high'))}\n"
                f"- Trim zone: {fmt_money(lv.get('trim_zone_low'))} - {fmt_money(lv.get('trim_zone_high'))}\n"
                f"- Hard stop: {fmt_money(lv.get('stop_loss'))}"
            )

        # News + sentiment
        s = brief_data.get("sentiment_score")
        bull = brief_data.get("bullish_ratio")
        bear = brief_data.get("bearish_ratio")
        headlines = brief_data.get("headlines") or []
        if s is not None or headlines:
            sent_line = f"**News (last {news_hours}h)** - sentiment {fmt_num(s, 2)}"
            if bull is not None or bear is not None:
                sent_line += f" (bull {fmt_pct(bull)} / bear {fmt_pct(bear)})"
            st.markdown(sent_line)
            if headlines:
                for h in headlines[:6]:
                    t = (h.get("published_at") or "")[:16].replace("T", " ")
                    pub = h.get("publisher") or ""
                    title = h.get("headline") or "(no headline)"
                    url = h.get("url") or ""
                    if url:
                        st.markdown(f"- {t} [{pub}] [{title}]({url})")
                    else:
                        st.markdown(f"- {t} [{pub}] {title}")
            else:
                st.caption(f"No qualifying headlines in last {news_hours}h.")

        # ---- Multi-source social/self-media block ----
        social = brief_data.get("social")
        agg_label = brief_data.get("aggregate_sentiment_label")
        if social or agg_label:
            sub_summary = []
            if agg_label:
                sub_summary.append(f"**Cross-source sentiment:** {agg_label}")
            if brief_data.get("aggregate_sentiment_evidence"):
                ev = brief_data["aggregate_sentiment_evidence"]
                sub_summary.append(f"_{' | '.join(ev)}_")
            if social:
                counts = []
                if social.get("reddit_count"):
                    counts.append(f"Reddit {social['reddit_count']} (buzz {social.get('reddit_buzz', 0)})")
                if social.get("stocktwits_count"):
                    sb = social.get("stocktwits_bullish", 0)
                    sbear = social.get("stocktwits_bearish", 0)
                    counts.append(f"StockTwits {social['stocktwits_count']} ({sb}B/{sbear}b)")
                if social.get("google_news_count"):
                    counts.append(f"Google News {social['google_news_count']}")
                if social.get("hn_count"):
                    counts.append(f"HN {social['hn_count']}")
                if counts:
                    sub_summary.append("**Sources:** " + " | ".join(counts))
            if sub_summary:
                st.markdown("---")
                st.markdown(f"**Self-media & news (last {news_hours}h)**")
                for line in sub_summary:
                    st.markdown(line)

            if social and social.get("posts"):
                # Group by source for cleaner browsing.
                by_src: dict[str, list[dict]] = {}
                for p in social["posts"]:
                    by_src.setdefault(p["source"], []).append(p)

                src_label = {
                    "reddit": "Reddit",
                    "stocktwits": "StockTwits",
                    "google_news": "Google News (WSJ / Reuters / Bloomberg / Seeking Alpha / blogs)",
                    "hackernews": "Hacker News",
                }
                for src, plist in by_src.items():
                    with st.expander(f"{src_label.get(src, src)} - {len(plist)} items", expanded=False):
                        for p in plist[:12]:
                            t = (p.get("published_at") or "")[:16].replace("T", " ")
                            sub = p.get("sub_source") or src
                            title = p.get("title") or "(no title)"
                            url = p.get("url") or ""
                            extras = []
                            if p.get("score") is not None:
                                extras.append(f"score {p['score']}")
                            if p.get("comments") is not None:
                                extras.append(f"{p['comments']} comments")
                            if p.get("sentiment"):
                                extras.append(p["sentiment"])
                            if p.get("author"):
                                extras.append(f"by {p['author']}")
                            extras_str = (" - " + ", ".join(extras)) if extras else ""
                            if url:
                                st.markdown(f"- `{t}` **[{sub}]** [{title}]({url}){extras_str}")
                            else:
                                st.markdown(f"- `{t}` **[{sub}]** {title}{extras_str}")

        if brief_data.get("fetch_errors"):
            with st.expander("Fetch errors"):
                for err in brief_data["fetch_errors"]:
                    st.error(err)


def main() -> None:
    cfg = sidebar()
    st.title("Daily Brief")
    st.caption(
        "Your portfolio's tactical view - position context, technicals, action levels, news."
    )

    # Load Robinhood snapshot (written by scripts/pull_robinhood.py)
    snap = SNAPSHOT_PATH.resolve()
    if not snap.is_file():
        st.error(f"Snapshot not found: `{snap}`")
        st.info(
            "Run a fresh pull (writes **data/robinhood_snapshot.json**):\n\n"
            "```bash\npython scripts/pull_robinhood.py\n```\n\n"
            "Optional: add `--legacy-csv` if you still want **my_robinhood.csv** for `run_analysis.py`."
        )
        st.stop()
    try:
        df, account_summary = load_robinhood_snapshot_cached(str(snap), snap.stat().st_mtime)
    except PL.PortfolioLoadError as exc:
        st.error(str(exc))
        st.stop()

    tracked = filter_tickers(df, cfg["min_value"], cfg["min_gain_pct"], cfg["explicit_tickers"])
    if not tracked:
        st.warning("No positions match the filter. Lower the threshold in the sidebar.")
        st.stop()

    acct = account_summary or {}
    acct_try: list[str] = [str(snap)]
    if not acct or acct.get("total_equity") is None:
        acct_try = [str(snap), "(missing account.total_equity — re-run pull_robinhood)"]
    render_kpi_strip(
        df,
        tracked,
        acct if acct.get("total_equity") is not None else None,
        acct_try if acct.get("total_equity") is None else None,
    )
    st.divider()

    if cfg["show_macro"]:
        with st.spinner("Loading market context..."):
            market_ctx = fetch_market_context_cached(int(time.time() // 900))
        render_market_context(market_ctx)
        st.divider()

    render_theme_allocation(df, tracked)
    st.divider()

    render_holdings_overview(df, tracked)
    st.divider()

    # Per-ticker section
    st.subheader("Per-Ticker Brief")
    st.caption(
        "Click any ticker to expand its full brief (technicals + news). "
        "First load fetches all data; cached for 15 minutes."
    )

    total_mv = float(df["market_value"].fillna(0).sum())
    df_indexed = df.set_index("ticker", drop=False)

    # Compute portfolio AI exposure for the rec engine.
    ai_tickers = (
        THEMES["AI Semis & Hardware"]
        + THEMES["AI Software & Cloud"]
        + THEMES["Data Center Power & Cooling"]
    )
    ai_mv = float(df[df["ticker"].isin(ai_tickers)]["market_value"].fillna(0).sum())
    ai_pct = ai_mv / total_mv if total_mv else 0.0

    # Group by theme for display order
    by_theme: dict[str, list[str]] = {}
    for tk in tracked:
        by_theme.setdefault(theme_for(tk), []).append(tk)

    cache_marker = int(time.time() // 900)  # rotates every 15 min
    progress = st.progress(0, text="Fetching ticker briefs (cached after first run)...")
    fetched: dict[str, dict] = {}
    total = len(tracked)
    done = 0
    for theme, tks in by_theme.items():
        tks_sorted = sorted(
            tks,
            key=lambda t: float(df_indexed.loc[t, "market_value"] if t in df_indexed.index else 0),
            reverse=True,
        )
        for tk in tks_sorted:
            row = df_indexed.loc[tk]
            if hasattr(row, "iloc") and getattr(row, "ndim", 1) > 1:
                row = row.iloc[0]
            fetched[tk] = fetch_brief_entry_cached(
                ticker=tk,
                qty=float(row.get("quantity") or 0),
                avg=float(row.get("average_cost") or 0),
                px=float(row.get("current_price") or 0),
                mv=float(row.get("market_value") or 0),
                name=str(row.get("name") or ""),
                news_hours=int(cfg["news_hours"]),
                history_period=cfg["history_period"],
                portfolio_total_mv=total_mv,
                use_finnhub=cfg["use_finnhub"],
                include_social=cfg["use_social"],
                portfolio_ai_pct=ai_pct,
                _marker=cache_marker,
            )
            done += 1
            progress.progress(done / max(total, 1), text=f"Fetched {done}/{total}")
    progress.empty()

    # ---- Executive Summary + Alerts (must run after fetched is populated) ----
    render_executive_summary(fetched, df, ai_pct)
    st.divider()
    render_alerts_panel(fetched)
    st.divider()
    render_action_distribution(fetched)
    st.divider()

    st.subheader("Per-Ticker Brief")
    st.caption(
        "Each ticker shows the system's recommendation + reasons + alerts up top, "
        "then position, quote, technicals, action levels, and posts from Reddit / StockTwits / Google News / Hacker News."
    )

    if cfg.get("group_by", "Action") == "Action":
        render_briefs_by_action(fetched, by_theme, cfg)
    else:
        for theme, tks in by_theme.items():
            tks_sorted = sorted(
                tks,
                key=lambda t: fetched.get(t, {}).get("market_value") or 0,
                reverse=True,
            )
            n = len(tks_sorted)
            theme_mv = sum((fetched.get(t, {}).get("market_value") or 0) for t in tks_sorted)
            st.markdown(f"### {theme}  ({n} positions, {fmt_money(theme_mv)})")
            for tk in tks_sorted:
                render_per_ticker(fetched[tk], cfg["news_hours"])
            st.markdown("")


# ---------------------------------------------------------------------------
# New top-level sections: Executive Summary + Alerts + Action Distribution
# ---------------------------------------------------------------------------

def render_executive_summary(fetched: dict[str, dict], full_df: pd.DataFrame, ai_pct: float) -> None:
    """Plain-English summary from per-ticker recommendations.

    ``total_mv`` / ``total_pl`` in the first sentence reflect **only the
    tickers in ``fetched``** (sidebar filter).  If that differs from the full
    CSV, a caption shows the full-book stock MV so the numbers never look
    "off" vs Robinhood.
    """
    from src import recommendations as REC

    recs = []
    total_pl_tracked = 0.0
    total_mv_tracked = 0.0
    for tk, d in fetched.items():
        rec_dict = d.get("recommendation")
        if not rec_dict:
            continue
        recs.append(
            REC.Recommendation(
                ticker=tk,
                action=rec_dict["action"],
                confidence=rec_dict["confidence"],
                score=rec_dict["score"],
                reasons=rec_dict.get("reasons", []),
                alerts=rec_dict.get("alerts", []),
            )
        )
        if d.get("unrealized_pl") is not None:
            total_pl_tracked += float(d["unrealized_pl"])
        if d.get("market_value") is not None:
            total_mv_tracked += float(d["market_value"])

    full_mv = float(pd.to_numeric(full_df["market_value"], errors="coerce").fillna(0).sum())
    n_full = len(full_df)
    n_tracked = len(fetched)

    summary = REC.portfolio_summary(
        recs, total_mv=total_mv_tracked, total_pl=total_pl_tracked, ai_pct=ai_pct
    )
    st.subheader("Executive Summary")
    st.markdown(summary)
    if n_tracked < n_full or abs(total_mv_tracked - full_mv) > 1.0:
        st.caption(
            f"**Full stock book (all CSV rows):** {n_full} positions, {fmt_money(full_mv)} MV. "
            f"The paragraph above describes the **{n_tracked}** names that passed the sidebar filter."
        )


def render_alerts_panel(fetched: dict[str, dict]) -> None:
    """Top alerts across the whole book - earnings soon, RSI extremes, breakdowns, etc."""
    from src import recommendations as REC

    recs = []
    for tk, d in fetched.items():
        rec_dict = d.get("recommendation")
        if not rec_dict:
            continue
        recs.append(
            REC.Recommendation(
                ticker=tk,
                action=rec_dict["action"],
                confidence=rec_dict["confidence"],
                score=rec_dict["score"],
                reasons=rec_dict.get("reasons", []),
                alerts=rec_dict.get("alerts", []),
            )
        )

    alerts = REC.portfolio_alerts(recs, top_n=14)
    st.subheader(f"Alerts ({len(alerts)})")
    if not alerts:
        st.success("No high-priority alerts. Book looks tactically clean.")
        return
    for a in alerts:
        msg = f"**{a['ticker']}** - {a['message']}"
        if a["severity"] == "high":
            st.error(msg)
        elif a["severity"] == "medium":
            st.warning(msg)
        else:
            st.info(msg)


# Order from most bullish to most bearish. Anything not in this list (or
# missing a recommendation) gets bucketed under "Unrated" at the end.
ACTION_ORDER = (
    "Strong Buy",
    "Buy",
    "Hold",
    "Hold (no add)",
    "Trim",
    "Sell",
)


def render_briefs_by_action(fetched: dict[str, dict], by_theme: dict[str, list[str]], cfg: dict) -> None:
    """Render per-ticker briefs grouped by recommended action.

    Sort order: Strong Buy -> Buy -> Hold -> Hold (no add) -> Trim -> Sell.
    Within each bucket, tickers are sorted by market value (largest first)
    so the most impactful positions in each action show up first.
    """
    # Bucket tickers by action.
    buckets: dict[str, list[str]] = {label: [] for label in ACTION_ORDER}
    unrated: list[str] = []
    for tk, data in fetched.items():
        rec = data.get("recommendation") or {}
        action = rec.get("action")
        if action in buckets:
            buckets[action].append(tk)
        else:
            unrated.append(tk)

    ticker_to_theme = {tk: theme for theme, tks in by_theme.items() for tk in tks}

    def _sort_key(tk: str) -> float:
        return float(fetched.get(tk, {}).get("market_value") or 0)

    for label in ACTION_ORDER:
        tks = sorted(buckets[label], key=_sort_key, reverse=True)
        if not tks:
            continue
        bucket_mv = sum(_sort_key(tk) for tk in tks)
        st.markdown(f"### {label}  ({len(tks)} positions, {fmt_money(bucket_mv)})")
        for tk in tks:
            theme = ticker_to_theme.get(tk, "Other")
            data = fetched[tk]
            # Append theme + MV to make it scannable in this view.
            mv_str = fmt_money(data.get("market_value") or 0)
            data["_extra_header"] = f"   [{theme}, {mv_str}]"
            render_per_ticker(data, cfg["news_hours"])
            data.pop("_extra_header", None)
        st.markdown("")

    if unrated:
        st.markdown(f"### Unrated  ({len(unrated)} positions)")
        for tk in sorted(unrated, key=_sort_key, reverse=True):
            render_per_ticker(fetched[tk], cfg["news_hours"])


def render_action_distribution(fetched: dict[str, dict]) -> None:
    """Counts + ticker list per recommendation bucket."""
    buckets: dict[str, list[str]] = {}
    for tk, d in fetched.items():
        rec_dict = d.get("recommendation")
        if not rec_dict:
            continue
        buckets.setdefault(rec_dict["action"], []).append(tk)

    st.subheader("Action Distribution")
    order = ["Strong Buy", "Buy", "Hold", "Hold (no add)", "Trim", "Sell"]
    cols = st.columns(len(order))
    for col, label in zip(cols, order):
        tks = buckets.get(label, [])
        col.metric(label, len(tks))
        if tks:
            col.caption(", ".join(tks[:8]) + (f", +{len(tks) - 8}" if len(tks) > 8 else ""))


if __name__ == "__main__":
    main()
