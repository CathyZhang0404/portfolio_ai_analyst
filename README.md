# portfolio_ai_analyst

A research and decision-support system for a Robinhood-style stock
portfolio.  Upload a CSV, get per-ticker valuation / quality / momentum /
news context, a composite 0-100 score, and a clear action label
(`Core Long-Term Hold`, `Hold`, `Hold but Do Not Add`, `Trim Candidate`,
`Sell Candidate`).

> **Not financial advice.** This system never connects to your brokerage,
> never stores Robinhood credentials, and never places trades. It is a
> read-only research tool.

---

## Git / GitHub (without leaking secrets)

**Do not commit:** `.env`, `data/robinhood_snapshot.json`, exported CSVs under
`data/`, or generated reports under `reports/` — they can hold API keys or
your real positions. These paths are listed in `.gitignore`. Before every
commit, run `git status` and confirm those files are **not** staged.

From the project root on your machine:

```bash
git init -b main
git add -A
git status                    # verify .env and data/* snapshots are absent
git commit -m "Initial commit: portfolio_ai_analyst"
```

Create an empty repository on GitHub (prefer **Private** for a personal trading
stack), then:

```bash
git remote add origin https://github.com/CathyZhang0404/YOUR_REPO.git
git push -u origin main
```

If `Finnhub` or other keys have ever been pasted into chat or an old commit,
rotate them in the provider’s dashboard.

---

## Features

- **CSV-only input.** Use Robinhood's exported portfolio CSV (or any CSV
  with `ticker, quantity, average_cost, current_price, market_value`).
  The loader also accepts Robinhood's native column names (`Symbol`,
  `Shares`, `Average Cost`, `Last Price`, `Equity`).
- **Multi-source data fetching with automatic disagreement flagging.**
  - `yfinance`  — primary: prices + fundamentals + headlines (no key)
  - `Finnhub`   — fundamentals + **real news sentiment** + quote (free key)
  - `SEC EDGAR` — authoritative quarterly fundamentals for US filers
  - `Stooq`     — independent price cross-check (no key)

  The `cross_check` layer reconciles them into a single consensus value
  and **warns** when providers disagree past a per-metric tolerance
  (e.g. ±2% on prices, ±15% on P/E).  Catches yfinance data bugs
  (split-adjustment glitches, stale fundamentals, etc.) automatically.
- **Fundamentals.** Trailing PE, forward PE, PEG, P/S, P/B, EV/EBITDA,
  revenue growth, EPS growth, gross / operating / net margin, ROE / ROA,
  debt/equity, current ratio, FCF, beta, dividend yield, market cap.
- **Historical valuation comparison.** Builds an approximate trailing P/E
  band from yfinance quarterly statements and reports today's percentile
  / z-score against it.
- **News & sentiment.** Defaults to **Finnhub** when a key is set
  (real bullish/bearish ratio + headlines).  Falls back to yfinance
  headlines.  Pluggable adapters for Polygon and Alpha Vantage too.
- **Composite scoring.** Six weighted sub-scores -> 0-100 composite
  score -> action label, with a written rationale per ticker.
- **Source tracking on every metric.** Each value carries
  `source_name`, `source_url`, `api_name`, and `retrieval_date` (see
  `src/sources.py`).  Cross-source consensus metrics record which
  provider was picked and why.
- **Markdown reports.** Per-portfolio + per-ticker.  Top of the portfolio
  report lists every ticker with cross-source disagreements.
- **Streamlit app.** Upload, run, view, download a report.
- **Daily-brief dashboard** (`app/daily_brief_app.py`) with:
  - **Executive Summary** — auto-generated plain-English read of the book
    (total MV, P/L, AI exposure, list of trim / sell / buy candidates).
  - **Alerts panel** — high / medium / low severity flags across the book
    (200-DMA breaks, extreme RSI, earnings within 7 days, deep losers,
    concentration risk, sentiment divergences).
  - **Per-ticker recommendation** card with action label
    (`Strong Buy / Buy / Hold / Hold (no add) / Trim / Sell`),
    confidence, reasons, and ticker-specific alerts.
  - **Action distribution** strip showing how many holdings fall in each
    bucket, with ticker lists.
- **Multi-source social & self-media signals** (no API keys required):
  - **Reddit** — r/stocks, r/wallstreetbets, r/investing, r/StockMarket,
    r/options.  Upvote / comment volume becomes a "buzz" proxy.
  - **StockTwits** — explicit bullish vs bearish votes per ticker, daily.
  - **Google News RSS** — aggregates WSJ, Reuters, Bloomberg, CNBC,
    Seeking Alpha, Substacks, and independent blogs.
  - **Hacker News** — tech-stock chatter via the Algolia API.
  - Sentiment is fused across sources into one label
    (`strong bullish / bullish / neutral / bearish / strong bearish`) that
    feeds the recommendation engine.

---

## Project layout

```
portfolio_ai_analyst/
├── README.md
├── requirements.txt
├── .env.example               # Copy to .env and fill in API keys
├── run_analysis.py            # CLI entry point
├── src/
│   ├── __init__.py
│   ├── analyst.py             # Multi-source pipeline orchestrator
│   ├── cross_check.py         # ConsensusMetric + disagreement detection
│   ├── portfolio_loader.py    # Robinhood CSV loader + normalizer
│   ├── market_data.py         # yfinance prices, history, momentum, alpha
│   ├── fundamentals.py        # yfinance fundamentals
│   ├── valuation.py           # Current vs historical P/E
│   ├── news_sentiment.py      # News + sentiment fallback chain
│   ├── scoring.py             # Sub-scores + action labels
│   ├── report_generator.py    # Markdown writer (incl. cross-source warnings)
│   ├── sources.py             # Metric (provenance) dataclass
│   ├── daily_brief.py         # Daily technicals, action zones, market context
│   ├── social_media.py        # Reddit + StockTwits + Google News + HN adapters
│   ├── recommendations.py     # Rule-based rec engine + alert generator
│   └── providers/
│       ├── __init__.py
│       ├── base.py            # PriceQuote / FundamentalsSnapshot dataclasses
│       ├── finnhub.py         # Finnhub provider (rate-limited)
│       ├── sec_edgar.py       # SEC EDGAR provider (cached CIK map)
│       └── stooq.py           # Stooq price provider (no key)
├── app/
│   ├── streamlit_app.py
│   └── daily_brief_app.py     # Daily decision dashboard (summary + alerts + recs)
├── data/
│   ├── sample_portfolio.csv
│   └── .cache/                # ticker->CIK map etc. (gitignored)
├── notebooks/
│   └── example_analysis.ipynb
├── reports/                   # Generated reports land here
└── tests/
    ├── test_portfolio_loader.py
    ├── test_scoring.py
    ├── test_cross_check.py
    ├── test_daily_brief.py
    ├── test_recommendations.py
    └── test_social_media.py
```

---

## Setup

Requires Python 3.10+.

```bash
cd portfolio_ai_analyst
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## CSV format

The minimum schema is:

| ticker | quantity | average_cost | current_price | market_value |
|--------|---------:|-------------:|--------------:|-------------:|
| AAPL   |       15 |       145.20 |        210.50 |      3157.50 |
| MSFT   |       10 |       280.10 |        420.00 |      4200.00 |

The loader is tolerant of:

- column-name synonyms (Robinhood's `Symbol`, `Shares`, `Average Cost`,
  `Last Price`, `Equity` are all mapped to canonical names),
- `$` and `,` in numeric columns,
- missing `market_value` (it is recomputed as `quantity * current_price`).

A working example is at `data/sample_portfolio.csv`.

---

## Running the CLI

```bash
python run_analysis.py data/sample_portfolio.csv \
    --reports-dir reports \
    --benchmark SPY \
    --history-period 2y
```

This writes a top-level Markdown report plus one Markdown file per ticker
into `reports/`.

---

## Running the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

In the sidebar:

- choose a benchmark ticker (default `SPY`),
- choose a history window,
- pick a news provider; leave it on `yfinance` for the free fallback or
  switch to `finnhub` / `polygon` / `alphavantage` and provide an API
  key (in the sidebar or via environment variable - see below).

The app does **not** persist the uploaded CSV.

---

## Running the daily-brief dashboard

```bash
streamlit run app/daily_brief_app.py
```

The dashboard reads **`data/robinhood_snapshot.json`** (created by
`python scripts/pull_robinhood.py`) and renders, in order:

1. **KPI strip** — total MV, day P/L, unrealized P/L, AI exposure.
2. **Executive Summary** — generated text: "Tracking N positions worth
   $X, AI thesis is Y% of book. Sell candidates: ... Strong buy: ...".
3. **Alerts** — sorted high → medium → low across the whole book.
4. **Action Distribution** — counts per bucket
   (Strong Buy / Buy / Hold / Hold (no add) / Trim / Sell).
5. **Market Context** — SPY, QQQ, VIX, 10Y yield, DXY, WTI, Gold.
6. **Theme Allocation** — pie chart + table grouping holdings into AI
   semis, AI software, cloud, fintech, etc.
7. **Per-ticker briefs** — recommendation card + reasons + alerts up
   top, then position, quote, technicals (50/200 SMA, RSI, pivots),
   action zones (add / trim / stop), Finnhub headlines, and posts from
   **Reddit / StockTwits / Google News / Hacker News**.

Sidebar toggles:

- `Use Finnhub` — adds Finnhub headlines + aggregate sentiment.
- `Use social / self-media sources` — adds Reddit, StockTwits, Google
  News, HN.  Disable for a faster first run.
- `Show market context` — toggles the macro overlay.

---

## Data source configuration

Copy `.env.example` to `.env` (or just `export` the vars in your shell):

```bash
export FINNHUB_API_KEY=...
export SEC_EDGAR_CONTACT="you@example.com"   # SEC requires a real contact
export POLYGON_API_KEY=...                   # optional
export ALPHAVANTAGE_API_KEY=...              # optional
export PORTFOLIO_AI_NEWS_PROVIDER=finnhub    # optional, default routing
```

| Source     | Key required? | What it adds |
|------------|---------------|--------------|
| yfinance   | no            | Primary prices + fundamentals + headlines |
| Finnhub    | yes (free 60 sec) | Real news sentiment + cross-check on fundamentals |
| SEC EDGAR  | no (UA contact) | Authoritative quarterly figures (US filers only) |
| Stooq      | no            | Independent price sanity-check |

Without any keys, the system runs on yfinance only and the news sub-score
becomes a neutral 50.  The cross-check layer still flags disagreements
between yfinance and Stooq.

You can also toggle individual providers from Python:

```python
from src.analyst import analyze_portfolio
analyze_portfolio(df, enable_finnhub=False, enable_sec_edgar=True, enable_stooq=True)
```

---

## Scoring overview

The composite score is a weighted blend of six sub-scores (each 0-100):

| Sub-score | Default weight | What it measures |
|---|---:|---|
| `fundamental_quality` | 0.20 | Margins, ROE, leverage, FCF yield |
| `growth_outlook` | 0.15 | Revenue growth, EPS growth |
| `valuation_attractiveness` | 0.20 | PEG, forward PE, current vs historical PE |
| `news_sentiment` | 0.10 | Aggregate sentiment + article count |
| `technical_momentum` | 0.20 | 1m/3m/6m returns, 50/200 SMA, RSI(14) |
| `concentration_risk` | 0.15 | Position weight + portfolio HHI (inverted) |

Action label rules (after guardrails):

- Composite >= 75 -> `Core Long-Term Hold`
- 60-75 -> `Hold`
- 45-60 -> `Hold but Do Not Add`
- 30-45 -> `Trim Candidate`
- < 30 -> `Sell Candidate`

A ticker with weight > 15% AND composite < 60 is auto-bumped to
`Trim Candidate` (the "concentrated and not great" guardrail).

You can override weights when calling `scoring.composite_score(...)`.

---

## Source tracking

Every numeric or categorical metric returned from `fundamentals.py`,
`market_data.py`, `valuation.py`, and `news_sentiment.py` is wrapped in a
`Metric`:

```python
Metric(
    name="trailing_pe",
    value=29.4,
    source_name="Yahoo Finance (via yfinance)",
    source_url="https://finance.yahoo.com/quote/AAPL",
    api_name="yfinance",
    retrieval_date="2026-05-08T22:00:00+00:00",
    notes="Price / trailing 12-month EPS.",
)
```

The Streamlit "Source provenance" expander and the bottom of the Markdown
report show the full source list.

---

## Tests

```bash
python -m unittest discover -s tests -v
```

The included tests cover the offline modules (`portfolio_loader`,
`scoring`).  Modules that rely on `yfinance` are kept thin so they can be
mocked in further tests later.

---

## Roadmap / not implemented

- Brokerage trading or order placement is **out of scope by design**.
- No Robinhood credential handling. CSV upload only.
- Real news-sentiment models are stubs; wire in a provider when ready.
- Historical valuation uses an approximate TTM-EPS series; swap in a
  proper fundamentals provider (e.g. Sharadar, FactSet, Tiingo) for
  production use.
