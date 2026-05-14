"""portfolio_ai_analyst source package.

Modules:
    portfolio_loader   - load and validate Robinhood-style portfolio CSV files
    market_data        - fetch current and historical price data
    fundamentals       - fetch valuation / quality fundamentals
    valuation          - compare current vs historical valuation
    news_sentiment     - news + sentiment placeholder (Finnhub / Polygon / Alpha Vantage)
    scoring            - composite score + action label engine
    report_generator   - markdown report writer for portfolio + per-ticker
    sources            - shared `Metric` dataclass for source tracking
"""

__version__ = "0.1.0"
