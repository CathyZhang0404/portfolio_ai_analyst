"""Unit tests for portfolio_loader. These run fully offline (no yfinance)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import portfolio_loader  # noqa: E402


SAMPLE_CSV = (
    "ticker,quantity,average_cost,current_price,market_value\n"
    "AAPL,10,100.00,150.00,1500.00\n"
    "MSFT,5,200.00,400.00,2000.00\n"
)

ROBINHOOD_CSV = (
    'Symbol,Shares,Average Cost,Last Price,Equity\n'
    'AAPL,10,$100.00,$150.00,"$1,500.00"\n'
    'MSFT,5,$200.00,$400.00,"$2,000.00"\n'
)


class PortfolioLoaderTests(unittest.TestCase):
    def test_loads_canonical_columns(self) -> None:
        df = portfolio_loader.load_portfolio(io.StringIO(SAMPLE_CSV))
        self.assertEqual(set(df["ticker"]), {"AAPL", "MSFT"})
        self.assertAlmostEqual(df["market_value"].sum(), 3500.0)
        self.assertAlmostEqual(df.loc[df.ticker == "AAPL", "weight"].iloc[0], 1500 / 3500)

    def test_loads_robinhood_synonyms_and_dollar_signs(self) -> None:
        df = portfolio_loader.load_portfolio(io.StringIO(ROBINHOOD_CSV))
        self.assertAlmostEqual(df["market_value"].sum(), 3500.0)
        self.assertAlmostEqual(
            df.loc[df.ticker == "MSFT", "unrealized_pl"].iloc[0],
            (400 - 200) * 5,
        )

    def test_summary(self) -> None:
        df = portfolio_loader.load_portfolio(io.StringIO(SAMPLE_CSV))
        summary = portfolio_loader.portfolio_summary(df)
        self.assertEqual(summary["n_positions"], 2)
        self.assertAlmostEqual(summary["total_market_value"], 3500.0)
        self.assertGreater(summary["hhi_concentration"], 0)
        self.assertLessEqual(summary["hhi_concentration"], 1)

    def test_missing_columns_raises(self) -> None:
        bad = "ticker,price\nAAPL,150\n"
        with self.assertRaises(portfolio_loader.PortfolioLoadError):
            portfolio_loader.load_portfolio(io.StringIO(bad))

    def test_load_robinhood_snapshot(self) -> None:
        payload = {
            "format_version": 1,
            "pulled_at": "2026-01-01T00:00:00+00:00",
            "positions": [
                {
                    "ticker": "ZZZ",
                    "quantity": 2,
                    "average_cost": 10.0,
                    "current_price": 15.0,
                    "market_value": 30.0,
                    "name": "Test Co",
                }
            ],
            "account": {"total_equity": 999.0, "cash": 5.0},
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            json.dump(payload, f)
            path = Path(f.name)
        try:
            df, acct = portfolio_loader.load_robinhood_snapshot(path)
            self.assertEqual(len(df), 1)
            self.assertAlmostEqual(df["market_value"].iloc[0], 30.0)
            self.assertEqual(df["name"].iloc[0], "Test Co")
            self.assertEqual(acct.get("total_equity"), 999.0)
            self.assertEqual(acct.get("pulled_at"), payload["pulled_at"])
        finally:
            path.unlink()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
