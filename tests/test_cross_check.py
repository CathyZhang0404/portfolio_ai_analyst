"""Unit tests for cross_check.py and provider parsers.

All tests run offline (HTTP is mocked or not called).
"""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import cross_check  # noqa: E402
from src.providers.base import FundamentalsSnapshot, PriceQuote  # noqa: E402


class ReconcileTests(unittest.TestCase):
    def test_numeric_agreement_picks_median(self) -> None:
        cm = cross_check.reconcile(
            "trailing_pe", {"yfinance": 25.0, "finnhub": 25.1, "sec_edgar": 24.9}
        )
        self.assertAlmostEqual(cm.value, 25.0, places=1)
        self.assertIsNone(cm.warning)
        self.assertEqual(set(cm.per_source.keys()), {"yfinance", "finnhub", "sec_edgar"})

    def test_numeric_disagreement_triggers_warning(self) -> None:
        # PE tolerance is 0.15; 50 vs 25 is >>15% apart.
        cm = cross_check.reconcile(
            "trailing_pe", {"yfinance": 50.0, "finnhub": 25.0}
        )
        self.assertIsNotNone(cm.warning)
        self.assertIn("trailing_pe", cm.warning)
        self.assertGreater(cm.disagreement_pct, 0.15)

    def test_single_source_never_warns(self) -> None:
        cm = cross_check.reconcile("trailing_pe", {"yfinance": 25.0})
        self.assertEqual(cm.value, 25.0)
        self.assertIsNone(cm.warning)

    def test_price_tolerance_is_tight(self) -> None:
        # Price tolerance is 2%; values span 1% (so each is 0.5% from median).
        cm = cross_check.reconcile(
            "current_price", {"yfinance": 100.0, "stooq": 101.0}
        )
        self.assertIsNone(cm.warning)
        # 10% apart -> each is 5% from median -> well past 2% tolerance.
        cm2 = cross_check.reconcile(
            "current_price", {"yfinance": 100.0, "stooq": 110.0}
        )
        self.assertIsNotNone(cm2.warning)

    def test_string_metric_disagreement(self) -> None:
        cm = cross_check.reconcile(
            "sector", {"yfinance": "Technology", "finnhub": "Communication Services"}
        )
        self.assertIsNotNone(cm.warning)
        self.assertIn("disagree", cm.warning.lower())

    def test_all_none_returns_none(self) -> None:
        cm = cross_check.reconcile("trailing_pe", {"yfinance": None, "finnhub": None})
        self.assertIsNone(cm.value)
        self.assertIsNone(cm.warning)


class ReconcileFundamentalsTests(unittest.TestCase):
    def test_three_provider_fundamentals(self) -> None:
        yf = FundamentalsSnapshot(
            ticker="AAPL",
            provider="yfinance",
            values={"trailing_pe": 30.0, "gross_margin": 0.45, "sector": "Technology"},
        )
        fh = FundamentalsSnapshot(
            ticker="AAPL",
            provider="finnhub",
            values={"trailing_pe": 30.2, "gross_margin": 0.44, "sector": "Technology"},
        )
        sec = FundamentalsSnapshot(
            ticker="AAPL",
            provider="sec_edgar",
            values={"gross_margin": 0.46},
        )
        xs = cross_check.reconcile_fundamentals("AAPL", [yf, fh, sec])
        self.assertEqual(set(xs.per_provider.keys()), {"yfinance", "finnhub", "sec_edgar"})
        # With two values 30.0 and 30.2, either is a valid "closest to median"
        # pick (median = 30.1, both 0.1 away; float-precision decides).
        self.assertIn(xs.consensus_value("trailing_pe"), {30.0, 30.2})
        self.assertIsNone(xs.reconciled["trailing_pe"].warning)
        # All three reported gross_margin and they agree within tolerance.
        gm = xs.reconciled["gross_margin"]
        self.assertEqual(len(gm.per_source), 3)
        self.assertIsNone(gm.warning)
        self.assertEqual(xs.warnings(), [])

    def test_yfinance_split_bug_caught_by_other_sources(self) -> None:
        """Simulate the LITE +1346% scenario:

        yfinance returns a wildly different PE (because of a split-adjustment
        bug), while Finnhub and EDGAR agree.  We should warn AND prefer the
        Finnhub/EDGAR consensus.
        """
        yf = FundamentalsSnapshot(
            ticker="LITE",
            provider="yfinance",
            values={"trailing_pe": 183.0},
        )
        fh = FundamentalsSnapshot(
            ticker="LITE",
            provider="finnhub",
            values={"trailing_pe": 22.0},
        )
        sec = FundamentalsSnapshot(
            ticker="LITE",
            provider="sec_edgar",
            values={"trailing_pe": 21.5},
        )
        xs = cross_check.reconcile_fundamentals("LITE", [yf, fh, sec])
        cm = xs.reconciled["trailing_pe"]
        self.assertIsNotNone(cm.warning)
        # Median of {21.5, 22.0, 183.0} is 22.0; chosen should be the closest source.
        self.assertEqual(cm.chosen_source, "finnhub")
        self.assertAlmostEqual(cm.value, 22.0, places=2)


class ReconcilePricesTests(unittest.TestCase):
    def test_three_provider_price_within_tolerance(self) -> None:
        quotes = [
            PriceQuote(ticker="AAPL", price=200.0, provider="yfinance"),
            PriceQuote(ticker="AAPL", price=200.3, provider="finnhub"),
            PriceQuote(ticker="AAPL", price=199.8, provider="stooq"),
        ]
        cm = cross_check.reconcile_prices("AAPL", quotes)
        self.assertAlmostEqual(cm.value, 200.0, places=1)
        self.assertIsNone(cm.warning)

    def test_one_provider_diverges(self) -> None:
        quotes = [
            PriceQuote(ticker="LITE", price=900.0, provider="yfinance"),  # bug!
            PriceQuote(ticker="LITE", price=90.0, provider="finnhub"),
            PriceQuote(ticker="LITE", price=89.5, provider="stooq"),
        ]
        cm = cross_check.reconcile_prices("LITE", quotes)
        self.assertIsNotNone(cm.warning)
        # Median of {89.5, 90.0, 900.0} = 90.0 — should pick finnhub/stooq side.
        self.assertIn(cm.chosen_source, {"finnhub", "stooq"})

    def test_none_quote_dropped(self) -> None:
        quotes = [
            PriceQuote(ticker="X", price=None, provider="yfinance"),
            PriceQuote(ticker="X", price=42.0, provider="stooq"),
        ]
        cm = cross_check.reconcile_prices("X", quotes)
        self.assertEqual(cm.value, 42.0)
        self.assertEqual(cm.chosen_source, "stooq")


class SafeFetchTests(unittest.TestCase):
    def test_returns_value_on_success(self) -> None:
        result = cross_check.safe_fetch("test", lambda: 42)
        self.assertEqual(result, 42)

    def test_swallows_provider_error(self) -> None:
        from src.providers.base import ProviderError

        def boom():
            raise ProviderError("upstream blew up")

        result = cross_check.safe_fetch("test", boom)
        self.assertIsNone(result)

    def test_swallows_provider_unavailable(self) -> None:
        from src.providers.base import ProviderUnavailable

        def no_key():
            raise ProviderUnavailable("missing FINNHUB_API_KEY")

        result = cross_check.safe_fetch("test", no_key)
        self.assertIsNone(result)


class StooqParseTests(unittest.TestCase):
    """Test Stooq CSV parsing without hitting the network."""

    SAMPLE_CSV = (
        b"Date,Open,High,Low,Close,Volume\n"
        b"2026-05-09,200.10,201.50,199.80,201.00,12345\n"
        b"2026-05-10,201.00,202.30,200.50,201.80,13456\n"
        b"2026-05-13,201.80,203.00,201.20,202.50,15000\n"
    )

    def test_parses_csv(self) -> None:
        from src.providers import stooq

        with patch("src.providers.stooq._http_get", return_value=self.SAMPLE_CSV):
            df = stooq.get_price_history("AAPL", period="1mo")
        self.assertEqual(len(df), 3)
        self.assertAlmostEqual(df["close"].iloc[-1], 202.50)
        self.assertEqual(list(df.columns), ["open", "high", "low", "close", "volume"])

    def test_quote_returns_last_close(self) -> None:
        from src.providers import stooq

        with patch("src.providers.stooq._http_get", return_value=self.SAMPLE_CSV):
            q = stooq.get_quote("AAPL")
        self.assertEqual(q.ticker, "AAPL")
        self.assertAlmostEqual(q.price, 202.50)
        self.assertEqual(q.provider, "stooq")

    def test_empty_html_response_returns_empty_df(self) -> None:
        from src.providers import stooq

        with patch("src.providers.stooq._http_get", return_value=b"<html>not found</html>"):
            df = stooq.get_price_history("FAKEXX", period="1mo")
        self.assertTrue(df.empty)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
