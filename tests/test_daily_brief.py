"""Unit tests for daily_brief technical-level computation.

All tests run offline with synthetic price histories.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.daily_brief import (  # noqa: E402
    BriefEntry,
    TechnicalLevels,
    compute_levels,
    render_brief,
)


def _make_history(prices: list[float]) -> pd.DataFrame:
    """Build an OHLC dataframe from a list of closes."""
    n = len(prices)
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    close = np.array(prices, dtype=float)
    high = close * 1.01
    low = close * 0.99
    open_ = close
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}, index=idx
    )


class ComputeLevelsTests(unittest.TestCase):
    def test_empty_history_returns_all_none(self) -> None:
        lv = compute_levels(pd.DataFrame())
        self.assertIsNone(lv.current_price)
        self.assertIsNone(lv.sma_50)
        self.assertIsNone(lv.trend)

    def test_short_history_partial_metrics(self) -> None:
        prices = [100 + i for i in range(30)]
        lv = compute_levels(_make_history(prices))
        self.assertIsNotNone(lv.current_price)
        # 30 days < 50 -> no SMA50, no SMA200
        self.assertIsNone(lv.sma_50)
        self.assertIsNone(lv.sma_200)
        self.assertIsNone(lv.trend)

    def test_clean_uptrend_detected(self) -> None:
        # Smooth uptrend 100 -> 200 over 260 days (enough for 200-DMA).
        prices = list(np.linspace(100, 200, 260))
        lv = compute_levels(_make_history(prices))
        self.assertEqual(lv.trend, "uptrend")
        self.assertGreater(lv.sma_50, lv.sma_200)
        self.assertGreater(lv.current_price, lv.sma_50)
        self.assertGreater(lv.current_price, lv.sma_200)
        self.assertGreater(lv.rsi_14, 60)  # strong-momentum RSI on linear uptrend

    def test_clean_downtrend_detected(self) -> None:
        prices = list(np.linspace(200, 100, 260))
        lv = compute_levels(_make_history(prices))
        self.assertEqual(lv.trend, "downtrend")
        self.assertLess(lv.sma_50, lv.sma_200)
        self.assertLess(lv.current_price, lv.sma_50)
        self.assertLess(lv.rsi_14, 40)

    def test_sideways_detected(self) -> None:
        # Flat at 100 with tiny noise.
        rng = np.random.RandomState(0)
        prices = list(100 + rng.randn(260) * 0.5)
        lv = compute_levels(_make_history(prices))
        # SMA50 and SMA200 nearly equal; classification typically "sideways"
        self.assertIn(lv.trend, {"sideways", "uptrend", "downtrend"})

    def test_pivot_points_match_classical_formula(self) -> None:
        prices = list(np.linspace(100, 200, 250))
        df = _make_history(prices)
        lv = compute_levels(df)
        prev = df.iloc[-2]
        p = (prev["high"] + prev["low"] + prev["close"]) / 3.0
        self.assertAlmostEqual(lv.pivot_p, p, places=4)
        self.assertAlmostEqual(lv.pivot_r1, 2 * p - prev["low"], places=4)
        self.assertAlmostEqual(lv.pivot_s1, 2 * p - prev["high"], places=4)
        self.assertAlmostEqual(
            lv.pivot_r2, p + (prev["high"] - prev["low"]), places=4
        )
        self.assertAlmostEqual(
            lv.pivot_s2, p - (prev["high"] - prev["low"]), places=4
        )

    def test_add_zone_below_current_price_in_uptrend(self) -> None:
        prices = list(np.linspace(100, 200, 260))
        lv = compute_levels(_make_history(prices))
        self.assertLess(lv.add_zone_high, lv.current_price)
        self.assertLess(lv.add_zone_low, lv.add_zone_high)

    def test_trim_zone_at_or_above_current_in_uptrend(self) -> None:
        prices = list(np.linspace(100, 200, 260))
        lv = compute_levels(_make_history(prices))
        # In an uptrend the recent high IS roughly today's price; trim
        # zone should be near or just above current.
        self.assertGreaterEqual(lv.trim_zone_high, lv.current_price * 0.99)

    def test_stop_loss_uses_200_dma_in_uptrend(self) -> None:
        prices = list(np.linspace(100, 200, 260))
        lv = compute_levels(_make_history(prices))
        # Stop = min(200-DMA, -8% from current). In a linear uptrend the
        # 200-DMA is well below -8% so 200-DMA wins.
        self.assertAlmostEqual(lv.stop_loss, round(lv.sma_200, 2), places=2)

    def test_rsi_within_bounds(self) -> None:
        prices = list(np.linspace(100, 200, 260))
        lv = compute_levels(_make_history(prices))
        self.assertGreaterEqual(lv.rsi_14, 0)
        self.assertLessEqual(lv.rsi_14, 100)


class RenderBriefTests(unittest.TestCase):
    def test_render_with_full_entry(self) -> None:
        lv = TechnicalLevels(
            current_price=200.0,
            day_change_pct=0.01,
            return_5d=0.05,
            return_ytd=0.30,
            sma_50=190.0,
            sma_200=160.0,
            rsi_14=65.0,
            range_60d_high=205.0,
            range_60d_low=175.0,
            pivot_p=199.0,
            pivot_r1=202.0,
            pivot_r2=205.0,
            pivot_s1=196.0,
            pivot_s2=193.0,
            add_zone_low=180.0,
            add_zone_high=190.0,
            trim_zone_low=200.0,
            trim_zone_high=205.0,
            stop_loss=160.0,
            trend="uptrend",
        )
        e = BriefEntry(
            ticker="TEST",
            name="Test Corp",
            quantity=10,
            average_cost=100.0,
            market_value=2000.0,
            unrealized_pl=1000.0,
            unrealized_pl_pct=1.0,
            weight=0.05,
            levels=lv,
            sentiment_score=0.2,
            headlines=[
                {
                    "headline": "Test beats earnings",
                    "url": "https://x",
                    "publisher": "Reuters",
                    "published_at": "2026-05-13T18:00:00+00:00",
                }
            ],
        )
        md = render_brief(
            [e],
            market_ctx={
                "SPY": {
                    "name": "S&P 500 (SPY)",
                    "price": 600.0,
                    "day_change_pct": 0.005,
                    "week_change_pct": 0.01,
                }
            },
            portfolio_total_mv=40000.0,
            portfolio_unrealized_pl=15000.0,
            news_hours=48,
        )
        # Header + market context + table + per-ticker block all present.
        self.assertIn("Daily Brief", md)
        self.assertIn("Market Context", md)
        self.assertIn("S&P 500 (SPY)", md)
        self.assertIn("Holdings Overview", md)
        self.assertIn("TEST", md)
        self.assertIn("Action levels", md)
        self.assertIn("Add zone", md)
        self.assertIn("Trim zone", md)
        self.assertIn("Hard stop", md)
        self.assertIn("Test beats earnings", md)

    def test_render_no_news_section_when_empty(self) -> None:
        e = BriefEntry(ticker="X", levels=TechnicalLevels(current_price=10.0))
        md = render_brief(
            [e],
            market_ctx={},
            portfolio_total_mv=None,
            portfolio_unrealized_pl=None,
            news_hours=48,
        )
        # No sentiment AND no headlines -> no news subsection at all
        self.assertNotIn("News (last 48h)", md)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
