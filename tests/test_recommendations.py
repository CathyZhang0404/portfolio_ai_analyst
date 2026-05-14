"""Tests for the recommendation engine."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import recommendations as REC  # noqa: E402


def _levels(**overrides):
    base = {
        "current_price": 100.0,
        "sma_50": 95.0,
        "sma_200": 80.0,
        "rsi_14": 55.0,
        "trend": "uptrend",
        "range_60d_low": 85.0,
        "range_60d_high": 105.0,
        "range_52w_low": 60.0,
        "range_52w_high": 110.0,
    }
    base.update(overrides)
    return base


def _position(**overrides):
    base = {
        "quantity": 100,
        "average_cost": 50.0,
        "market_value": 10000.0,
        "unrealized_pl": 5000.0,
        "unrealized_pl_pct": 1.0,
        "weight": 0.05,
    }
    base.update(overrides)
    return base


class RecommendationEngineTests(unittest.TestCase):
    def test_clean_uptrend_is_bullish(self):
        rec = REC.recommend(
            ticker="X",
            levels=_levels(rsi_14=55.0),
            position=_position(unrealized_pl_pct=0.2, weight=0.03),
        )
        self.assertIn(rec.action, ("Hold", "Buy", "Strong Buy"))
        self.assertGreater(rec.score, 0)
        self.assertTrue(any("Uptrend" in r for r in rec.reasons))

    def test_huge_winner_overweight_flags_trim_candidate(self):
        rec = REC.recommend(
            ticker="MU",
            levels=_levels(rsi_14=75.0, current_price=100.0, range_52w_high=110.0),
            position=_position(unrealized_pl_pct=3.0, weight=0.12),
        )
        self.assertTrue(any("trim candidate" in a.lower() for a in rec.alerts))

    def test_downtrend_below_200dma_emits_high_severity_alert(self):
        rec = REC.recommend(
            ticker="DOG",
            levels=_levels(
                current_price=70.0, sma_50=80.0, sma_200=100.0, trend="downtrend"
            ),
            position=_position(unrealized_pl_pct=-0.3, weight=0.04),
        )
        self.assertLess(rec.score, 0)
        self.assertTrue(any("200-dma" in a.lower() for a in rec.alerts))
        self.assertTrue(any("downtrend" in a.lower() for a in rec.alerts))

    def test_oversold_in_uptrend_gives_buy_signal(self):
        rec = REC.recommend(
            ticker="BUY",
            levels=_levels(rsi_14=25.0, current_price=86.0, range_60d_low=85.0),
            position=_position(unrealized_pl_pct=0.1, weight=0.02),
        )
        self.assertGreater(rec.score, 0)
        self.assertTrue(any("oversold" in r.lower() for r in rec.reasons))

    def test_deep_loser_flags_tax_loss(self):
        rec = REC.recommend(
            ticker="LOS",
            levels=_levels(
                current_price=60.0, sma_50=70.0, sma_200=90.0, trend="downtrend"
            ),
            position=_position(unrealized_pl_pct=-0.5, weight=0.04),
        )
        self.assertTrue(any("tax-loss" in a.lower() for a in rec.alerts))

    def test_earnings_window_creates_alert(self):
        in_three = (datetime.utcnow() + timedelta(days=3)).date().isoformat()
        rec = REC.recommend(
            ticker="EARN",
            levels=_levels(),
            position=_position(),
            earnings_date=in_three,
        )
        self.assertTrue(any("earnings" in a.lower() for a in rec.alerts))

    def test_strong_bearish_sentiment_pushes_score_down(self):
        rec_bull = REC.recommend(
            ticker="A",
            levels=_levels(),
            position=_position(unrealized_pl_pct=0.05, weight=0.02),
        )
        rec_bear = REC.recommend(
            ticker="A",
            levels=_levels(),
            position=_position(unrealized_pl_pct=0.05, weight=0.02),
            sentiment_label="strong bearish",
        )
        self.assertLess(rec_bear.score, rec_bull.score)

    def test_confidence_grows_with_signal_magnitude(self):
        # Truly weak (sideways, no extremes) vs strong mixed signals.
        weak = REC.recommend(
            ticker="W",
            levels=_levels(
                rsi_14=50.0, trend="sideways", current_price=100.0,
                sma_50=100.0, sma_200=100.0,
            ),
            position=_position(unrealized_pl_pct=0.05, weight=0.02),
        )
        strong = REC.recommend(
            ticker="S",
            levels=_levels(rsi_14=85.0, current_price=100.0, range_52w_high=101.0),
            position=_position(unrealized_pl_pct=4.0, weight=0.15),
            sentiment_label="strong bearish",
        )
        self.assertGreater(strong.confidence, weak.confidence)


class PortfolioAggregateTests(unittest.TestCase):
    def test_portfolio_summary_includes_action_counts(self):
        recs = [
            REC.Recommendation(ticker="A", action="Strong Buy"),
            REC.Recommendation(ticker="B", action="Trim"),
            REC.Recommendation(ticker="C", action="Trim"),
            REC.Recommendation(ticker="D", action="Hold"),
        ]
        summary = REC.portfolio_summary(
            recs, total_mv=100000, total_pl=20000, ai_pct=0.6
        )
        self.assertIn("Trim", summary)
        self.assertIn("Strong buy", summary)
        self.assertIn("60%", summary)

    def test_portfolio_alerts_sorted_by_severity(self):
        recs = [
            REC.Recommendation(ticker="A", alerts=["Within 3% of 52-week high"]),
            REC.Recommendation(
                ticker="B",
                alerts=["Price BELOW 200-DMA (100) - secular trend broken"],
            ),
            REC.Recommendation(ticker="C", alerts=["Earnings in 5 days"]),
        ]
        out = REC.portfolio_alerts(recs)
        self.assertEqual(out[0]["ticker"], "B")


if __name__ == "__main__":
    unittest.main()
