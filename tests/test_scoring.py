"""Unit tests for scoring. Fully offline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import scoring  # noqa: E402


class ScoringTests(unittest.TestCase):
    def test_composite_returns_label_and_score(self) -> None:
        result = scoring.composite_score(
            ticker="AAPL",
            fundamentals={
                "gross_margin": 0.42,
                "operating_margin": 0.30,
                "return_on_equity": 0.45,
                "debt_to_equity": 1.5,
                "free_cash_flow": 1e11,
                "market_cap": 3e12,
                "revenue_growth": 0.08,
                "earnings_growth": 0.10,
                "peg_ratio": 1.4,
                "forward_pe": 25.0,
            },
            valuation={
                "valuation_signal": "above_average",
                "pe_percentile_today": 0.7,
            },
            momentum={
                "return_1m": 0.02,
                "return_3m": 0.05,
                "return_6m": 0.10,
                "sma_50_vs_200": 0.04,
                "rsi_14": 58.0,
            },
            news={"aggregate_sentiment": 0.1, "n_articles": 5},
            portfolio_context={"weight": 0.10, "hhi": 0.15, "n_positions": 10},
        )
        self.assertIn(
            result.action_label,
            {
                "Core Long-Term Hold",
                "Hold",
                "Hold but Do Not Add",
                "Trim Candidate",
                "Sell Candidate",
            },
        )
        self.assertGreaterEqual(result.composite_score, 0.0)
        self.assertLessEqual(result.composite_score, 100.0)
        self.assertEqual(set(result.sub_scores.keys()), set(scoring.DEFAULT_WEIGHTS))

    def test_concentration_penalty_triggers_trim(self) -> None:
        result = scoring.composite_score(
            ticker="X",
            fundamentals={},
            valuation={"valuation_signal": "above_average"},
            momentum={"return_1m": -0.10, "return_3m": -0.20, "return_6m": -0.30},
            news={"aggregate_sentiment": -0.4, "n_articles": 4},
            portfolio_context={"weight": 0.40, "hhi": 0.40, "n_positions": 4},
        )
        self.assertIn(
            result.action_label,
            {"Trim Candidate", "Sell Candidate", "Hold but Do Not Add"},
        )

    def test_high_quality_low_concentration_can_be_core(self) -> None:
        result = scoring.composite_score(
            ticker="GOOD",
            fundamentals={
                "gross_margin": 0.65,
                "operating_margin": 0.40,
                "return_on_equity": 0.40,
                "debt_to_equity": 0.20,
                "free_cash_flow": 5e10,
                "market_cap": 1e12,
                "revenue_growth": 0.20,
                "earnings_growth": 0.25,
                "peg_ratio": 0.8,
                "forward_pe": 18.0,
            },
            valuation={
                "valuation_signal": "below_average",
                "pe_percentile_today": 0.3,
            },
            momentum={
                "return_1m": 0.05,
                "return_3m": 0.10,
                "return_6m": 0.20,
                "sma_50_vs_200": 0.06,
                "rsi_14": 60,
            },
            news={"aggregate_sentiment": 0.4, "n_articles": 10},
            portfolio_context={"weight": 0.05, "hhi": 0.10, "n_positions": 15},
        )
        self.assertGreaterEqual(result.composite_score, 65)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
