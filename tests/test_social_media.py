"""Tests for the social media adapters (offline, mocked HTTP)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import social_media as SM  # noqa: E402


def _fake_response(status: int = 200, json_payload=None, text: str = ""):
    r = MagicMock()
    r.status_code = status
    if json_payload is not None:
        r.json.return_value = json_payload
        r.content = b""
    if text:
        r.content = text.encode("utf-8")
    return r


REDDIT_FIXTURE = {
    "data": {
        "children": [
            {
                "data": {
                    "title": "MU is going to the moon, just bought 100 shares",
                    "selftext": "Micron earnings looked great",
                    "permalink": "/r/wallstreetbets/123",
                    "score": 542,
                    "num_comments": 87,
                    "subreddit": "wallstreetbets",
                    "author": "wsb_trader",
                    "created_utc": 9_999_999_999,
                }
            },
            {
                "data": {
                    "title": "Something completely unrelated",
                    "selftext": "nope",
                    "permalink": "/r/stocks/456",
                    "score": 1,
                    "num_comments": 0,
                    "subreddit": "stocks",
                    "author": "u",
                    "created_utc": 9_999_999_999,
                }
            },
        ]
    }
}


class RedditTests(unittest.TestCase):
    def test_filters_unrelated_titles(self):
        with patch.object(SM, "_safe_get", return_value=_fake_response(json_payload=REDDIT_FIXTURE)):
            posts = SM.get_reddit_posts("MU", hours=24)
        self.assertEqual(len(posts), 1)
        self.assertTrue(posts[0].title.startswith("MU is going to the moon"))
        self.assertEqual(posts[0].score, 542)
        self.assertEqual(posts[0].sub_source, "r/wallstreetbets")

    def test_handles_empty_response(self):
        with patch.object(SM, "_safe_get", return_value=_fake_response(json_payload={"data": {"children": []}})):
            self.assertEqual(SM.get_reddit_posts("MU", hours=24), [])

    def test_handles_http_failure(self):
        with patch.object(SM, "_safe_get", return_value=None):
            self.assertEqual(SM.get_reddit_posts("MU", hours=24), [])


STOCKTWITS_FIXTURE = {
    "messages": [
        {
            "id": 1,
            "body": "Loaded $MU calls expiring Friday",
            "created_at": "2099-01-01T10:00:00Z",
            "user": {"username": "bull_trader"},
            "entities": {"sentiment": {"basic": "Bullish"}},
        },
        {
            "id": 2,
            "body": "Bear flag on $MU, shorting here",
            "created_at": "2099-01-01T10:05:00Z",
            "user": {"username": "bear_trader"},
            "entities": {"sentiment": {"basic": "Bearish"}},
        },
        {
            "id": 3,
            "body": "No opinion either way",
            "created_at": "2099-01-01T10:10:00Z",
            "user": {"username": "neutral_trader"},
            "entities": {},
        },
    ]
}


class StockTwitsTests(unittest.TestCase):
    def test_counts_bull_bear(self):
        with patch.object(SM, "_safe_get", return_value=_fake_response(json_payload=STOCKTWITS_FIXTURE)):
            posts, n_bull, n_bear = SM.get_stocktwits("MU", hours=24 * 365 * 100)
        self.assertEqual(len(posts), 3)
        self.assertEqual(n_bull, 1)
        self.assertEqual(n_bear, 1)


GOOGLE_NEWS_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss>
  <channel>
    <item>
      <title>Micron beats earnings, stock jumps 8%</title>
      <link>https://wsj.example/article-1</link>
      <pubDate>Wed, 13 May 2099 14:00:00 +0000</pubDate>
      <source>WSJ</source>
    </item>
    <item>
      <title>HBM3 supply remains tight - Seeking Alpha</title>
      <link>https://seekingalpha.example/article-2</link>
      <pubDate>Wed, 13 May 2099 12:30:00 +0000</pubDate>
      <source>Seeking Alpha</source>
    </item>
  </channel>
</rss>
"""


class GoogleNewsTests(unittest.TestCase):
    def test_parses_rss(self):
        with patch.object(SM, "_safe_get", return_value=_fake_response(text=GOOGLE_NEWS_RSS)):
            posts = SM.get_google_news("MU", name="Micron", hours=24 * 365 * 200)
        self.assertEqual(len(posts), 2)
        sources = {p.sub_source for p in posts}
        self.assertIn("WSJ", sources)
        self.assertIn("Seeking Alpha", sources)


HN_FIXTURE = {
    "hits": [
        {
            "title": "Micron unveils 192-layer NAND",
            "url": "https://example.com/news",
            "created_at": "2099-01-01T10:00:00Z",
            "points": 142,
            "num_comments": 56,
            "author": "rdl",
            "objectID": "abc",
        }
    ]
}


class HackerNewsTests(unittest.TestCase):
    def test_parses_hits(self):
        with patch.object(SM, "_safe_get", return_value=_fake_response(json_payload=HN_FIXTURE)):
            posts = SM.get_hackernews("Micron", name="Micron", hours=24)
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0].score, 142)


class AggregateSentimentTests(unittest.TestCase):
    def test_combines_signals(self):
        snap = SM.SocialSnapshot(ticker="MU")
        snap.stocktwits_bullish = 12
        snap.stocktwits_bearish = 2
        snap.stocktwits_bull_ratio = 12 / 14
        snap.reddit_count = 8
        snap.reddit_buzz = 1500
        label, evidence = SM.aggregate_sentiment_label(snap, finnhub_sentiment=0.45)
        self.assertIn(label, ("bullish", "strong bullish"))
        self.assertTrue(any("StockTwits" in e for e in evidence))
        self.assertTrue(any("Finnhub" in e for e in evidence))

    def test_returns_none_when_no_data(self):
        snap = SM.SocialSnapshot(ticker="MU")
        label, evidence = SM.aggregate_sentiment_label(snap, finnhub_sentiment=None)
        self.assertIsNone(label)
        self.assertEqual(evidence, [])


if __name__ == "__main__":
    unittest.main()
