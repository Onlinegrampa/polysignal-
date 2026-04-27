"""
research_engine.py — Tavily Search API Interface
Searches for the top 3 most recent news catalysts for a prediction market
and returns a structured evidence summary with a 0.0–1.0 Confidence Score.

Live mode:  requires TAVILY_API_KEY in environment.
Mock mode:  triggered automatically when key is absent.

Sentiment scoring:
  Tavily returns search results (title + snippet). Since Tavily is a search
  tool rather than an LLM, sentiment is derived via a keyword lexicon applied
  to each result's title and content. The per-result scores are weighted by
  Tavily's own relevance score and averaged into a final Confidence Score.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

import requests
from dotenv import load_dotenv

load_dotenv()

TAVILY_BASE_URL = "https://api.tavily.com"


# ---------------------------------------------------------------------------
# Sentiment lexicon
# ---------------------------------------------------------------------------

_BULLISH_WORDS = {
    "rises", "rise", "surges", "surge", "gains", "gain", "rallies", "rally",
    "increases", "increase", "higher", "jumps", "jump", "beats", "beat",
    "exceeds", "exceed", "likely", "confirms", "confirm", "supports", "support",
    "positive", "bullish", "strong", "strength", "approves", "approve",
    "passes", "pass", "wins", "win", "victory", "advances", "advance",
    "agrees", "agree", "favors", "favor", "backs", "back", "boosts", "boost",
    "signals", "signal", "cut", "cuts", "eases", "ease", "dovish",
}

_BEARISH_WORDS = {
    "falls", "fall", "drops", "drop", "declines", "decline", "loses", "lose",
    "misses", "miss", "lower", "plunges", "plunge", "disappoints", "disappoint",
    "unlikely", "doubt", "doubts", "casts", "risks", "risk", "warns", "warn",
    "negative", "bearish", "weak", "weakness", "rejects", "reject", "fails",
    "fail", "defeat", "retreats", "retreat", "opposes", "oppose", "blocks",
    "block", "delays", "delay", "pauses", "pause", "hawkish", "hikes", "hike",
    "concern", "concerns", "uncertain", "uncertainty", "volatile",
}


def _score_text(text: str) -> float:
    """
    Returns a sentiment score in [0, 1]:
      1.0 = fully bullish, 0.0 = fully bearish, 0.5 = neutral.
    Scored by counting lexicon hits (case-insensitive word tokens).
    """
    words = text.lower().split()
    bull = sum(1 for w in words if w.strip(".,!?;:\"'()") in _BULLISH_WORDS)
    bear = sum(1 for w in words if w.strip(".,!?;:\"'()") in _BEARISH_WORDS)
    total = bull + bear
    if total == 0:
        return 0.5
    return round(bull / total, 3)


def _label(score: float) -> str:
    if score >= 0.60:
        return "bullish"
    if score <= 0.40:
        return "bearish"
    return "neutral"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class NewsCatalyst:
    headline: str
    source: str
    url: str
    sentiment: str        # "bullish" | "bearish" | "neutral"
    weight: float         # Tavily relevance score (0.0 – 1.0)
    score: float          # per-catalyst sentiment score (0.0 – 1.0)


@dataclass
class ResearchResult:
    market_title: str
    catalysts: list[NewsCatalyst] = field(default_factory=list)
    confidence_score: float = 0.5
    evidence_summary: str = ""

    @property
    def consensus_label(self) -> str:
        if self.confidence_score >= 0.65:
            return "BULLISH"
        if self.confidence_score <= 0.35:
            return "BEARISH"
        return "NEUTRAL"


# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------

_MOCK_TEMPLATES = [
    ("{title} odds rise as latest data shows favorable trend",
     "reuters.com", "bullish"),
    ("Analysts raise probability of {title} outcome to 72%",
     "bloomberg.com", "bullish"),
    ("Unexpected report casts doubt on {title} narrative",
     "ft.com", "bearish"),
    ("{title}: opposition argues evidence is overstated",
     "apnews.com", "bearish"),
    ("Markets split — {title} still too close to call",
     "cnbc.com", "neutral"),
    ("New data supports {title} scenario, experts say",
     "wsj.com", "bullish"),
]

_SENTIMENT_SCORES = {"bullish": 0.78, "bearish": 0.22, "neutral": 0.50}


def _generate_mock_research(market_title: str) -> ResearchResult:
    seed = sum(ord(c) for c in market_title)
    rng  = random.Random(seed)

    templates = rng.sample(_MOCK_TEMPLATES, k=3)
    catalysts: list[NewsCatalyst] = []
    weighted_scores: list[float]  = []

    short_title = market_title[:45]
    for tmpl, source, sentiment in templates:
        headline = tmpl.replace("{title}", short_title)
        weight   = round(rng.uniform(0.60, 0.95), 2)
        score    = _SENTIMENT_SCORES[sentiment]
        catalysts.append(NewsCatalyst(
            headline  = headline,
            source    = source,
            url       = f"https://{source}/mock-article",
            sentiment = sentiment,
            weight    = weight,
            score     = score,
        ))
        weighted_scores.append(score * weight)

    total_weight     = sum(c.weight for c in catalysts)
    confidence_score = round(sum(weighted_scores) / total_weight, 3)
    summary = (
        f"[MOCK] {len(catalysts)} sources scanned. "
        f"Dominant signal: {_label(confidence_score).upper()}. "
        f"Key headline: \"{catalysts[0].headline[:80]}\""
    )

    return ResearchResult(
        market_title     = market_title,
        catalysts        = catalysts,
        confidence_score = confidence_score,
        evidence_summary = summary,
    )


# ---------------------------------------------------------------------------
# Core client
# ---------------------------------------------------------------------------

class TavilyResearcher:
    """
    Queries Tavily's Search API for the top 3 news catalysts relevant to a
    prediction market title and returns a structured ResearchResult.

    Live mode:  requires TAVILY_API_KEY.
    Mock mode:  triggered automatically when key is absent.
    """

    def __init__(self):
        raw = os.getenv("TAVILY_API_KEY", "").strip()
        # Treat obviously placeholder values as absent
        self.api_key: str | None = raw if (raw and not raw.startswith("your_")) else None
        self.mock_mode: bool = not bool(self.api_key)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def research_market(self, market_title: str) -> ResearchResult:
        """Main entry point — returns a ResearchResult for the given market."""
        if self.mock_mode:
            return _generate_mock_research(market_title)
        return self._live_research(market_title)

    # ------------------------------------------------------------------ #
    # Live API call                                                        #
    # ------------------------------------------------------------------ #

    def _live_research(self, market_title: str) -> ResearchResult:
        query = f'prediction market news "{market_title}" latest catalyst 2025'

        payload = {
            "api_key":      self.api_key,
            "query":        query,
            "search_depth": "advanced",
            "max_results":  5,           # fetch 5, keep top 3 by relevance
            "include_answer": True,      # Tavily AI-generated summary
            "include_raw_content": False,
        }

        resp = requests.post(
            f"{TAVILY_BASE_URL}/search",
            json=payload,
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()

        results   = data.get("results", [])[:3]
        ai_answer = data.get("answer", "")

        catalysts: list[NewsCatalyst] = []
        weighted_scores: list[float]  = []

        for item in results:
            text      = f"{item.get('title', '')} {item.get('content', '')}"
            score     = _score_text(text)
            weight    = float(item.get("score", 0.5))
            sentiment = _label(score)
            source    = item.get("url", "").split("/")[2] if item.get("url") else "unknown"

            catalysts.append(NewsCatalyst(
                headline  = item.get("title", "No title"),
                source    = source,
                url       = item.get("url", ""),
                sentiment = sentiment,
                weight    = round(weight, 3),
                score     = score,
            ))
            weighted_scores.append(score * weight)

        if not catalysts:
            return _generate_mock_research(market_title)  # graceful fallback

        total_weight     = sum(c.weight for c in catalysts)
        confidence_score = round(sum(weighted_scores) / total_weight, 3) if total_weight else 0.5
        summary = ai_answer or (
            f"{len(catalysts)} sources. "
            f"Consensus: {_label(confidence_score).upper()} "
            f"({confidence_score:.0%} confidence)."
        )

        return ResearchResult(
            market_title     = market_title,
            catalysts        = catalysts,
            confidence_score = confidence_score,
            evidence_summary = summary,
        )
