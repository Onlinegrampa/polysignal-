"""
processor.py — The "Brain" of PolySignal
Compares Market Price vs AI Confidence Score to generate divergence signals.
Implements Advance/Decline confirmation and Value Area context.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from dotenv import load_dotenv

from market_data import MarketSnapshot
from research_engine import ResearchResult

load_dotenv()

DIVERGENCE_THRESHOLD = float(os.getenv("DIVERGENCE_THRESHOLD", 0.15))
AD_CONFIRM_COUNT = int(os.getenv("AD_CONFIRM_COUNT", 2))


# ---------------------------------------------------------------------------
# Signal types
# ---------------------------------------------------------------------------

class Signal(str, Enum):
    STRONG_BUY  = "STRONG BUY"
    BUY         = "BUY"
    HOLD        = "HOLD"
    SELL        = "SELL"
    STRONG_SELL = "STRONG SELL"


@dataclass
class DivergenceAlert:
    """Fired when market price and AI evidence diverge beyond threshold."""
    direction: str          # "BULLISH" | "BEARISH"
    market_price: float
    ai_confidence: float
    gap: float              # abs(ai_confidence - market_price)
    message: str


@dataclass
class AdvanceDeclineReading:
    """Tracks trend confirmation across a basket of related markets."""
    total_markets: int
    bullish_count: int
    bearish_count: int
    confirmed: bool
    dominant_direction: str     # "BULLISH" | "BEARISH" | "MIXED"


@dataclass
class ProcessorResult:
    market_title: str
    signal: Signal
    divergence_score: float         # 0.0 = no divergence, 1.0 = max divergence
    alert: Optional[DivergenceAlert]
    advance_decline: Optional[AdvanceDeclineReading]
    value_area_context: str         # human-readable context string
    rationale: str                  # plain-English explanation
    snapshot: MarketSnapshot
    research: ResearchResult


# ---------------------------------------------------------------------------
# Core processor
# ---------------------------------------------------------------------------

class SignalProcessor:
    """
    Combines market microstructure data (VWAP, Value Area) with AI-derived
    sentiment (Perplexity confidence score) to produce a final trade signal.

    Key concepts borrowed from professional tape-reading:
    ─────────────────────────────────────────────────────
    • Divergence Score = |AI Confidence − Market Price|
      A high score means the crowd and the evidence disagree.

    • Bullish Divergence: Market Price < AI Confidence
      The market is UNDERPRICING the probability — potential long edge.

    • Bearish Divergence: Market Price > AI Confidence
      The market is OVERPRICING the probability — potential short edge.

    • VWAP context: Price above VWAP = market participants biased long;
      below = biased short. Aligns/contra-indicates the divergence signal.

    • Value Area (70% volume): If price is outside the VA, it's in
      "discovery" territory — signals carry higher conviction.

    • Advance/Decline: If N correlated markets (same theme, e.g. "Election")
      all move the same way, the move is broad-based and more trustworthy.
    """

    def __init__(self, threshold: float = DIVERGENCE_THRESHOLD):
        self.threshold = threshold

    # ------------------------------------------------------------------ #
    # Main entry point                                                     #
    # ------------------------------------------------------------------ #

    def process(
        self,
        snapshot: MarketSnapshot,
        research: ResearchResult,
        related_snapshots: list[MarketSnapshot] | None = None,
    ) -> ProcessorResult:
        """
        Synthesize all inputs into a single ProcessorResult with a
        BUY / SELL / HOLD signal.

        Args:
            snapshot:          The primary market's data.
            research:          Perplexity evidence for this market.
            related_snapshots: Optional list of correlated markets for A/D.
        """
        price = snapshot.current_price
        ai_conf = research.confidence_score
        div_score = self._divergence_score(price, ai_conf)

        alert = self._build_alert(price, ai_conf, div_score)
        ad_reading = self._advance_decline(snapshot, related_snapshots)
        va_context = self._value_area_context(snapshot)
        signal = self._derive_signal(price, ai_conf, div_score, snapshot, ad_reading)
        rationale = self._build_rationale(price, ai_conf, div_score, snapshot,
                                           alert, ad_reading, signal)

        return ProcessorResult(
            market_title=snapshot.market_title,
            signal=signal,
            divergence_score=div_score,
            alert=alert,
            advance_decline=ad_reading,
            value_area_context=va_context,
            rationale=rationale,
            snapshot=snapshot,
            research=research,
        )

    # ------------------------------------------------------------------ #
    # Divergence logic                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _divergence_score(market_price: float, ai_confidence: float) -> float:
        """Normalised divergence: 0.0 = perfect alignment, 1.0 = maximum gap."""
        return round(abs(ai_confidence - market_price), 4)

    def _build_alert(
        self, price: float, ai_conf: float, div_score: float
    ) -> Optional[DivergenceAlert]:
        if div_score < self.threshold:
            return None

        if ai_conf > price:
            direction = "BULLISH"
            msg = (
                f"Market is UNDERPRICING the news. "
                f"Price={price:.0%} but AI evidence scores {ai_conf:.0%} — "
                f"gap of {div_score:.0%} suggests upside potential."
            )
        else:
            direction = "BEARISH"
            msg = (
                f"Market is OVERPRICING the news. "
                f"Price={price:.0%} but AI evidence scores {ai_conf:.0%} — "
                f"gap of {div_score:.0%} suggests downside risk."
            )

        return DivergenceAlert(
            direction=direction,
            market_price=price,
            ai_confidence=ai_conf,
            gap=div_score,
            message=msg,
        )

    # ------------------------------------------------------------------ #
    # Advance / Decline (breadth confirmation)                             #
    # ------------------------------------------------------------------ #

    def _advance_decline(
        self,
        primary: MarketSnapshot,
        related: list[MarketSnapshot] | None,
    ) -> Optional[AdvanceDeclineReading]:
        """
        Mike's A/D concept: if multiple correlated markets are all drifting
        the same way relative to VWAP, the directional move is confirmed.
        """
        if not related:
            return None

        all_markets = [primary] + related
        bullish = sum(1 for m in all_markets if m.price_vs_vwap > 0.01)
        bearish = sum(1 for m in all_markets if m.price_vs_vwap < -0.01)

        if bullish >= AD_CONFIRM_COUNT and bullish > bearish:
            dominant = "BULLISH"
            confirmed = True
        elif bearish >= AD_CONFIRM_COUNT and bearish > bullish:
            dominant = "BEARISH"
            confirmed = True
        else:
            dominant = "MIXED"
            confirmed = False

        return AdvanceDeclineReading(
            total_markets=len(all_markets),
            bullish_count=bullish,
            bearish_count=bearish,
            confirmed=confirmed,
            dominant_direction=dominant,
        )

    # ------------------------------------------------------------------ #
    # Value Area context string                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _value_area_context(snapshot: MarketSnapshot) -> str:
        price = snapshot.current_price
        va_h = snapshot.value_area_high
        va_l = snapshot.value_area_low
        poc_proxy = round((va_h + va_l) / 2, 4)  # approximate POC

        if price > va_h:
            return (
                f"Price {price:.2%} is ABOVE Value Area ({va_l:.2%}–{va_h:.2%}). "
                "Breakout territory — momentum buyers in control."
            )
        elif price < va_l:
            return (
                f"Price {price:.2%} is BELOW Value Area ({va_l:.2%}–{va_h:.2%}). "
                "Breakdown territory — sellers in control."
            )
        else:
            return (
                f"Price {price:.2%} is INSIDE Value Area ({va_l:.2%}–{va_h:.2%}), "
                f"near fair value (≈{poc_proxy:.2%}). Range-bound action."
            )

    # ------------------------------------------------------------------ #
    # Signal derivation (the core decision tree)                           #
    # ------------------------------------------------------------------ #

    def _derive_signal(
        self,
        price: float,
        ai_conf: float,
        div_score: float,
        snapshot: MarketSnapshot,
        ad: Optional[AdvanceDeclineReading],
    ) -> Signal:
        """
        Decision matrix:
        ┌────────────────────┬────────────────┬───────────────────────────┐
        │ Divergence         │ VWAP context   │ Signal                    │
        ├────────────────────┼────────────────┼───────────────────────────┤
        │ Bullish, strong    │ Above VWAP     │ STRONG BUY                │
        │ Bullish, moderate  │ Below VWAP     │ BUY (VWAP resistance)     │
        │ Bearish, strong    │ Below VWAP     │ STRONG SELL               │
        │ Bearish, moderate  │ Above VWAP     │ SELL (VWAP support)       │
        │ Low divergence     │ Any            │ HOLD                      │
        └────────────────────┴────────────────┴───────────────────────────┘
        A/D confirmation upgrades moderate → strong.
        """
        above_vwap = price > snapshot.vwap
        ad_confirms_bull = ad is not None and ad.confirmed and ad.dominant_direction == "BULLISH"
        ad_confirms_bear = ad is not None and ad.confirmed and ad.dominant_direction == "BEARISH"

        if div_score < self.threshold:
            return Signal.HOLD

        bullish_div = ai_conf > price

        if bullish_div:
            if div_score >= self.threshold * 2 or ad_confirms_bull:
                return Signal.STRONG_BUY
            return Signal.BUY
        else:  # bearish divergence
            if div_score >= self.threshold * 2 or ad_confirms_bear:
                return Signal.STRONG_SELL
            return Signal.SELL

    # ------------------------------------------------------------------ #
    # Human-readable rationale                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_rationale(
        price: float,
        ai_conf: float,
        div_score: float,
        snapshot: MarketSnapshot,
        alert: Optional[DivergenceAlert],
        ad: Optional[AdvanceDeclineReading],
        signal: Signal,
    ) -> str:
        lines: list[str] = []

        # Price vs VWAP
        pvw = snapshot.price_vs_vwap
        if pvw > 0:
            lines.append(f"Price is {pvw:.2%} ABOVE VWAP ({snapshot.vwap:.2%}) — intraday bias is long.")
        elif pvw < 0:
            lines.append(f"Price is {abs(pvw):.2%} BELOW VWAP ({snapshot.vwap:.2%}) — intraday bias is short.")
        else:
            lines.append(f"Price is at VWAP ({snapshot.vwap:.2%}) — no directional bias.")

        # Divergence
        if alert:
            lines.append(alert.message)
        else:
            lines.append(f"Divergence score {div_score:.2%} is below the {DIVERGENCE_THRESHOLD:.0%} threshold — no edge.")

        # A/D
        if ad:
            if ad.confirmed:
                lines.append(
                    f"Advance/Decline CONFIRMS {ad.dominant_direction} breadth "
                    f"({ad.bullish_count}B / {ad.bearish_count}S across {ad.total_markets} markets)."
                )
            else:
                lines.append(
                    f"Advance/Decline is MIXED — no broad confirmation "
                    f"({ad.bullish_count}B / {ad.bearish_count}S across {ad.total_markets} markets)."
                )

        lines.append(f"Final Signal: {signal.value}")
        return " ".join(lines)
