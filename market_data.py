"""
market_data.py — Polymarket CLOB API Interface
Fetches trade history for a given token_id and computes VWAP + Value Area.

Auth model (live mode):
  Polymarket uses private-key-based credentials, not a static API key.
  On first call the client signs a message with POLY_PRIVATE_KEY to derive
  a short-lived API credential (key/secret/passphrase), then uses that
  credential for all subsequent REST calls.

  Required env vars:
    POLY_PRIVATE_KEY      — 0x... Ethereum private key
    POLY_FUNDER_ADDRESS   — your Polymarket proxy wallet address
    POLY_SIGNATURE_TYPE   — 1 (Email/Magic) or 2 (Browser/MetaMask)

Mock mode:
  Triggered automatically when POLY_PRIVATE_KEY is absent or blank.
  Returns deterministic simulated data so the full pipeline can run
  without credentials.
"""

from __future__ import annotations

import os
import re
import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

CLOB_BASE_URL    = "https://clob.polymarket.com"
CHAIN_ID         = 137                                          # Polygon mainnet
TRADE_HISTORY_LIMIT = int(os.getenv("TRADE_HISTORY_LIMIT", 100))
VALUE_AREA_PCT   = float(os.getenv("VALUE_AREA_PCT", 0.70))


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    price: float          # 0.00 – 1.00 (implied probability)
    size: float           # USDC notional
    timestamp: int        # unix epoch seconds
    side: str             # "BUY" or "SELL"


@dataclass
class MarketSnapshot:
    token_id: str
    market_title: str
    current_price: float
    vwap: float
    value_area_high: float
    value_area_low: float
    volume_4h: float
    trades: list[Trade] = field(default_factory=list)

    @property
    def price_vs_vwap(self) -> float:
        """Positive = above VWAP (bullish bias), negative = below."""
        return round(self.current_price - self.vwap, 4)

    @property
    def in_value_area(self) -> bool:
        return self.value_area_low <= self.current_price <= self.value_area_high


# ---------------------------------------------------------------------------
# Mock data generator
# ---------------------------------------------------------------------------

def _generate_mock_trades(token_id: str, n: int = TRADE_HISTORY_LIMIT) -> list[Trade]:
    """
    Reproducible synthetic trade stream.
    Seeded from token_id so the same market always returns the same mock data.
    """
    seed = sum(ord(c) for c in token_id)
    rng = random.Random(seed)

    base_price = rng.uniform(0.30, 0.75)
    now = int(time.time())
    trades: list[Trade] = []

    for i in range(n):
        drift = rng.gauss(0, 0.012)
        base_price = max(0.02, min(0.98, base_price + drift))
        size = rng.uniform(50, 2000)
        ts = now - (n - i) * rng.randint(60, 300)
        side = "BUY" if rng.random() > 0.45 else "SELL"
        trades.append(Trade(
            price=round(base_price, 4),
            size=round(size, 2),
            timestamp=ts,
            side=side,
        ))

    return trades


# ---------------------------------------------------------------------------
# Credential helper
# ---------------------------------------------------------------------------

def _derive_api_creds(clob_client) -> None:
    """
    Call create_or_derive_api_creds() and attach the result to the client.
    This signs a challenge with the private key to obtain a short-lived
    key/secret/passphrase tuple.  Idempotent — safe to call multiple times.
    """
    creds = clob_client.create_or_derive_api_creds()
    clob_client.set_api_creds(creds)


# ---------------------------------------------------------------------------
# Core client
# ---------------------------------------------------------------------------

class PolymarketClient:
    """
    Wraps the Polymarket CLOB API using py-clob-client for auth.

    Live mode  — requires POLY_PRIVATE_KEY, POLY_FUNDER_ADDRESS,
                 POLY_SIGNATURE_TYPE in the environment.
    Mock mode  — triggered when POLY_PRIVATE_KEY is absent; returns
                 simulated data for all calls.
    """

    def __init__(self):
        private_key   = os.getenv("POLY_PRIVATE_KEY", "").strip()
        funder        = os.getenv("POLY_FUNDER_ADDRESS", "").strip()
        sig_type      = int(os.getenv("POLY_SIGNATURE_TYPE", 2) or 2)
        # Treat placeholder values as absent
        if private_key.startswith("your_"):
            private_key = ""

        self.mock_mode: bool = not self._is_valid_private_key(private_key)
        self._clob = None
        self._session = requests.Session()

        if not self.mock_mode:
            self._clob = self._init_clob_client(private_key, funder, sig_type)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def fetch_trades(self, token_id: str, limit: int = TRADE_HISTORY_LIMIT) -> list[Trade]:
        """Return the last `limit` trades for a given token_id."""
        if self.mock_mode:
            return _generate_mock_trades(token_id, limit)
        return self._live_fetch_trades(token_id, limit)

    def fetch_market_price(self, token_id: str) -> float:
        """Return the current mid-market price (0.00 – 1.00)."""
        if self.mock_mode:
            return _generate_mock_trades(token_id, 5)[-1].price
        return self._live_fetch_price(token_id)

    def build_snapshot(self, token_id: str, market_title: str) -> MarketSnapshot:
        """
        Fetch trades, compute all indicators, and return a fully populated
        MarketSnapshot ready for the processor.
        """
        trades        = self.fetch_trades(token_id)
        current_price = self.fetch_market_price(token_id)
        vwap          = self._calculate_vwap(trades)
        va_high, va_low, vol_4h = self._calculate_value_area(trades)

        return MarketSnapshot(
            token_id=token_id,
            market_title=market_title,
            current_price=current_price,
            vwap=vwap,
            value_area_high=va_high,
            value_area_low=va_low,
            volume_4h=vol_4h,
            trades=trades,
        )

    # ------------------------------------------------------------------ #
    # Indicator calculations                                               #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _calculate_vwap(trades: list[Trade]) -> float:
        """
        100-period VWAP:  VWAP = Sum(price * size) / Sum(size)
        """
        if not trades:
            return 0.0
        pv  = sum(t.price * t.size for t in trades)
        vol = sum(t.size for t in trades)
        return round(pv / vol, 4) if vol else 0.0

    @staticmethod
    def _calculate_value_area(
        trades: list[Trade],
        num_bins: int = 20,
    ) -> tuple[float, float, float]:
        """
        Value Area — price range containing VALUE_AREA_PCT of total volume
        over the last 4 hours (Market Profile methodology).

        Steps:
          1. Bucket price range into num_bins equal-width bins.
          2. Find POC = bin with the highest volume.
          3. Expand outward from POC, always absorbing the larger adjacent
             bin, until accumulated volume >= VALUE_AREA_PCT * total.

        Returns (VA_High, VA_Low, total_4h_volume).
        """
        cutoff = int(time.time()) - 4 * 3600
        recent = [t for t in trades if t.timestamp >= cutoff] or trades

        prices = [t.price for t in recent]
        lo, hi = min(prices), max(prices)

        if math.isclose(lo, hi):
            return round(hi + 0.01, 4), round(lo - 0.01, 4), sum(t.size for t in recent)

        bin_width         = (hi - lo) / num_bins
        bins: list[float] = [0.0] * num_bins

        for t in recent:
            idx = min(int((t.price - lo) / bin_width), num_bins - 1)
            bins[idx] += t.size

        total_vol  = sum(bins)
        target_vol = total_vol * VALUE_AREA_PCT
        poc_idx    = bins.index(max(bins))
        accumulated = bins[poc_idx]
        low_idx = high_idx = poc_idx

        while accumulated < target_vol:
            can_go_low  = low_idx > 0
            can_go_high = high_idx < num_bins - 1
            if not can_go_low and not can_go_high:
                break
            low_vol  = bins[low_idx - 1]  if can_go_low  else -1.0
            high_vol = bins[high_idx + 1] if can_go_high else -1.0
            if high_vol >= low_vol:
                high_idx    += 1
                accumulated += bins[high_idx]
            else:
                low_idx     -= 1
                accumulated += bins[low_idx]

        va_low  = round(lo + low_idx           * bin_width, 4)
        va_high = round(lo + (high_idx + 1)    * bin_width, 4)
        return va_high, va_low, round(total_vol, 2)

    # ------------------------------------------------------------------ #
    # Live client initialisation                                           #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _is_valid_private_key(key: str) -> bool:
        """Returns True only if the key looks like a real 32-byte hex private key."""
        k = key[2:] if key.startswith("0x") else key
        return bool(k and re.match(r'^[0-9a-fA-F]{64}$', k))

    @staticmethod
    def _init_clob_client(private_key: str, funder: str, sig_type: int):
        """
        Initialise py-clob-client and derive short-lived API credentials.
        The private key signs a server challenge to obtain the key/secret/
        passphrase triple — it is never transmitted directly.
        """
        try:
            from py_clob_client.client import ClobClient
        except ImportError as exc:
            raise ImportError(
                "py-clob-client is not installed. "
                "Run: pip install py-clob-client"
            ) from exc

        client = ClobClient(
            host           = CLOB_BASE_URL,
            key            = private_key,
            chain_id       = CHAIN_ID,
            signature_type = sig_type,
            funder         = funder,
        )
        _derive_api_creds(client)
        return client

    # ------------------------------------------------------------------ #
    # Live REST calls (public endpoints — no auth header required)        #
    # ------------------------------------------------------------------ #

    def _live_fetch_trades(self, token_id: str, limit: int) -> list[Trade]:
        """
        GET /trades  — public endpoint, no auth required.
        Returns a list of recent trade executions for the token.
        """
        resp = self._session.get(
            f"{CLOB_BASE_URL}/trades",
            params={"token_id": token_id, "limit": limit},
            timeout=10,
        )
        resp.raise_for_status()
        raw = resp.json()

        trades: list[Trade] = []
        for item in raw:
            trades.append(Trade(
                price     = float(item["price"]),
                size      = float(item["size"]),
                timestamp = int(item["timestamp"]),
                side      = str(item.get("side", "BUY")).upper(),
            ))
        return trades

    def _live_fetch_price(self, token_id: str) -> float:
        """
        GET /midpoint  — public endpoint, no auth required.
        Returns the current mid-market price as a float in [0, 1].
        """
        resp = self._session.get(
            f"{CLOB_BASE_URL}/midpoint",
            params={"token_id": token_id},
            timeout=10,
        )
        resp.raise_for_status()
        return float(resp.json()["mid"])
