"""
server.py — PolySignal Web Server  (port 8080)

Routes:
  GET  /                       → UI
  GET  /api/health             → liveness
  GET  /api/markets/search     → keyword market search
  GET  /api/opportunities      → ranked scanner (sports + elections)
  POST /api/analyze            → deep single-market analysis
"""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import requests as _req
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from market_data import PolymarketClient
from processor import SignalProcessor
from research_engine import TavilyResearcher

load_dotenv()

PORT      = int(os.getenv("PORT", 8080))
GAMMA_API = "https://gamma-api.polymarket.com"

app = FastAPI(title="PolySignal", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

_poly   = PolymarketClient()
_tavily = TavilyResearcher()
_proc   = SignalProcessor()


# ---------------------------------------------------------------------------
# Category detection
# ---------------------------------------------------------------------------
_SPORTS_KW = {
    # Leagues / organisations
    "nfl","nba","mlb","nhl","ufc","mma","nascar","pga","ncaa","wnba",
    "premier league","champions league","la liga","bundesliga","serie a",
    # Sports
    "golf","tennis","soccer","football","basketball","baseball","hockey",
    "boxing","f1","formula 1","cricket","rugby","cycling","swimming",
    # Events
    "super bowl","world cup","wimbledon","march madness","stanley cup",
    "world series","olympics","tour de france","grand slam","grand prix",
    # Game/match context
    " vs ","vs.","match","game","playoff","championship","semifinal",
    "final","season","draft","transfer","fixture","roster","spread",
    "over/under","moneyline","cover","handicap","points",
    # Common team words
    "lakers","celtics","warriors","bulls","heat","knicks","nets","suns",
    "hawks","magic","kings","raptors","pacers","bucks","nuggets","clippers",
    "eagles","cowboys","chiefs","patriots","rams","49ers","bills","ravens",
    "yankees","dodgers","red sox","cubs","mets","cardinals",
    "ducks","sharks","bruins","maple leafs","blackhawks","penguins",
}
_ELECTION_KW = {
    # Elections / politics
    "election","president","senate","congress","house","vote","voting",
    "poll","ballot","candidate","republican","democrat","gop","primary",
    "trump","harris","biden","governor","mayor","parliament","minister",
    "referendum","seats","approval","impeach","inauguration","cabinet",
    "party","campaign","swing","midterm","runoff","coalition",
    # Geopolitics / world events (high-volume Polymarket category)
    "iran","israel","ukraine","russia","china","taiwan","nato","un ",
    "war","ceasefire","sanctions","nuclear","missile","invasion","troops",
    "forces","regime","coup","assassination","tariff","trade deal","fed",
    "interest rate","inflation","recession","gdp","unemployment","debt",
    "default","bail","stimulus","budget","deficit","surplus",
    "supreme court","indictment","arrest","verdict","trial","sentence",
    "elon","spacex","doge","department","secretary","nomination","confirm",
}

def _classify(title: str) -> str:
    t = title.lower()
    s = sum(1 for w in _SPORTS_KW    if w in t)
    e = sum(1 for w in _ELECTION_KW  if w in t)
    if s == 0 and e == 0:
        return "other"
    return "sports" if s >= e else "elections"


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def _parse_tokens(raw) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    try:
        return [str(x) for x in json.loads(raw) if x]
    except Exception:
        return [str(raw)]

def _parse_price(raw) -> Optional[float]:
    try:
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, list):
            return float(raw[0])
        if isinstance(raw, str):
            s = raw.strip()
            if s.startswith('['):               # JSON array string
                return float(json.loads(s)[0])
            return float(s)                     # plain float string
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _opp_score(divergence: float, vol: float, price: float, max_vol: float) -> float:
    """45% divergence + 35% volume (log-normalised) + 20% price zone quality."""
    v = math.log1p(vol) / math.log1p(max_vol) if max_vol > 0 else 0
    p = 4 * price * (1 - price)   # peaks at 1.0 when price = 0.50
    return round(divergence * 0.45 + v * 0.35 + p * 0.20, 4)

def _expected_return(price: float, ai_conf: float) -> float:
    """% gain to fair-value if AI is right."""
    try:
        if ai_conf > price:
            return round((ai_conf - price) / price * 100, 1)
        else:
            no = 1 - price
            return round((price - ai_conf) / no * 100, 1) if no > 0 else 0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Result serialiser
# ---------------------------------------------------------------------------

def _result_dict(result) -> dict:
    snap = result.snapshot
    res  = result.research
    ad   = result.advance_decline
    return {
        "market_title":     result.market_title,
        "signal":           result.signal.value,
        "divergence_score": result.divergence_score,
        "rationale":        result.rationale,
        "alert": {
            "direction":     result.alert.direction,
            "market_price":  result.alert.market_price,
            "ai_confidence": result.alert.ai_confidence,
            "gap":           result.alert.gap,
            "message":       result.alert.message,
        } if result.alert else None,
        "advance_decline": {
            "total_markets":      ad.total_markets,
            "bullish_count":      ad.bullish_count,
            "bearish_count":      ad.bearish_count,
            "confirmed":          ad.confirmed,
            "dominant_direction": ad.dominant_direction,
        } if ad else None,
        "snapshot": {
            "token_id":        snap.token_id,
            "current_price":   snap.current_price,
            "vwap":            snap.vwap,
            "value_area_high": snap.value_area_high,
            "value_area_low":  snap.value_area_low,
            "volume_4h":       snap.volume_4h,
            "price_vs_vwap":   snap.price_vs_vwap,
            "in_value_area":   snap.in_value_area,
        },
        "research": {
            "confidence_score": res.confidence_score,
            "consensus_label":  res.consensus_label,
            "evidence_summary": res.evidence_summary,
            "catalysts": [
                {"headline": c.headline, "source": c.source,
                 "url": getattr(c,"url",""), "sentiment": c.sentiment, "weight": c.weight}
                for c in res.catalysts
            ],
        },
        "modes": {"market_mock": _poly.mock_mode, "research_mock": _tavily.mock_mode},
    }


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class MarketInput(BaseModel):
    token_id: str
    title: str

class AnalyzeRequest(BaseModel):
    primary: MarketInput
    related: list[MarketInput] = []


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", encoding="utf-8") as f:
        return f.read()


@app.get("/api/health")
async def health():
    return {"status": "ok",
            "market_live":   not _poly.mock_mode,
            "research_live": not _tavily.mock_mode}


@app.get("/api/markets/search")
async def search_markets(q: str = Query(..., min_length=2)):
    try:
        resp = _req.get(f"{GAMMA_API}/markets",
                        params={"active": "true", "closed": "false",
                                "limit": 100, "order": "volume24hr", "ascending": "false"},
                        timeout=10)
        resp.raise_for_status()
        ql = q.lower()
        out = []
        for m in resp.json():
            title = m.get("question") or m.get("title") or ""
            if ql not in title.lower():
                continue
            toks = _parse_tokens(m.get("clobTokenIds"))
            out.append({"title": title, "token_id": toks[0] if toks else "",
                         "slug": m.get("slug",""), "volume": float(m.get("volume24hr") or 0),
                         "end_date": m.get("endDate","")})
        return {"results": out[:20]}
    except Exception as e:
        raise HTTPException(502, str(e))


@app.get("/api/opportunities")
async def opportunities(
    category: str = Query("all"),   # "all" | "sports" | "elections"
    limit:    int  = Query(12),
):
    """
    Scans Polymarket for profitable opportunities in sports & elections.

    Filters OUT:
      - Markets near resolution (price < 6% or > 94%)
      - Illiquid markets (24h volume < $500)
      - Low-signal results (divergence < 8%)
      - HOLD signals with no actionable edge

    Ranks by: 45% divergence  +  35% liquidity  +  20% price-zone quality
    """
    # 1. Fetch
    try:
        resp = _req.get(f"{GAMMA_API}/markets",
                        params={"active": "true", "closed": "false",
                                "limit": 200, "order": "volume24hr", "ascending": "false"},
                        timeout=12)
        resp.raise_for_status()
        raw = resp.json()
    except Exception as e:
        raise HTTPException(502, f"Gamma API: {e}")

    # 2. Filter candidates
    candidates = []
    for m in raw:
        title = m.get("question") or m.get("title") or ""
        vol   = float(m.get("volume24hr") or 0)
        toks  = _parse_tokens(m.get("clobTokenIds"))
        price = _parse_price(m.get("outcomePrices"))

        if not title or not toks:               continue
        if vol < 500:                           continue
        if price is None or not (0.06 < price < 0.94): continue

        cat = _classify(title)
        if cat == "other":                      continue
        if category != "all" and cat != category: continue

        candidates.append({
            "token_id": toks[0], "title": title, "price": price,
            "volume": vol, "category": cat,
            "end_date": m.get("endDate",""), "slug": m.get("slug",""),
        })

    scanned = len(candidates)
    if not candidates:
        return {"opportunities": [], "scanned": 0, "filtered": 0}

    # 3. Top 20 by volume → research
    pool_targets = sorted(candidates, key=lambda x: x["volume"], reverse=True)[:20]
    max_vol      = pool_targets[0]["volume"]

    def _research(item: dict) -> dict:
        r    = _tavily.research_market(item["title"])
        div  = abs(r.confidence_score - item["price"])
        sc   = _opp_score(div, item["volume"], item["price"], max_vol)
        xret = _expected_return(item["price"], r.confidence_score)
        bull = r.confidence_score > item["price"]
        direction = "BUY" if bull else "SELL"
        if div < 0.08:          sig = "HOLD"
        elif div >= 0.20:       sig = f"STRONG {direction}"
        else:                   sig = direction
        top = r.catalysts[0] if r.catalysts else None
        return {
            **item,
            "ai_confidence":    r.confidence_score,
            "consensus":        r.consensus_label,
            "divergence":       round(div, 4),
            "signal":           sig,
            "opp_score":        sc,
            "expected_return":  xret,
            "top_headline":     top.headline            if top else "",
            "top_source":       top.source              if top else "",
            "top_url":          getattr(top,"url","")   if top else "",
            "top_sentiment":    top.sentiment           if top else "neutral",
            "evidence_summary": r.evidence_summary,
            "catalysts": [
                {"headline": c.headline, "source": c.source,
                 "url": getattr(c,"url",""), "sentiment": c.sentiment, "weight": c.weight}
                for c in r.catalysts
            ],
        }

    results = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for fut in as_completed({pool.submit(_research, it): it for it in pool_targets}):
            try:
                results.append(fut.result())
            except Exception:
                pass

    # 4. Remove noise, rank
    results = [r for r in results if r["divergence"] >= 0.08 and r["signal"] != "HOLD"]
    results.sort(key=lambda x: x["opp_score"], reverse=True)

    return {
        "opportunities":  results[:limit],
        "scanned":        scanned,
        "filtered":       len(results),
        "mock_research":  _tavily.mock_mode,
    }


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    try:
        snap   = _poly.build_snapshot(req.primary.token_id, req.primary.title)
        res    = _tavily.research_market(req.primary.title)
        rel    = [_poly.build_snapshot(r.token_id, r.title) for r in req.related]
        result = _proc.process(snap, res, related_snapshots=rel or None)
        return _result_dict(result)
    except Exception as e:
        raise HTTPException(500, str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=PORT, reload=True)
