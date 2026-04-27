"""
main.py — PolySignal Terminal Dashboard
Rich-powered CLI that wires together market_data, research_engine, and processor.

Usage:
    python main.py
    python main.py --token-id 0xABC123 --title "Will the Fed cut rates in 2025?"
    python main.py --demo     # runs three mock markets to showcase A/D logic
"""

from __future__ import annotations

import argparse
import sys
import time

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from market_data import MarketSnapshot, PolymarketClient
from processor import ProcessorResult, Signal, SignalProcessor
from research_engine import TavilyResearcher, ResearchResult

console = Console(legacy_windows=False)


# ---------------------------------------------------------------------------
# Signal → colour mapping
# ---------------------------------------------------------------------------

SIGNAL_STYLES = {
    Signal.STRONG_BUY:  ("bright_green",  "^^ STRONG BUY"),
    Signal.BUY:         ("green",          "^  BUY"),
    Signal.HOLD:        ("yellow",         "-- HOLD"),
    Signal.SELL:        ("red",            "v  SELL"),
    Signal.STRONG_SELL: ("bright_red",     "vv STRONG SELL"),
}


# ---------------------------------------------------------------------------
# Dashboard panels
# ---------------------------------------------------------------------------

def _header_panel(result: ProcessorResult, mock_mode: bool) -> Panel:
    mode_tag = " [dim](MOCK DATA)[/dim]" if mock_mode else ""
    title_text = Text(result.market_title, style="bold white")
    subtitle = Text(f"Token: {result.snapshot.token_id}{mode_tag}", style="dim")
    content = Text.assemble(title_text, "\n", subtitle)
    return Panel(content, title="[bold cyan]PolySignal[/bold cyan]",
                 border_style="cyan", box=box.DOUBLE_EDGE)


def _price_table(result: ProcessorResult) -> Table:
    snap = result.snapshot
    t = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold blue",
              expand=True)
    t.add_column("Metric", style="bold", min_width=22)
    t.add_column("Value", justify="right", min_width=12)
    t.add_column("Context", style="dim", min_width=30)

    # Current price
    pvw = snap.price_vs_vwap
    vwap_delta_str = (f"[green]+{pvw:.2%}[/green]" if pvw >= 0
                      else f"[red]{pvw:.2%}[/red]")
    t.add_row("Current Price", f"{snap.current_price:.2%}",
              f"vs VWAP {vwap_delta_str}")

    # VWAP
    t.add_row("VWAP (100-trade)", f"{snap.vwap:.2%}", "Volume-weighted anchor")

    # Value Area
    va_tag = "[green]INSIDE[/green]" if snap.in_value_area else "[yellow]OUTSIDE[/yellow]"
    t.add_row("Value Area (70%)",
              f"{snap.value_area_low:.2%} – {snap.value_area_high:.2%}",
              f"Price is {va_tag} the VA")

    # 4h Volume
    t.add_row("4-Hour Volume", f"${snap.volume_4h:,.0f}", "USDC notional")

    # AI Confidence
    ai_conf = result.research.confidence_score
    t.add_row("AI Confidence", f"{ai_conf:.2%}",
              f"Tavily Search — {result.research.consensus_label}")

    # Divergence score
    div_colour = "green" if result.divergence_score >= 0.15 else "dim"
    t.add_row("Divergence Score",
              f"[{div_colour}]{result.divergence_score:.2%}[/{div_colour}]",
              "Edge magnitude (>15% = actionable)")

    return t


def _catalysts_panel(result: ProcessorResult) -> Panel:
    research = result.research
    rows: list[str] = []

    for i, cat in enumerate(research.catalysts, 1):
        sentiment_colour = {
            "bullish": "green",
            "bearish": "red",
            "neutral": "yellow",
        }.get(cat.sentiment, "white")
        rows.append(
            f"[bold]{i}.[/bold] [{sentiment_colour}]{cat.sentiment.upper()}[/{sentiment_colour}]  "
            f"[white]{cat.headline}[/white]\n"
            f"   [dim]Source: {cat.source}  |  Weight: {cat.weight:.0%}[/dim]"
        )

    body = "\n\n".join(rows)
    if research.evidence_summary:
        body += f"\n\n[italic dim]{research.evidence_summary}[/italic dim]"

    return Panel(body, title="[bold magenta]Tavily Evidence (Top 3 Catalysts)[/bold magenta]",
                 border_style="magenta", padding=(1, 2))


def _advance_decline_panel(result: ProcessorResult) -> Panel | None:
    ad = result.advance_decline
    if ad is None:
        return None

    conf_text = (
        f"[bold green]CONFIRMED {ad.dominant_direction}[/bold green]"
        if ad.confirmed else "[yellow]MIXED — no confirmation[/yellow]"
    )
    body = (
        f"Markets scanned: [bold]{ad.total_markets}[/bold]\n"
        f"Advancing (above VWAP): [green]{ad.bullish_count}[/green]   "
        f"Declining (below VWAP): [red]{ad.bearish_count}[/red]\n\n"
        f"Breadth Verdict: {conf_text}"
    )
    return Panel(body, title="[bold blue]Advance / Decline Breadth[/bold blue]",
                 border_style="blue", padding=(1, 2))


def _signal_panel(result: ProcessorResult) -> Panel:
    colour, label = SIGNAL_STYLES[result.signal]
    alert = result.alert

    alert_line = ""
    if alert:
        alert_colour = "green" if alert.direction == "BULLISH" else "red"
        alert_line = (
            f"\n\n[bold {alert_colour}]!! {alert.direction} DIVERGENCE ALERT[/bold {alert_colour}]\n"
            f"[dim]{alert.message}[/dim]"
        )

    rationale_line = f"\n\n[dim]Rationale: {result.rationale}[/dim]"

    body = f"[bold {colour} on grey15]{label}[/bold {colour} on grey15]" + alert_line + rationale_line
    return Panel(
        body,
        title="[bold white on grey15] FINAL SIGNAL [/bold white on grey15]",
        border_style=colour,
        box=box.HEAVY,
        padding=(1, 2),
    )


# ---------------------------------------------------------------------------
# Full dashboard render
# ---------------------------------------------------------------------------

def render_dashboard(result: ProcessorResult, mock_mode: bool) -> None:
    console.print()
    console.print(_header_panel(result, mock_mode))
    console.print()
    console.print(Rule("[bold blue]Market Microstructure[/bold blue]"))
    console.print(_price_table(result))
    console.print()
    console.print(_catalysts_panel(result))
    console.print()

    ad_panel = _advance_decline_panel(result)
    if ad_panel:
        console.print(ad_panel)
        console.print()

    console.print(_signal_panel(result))
    console.print()


# ---------------------------------------------------------------------------
# Demo mode — three correlated mock markets
# ---------------------------------------------------------------------------

_DEMO_MARKETS = [
    ("0xDEMO_TOKEN_001", "Will the Fed cut rates in July 2025?"),
    ("0xDEMO_TOKEN_002", "Will the Fed cut rates at all in 2025?"),
    ("0xDEMO_TOKEN_003", "Will the Fed cut rates twice or more in 2025?"),
]


def run_demo() -> None:
    console.print(Panel(
        "[bold cyan]Running in DEMO mode[/bold cyan] — three correlated Fed markets.\n"
        "This showcases Advance/Decline breadth confirmation.\n"
        "[dim]No API keys required.[/dim]",
        border_style="cyan",
    ))
    time.sleep(0.5)

    poly_client = PolymarketClient()
    researcher = TavilyResearcher()
    processor = SignalProcessor()

    snapshots: list[MarketSnapshot] = []
    researches: list[ResearchResult] = []

    with console.status("[cyan]Fetching mock market data...[/cyan]"):
        for token_id, title in _DEMO_MARKETS:
            snapshots.append(poly_client.build_snapshot(token_id, title))
            researches.append(researcher.research_market(title))

    # Process primary market with related markets for A/D
    primary_result = processor.process(
        snapshot=snapshots[0],
        research=researches[0],
        related_snapshots=snapshots[1:],
    )
    render_dashboard(primary_result, mock_mode=True)

    # Quick summary of all three
    console.print(Rule("[bold blue]Related Market Summary[/bold blue]"))
    summary_table = Table(box=box.SIMPLE, expand=True, show_header=True,
                          header_style="bold")
    summary_table.add_column("Market")
    summary_table.add_column("Price", justify="right")
    summary_table.add_column("vs VWAP", justify="right")
    summary_table.add_column("AI Conf", justify="right")
    summary_table.add_column("Divergence", justify="right")

    for snap, res in zip(snapshots, researches):
        pvw = snap.price_vs_vwap
        vwap_col = f"[green]+{pvw:.2%}[/green]" if pvw >= 0 else f"[red]{pvw:.2%}[/red]"
        div = abs(res.confidence_score - snap.current_price)
        summary_table.add_row(
            snap.market_title[:55],
            f"{snap.current_price:.2%}",
            vwap_col,
            f"{res.confidence_score:.2%}",
            f"{div:.2%}",
        )

    console.print(summary_table)


# ---------------------------------------------------------------------------
# Single-market mode
# ---------------------------------------------------------------------------

def run_single(token_id: str, title: str) -> None:
    poly_client = PolymarketClient()
    researcher = TavilyResearcher()
    processor = SignalProcessor()
    mock = poly_client.mock_mode or researcher.mock_mode

    with console.status(f"[cyan]Analysing '{title[:50]}...'[/cyan]"):
        snapshot = poly_client.build_snapshot(token_id, title)
        research = researcher.research_market(title)

    result = processor.process(snapshot, research)
    render_dashboard(result, mock_mode=mock)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PolySignal — AI-Driven Prediction Market Intelligence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--token-id", default="0xDEFAULT_TOKEN",
                   help="Polymarket token ID to analyse")
    p.add_argument("--title", default="Will the Fed cut rates in 2025?",
                   help="Market title (used for Tavily research)")
    p.add_argument("--demo", action="store_true",
                   help="Run the multi-market demo with A/D confirmation")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        if args.demo:
            run_demo()
        else:
            run_single(args.token_id, args.title)
    except KeyboardInterrupt:
        console.print("\n[dim]Interrupted.[/dim]")
        sys.exit(0)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
