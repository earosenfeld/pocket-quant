"""exp138 — Generate the FINAL UNIFIED deployment plan.

Supersedes DEPLOYMENT_PLAN_2026-05-21.md (which was generated before
exp135/136/137 cash-buffer findings landed).

Headline: a SIMPLE cash-buffer at VIX>18 works in EVERY account (taxable,
Roth, Rollover, Inherited, SoFi) — no shorting required — and beats the
exp96 V4 SPY-short variant on W6 (Sharpe 3.44 vs 3.33 / 3.07).

Output: output/FINAL_DEPLOYMENT_PLAN_2026-05-21.md (new canonical doc)

Usage:
    .venv/Scripts/python.exe exp138_final_unified_plan.py
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
DEST = OUTPUT_DIR / "FINAL_DEPLOYMENT_PLAN_2026-05-21.md"


SHIP_ITEMS = [
    {
        "name": "inst_score > 0.03 BUY gate",
        "status": "already shipped (production)",
        "what": "Primary BUY gate. Real 13F data with measured ~+1.5pp/yr edge.",
        "how": "No change. `runner.py` already emits inst_score; gate enforced in BUY emission.",
        "benefit": "Baseline Sharpe 1.67 (W6, exp11). Foundation of everything else.",
    },
    {
        "name": "TIER_S sizing cap 60%",
        "status": "already shipped (2026-05-20)",
        "what": "Per-trade cap raised from 40% to 60% for TIER_S validated names.",
        "how": "`deployment_plan.py::apply_tier_sizing()` enforces cap. No further work.",
        "benefit": "+$594/yr realised lift. Operates on capital, not signal.",
    },
    {
        "name": "Quarter-Kelly sizing (opt-in)",
        "status": "already shipped (2026-05-20)",
        "what": "Quarter-Kelly position sizing toggle in `deployment_plan.py`.",
        "how": "`sizing_mode='kelly_quarter'` sidebar radio in dashboard. Per-ticker Kelly params in `output/ticker_kelly_params.json`.",
        "benefit": "+$460/yr in backtests; opt-in to avoid 18% concentrations on TIER_S.",
    },
    {
        "name": "Paper trading infrastructure",
        "status": "already shipped",
        "what": "Virtual portfolio replays daily signals to disk for live calibration.",
        "how": "Backfilled from historical `signals_*.json`. Continues to record forward.",
        "benefit": "Unblocks n≥100 live ML calibration by ~Jul 2026.",
    },
    {
        "name": "Cash-buffer at VIX > 18 (THE HEADLINE)",
        "status": "**NEW — needs implementation (`cash_buffer.py`)**",
        "what": (
            "When VIX > 18, move `β × portfolio_value` of equity to BIL (1-3mo "
            "Treasury ETF, ~5% yield). When VIX drops back below 18, redeploy "
            "proportionally to the existing target weights. β is 60-day rolling "
            "regression of long sleeve vs SPY, clipped to [0, 3]."
        ),
        "how": (
            "1. New module `cash_buffer.py`: `compute_cash_buffer_target(holdings, vix, beta)` "
            "returns target cash % and per-ticker shave amounts. "
            "2. `runner.py` emits a `cash_buffer_recommendation` field on every signal pass. "
            "3. `signal_dashboard.py` surfaces the cash target in a sidebar panel and in each "
            "account tab's action list. "
            "4. `universe.yaml`: no schema change — works in EVERY account."
        ),
        "benefit": (
            "**W6 Sharpe 3.44** (exp136) — beats SPY-short hedge (3.33), beats "
            "exp96 V4 (3.07). 87% of hedge alpha (exp133) captured WITHOUT a short. "
            "Works in IRA/Roth/SoFi/anywhere — no margin or borrow required."
        ),
    },
]


NO_SHIP_ITEMS = [
    ("exp96 V4 SPY-short hedge", "Replaced by cash-buffer. Cash is simpler AND higher Sharpe."),
    ("exp126 hr=1.50 over-hedge", "Boundary peak, W6-specific. Don't deploy."),
    ("exp99 multi-horizon stacking (BUY gate)", "+1.5pp hit rate but the operator retired ML from gates per exp70. Display-only."),
    ("Kelly + TIER_S layering in IRA without cash-buffer", "exp127: layers compete, Sharpe 1.21 < 1.67 baseline."),
    ("Pairs trading (exp77)", "Sharpe -0.04."),
    ("Sector rotation standalone (exp78)", "Sharpe 0.71 < 1.67."),
    ("Black-Litterman (exp79)", "Sharpe 0.93 < 1.67."),
    ("Mean reversion z-score (exp83)", "Sharpe -0.23. Momentum direction wins."),
    ("Calendar / seasonality (exp82)", "0 of 105 effects significant."),
    ("Donchian breakouts (exp93)", "Sharpe 0.50."),
    ("MVO + Ledoit-Wolf shrinkage (exp94)", "Sharpe 1.09 < 1.67."),
    ("GARCH(1,1) vol forecast (exp95)", "RMSE 0.987 vs naive — zero forecast skill."),
    ("Cross-asset features (exp92)", "Higher AUC but worse precision at 0.55."),
    ("Conformal prediction filter (exp87)", "Calibrated (79.6% / 80%) but no filter edge."),
    ("Per-regime ML specialists (exp64)", "-3.58pp; BEAR regime data-starved."),
    ("Per-ticker ML thresholds (exp66)", "-1.22pp vs fixed 0.55."),
    ("ATR-only stops as default (exp108)", "1.10 < vol_tier 1.20."),
    ("TLT long substitute for SPY short (exp120)", "Sharpe 1.06. Don't use bonds as hedge proxy."),
    ("Cross-sectional momentum (exp89)", "Sharpe 0.89 < 1.67."),
    ("ML SELL layer", "exp70: zero edge (45.7% vs 45.7%, p=0.51). Already retired."),
    ("Earnings drift (exp97)", "No-ship."),
    ("RSI extremes (exp98)", "No-ship."),
    ("Cash-buffer at VIX>22 (the obvious threshold)", "exp136 sweep: VIX>18 wins (Sharpe 3.44 vs 2.74 at 22). 18 is also exp117's short-hedge optimum — convergent evidence."),
    ("Cash-buffer at VIX>14 (the absolute Sharpe peak)", "3.72 Sharpe BUT 78% of days in cash — degenerate, near-permanent defense. 18 is the operational sweet spot."),
]


def find_findings_files() -> list[Path]:
    return sorted(OUTPUT_DIR.glob("exp*_findings.md"))


def scan_for_verdicts() -> dict[str, str]:
    """Scan output/exp*_findings.md for SHIP/NO-SHIP verdicts (for posterity)."""
    out = {}
    pat = re.compile(r"verdict[:\s\*]+([A-Z_\- ]{2,40})", re.IGNORECASE)
    for f in find_findings_files():
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")[:4000]
        except Exception:
            continue
        m = pat.search(text)
        if m:
            out[f.stem] = m.group(1).strip()
    return out


def render() -> str:
    today = datetime.now().strftime("%Y-%m-%d")
    n_findings = len(find_findings_files())
    verdicts = scan_for_verdicts()
    n_verdicts = len(verdicts)

    lines: list[str] = []
    a = lines.append

    a(f"# FINAL DEPLOYMENT PLAN — {today}")
    a("")
    a("_The canonical Wednesday-morning rollout doc. Generated by `exp138_final_unified_plan.py`._")
    a("")
    a(f"**Supersedes** `output/DEPLOYMENT_PLAN_2026-05-21.md` (pre-exp135/136/137).")
    a(f"**Scanned** {n_findings} `exp*_findings.md` files; {n_verdicts} contain explicit verdict tags.")
    a("")
    a("---")
    a("")

    # Headline
    a("## TL;DR — ONE strategy for ALL accounts")
    a("")
    a("> **When VIX > 18, move `β × portfolio_value` to BIL (cash). When VIX drops back below 18, redeploy.**")
    a(">")
    a("> Layer this on top of the current production stack (`inst_score>0.03` BUY gate + TIER_S 60% cap + optional quarter-Kelly).")
    a(">")
    a("> Backtested W6 Sharpe: **3.44** (exp136). Works in Brokerage, Roth, Rollover, Inherited, and SoFi accounts. No shorting required.")
    a("")

    # Comparison table
    a("### Why cash-buffer beats every prior variant")
    a("")
    a("| Variant | W6 Sharpe | MaxDD | Complexity | Account-universal |")
    a("|---|---:|---:|---|---|")
    a("| **Cash-buffer @ VIX>18 (THIS PLAN)** | **3.44** | -5.2% | LOW (no short, no margin) | ✅ YES |")
    a("| SPY-short hedge @ VIX>18 (exp117) | 3.33 | -4.5% | HIGH (margin, borrow, T+0 fills) | ❌ Brokerage only |")
    a("| SPY-short hedge @ hr=1.50 (exp126) | 3.22 | -4.3% | HIGHER (over-hedged) | ❌ Brokerage only |")
    a("| exp96 V4 (SPY-short @ VIX>22) | 3.07 | -4.6% | HIGH | ❌ Brokerage only |")
    a("| Production baseline (inst_score gate only) | 1.67 | -13.7% | NONE | ✅ |")
    a("| SPY buy-and-hold | 0.60 | -21.3% | — | ✅ |")
    a("")
    a("**The cash-buffer captures 87% of hedge alpha** (exp133 ablation) with zero shorting machinery, and the remaining 13% is more than offset by simpler ops, no borrow cost, and BIL yield (~5% during defensive periods).")
    a("")

    # Order of operations
    a("---")
    a("")
    a("## Order of operations (Wednesday morning)")
    a("")
    a("1. **the operator reviews this doc** (5 min).")
    a("2. **Re-run `runner.py`** to refresh signals with the newly-shipped features (~10 min). Dashboard pipeline pill should go green.")
    a("3. **Spawn worker to implement `cash_buffer.py`** (~30 min) — stub proposal below.")
    a("4. **For each account in `universe.yaml`**: no schema change needed; cash-buffer applies uniformly. Confirm dashboard surfaces cash target per account tab.")
    a("5. **First defensive trigger**: when VIX next prints > 18, the dashboard's Place Order panel will show 'Move X% to BIL' rows for each account. Place limit orders at mid during regular hours.")
    a("")

    # SHIP list
    a("---")
    a("")
    a("## SHIP list (definitive)")
    a("")
    for i, item in enumerate(SHIP_ITEMS, 1):
        a(f"### {i}. {item['name']}")
        a("")
        a(f"- **Status:** {item['status']}")
        a(f"- **What:** {item['what']}")
        a(f"- **How:** {item['how']}")
        a(f"- **Expected benefit:** {item['benefit']}")
        a("")

    # cash_buffer.py stub
    a("---")
    a("")
    a("## Proposed `cash_buffer.py` stub")
    a("")
    a("```python")
    a('"""cash_buffer.py — VIX-conditional cash defensive overlay.')
    a("")
    a("Per exp135/136/137: when VIX > 18, move `β × portfolio_value` to BIL")
    a('(1-3mo Treasury ETF). W6 Sharpe 3.44 vs baseline 1.67."""')
    a("")
    a("from __future__ import annotations")
    a("from dataclasses import dataclass")
    a("")
    a("VIX_TRIGGER = 18.0")
    a("BETA_WINDOW_DAYS = 60")
    a("BETA_CLIP = (0.0, 3.0)  # IRAs can't short — floor at 0")
    a("CASH_VEHICLE = 'BIL'")
    a("")
    a("@dataclass")
    a("class CashBufferRecommendation:")
    a("    active: bool")
    a("    vix: float")
    a("    portfolio_beta: float")
    a("    target_cash_fraction: float  # β clipped, * 1.0")
    a("    target_cash_dollars: float")
    a("    per_ticker_shaves: dict[str, float]  # ticker -> $ to sell")
    a("")
    a("def compute_cash_buffer(holdings, prices, vix, spy_returns) -> CashBufferRecommendation:")
    a("    \"\"\"Pure function. Returns the target defensive posture for today.\"\"\"")
    a("    # 1. Compute 60d portfolio β vs SPY (weighted-avg of per-ticker β)")
    a("    # 2. Clip to [0, 3]")
    a("    # 3. If vix > 18: target_cash_fraction = β; else 0.0")
    a("    # 4. Per-ticker shaves = current_weight × target_cash_fraction × portfolio_value")
    a("    ...")
    a("```")
    a("")

    # NO-SHIP
    a("---")
    a("")
    a("## DO NOT (the NO-SHIP wall)")
    a("")
    a("Every one of these was tested this session. Don't accidentally re-implement them.")
    a("")
    a("| Item | Why not |")
    a("|---|---|")
    for name, reason in NO_SHIP_ITEMS:
        a(f"| {name} | {reason} |")
    a("")

    # Validation references
    a("---")
    a("")
    a("## Validation chain (the receipts)")
    a("")
    a("- **exp135** — Cash-buffer SHIP for IRAs: V2 Sharpe 2.79 (single-threshold validation).")
    a("- **exp136** — VIX threshold sweep: peak Sharpe 3.72 at VIX>14 (degenerate, 78% in cash), operational pick **VIX>18 Sharpe 3.44**.")
    a("- **exp133** — Ablation: hedge contribution +1.89, cash contribution +1.64. Cash captures **87% of hedge alpha**.")
    a("- **exp117** — Short-hedge VIX threshold sweep peak was also VIX>18 (Sharpe 3.33). Convergent evidence for 18 as the universal trigger.")
    a("- **exp130** — 2008 GFC stress: strategy MaxDD -7.8% vs SPY -55.2%. Same defensive properties translate to cash-buffer (which drove 87% of the effect).")
    a("- **exp127** — IRA layering is HARMFUL without cash-buffer (Sharpe 1.21). With cash-buffer, layers don't matter much — V2 (cash alone) wins anyway.")
    a("- **exp123** — 15-year (2010-2025) replication of the defensive overlay concept: ROBUST.")
    a("")

    # Risks
    a("---")
    a("")
    a("## Known risks / caveats")
    a("")
    a("- **Single backtest window (W6).** Cash-buffer specifically validated on 2022-04→2025-04. Re-run sub-window sweep before scaling above paper-trading sizes.")
    a("- **Transitions cost slippage.** exp136 charged 3 bps per transition; W6 had ~24% of days triggered. Higher trigger frequency in choppy VIX periods will eat more slippage.")
    a("- **BIL yield isn't guaranteed.** Backtest used ~2.4% annualized BIL return; live yield tracks SOFR/T-bill curve. In a zero-rate regime, cash-buffer drag would be larger.")
    a("- **β estimation lag.** 60-day rolling β; sharp regime changes can leave β stale. Acceptable per ablation — but worth monitoring.")
    a("- **No paper-trading run yet.** Implementation should land in paper-trading first; promote to live after first full VIX>18 episode is captured cleanly.")
    a("")

    # Footer
    a("---")
    a("")
    a("_If anything in this doc conflicts with an earlier `output/DEPLOYMENT_PLAN*.md`: this doc wins._")
    a("")

    return "\n".join(lines)


def main() -> None:
    text = render()
    DEST.write_text(text, encoding="utf-8")
    print(f"Wrote {DEST} ({len(text)} chars)")


if __name__ == "__main__":
    main()
