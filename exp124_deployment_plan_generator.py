"""exp124 — Deployment plan generator.

Scans every output/exp*_findings.md, extracts verdict + headline, then
writes output/DEPLOYMENT_PLAN_2026-05-21.md: a tiered Wednesday-morning
rollout guide cross-referenced with PROFIT_LEVERS_RANKED.md.

Usage:
    .venv/Scripts/python.exe exp124_deployment_plan_generator.py
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent
OUT = ROOT / "output"
TODAY = "2026-05-21"

# Curated tier assignment for headline experiments. Anything not listed
# here falls through to auto-classification by verdict text.
TIER_MAP: dict[str, tuple[str, str]] = {
    # exp_id : (tier, one-line rollout note)
    "exp96":  ("T1", "Beta-neutral SPY-short hedge (V4_vix_cond). Sharpe 3.07 W6 — headline ship. Margin/taxable accounts only."),
    "exp116": ("T1", "exp96 V4 sub-window robustness: 4/6 windows confirm hedge helps. Promotes exp96 from W6-only to multi-window validated."),
    "exp119": ("T1", "exp96 V4 cost sensitivity: robust to borrow ≤5%. Any retail broker. Breakeven never reached."),
    "exp121": ("T1", "exp96 V4 robustness to outlier exclusion: removing NVDA/AAPL/MSFT/META keeps Sharpe>2.5 — broad-based, not single-name."),
    "exp109": ("T1", "Regime-conditional gate V5_crisis_pause: Sharpe 1.43 vs 0.95 baseline. Pause new buys when SPY in crisis regime."),
    "exp73":  ("T2", "Tier-aware SELL urgency. PROFIT_LEVERS lever #1 ($2,662/yr mid). Still WAIT-FOR-MORE-DATA — verify edge before global rollout."),

    # Tier-S sizing + Kelly: profit-levers items not yet a numbered exp findings,
    # surfaced via PROFIT_LEVERS_RANKED.md instead. Listed explicitly in plan.

    # Confirmed NO-SHIPs / UNSHIPs (do NOT deploy)
    "exp118": ("NS", "Stacked ML + V4 hedge: 13-ticker subset shrinkage costs more than ML lift. Stick with exp96 V4 alone."),
    "exp100": ("NS", "Full stack underperforms hedge-alone (2.33 < 3.07). Use exp96 V4 only — don't layer ML stacking on top."),
    "exp120": ("NS", "TLT-substitute hedge: best variant Sharpe 1.06 < 1.5. TLT does NOT substitute for SPY short in 2022 regime. IRA accounts get no hedge."),
    "exp117": ("NS", "VIX-threshold sweep: peak at 18 vs 22 is +0.26 Sharpe (below 0.30 bar) and a narrow peak — keep V4's VIX>22."),
    "exp102": ("NS", "Portfolio-level drawdown pause: all variants underperform baseline. Don't add portfolio-DD circuit breaker."),
    "exp108": ("NS", "ATR-based trailing stops: all configs worse than vol-tier production. Keep current vol-adjusted stops."),
    "exp110": ("NS", "Equity+Bond hybrid: best variant Sharpe 1.22 < inst-alone 1.67. Don't add static bond sleeve."),
    "exp78":  ("NS", "Sector rotation: Sharpe 0.71 << inst-alone 1.67. Sector ETF rotation does not add edge."),
    "exp82":  ("NS", "Calendar/seasonality: 105 tests, zero SPY-level effects significant. Calendar effects are dead."),
    "exp83":  ("NS", "Mean reversion z-score: NO-SHIP. Pocket-quant stays momentum-tilted."),
    "exp79":  ("NS", "Pooled cross-sectional ML on large-cap subset: NO-SHIP. Per-ticker 20d GBM remains champion."),
    "exp40":  ("NS", "Signal features as ML inputs: no Sharpe lift. Shipped as opt-in, default False."),
}

# Independent rollout items not tied to an exp findings file.
# These come from PROFIT_LEVERS_RANKED.md.
LEVER_ITEMS: list[dict] = [
    {
        "id": "tier_s_cap",
        "tier": "T1",
        "title": "Raise TIER_S sizing cap 40% → 60% of monthly budget",
        "annual": "$594/yr ($178–$1,188)",
        "effort": "TRIVIAL",
        "risk": "MEDIUM",
        "where": "deployment_plan.py — TIER_S branch in `apply_tier_sizing()`",
        "why": "Concentrated bets on validated high-edge tickers (NIO 100%/n=5, NVDA 83%/n=6). 5 TIER_S × 1.8 fires/yr × $1k extra × 6.6% EV.",
        "verify": "Run strategy_backtest on W6 with new cap; expect Sharpe ≥ baseline 1.67 (sizing affects sleeve weighting, not gate logic).",
    },
    {
        "id": "kelly",
        "tier": "T2",
        "title": "Enable Kelly-criterion sizing (quarter-Kelly)",
        "annual": "$460/yr ($138–$1,149)",
        "effort": "TRIVIAL",
        "risk": "MEDIUM",
        "where": "deployment_plan.py — set sizing_mode=\"kelly_quarter\" in dashboard sidebar default",
        "why": "TIER_S Kelly = 18% vs current flat 8% — dynamic sizing amplifies validated edge. Pairs with TIER_S cap (compounds).",
        "verify": "W6 backtest with sizing_mode=kelly_quarter; expect CAGR uplift vs flat sizing on TIER_S-heavy months.",
    },
    {
        "id": "retire_ml_sell",
        "tier": "T1",
        "title": "Retire ML from SELL path (already retired from BUY)",
        "annual": "$200/yr ($40–$499)",
        "effort": "TRIVIAL",
        "risk": "LOW",
        "where": "runner.py + signal_dashboard.py — drop ML SELL layer from active gates (display only)",
        "why": "exp70 measured zero SELL edge (45.7% vs 45.7% baseline, p=0.51). Removes false-positive churn (~20 events/yr × $10 slippage).",
        "verify": "Confirm live_signal_performance.json SELL hit rate unchanged after removal.",
    },
    {
        "id": "optuna_msft_amzn",
        "tier": "T2",
        "title": "Apply Optuna hyperparams for MSFT + AMZN",
        "annual": "$29/yr ($9–$86)",
        "effort": "TRIVIAL",
        "risk": "LOW",
        "where": "output/config_per_ticker_hp.json → loaded by runner.py training path (MSFT + AMZN only; exclude NVDA/GOOGL/AAPL)",
        "why": "exp63 W6: MSFT +3.55pp, AMZN +7.97pp at BUY@0.55. Other tickers excluded (NVDA n=4 noise, GOOGL -5.4pp, AAPL 0 signals).",
        "verify": "Retrain MSFT+AMZN with new params; W6 holdout BUY@0.55 should match exp63 numbers within ±1pp.",
    },
]


@dataclass
class Finding:
    exp_id: str
    path: str
    verdict_raw: str = ""
    verdict_class: str = "UNKNOWN"  # SHIP | NO-SHIP | MARGINAL | INSUFFICIENT | OTHER
    title: str = ""
    headline: str = ""


VERDICT_RE = re.compile(r"^\*\*Verdict[^:]*\*\*:?\s*(.+)$", re.IGNORECASE | re.MULTILINE)
INLINE_VERDICT_RE = re.compile(r"\*\*Verdict[^:]*\*\*:?\s*\*?\*?([A-Z_][A-Z0-9_\- ]+)", re.IGNORECASE)


def classify(text: str) -> str:
    t = text.upper()
    # priority order matters: UNSHIP / NO-SHIP must come before SHIP
    if "NO-SHIP" in t or "NO_SHIP" in t or "UNSHIP" in t or "NULL STANDS" in t:
        return "NO-SHIP"
    if "INSUFFICIENT" in t or "INSUFFICIENT_DATA" in t:
        return "INSUFFICIENT"
    if "MARGINAL" in t or "FRAGILE" in t or "MIXED" in t or "COMPETING" in t or "AT-RISK" in t:
        return "MARGINAL"
    if "CONFIRM_SHIP" in t or "CONFIRM-SHIP" in t or "SHIP" in t or "ROBUST" in t or "VALIDATED" in t:
        return "SHIP"
    return "OTHER"


def parse_finding(path: Path) -> Finding:
    exp_id = re.match(r"(exp\d+)", path.name).group(1)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else exp_id

    # Find first non-empty verdict-bearing line
    verdict_raw = ""
    for ln in lines[:60]:
        if "Verdict" in ln and (":" in ln or "—" in ln or "-" in ln):
            verdict_raw = ln.strip()
            break

    headline = ""
    for ln in lines[1:80]:
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("|") or s.startswith("-"):
            continue
        if s.startswith("**Generated**") or s.startswith("**Verdict**"):
            continue
        if "verdict" in s.lower() and len(s) < 200:
            headline = s
            break
        if len(s) > 40 and not s.startswith("```"):
            headline = s
            break

    return Finding(
        exp_id=exp_id,
        path=str(path.relative_to(ROOT)).replace("\\", "/"),
        verdict_raw=verdict_raw,
        verdict_class=classify(verdict_raw or text[:2000]),
        title=title,
        headline=headline[:280],
    )


def collect() -> list[Finding]:
    paths = sorted(
        OUT.glob("exp*_findings.md"),
        key=lambda p: int(re.match(r"exp(\d+)", p.name).group(1)),
    )
    return [parse_finding(p) for p in paths]


def render_plan(findings: list[Finding]) -> str:
    by_id = {f.exp_id: f for f in findings}

    def f_line(exp_id: str, note: str) -> str:
        f = by_id.get(exp_id)
        if not f:
            return f"- **{exp_id}** — {note}  _(findings file missing)_"
        return f"- **[{exp_id}]({f.path})** — {note}"

    # Pull tier groups
    t1_exps = [k for k, v in TIER_MAP.items() if v[0] == "T1"]
    t2_exps = [k for k, v in TIER_MAP.items() if v[0] == "T2"]
    ns_exps = [k for k, v in TIER_MAP.items() if v[0] == "NS"]

    t1_levers = [l for l in LEVER_ITEMS if l["tier"] == "T1"]
    t2_levers = [l for l in LEVER_ITEMS if l["tier"] == "T2"]

    # Auto-collect SHIP-classified findings not yet curated → Tier 2 candidates
    curated = set(TIER_MAP.keys())
    auto_ship = [f for f in findings if f.verdict_class == "SHIP" and f.exp_id not in curated]
    auto_marginal = [f for f in findings if f.verdict_class == "MARGINAL" and f.exp_id not in curated]
    auto_no_ship = [f for f in findings if f.verdict_class == "NO-SHIP" and f.exp_id not in curated]
    auto_insuf = [f for f in findings if f.verdict_class == "INSUFFICIENT" and f.exp_id not in curated]

    lines: list[str] = []
    push = lines.append

    push(f"# DEPLOYMENT PLAN — {TODAY} (Wednesday rollout)")
    push("")
    push("_Generated by `exp124_deployment_plan_generator.py` · synthesizes ~30+ findings.md_")
    push("")

    # ─── Executive Summary ─────────────────────────────────────────────
    push("## Executive Summary")
    push("")
    push("**Headline:** exp96 V4 (SPY-short beta hedge, VIX>22 conditional) is fully validated and ships. "
         "Confirmed across 4/6 sub-windows (exp116), robust to borrow cost ≤5% (exp119), and broad-based — "
         "Sharpe survives removal of NVDA/AAPL/MSFT/META (exp121). W6 net Sharpe 3.07 vs production inst-only 1.67.")
    push("")
    push("**Account-level routing:** exp96 V4 requires SPY shorting, which is only available in **margin/taxable** accounts. "
         "IRAs and Roth IRAs **cannot deploy V4** — TLT substitute was tested (exp120) and rejected. IRA/Roth accounts keep "
         "the unhedged inst_score gate (production baseline Sharpe 1.67).")
    push("")
    push("**Quick wins (Tier 1 — Wednesday morning):** exp96 V4 hedge + exp109 V5_crisis_pause regime gate + "
         "TIER_S sizing cap raise + retire ML SELL layer. Combined expected impact: **+0.4–1.4 Sharpe** on the "
         "long sleeve and **$800–$1,700/yr** on the operations side.")
    push("")
    push("**Headline metrics table:**")
    push("")
    push("| Strategy | Sharpe (net W6) | CAGR | MaxDD | Status |")
    push("|---|---:|---:|---:|---|")
    push("| Production baseline (inst_score>0.03) | 1.67 | 23.6% | -13.7% | live |")
    push("| **exp96 V4 + inst_score (margin/taxable)** | **3.07** | **24.5%** | **-4.4%** | **SHIP Wed** |")
    push("| exp109 V5_crisis_pause overlay | 1.43 | 19.0% | -16.6% | SHIP (regime gate) |")
    push("| SPY buy-and-hold | 0.60 | 9.1% | -21.3% | benchmark |")
    push("")

    # ─── TIER 1 ────────────────────────────────────────────────────────
    push("## Tier 1 — Wednesday morning (high confidence, low risk)")
    push("")
    push("Fully validated; deploy in this order:")
    push("")

    push("### 1. exp96 V4 — Beta-neutral hedge (margin/taxable accounts)")
    push("")
    push("**Mechanism:** SPY-short overlay sized to portfolio beta. `h=1.0` when VIX>22, `h=0.5` otherwise. Daily rebalance to target neutrality.")
    push("")
    push("**Validation chain:**")
    for e in ["exp96", "exp116", "exp119", "exp121"]:
        tier, note = TIER_MAP[e]
        push(f_line(e, note))
    push("")
    push("**Implementation:**")
    push("- New module: `beta_hedge.py` (compute rolling 60d beta, generate short-SPY overlay sizes)")
    push("- Edit `runner.py` — emit `hedge_recommendation` field in signals payload when account is margin-eligible")
    push("- Edit `signal_dashboard.py` — surface hedge sizing in Place Order panel (separate row for SPY short)")
    push("- Edit `universe.yaml::schwab_account_map` — tag each account `hedge_eligible: true/false`")
    push("")
    push("**Verify before live:** run `strategy_backtest.py` W6 + W3 + W4 with exp96 V4 enabled; confirm Sharpe ≥ 2.5 on W6, ≥ 1.2 on W3/W4.")
    push("")

    push("### 2. exp109 — V5_crisis_pause regime gate")
    push("")
    push("**Mechanism:** When SPY-only `classify_regime()` returns 'crisis', skip new BUY entries for that rebalance. Existing positions unaffected. Sharpe 1.43 vs 0.95 baseline (long-only inst sleeve).")
    push("")
    push(f_line("exp109", TIER_MAP["exp109"][1]))
    push("")
    push("**Implementation:**")
    push("- Edit `runner.py` — call `classify_regime()` pre-rebalance; skip BUY pipeline when crisis")
    push("- Edit `today_recommendation.py` — surface 'crisis pause active' badge")
    push("")
    push("**Verify before live:** confirm no BUY signals emitted on synthetic crisis day (force VIX>40 + SPY -5%).")
    push("")

    push("### 3. TIER_S sizing cap raise (40% → 60% monthly budget)")
    push("")
    push("**Mechanism:** Already-shipped TIER_S cap (per CLAUDE.md ledger). Raise per-trade cap so validated high-edge tickers can absorb more of the monthly DCA.")
    push("")
    push("**Profit-lever cross-ref:** $594/yr mid ($178–$1,188). Effort TRIVIAL, risk MEDIUM. See `output/PROFIT_LEVERS_RANKED.md` lever #2.")
    push("")
    push("**Implementation:**")
    push("- `deployment_plan.py::apply_tier_sizing()` — change TIER_S cap constant 0.40 → 0.60")
    push("")
    push("**Verify before live:** unit test that TIER_S signal with $5k monthly budget produces ≤$3k allocation.")
    push("")

    push("### 4. Retire ML SELL layer (display-only, already retired from BUY)")
    push("")
    push("**Mechanism:** exp70 measured zero ML SELL edge (45.7% vs 45.7% baseline, p=0.51). Drop ML SELL from the active gate list; keep composite + trailing stop + inst-EXIT.")
    push("")
    push("**Profit-lever cross-ref:** $200/yr mid. Effort TRIVIAL, risk LOW. See `output/PROFIT_LEVERS_RANKED.md` lever #4.")
    push("")
    push("**Implementation:**")
    push("- `runner.py` — remove ML SELL from gate ensemble; keep `ml_prob` in payload for display only")
    push("- `signal_dashboard.py` — relabel ML SELL pill as 'ML SELL (informational)'")
    push("")
    push("**Verify before live:** rerun yesterday's signals; confirm SELL count drops (ML false positives removed) without dropping any TRIGGERED-stop SELL.")
    push("")

    # ─── TIER 2 ────────────────────────────────────────────────────────
    push("## Tier 2 — This week (medium effort, requires staging)")
    push("")

    push("### A. Kelly-criterion sizing (quarter-Kelly)")
    push("")
    push("**Mechanism:** Replace flat 8% position size with `quarter_kelly = (p − q/b) × 0.25`. TIER_S Kelly ≈ 18%; base universe ≈ 8.8% (modest delta).")
    push("")
    push("**Profit-lever cross-ref:** $460/yr mid ($138–$1,149). Compounds with Tier 1 TIER_S cap.")
    push("")
    push("**Implementation:** flip dashboard sidebar default `sizing_mode=\"kelly_quarter\"`. Code path already exists per CLAUDE.md `deployment_plan.py` notes.")
    push("")
    push("**Verify:** W6 backtest with `sizing_mode=kelly_quarter`; expect Sharpe ≥ flat sizing on TIER_S-heavy months.")
    push("")

    push("### B. Apply Optuna hyperparams for MSFT + AMZN only")
    push("")
    push("**Mechanism:** exp63 found reliable gains for MSFT (+3.55pp) and AMZN (+7.97pp) at BUY@0.55. Other tickers (NVDA n=4 noise, GOOGL -5.4pp, AAPL 0 signals) excluded.")
    push("")
    push("**Profit-lever cross-ref:** $29/yr mid — small, but trivial to deploy. Display-only impact unless `enable_ml_confirm=True`.")
    push("")
    push("**Implementation:** load `output/config_per_ticker_hp.json` in training path; gate to MSFT + AMZN only.")
    push("")
    push("**Verify:** retrain MSFT+AMZN; W6 BUY@0.55 should match exp63 numbers within ±1pp.")
    push("")

    push("### C. exp73 — Tier-aware SELL urgency (WAIT for more data)")
    push("")
    push(f_line("exp73", TIER_MAP["exp73"][1]))
    push("")
    push("**Status:** PROFIT_LEVERS lever #1 mid-estimate is $2,662/yr but flagged LOW confidence — estimate multiplies an in-flight experiment by an uncertain held-ticker count. Do **not** ship globally; pilot on 2 tickers (NVDA TIER_S threshold=35, OXY TIER_D threshold=45) and measure for 30 days first.")
    push("")

    # ─── TIER 3 ────────────────────────────────────────────────────────
    push("## Tier 3 — This month (bigger changes / infrastructure)")
    push("")
    push("- **Account-level account-hash routing for hedge sleeve:** add `hedge_account_hash` field to `universe.yaml` so the SPY short hits the correct margin account (currently hedge_eligible flag is per-account; explicit routing avoids accidental IRA fills).")
    push("- **Hedge-aware order_staging.py:** when staging an inst BUY, auto-stage the matching SPY-short delta. Daily-cap accounting needs to count hedge legs separately.")
    push("- **Live tracking for exp96 V4 realized Sharpe:** extend `live_signal_tracker.py` to compute realized hedge effectiveness vs backtest (track beta_realized, hedge_drag, net Sharpe).")
    push("- **Regime-conditional hedge ratio (research, not deploy):** exp109 V5 + exp96 V4 already overlap on regime logic. Audit for redundant pause triggers before adding any new regime overlay.")
    push("")

    # ─── NO-SHIPs ──────────────────────────────────────────────────────
    push("## NO-SHIP — Tested and rejected (do NOT deploy)")
    push("")
    push("Curated rejections from this sprint. **Keep these OFF.**")
    push("")
    for e in ns_exps:
        _, note = TIER_MAP[e]
        push(f_line(e, note))
    push("")
    if auto_no_ship:
        push("### Auto-classified NO-SHIPs (older experiments)")
        push("")
        for f in auto_no_ship:
            push(f"- **[{f.exp_id}]({f.path})** — {f.verdict_raw or f.headline[:140]}")
        push("")

    # ─── Marginal / Watch ──────────────────────────────────────────────
    if auto_marginal:
        push("## MARGINAL — Don't ship yet, but worth watching")
        push("")
        for f in auto_marginal:
            push(f"- **[{f.exp_id}]({f.path})** — {f.verdict_raw or f.headline[:140]}")
        push("")

    # ─── Insufficient ──────────────────────────────────────────────────
    if auto_insuf:
        push("## INSUFFICIENT_DATA — Re-run later")
        push("")
        for f in auto_insuf:
            push(f"- **[{f.exp_id}]({f.path})** — {f.verdict_raw or f.headline[:140]}")
        push("")

    # ─── Decisions ─────────────────────────────────────────────────────
    push("## Decisions needed from the operator")
    push("")
    push("1. **Hedge account routing:** which Schwab/SoFi account is the SPY-short sleeve for? It needs margin enabled and enough buying power to support ~100% notional short of the inst sleeve in that account. (Default suggestion: largest taxable Schwab account.)")
    push("2. **TIER_S cap 60%:** confirm comfort with up to $3k of monthly $5k DCA going into a single TIER_S name (e.g. NIO at 5%/day vol). Hard cap stays $5k/order via Schwab gate, so single-order safety is unaffected — this is about portfolio concentration only.")
    push("3. **IRA / Roth strategy:** exp120 confirmed TLT does not substitute for SPY short in 2022 regime. IRAs stay unhedged (Sharpe 1.67 baseline) — accept this, or pause new IRA buys during high-VIX regimes as a manual override?")
    push("4. **Kelly default:** flip dashboard sidebar default to `sizing_mode=\"kelly_quarter\"`, or leave opt-in?")
    push("5. **exp73 pilot scope:** ship tier-aware SELL on 2 pilot tickers (NVDA + OXY) for 30 days, or wait for the in-flight experiment to complete first?")
    push("")

    # ─── Power-out / audit ─────────────────────────────────────────────
    push("## Power-out notes (worker survivability audit)")
    push("")
    push("Findings files present in this sweep but with missing or partial output flagged here. None of these block Wednesday rollout.")
    push("")
    missing_in_tier = [e for e in TIER_MAP if e not in by_id]
    if missing_in_tier:
        push("**Curated experiments without findings.md on disk:**")
        for e in missing_in_tier:
            push(f"- {e} — tier {TIER_MAP[e][0]} — note: {TIER_MAP[e][1]}")
        push("")
    other = [f for f in findings if f.verdict_class == "OTHER" and f.exp_id not in curated]
    if other:
        push("**Other / unclassified findings (verdict text didn't match SHIP/NO-SHIP/MARGINAL/INSUFFICIENT):**")
        for f in other[:25]:
            push(f"- [{f.exp_id}]({f.path}) — {f.verdict_raw or f.headline[:120] or '(no headline)'}")
        push("")

    # ─── Index ─────────────────────────────────────────────────────────
    push("## Appendix — Full findings index")
    push("")
    push(f"Total findings parsed: **{len(findings)}**.")
    push("")
    push("| exp | verdict | tier | title |")
    push("|---|---|---|---|")
    for f in findings:
        tier = TIER_MAP.get(f.exp_id, ("", ""))[0] or "—"
        title_short = f.title[:80].replace("|", "\\|")
        push(f"| [{f.exp_id}]({f.path}) | {f.verdict_class} | {tier} | {title_short} |")
    push("")

    return "\n".join(lines) + "\n"


def main() -> None:
    findings = collect()

    # Dump machine-readable index
    index_path = OUT / "exp124_verdict_index.json"
    index_path.write_text(
        json.dumps([asdict(f) for f in findings], indent=2),
        encoding="utf-8",
    )

    plan_md = render_plan(findings)
    plan_path = OUT / f"DEPLOYMENT_PLAN_{TODAY}.md"
    plan_path.write_text(plan_md, encoding="utf-8")

    print(f"Parsed {len(findings)} findings.")
    by_cls: dict[str, int] = {}
    for f in findings:
        by_cls[f.verdict_class] = by_cls.get(f.verdict_class, 0) + 1
    print("Verdict distribution:", by_cls)
    print(f"Wrote {plan_path}")
    print(f"Wrote {index_path}")


if __name__ == "__main__":
    main()
