"""Experiment 4 runner: inst_score=0 vs inst_score=real across 4 configs."""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import logging
from dataclasses import asdict
from pathlib import Path

from strategy_backtest import BacktestConfig, run_strategy_backtest, save_result
from inst_score_lookup import compute_inst_score_history, coverage_stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NVDA", "TSLA",
    "JNJ", "WMT", "JPM", "XOM", "PG", "KO", "INTC", "AMD", "AVGO", "COST",
]
START = "2023-01-01"
END = "2025-12-31"
OUTPUT = Path("output")

# ── 1. Build the inst_score lookup once (cached) ────────────────────────────
logger.info("Building inst_score lookup...")
try:
    lookup = compute_inst_score_history(
        tickers=UNIVERSE,
        start_date=START,
        end_date=END,
    )
    cov = coverage_stats(lookup, UNIVERSE, START, END)
    logger.info("Coverage: %s", cov)
except Exception as e:
    logger.warning("inst_score lookup build failed: %s — using empty lookup", e)
    lookup = {}
    cov = {"coverage_pct": 0.0, "nonzero_cells": 0, "total_cells": 0}

# ── 2. Define configs to test ───────────────────────────────────────────────
base_kwargs = dict(start_date=START, end_date=END, universe=UNIVERSE)

CONFIGS = {
    "full_strategy_inst0": BacktestConfig(
        **base_kwargs, label="full_strategy_inst0",
        enable_real_inst_score=False,
    ),
    "full_strategy_real_inst": BacktestConfig(
        **base_kwargs, label="full_strategy_real_inst",
        enable_real_inst_score=True,
    ),
    "exp1_winner_inst0": BacktestConfig(
        **base_kwargs, label="exp1_winner_inst0",
        composite_threshold=40.0, enable_ml_confirm=True,
        enable_real_inst_score=False,
    ),
    "exp1_winner_real_inst": BacktestConfig(
        **base_kwargs, label="exp1_winner_real_inst",
        composite_threshold=40.0, enable_ml_confirm=True,
        enable_real_inst_score=True,
    ),
    "exp2_winner_inst0": BacktestConfig(
        **base_kwargs, label="exp2_winner_inst0",
        enable_composite_gate=False, position_size_pct=0.08, max_positions=16,
        enable_real_inst_score=False,
    ),
    "exp2_winner_real_inst": BacktestConfig(
        **base_kwargs, label="exp2_winner_real_inst",
        enable_composite_gate=False, position_size_pct=0.08, max_positions=16,
        enable_real_inst_score=True,
    ),
    "no_ml_confirm_inst0": BacktestConfig(
        **base_kwargs, label="no_ml_confirm_inst0",
        enable_ml_confirm=False, enable_composite_gate=False,
        enable_real_inst_score=False,
    ),
    "no_ml_confirm_real_inst": BacktestConfig(
        **base_kwargs, label="no_ml_confirm_real_inst",
        enable_ml_confirm=False, enable_composite_gate=False,
        enable_real_inst_score=True,
    ),
}

# ── 3. Run all configs and save results ─────────────────────────────────────
results = {}
for label, cfg in CONFIGS.items():
    logger.info("Running: %s", label)
    try:
        r = run_strategy_backtest(cfg)
        results[label] = r
        path = save_result(r, OUTPUT / f"exp4_{label}.json")
        m = r.metrics
        logger.info("  Sharpe=%.2f CAGR=%.1f%% MDD=%.1f%% trades=%d",
                    m.get("sharpe", 0), m.get("cagr", 0) * 100,
                    m.get("max_drawdown", 0) * 100, m.get("n_trades", 0))
    except Exception as e:
        logger.error("Config %s failed: %s", label, e)
        results[label] = None

# ── 4. Compute deltas and write findings ─────────────────────────────────────
pairs = [
    ("full_strategy",  "full_strategy_inst0",   "full_strategy_real_inst"),
    ("exp1_winner",    "exp1_winner_inst0",      "exp1_winner_real_inst"),
    ("exp2_winner",    "exp2_winner_inst0",      "exp2_winner_real_inst"),
    ("no_ml_confirm",  "no_ml_confirm_inst0",    "no_ml_confirm_real_inst"),
]

findings = []
findings.append("# Experiment 4 Findings: Real inst_score vs inst_score=0\n")
findings.append(f"**Date:** 2026-05-13  ")
findings.append(f"**inst_score coverage:** {cov.get('coverage_pct', 0):.1f}% of (ticker×day) cells are non-zero  ")
findings.append(f"**Non-zero cells:** {cov.get('nonzero_cells', 0):,} / {cov.get('total_cells', 0):,}\n")
findings.append("---\n")
findings.append("## Comparison Table\n")
findings.append("| Config | Sharpe (inst=0) | Sharpe (real inst) | Δ Sharpe | CAGR (inst=0) | CAGR (real) | Δ CAGR | Trades (inst=0) | Trades (real) |")
findings.append("|--------|----------------|-------------------|----------|--------------|------------|--------|----------------|--------------|")

delta_rows = []
for config_name, key0, key_real in pairs:
    r0 = results.get(key0)
    r_real = results.get(key_real)
    if r0 and r_real:
        s0 = r0.metrics.get("sharpe", 0)
        s_r = r_real.metrics.get("sharpe", 0)
        c0 = r0.metrics.get("cagr", 0)
        c_r = r_real.metrics.get("cagr", 0)
        t0 = r0.metrics.get("n_trades", 0)
        t_r = r_real.metrics.get("n_trades", 0)
        ds = s_r - s0
        dc = c_r - c0
        findings.append(
            f"| {config_name} | {s0:.2f} | {s_r:.2f} | {ds:+.2f} | "
            f"{c0*100:.1f}% | {c_r*100:.1f}% | {dc*100:+.1f}pp | {t0} | {t_r} |"
        )
        delta_rows.append((config_name, s0, s_r, ds, c0, c_r, dc, t0, t_r))
    else:
        findings.append(f"| {config_name} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")

findings.append("\n---\n")
findings.append("## Baseline Regression Check\n")
full0 = results.get("full_strategy_inst0")
if full0:
    sh = full0.metrics.get("sharpe", 0)
    findings.append(f"- `enable_real_inst_score=False` Sharpe = **{sh:.2f}** (expected 0.71 ±0.01)")
    ok = abs(sh - 0.71) <= 0.01
    findings.append(f"- Regression: **{'PASS' if ok else 'FAIL — exceeds ±0.01 tolerance'}**\n")

findings.append("---\n")
findings.append("## no_ml_confirm Analysis\n")
nm0 = results.get("no_ml_confirm_inst0")
nm_r = results.get("no_ml_confirm_real_inst")
if nm0 and nm_r:
    t0 = nm0.metrics.get("n_trades", 0)
    t_r = nm_r.metrics.get("n_trades", 0)
    findings.append(f"- `enable_ml_confirm=False, inst_score=0`: **{t0} trades** (expected 0 — historically degenerate)")
    findings.append(f"- `enable_ml_confirm=False, real_inst_score`: **{t_r} trades**")
    if t_r > 0:
        s_r = nm_r.metrics.get("sharpe", 0)
        c_r = nm_r.metrics.get("cagr", 0)
        findings.append(f"- With real inst_score: Sharpe={s_r:.2f}, CAGR={c_r*100:.1f}%")
        findings.append("- **Conclusion: inst_score DOES generate trades when ML is disabled.** 13F data alone can gate BUYs.")
    else:
        findings.append("- **Conclusion: Even with real inst_score, no trades fire when ML is disabled.**")
        findings.append("  Coverage gap: either no tickers in universe crossed inst_score>0.10 threshold, or 13F data")
        findings.append("  coverage was insufficient for this 2023-2025 window.")

findings.append("\n---\n")
findings.append("## Coverage Analysis\n")
findings.append(f"- Tickers: {cov.get('tickers', len(UNIVERSE))}  ")
findings.append(f"- Backtest days: {cov.get('days', 0):,}  ")
findings.append(f"- Total (ticker × day) cells: {cov.get('total_cells', 0):,}  ")
findings.append(f"- Non-zero inst_score cells: {cov.get('nonzero_cells', 0):,} ({cov.get('coverage_pct', 0):.1f}%)  ")
findings.append("")
if cov.get("coverage_pct", 0) < 5:
    findings.append("**Coverage is LOW (<5%).** Primary reasons:")
    findings.append("1. SEC EDGAR `_fetch_holdings` makes live HTTP calls; many older filings may have been unavailable or throttled.")
    findings.append("2. `_match_ticker()` only matches ~200 name fragments; many 13F entries are unmatched.")
    findings.append("3. The 45-day lag + 90-day window creates gaps between quarterly filings.")
    findings.append("4. Not all 12 institutions file for the same tickers in this universe.")
elif cov.get("coverage_pct", 0) < 20:
    findings.append("**Coverage is MODERATE (5-20%)**. 13F data is inherently sparse (quarterly, not daily).")
else:
    findings.append("**Coverage is GOOD (>20%)**. Historical 13F data wired in successfully.")

findings.append("\n---\n")
findings.append("## Delta Summary\n")
for row in delta_rows:
    name, s0, s_r, ds, c0, c_r, dc, t0, t_r = row
    direction = "improves" if ds > 0.02 else "slightly improves" if ds > 0 else "hurts" if ds < -0.02 else "negligible effect on"
    findings.append(f"- **{name}**: real inst_score {direction} Sharpe ({s0:.2f} → {s_r:.2f}, Δ{ds:+.2f}), {dc*100:+.1f}pp CAGR")

findings.append("\n---\n")
findings.append("## Recommended Experiment 5\n")
# Choose recommendation based on results
best_delta = max(delta_rows, key=lambda r: r[3]) if delta_rows else None
if best_delta and best_delta[3] > 0.05:
    findings.append(f"**Exp 5: inst_score threshold sweep** — since real inst_score adds meaningful edge (best Δ Sharpe={best_delta[3]:+.2f} on {best_delta[0]}),")
    findings.append("explore the `inst_supports_buy` threshold (currently 0.10). Test thresholds: 0.05, 0.08, 0.10, 0.15, 0.20.")
    findings.append("Also: run no_ml_confirm×real_inst with threshold sweep — if inst_score gates BUYs without ML, find its optimal threshold.")
elif nm_r and nm_r.metrics.get("n_trades", 0) > 0:
    findings.append("**Exp 5: ML×inst_score interaction** — now that both gates have real data, test all 4 combinations:")
    findings.append("(ML on/off) × (inst gate on/off) with real inst_score. Measure marginal contribution of each gate independently.")
else:
    findings.append("**Exp 5: 13F coverage expansion** — current coverage is insufficient to unlock inst_score as a standalone gate.")
    findings.append("Options:")
    findings.append("1. Expose `institutional_backtest.py::_fetch_holdings` cache so all filings are pre-fetched and stored in a durable DB (SQLite).")
    findings.append("2. Add more ticker mappings to `_NAME_TO_TICKER` in sec_monitor.py.")
    findings.append("3. Switch to a paid point-in-time institutional data source (e.g., Quandl, Refinitiv) for complete historical coverage.")
    findings.append("4. As a proxy: synthetic inst_score from momentum of institutions' known mega-holdings (AAPL, MSFT, NVDA) for 2023-2025.")

findings_text = "\n".join(findings)
out_path = OUTPUT / "exp4_findings.md"
out_path.write_text(findings_text, encoding="utf-8")
logger.info("Findings written to %s", out_path)

print("\n" + "=" * 70)
print("EXP 4 SUMMARY")
print("=" * 70)
print(f"inst_score coverage: {cov.get('coverage_pct', 0):.1f}%")
for row in delta_rows:
    name, s0, s_r, ds, c0, c_r, dc, t0, t_r = row
    print(f"  {name:<20}: Sharpe {s0:.2f} → {s_r:.2f} ({ds:+.2f}) | trades {t0} → {t_r}")
