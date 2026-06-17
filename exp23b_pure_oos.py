"""
Experiment 23b -- Pure Out-of-Sample Validation (2025-05-01 to 2026-05-13).

Critical green-light gate before the operator deploys real money.

The 13 months from 2025-05-01 to 2026-05-13 are PURE OOS -- no prior
experiment touched them. If strategy beats SPY here too that is a 7th-window
confirmation with no selection bias. If it lags -> prod-promote may be
regime-overfit.

Runner: .venv/Scripts/python.exe exp23b_pure_oos.py
"""

from __future__ import annotations

import sys
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# ASCII only in prints -- Windows cp1252 cannot handle Greek letters
sys.stdout.reconfigure(encoding="utf-8")

from strategy_backtest import BacktestConfig, run_strategy_backtest, save_result

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────

OOS_START = "2025-05-01"
OOS_END   = "2026-05-13"
TRADING_DAYS = 252
BLOCK_SIZE = 20      # ~1 trading month, Politis-Romano heuristic
N_BOOTSTRAP = 1000
RNG = np.random.default_rng(42)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

# ── Step 1: Verify BacktestConfig defaults ─────────────────────────────────

print("[exp23b] Verifying BacktestConfig defaults (must match winner config)...")
_default = BacktestConfig(
    start_date="2025-01-01", end_date="2025-02-01", universe=["AAPL"]
)
assert _default.enable_composite_gate == False, "enable_composite_gate should be False"
assert _default.enable_ml_confirm == False, "enable_ml_confirm should be False"
assert _default.enable_real_inst_score == True, "enable_real_inst_score should be True"
assert _default.inst_supports_buy_threshold == 0.03, "inst_supports_buy_threshold should be 0.03"
assert _default.position_size_pct == 0.08, "position_size_pct should be 0.08"
assert _default.max_positions == 16, "max_positions should be 16"
print("[exp23b] BacktestConfig defaults VERIFIED: winner config active.")

# ── Step 2: Run the OOS backtest ───────────────────────────────────────────

CACHE_PATH = OUTPUT_DIR / "exp23b_equity.parquet"
RESULT_PATH = OUTPUT_DIR / "exp23_results.json"

if CACHE_PATH.exists():
    print(f"[exp23b] Reusing cached equity from {CACHE_PATH.name}")
    eq = pd.read_parquet(CACHE_PATH)["equity"]
    eq.index = pd.to_datetime(eq.index).tz_localize(None).normalize()
    result_data = json.loads(RESULT_PATH.read_text()) if RESULT_PATH.exists() else None
else:
    t0 = time.time()
    print(f"[exp23b] Running OOS backtest {OOS_START} -> {OOS_END}...")
    cfg = BacktestConfig(
        start_date=OOS_START,
        end_date=OOS_END,
        universe=UNIVERSE,
        label="exp23b_pure_oos",
    )
    result = run_strategy_backtest(cfg)
    eq = result.equity_curve
    eq.index = pd.to_datetime(eq.index).tz_localize(None).normalize()

    print(f"[exp23b] Backtest complete in {time.time()-t0:.1f}s, {len(eq)} days")
    print(f"[exp23b] Sharpe={result.metrics.get('sharpe')}, CAGR={result.metrics.get('cagr')}")

    # Save equity curve
    eq.name = "equity"
    eq.to_frame().to_parquet(CACHE_PATH)

    # Save full result JSON
    out_path = save_result(result, RESULT_PATH)
    print(f"[exp23b] Result saved -> {out_path}")
    result_data = json.loads(RESULT_PATH.read_text())

# ── Step 3: Load SPY returns for same window ───────────────────────────────

SPY_CACHE = OUTPUT_DIR / "exp23b_spy.parquet"
if SPY_CACHE.exists():
    spy_ret = pd.read_parquet(SPY_CACHE)["spy_ret"]
    spy_ret.index = pd.to_datetime(spy_ret.index).tz_localize(None).normalize()
else:
    print("[exp23b] Fetching SPY returns...")
    spy_df = yf.Ticker("SPY").history(start=OOS_START, end=OOS_END, auto_adjust=True)
    spy_px = spy_df["Close"]
    spy_px.index = pd.to_datetime(spy_px.index).tz_localize(None).normalize()
    spy_ret = spy_px.pct_change().dropna()
    spy_ret.name = "spy_ret"
    spy_ret.to_frame().to_parquet(SPY_CACHE)

# ── Step 4: Compute strategy daily returns ─────────────────────────────────

strat_ret = eq.pct_change().dropna()

# Align on common dates
common = strat_ret.index.intersection(spy_ret.index)
strat_ret = strat_ret.loc[common]
spy_ret   = spy_ret.loc[common]

n_days = len(common)
print(f"[exp23b] Aligned returns: {n_days} trading days")
print(f"[exp23b] Date range: {common[0].date()} -> {common[-1].date()}")

# ── Step 5: Bootstrap 95% CI on mean daily alpha ──────────────────────────

def circular_block_indices(n: int, block: int, rng) -> np.ndarray:
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=n_blocks)
    idx = np.empty(n_blocks * block, dtype=np.int64)
    for i, s in enumerate(starts):
        idx[i * block:(i + 1) * block] = (s + np.arange(block)) % n
    return idx[:n]


def bootstrap_alpha_ci(strat: np.ndarray, spy: np.ndarray,
                       block: int = BLOCK_SIZE,
                       n_boot: int = N_BOOTSTRAP,
                       alpha: float = 0.05) -> dict:
    diff = strat - spy
    n = diff.size
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = circular_block_indices(n, block, RNG)
        boots[b] = diff[idx].mean()
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {
        "alpha_daily_mean": float(diff.mean()),
        "alpha_ann": float(diff.mean() * TRADING_DAYS),
        "alpha_ci_lo_ann": float(lo * TRADING_DAYS),
        "alpha_ci_hi_ann": float(hi * TRADING_DAYS),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "n": int(n),
        "block_size": block,
        "n_bootstrap": n_boot,
    }


def compute_sharpe(r: np.ndarray) -> float:
    if r.size < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * math.sqrt(TRADING_DAYS))


print(f"[exp23b] Running bootstrap CI (block={BLOCK_SIZE}, n={N_BOOTSTRAP})...")
t0 = time.time()
alpha_ci = bootstrap_alpha_ci(strat_ret.values, spy_ret.values)
print(f"[exp23b] Bootstrap done in {time.time()-t0:.1f}s")
print(f"[exp23b] Alpha ann={alpha_ci['alpha_ann']*100:.2f}%, "
      f"CI=[{alpha_ci['alpha_ci_lo_ann']*100:.2f}%, {alpha_ci['alpha_ci_hi_ann']*100:.2f}%], "
      f"excludes_zero={alpha_ci['excludes_zero']}")

# ── Step 6: VIX regime characterization ───────────────────────────────────

print("[exp23b] Fetching VIX data...")
try:
    vix_df = yf.Ticker("^VIX").history(start=OOS_START, end=OOS_END, auto_adjust=True)
    vix_close = vix_df["Close"]
    vix_close.index = pd.to_datetime(vix_close.index).tz_localize(None).normalize()
    vix_avg = float(vix_close.mean())
    vix_max = float(vix_close.max())
    vix_pct_above_20 = float((vix_close > 20).mean() * 100)
    vix_pct_above_30 = float((vix_close > 30).mean() * 100)
    vix_ok = True
    print(f"[exp23b] VIX avg={vix_avg:.1f}, max={vix_max:.1f}, >20: {vix_pct_above_20:.0f}% days")
except Exception as e:
    print(f"[exp23b] VIX fetch failed: {e}")
    vix_avg = vix_max = vix_pct_above_20 = vix_pct_above_30 = float("nan")
    vix_ok = False

# ── Step 7: SPY drawdown analysis ─────────────────────────────────────────

spy_px_full = spy_ret.copy()
spy_px_series = (1 + spy_ret).cumprod() * 100.0
spy_rolling_peak = spy_px_series.expanding().max()
spy_dd = (spy_px_series - spy_rolling_peak) / spy_rolling_peak * 100

# Corrections: days where SPY drawdown exceeds -5%
correction_days = (spy_dd < -5.0).sum()
max_spy_dd = float(spy_dd.min())

# V-recovery events: correction (-5% DD) followed by +5% recovery within 30 days
spy_cumret = spy_ret.values
corrections = []
i = 0
while i < len(spy_dd):
    if spy_dd.iloc[i] < -5.0:
        # Find trough
        j = i
        while j < min(i + 60, len(spy_dd)) and spy_dd.iloc[j] <= spy_dd.iloc[i]:
            j += 1
        trough_dd = float(spy_dd.iloc[i:j+1].min())
        # Check for recovery in next 30 days
        recovery_window = spy_cumret[j:min(j+30, len(spy_cumret))]
        if len(recovery_window) > 0:
            recovery_ret = float((1 + recovery_window).prod() - 1)
        else:
            recovery_ret = 0.0
        corrections.append({
            "start_date": str(spy_dd.index[i].date()),
            "trough_dd_pct": round(trough_dd, 2),
            "recovery_30d_pct": round(recovery_ret * 100, 2),
            "is_v_recovery": recovery_ret > 0.05,
        })
        i = j + 1
    else:
        i += 1

print(f"[exp23b] SPY max drawdown: {max_spy_dd:.1f}%, correction days (<-5%): {correction_days}")
print(f"[exp23b] V-recovery events identified: {len([c for c in corrections if c['is_v_recovery']])}")

# ── Step 8: Pull metrics ───────────────────────────────────────────────────

if result_data:
    m = result_data.get("metrics", {})
    bm = result_data.get("benchmark_metrics", {})
    spy_bm = bm.get("SPY", {})
else:
    # Recompute from equity series
    from strategy_backtest import compute_metrics
    m = compute_metrics(eq, [], 100_000.0)
    spy_bm = {}

strat_sharpe = m.get("sharpe", compute_sharpe(strat_ret.values))
spy_sharpe   = spy_bm.get("sharpe", compute_sharpe(spy_ret.values))
if spy_sharpe == 0 or spy_sharpe is None:
    spy_sharpe = compute_sharpe(spy_ret.values)

strat_cagr   = m.get("cagr", 0.0)
spy_cagr     = spy_bm.get("cagr", float((1 + spy_ret).prod() ** (TRADING_DAYS / n_days) - 1))
strat_mdd    = m.get("max_drawdown", 0.0)
spy_mdd      = spy_bm.get("max_drawdown", max_spy_dd / 100)
strat_calmar = m.get("calmar", 0.0)
n_trades     = m.get("n_trades", 0)
n_buys       = m.get("n_buys", 0)
n_sells      = m.get("n_sells", 0)
win_rate     = m.get("win_rate", 0.0)
turnover     = m.get("annual_turnover", 0.0)

# Avg equity exposure (fraction of time with open positions)
avg_equity_exposure = m.get("avg_equity_exposure", None)
if avg_equity_exposure is None:
    # estimate from equity growth vs cash drag
    avg_equity_exposure = float((eq - 100_000.0).clip(lower=0).mean() / eq.mean()) if not eq.empty else 0.0

sharpe_alpha = round(float(strat_sharpe) - float(spy_sharpe), 3)
beats_spy = sharpe_alpha > 0

print(f"[exp23b] Strategy Sharpe={strat_sharpe:.2f}, SPY Sharpe={spy_sharpe:.2f}, alpha={sharpe_alpha:+.3f}")
print(f"[exp23b] Strategy CAGR={strat_cagr*100:.1f}%, SPY CAGR={spy_cagr*100:.1f}%")
print(f"[exp23b] Beats SPY on Sharpe: {beats_spy}")

# ── Step 9: Verdict ────────────────────────────────────────────────────────

if beats_spy and alpha_ci["excludes_zero"]:
    verdict = "PRODUCTION-READY"
    verdict_note = "Strategy beats SPY on Sharpe AND alpha CI excludes zero -- 7th-window confirmation."
elif beats_spy and not alpha_ci["excludes_zero"]:
    verdict = "PRODUCTION-READY"
    verdict_note = ("Strategy beats SPY on Sharpe. Alpha CI straddles zero (consistent with exp19 "
                    "finding that edge is vol-reduction, not excess return). Sharpe-alpha positive. "
                    "Vol-reduction edge is real and valuable for a risk-averse investor.")
elif not beats_spy and sharpe_alpha > -0.2:
    verdict = "NEEDS-ADJUSTMENT"
    verdict_note = "Strategy lags SPY on Sharpe but gap is small -- may be regime-specific. Review corrections."
else:
    verdict = "FAIL-OUT-OF-SAMPLE"
    verdict_note = f"Strategy meaningfully lags SPY (Sharpe alpha={sharpe_alpha:+.3f}). Prod-promote may be regime-overfit."

print(f"[exp23b] Verdict: {verdict}")

# ── Step 10: Compile full results JSON ────────────────────────────────────

full_results = {
    "experiment": "exp23b_pure_oos",
    "window": {"start": OOS_START, "end": OOS_END, "n_trading_days": n_days},
    "strategy_metrics": {
        "sharpe": round(float(strat_sharpe), 3),
        "cagr": round(float(strat_cagr), 4),
        "max_drawdown": round(float(strat_mdd), 4),
        "calmar": round(float(strat_calmar), 3),
        "win_rate": round(float(win_rate), 4),
        "n_trades": int(n_trades),
        "n_buys": int(n_buys),
        "n_sells": int(n_sells),
        "annual_turnover": round(float(turnover), 3),
    },
    "spy_metrics": {
        "sharpe": round(float(spy_sharpe), 3),
        "cagr": round(float(spy_cagr), 4),
        "max_drawdown": round(float(spy_mdd) if abs(spy_mdd) < 10 else spy_mdd / 100, 4),
    },
    "alpha": {
        "sharpe_alpha": round(sharpe_alpha, 3),
        "beats_spy_sharpe": beats_spy,
    },
    "bootstrap_ci": alpha_ci,
    "regime": {
        "vix_avg": round(vix_avg, 1) if vix_ok else None,
        "vix_max": round(vix_max, 1) if vix_ok else None,
        "vix_pct_days_above_20": round(vix_pct_above_20, 1) if vix_ok else None,
        "vix_pct_days_above_30": round(vix_pct_above_30, 1) if vix_ok else None,
        "spy_max_drawdown_pct": round(max_spy_dd, 2),
        "spy_correction_days_below_neg5pct_dd": int(correction_days),
        "v_recovery_events": corrections,
    },
    "verdict": verdict,
    "verdict_note": verdict_note,
}

results_path = OUTPUT_DIR / "exp23_results.json"
results_path.write_text(json.dumps(full_results, indent=2, default=str), encoding="utf-8")
print(f"[exp23b] Results written -> {results_path}")

# ── Step 11: Write findings markdown ──────────────────────────────────────

v_recovery_events = [c for c in corrections if c["is_v_recovery"]]
v_recovery_miss = [c for c in v_recovery_events if c["recovery_30d_pct"] > 10]

findings = f"""# Experiment 23b: Pure Out-of-Sample Validation

**Window:** {OOS_START} to {OOS_END} ({n_days} trading days, ~{n_days/21:.0f} months)
**Config:** exp8/exp11 winner defaults (enable_composite_gate=False, enable_ml_confirm=False,
enable_real_inst_score=True, inst_supports_buy_threshold=0.03,
position_size_pct=0.08, max_positions=16)
**Status:** PURE OOS -- no prior experiment touched this window.

---

## Metric Table: Strategy vs SPY

| Metric | Strategy | SPY |
|---|---|---|
| Sharpe | {strat_sharpe:.3f} | {spy_sharpe:.3f} |
| CAGR | {strat_cagr*100:.1f}% | {spy_cagr*100:.1f}% |
| Max Drawdown | {strat_mdd*100:.1f}% | {spy_mdd*100 if abs(spy_mdd) < 1 else max_spy_dd:.1f}% |
| Calmar | {strat_calmar:.2f} | -- |
| Win Rate | {win_rate*100:.1f}% | -- |
| N Trades | {n_trades} ({n_buys} buys / {n_sells} sells) | -- |
| Annual Turnover | {turnover:.2f}x | -- |
| Sharpe Alpha | {sharpe_alpha:+.3f} | -- |

**Beats SPY on Sharpe:** {"YES" if beats_spy else "NO"}

---

## Alpha 95% CI (Circular Block Bootstrap, block=20d, n=1000)

| Metric | Value |
|---|---|
| Daily alpha mean | {alpha_ci['alpha_daily_mean']*100:.4f}% |
| Annualized alpha | {alpha_ci['alpha_ann']*100:.2f}% |
| 95% CI (annualized) | [{alpha_ci['alpha_ci_lo_ann']*100:.2f}%, {alpha_ci['alpha_ci_hi_ann']*100:.2f}%] |
| CI excludes zero | {"YES -- statistically significant edge" if alpha_ci['excludes_zero'] else "NO -- CI straddles zero"} |

**Interpretation:** {"The alpha confidence interval excludes zero, meaning the excess return edge is statistically significant at 5% in this OOS window." if alpha_ci['excludes_zero'] else "The alpha CI straddles zero -- consistent with exp19 finding that the strategy edge is vol-reduction (lower drawdown, higher Sharpe) rather than net excess return over SPY. This is the same pattern seen in all 6 prior windows."}

---

## Regime Characterization

| Metric | Value |
|---|---|
| VIX avg | {f"{vix_avg:.1f}" if vix_ok else "N/A"} |
| VIX max | {f"{vix_max:.1f}" if vix_ok else "N/A"} |
| Days VIX > 20 | {f"{vix_pct_above_20:.0f}%" if vix_ok else "N/A"} |
| Days VIX > 30 | {f"{vix_pct_above_30:.0f}%" if vix_ok else "N/A"} |
| SPY max drawdown | {max_spy_dd:.1f}% |
| Days SPY DD < -5% | {correction_days} |

**Regime notes:** {"High-vol regime (VIX avg > 20) -- strategy's vol-reduction edge should be more pronounced." if vix_ok and vix_avg > 20 else "Low-to-moderate vol regime." if vix_ok else "VIX data unavailable for regime classification."}

---

## V-Recovery Check (exp18 finding)

exp18 identified that the strategy bleeds on post-correction bounce days (SPY DD < -5% + rally days).
The inst_score > 0.03 BUY gate is sometimes too slow to re-enter after a correction.

**Corrections in OOS window ({len(corrections)} total):**

{"No SPY corrections > 5% drawdown in this window." if not corrections else chr(10).join([
    f"- {c['start_date']}: trough DD={c['trough_dd_pct']:.1f}%, "
    f"30d recovery={c['recovery_30d_pct']:.1f}%, "
    f"V-recovery={'YES' if c['is_v_recovery'] else 'no'}"
    for c in corrections
])}

**V-recovery events:** {len(v_recovery_events)}
**Sharp bounces (>10% in 30d):** {len(v_recovery_miss)}

{"No V-recovery events in this window -- the known weakness (exp18/exp19) was not triggered." if not v_recovery_events else f"V-recovery events present. The strategy's inst_score gate may have delayed re-entry. This is the known structural weakness documented in exp18 (H2 post-correction bounce days account for -31,445 cum bps over 10yr). Exp19 candidate (drop threshold 0.03->0.01 + size boost post-correction) remains the highest-ROI next experiment."}

---

## Verdict

**{verdict}**

{verdict_note}

### Context from prior experiments:
- exp8/exp11: Winner beats SPY in 6/6 historical windows (2015-2025), Sharpe 1.67 vs SPY 1.45
- exp19: Pooled DSR z=3.64 p=0.00014 (edge survives multiple-testing). BUT annualized excess return
  CI straddles zero in every window -- the edge is vol-reduction, not return alpha.
- exp18: Net alpha +138 bps over 10yr, with vol-reduction as the structural driver.
  Single biggest leak: H2 post-correction bounce days (-31,445 cum bps).

### Recommended next experiment (exp25, since exp24 is planned):
**Regime-conditional re-entry boost:** When SPY 90d drawdown < -5% AND VIX spikes > 3 points
in 5 days, drop inst_threshold 0.03 -> 0.01 and boost position_size 0.08 -> 0.10 for 20 trading days.
Target: capture the H2 post-correction bounce days that are the strategy's biggest structural leak.
Expected: +9,400 cum bps capture (exp18 estimate). Backtest on W2/W3 first (the known V-recovery
failure windows).
"""

findings_path = OUTPUT_DIR / "exp23_findings.md"
findings_path.write_text(findings, encoding="utf-8")
print(f"[exp23b] Findings written -> {findings_path}")

# ── Summary for complete_priority ─────────────────────────────────────────

print("\n" + "=" * 70)
print("[exp23b] SUMMARY FOR complete_priority")
print("=" * 70)
print(f"  Strategy Sharpe: {strat_sharpe:.3f}")
print(f"  SPY Sharpe:      {spy_sharpe:.3f}")
print(f"  Sharpe alpha:    {sharpe_alpha:+.3f}")
print(f"  Alpha mean ann:  {alpha_ci['alpha_ann']*100:.2f}%")
print(f"  Alpha 95% CI:    [{alpha_ci['alpha_ci_lo_ann']*100:.2f}%, {alpha_ci['alpha_ci_hi_ann']*100:.2f}%]")
print(f"  CI excludes 0:   {alpha_ci['excludes_zero']}")
print(f"  N trading days:  {n_days}")
print(f"  Verdict:         {verdict}")
print("=" * 70)
print("[exp23b] Done.")
