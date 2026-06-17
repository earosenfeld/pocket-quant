"""Validation script for v13 winner 81fb7517 (max_rise=0.5/day VIX velocity gate).

Runs all 6 validation checks from the task brief.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))
from strategy_backtest import BacktestConfig, run_strategy_backtest  # noqa: E402
import yfinance as yf
import pandas as pd

ROOT = Path(__file__).parent
OUT  = ROOT / "output"

UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

COMMON = dict(
    universe=UNIVERSE,
    initial_capital=100_000.0,
    rebalance_frequency="weekly",
    cash_buffer_enabled=True,
    vix_threshold=18.0,
    cash_buffer_mode="graduated",
    cash_buffer_band_low=-0.5,
    cash_buffer_band_mid=0.0,
    cash_buffer_band_high=0.5,
    enable_composite_gate=False,
    enable_ml_confirm=False,
    enable_real_inst_score=True,
    inst_supports_buy_threshold=0.04,
    enable_recovery_mode=True,
    position_size_pct=0.08,
    position_sizing_mode="flat",
    sizing_kelly_multiplier=0.2,
    cost_regime_mode="regime_conditioned",
    slippage_bps_per_side=3.0,
    transaction_cost_bps=5.0,
    commission_per_trade=0.0,
    trend_override_enabled=True,
    trend_override_spy_ma_pct=0.05,
    trend_override_vix_max=16.0,
    trend_override_relaxed_inst=0.005,
    per_ticker_momentum_override_enabled=True,
    per_ticker_momentum_ma_window=100,
    per_ticker_momentum_pct=0.08,
    per_ticker_momentum_relaxed_inst=0.005,
    leveraged_etf_enabled=True,
    leveraged_etf_ticker="TQQQ",
    leveraged_etf_vix_max=18.0,
    leveraged_etf_sleeve_pct=0.55,
    leveraged_etf_decay_bps_per_day=3.0,
)

WINNER_EXTRA = dict(
    vix_velocity_gate_enabled=True,
    vix_velocity_mode="max_rise",
    vix_velocity_lookback_days=3,
    vix_velocity_max_rise_per_day=0.5,
)

results = {}

# ── Check A: Gate behavior analysis via VIX data ─────────────────────────
print("\n=== CHECK A: VIX velocity gate behavior ===")
vix_raw = yf.download("^VIX", start="1995-01-01", end="2025-12-31", auto_adjust=True, progress=False)
if isinstance(vix_raw.columns, pd.MultiIndex):
    vix = vix_raw["Close"].squeeze()
else:
    vix = vix_raw["Close"] if "Close" in vix_raw else vix_raw.iloc[:, 0]
vix = vix.dropna()

# V7 gate: VIX < 18 (leveraged ETF fires)
v7_below18 = (vix < 18.0).sum()
total_days = len(vix)

# V13 max_rise gate: (VIX[t] - VIX[t-3]) / 3 < 0.5 AND VIX < 18
vix_change_per_day = (vix - vix.shift(3)) / 3
velocity_ok = vix_change_per_day < 0.5
both_ok = (vix < 18.0) & velocity_ok

v13_fire_days = both_ok.sum()
v7_fire_days_adj = (vix < 18.0).sum()

pct_of_v7 = 100.0 * v13_fire_days / max(v7_fire_days_adj, 1)
pct_of_total = 100.0 * v13_fire_days / max(total_days, 1)
pct_v7_total = 100.0 * v7_fire_days_adj / max(total_days, 1)

# Additional: how often is velocity_ok alone (regardless of vix_max)
vel_ok_only = velocity_ok.dropna().sum()
vel_total = len(velocity_ok.dropna())
pct_vel_ok = 100.0 * vel_ok_only / max(vel_total, 1)

print(f"Total trading days 1995-2025: {total_days}")
print(f"V7 fires (VIX<18): {v7_fire_days_adj} days ({pct_v7_total:.1f}% of all days)")
print(f"V13 fires (VIX<18 AND avg_rise/3d < 0.5): {v13_fire_days} days ({pct_of_total:.1f}% of all days)")
print(f"V13 as fraction of V7 fire days: {pct_of_v7:.1f}%")
print(f"velocity_ok (avg_rise<0.5 regardless of vix_max): {vel_ok_only}/{vel_total} = {pct_vel_ok:.1f}%")

# Post-2010 gate analysis (TQQQ era only)
vix_post2010 = vix["2010-02-09":]
vix_c_post = (vix_post2010 - vix_post2010.shift(3)) / 3
vel_ok_post = vix_c_post < 0.5
v7_post = (vix_post2010 < 18.0).sum()
v13_post = ((vix_post2010 < 18.0) & vel_ok_post).sum()
pct_post = 100.0 * v13_post / max(v7_post, 1)
print(f"\nPost-2010 (TQQQ era):")
print(f"  V7 fires (VIX<18): {v7_post} days")
print(f"  V13 fires: {v13_post} days ({pct_post:.1f}% of V7)")

results["check_a"] = {
    "total_days": int(total_days),
    "v7_fire_days": int(v7_fire_days_adj),
    "v13_fire_days": int(v13_fire_days),
    "v13_pct_of_v7": round(pct_of_v7, 1),
    "v13_pct_of_total": round(pct_of_total, 1),
    "velocity_ok_pct_all": round(pct_vel_ok, 1),
    "post2010_v7": int(v7_post),
    "post2010_v13": int(v13_post),
    "post2010_pct": round(pct_post, 1),
}

# ── Check B: 30yr reproducibility ─────────────────────────────────────────
print("\n=== CHECK B: 30yr reproducibility ===")
cfg_30yr = BacktestConfig(
    start_date="1995-01-01", end_date="2025-12-31",
    label="validate_v13_30yr",
    **COMMON, **WINNER_EXTRA,
)
r30 = run_strategy_backtest(cfg_30yr)
m30 = r30.metrics
cagr30 = float(m30.get("cagr", 0.0)) * 100
sharpe30 = float(m30.get("sharpe", 0.0))
maxdd30 = float(m30.get("max_drawdown", 0.0)) * 100
final30 = float(m30.get("final_value", 100000.0))
terminal_b = final30 / 1e9

print(f"Claimed: CAGR=44.86%, Sharpe=2.71, MaxDD=-10.93%, $100k->$6.74B")
print(f"Reprod:  CAGR={cagr30:.2f}%, Sharpe={sharpe30:.2f}, MaxDD={maxdd30:.2f}%, $100k->${terminal_b:.2f}B")
delta_cagr = cagr30 - 44.86
print(f"Delta:   CAGR={delta_cagr:+.2f}pp")

results["check_b"] = {
    "claimed_cagr": 44.86,
    "repro_cagr": round(cagr30, 2),
    "claimed_sharpe": 2.71,
    "repro_sharpe": round(sharpe30, 2),
    "claimed_maxdd": -10.93,
    "repro_maxdd": round(maxdd30, 2),
    "terminal_value_B": round(terminal_b, 2),
    "delta_cagr_pp": round(delta_cagr, 2),
}

# ── Check C: Post-2010 split ───────────────────────────────────────────────
print("\n=== CHECK C: Post-2010 split ===")
cfg_post2010 = BacktestConfig(
    start_date="2010-02-09", end_date="2025-12-31",
    label="validate_v13_post2010",
    **COMMON, **WINNER_EXTRA,
)
r_post = run_strategy_backtest(cfg_post2010)
m_post = r_post.metrics
cagr_post = float(m_post.get("cagr", 0.0)) * 100
sharpe_post = float(m_post.get("sharpe", 0.0))
maxdd_post = float(m_post.get("max_drawdown", 0.0)) * 100
print(f"Post-2010: CAGR={cagr_post:.2f}%, Sharpe={sharpe_post:.2f}, MaxDD={maxdd_post:.2f}%")
print(f"30yr CAGR = {cagr30:.2f}% (pre-2010 dead zone deflates)")
results["check_c"] = {
    "post2010_cagr": round(cagr_post, 2),
    "post2010_sharpe": round(sharpe_post, 2),
    "post2010_maxdd": round(maxdd_post, 2),
}

# ── Check D: Cost sensitivity ──────────────────────────────────────────────
print("\n=== CHECK D: Cost sensitivity (decay_bps_per_day sweep) ===")
decay_results = {}
for decay in [3, 6, 10, 15, 25]:
    extra_d = {**WINNER_EXTRA, "leveraged_etf_decay_bps_per_day": float(decay)}
    cfg_d = BacktestConfig(
        start_date="1995-01-01", end_date="2025-12-31",
        label=f"validate_v13_decay{decay}",
        **{k: v for k, v in COMMON.items() if k != "leveraged_etf_decay_bps_per_day"},
        **extra_d,
    )
    r_d = run_strategy_backtest(cfg_d)
    m_d = r_d.metrics
    c = float(m_d.get("cagr", 0.0)) * 100
    s = float(m_d.get("sharpe", 0.0))
    dd = float(m_d.get("max_drawdown", 0.0)) * 100
    print(f"  decay={decay:2d}bps/day  CAGR={c:.1f}%  Sharpe={s:.2f}  MaxDD={dd:.1f}%")
    decay_results[decay] = {"cagr": round(c, 1), "sharpe": round(s, 2), "maxdd": round(dd, 1)}
results["check_d"] = decay_results

# ── Check E: MaxDD trace 2008/2022 ────────────────────────────────────────
print("\n=== CHECK E: MaxDD trace 2008/2022 ===")
# 2008 window
cfg_2008 = BacktestConfig(
    start_date="2007-01-01", end_date="2010-12-31",
    label="validate_v13_2008",
    **COMMON, **WINNER_EXTRA,
)
r_2008 = run_strategy_backtest(cfg_2008)
m_2008 = r_2008.metrics
cagr_2008 = float(m_2008.get("cagr", 0.0)) * 100
sharpe_2008 = float(m_2008.get("sharpe", 0.0))
maxdd_2008 = float(m_2008.get("max_drawdown", 0.0)) * 100
print(f"2007-2010: CAGR={cagr_2008:.2f}%, Sharpe={sharpe_2008:.2f}, MaxDD={maxdd_2008:.2f}%")

# 2022 window
cfg_2022 = BacktestConfig(
    start_date="2022-01-01", end_date="2022-12-31",
    label="validate_v13_2022",
    **COMMON, **WINNER_EXTRA,
)
r_2022 = run_strategy_backtest(cfg_2022)
m_2022 = r_2022.metrics
cagr_2022 = float(m_2022.get("cagr", 0.0)) * 100
maxdd_2022 = float(m_2022.get("max_drawdown", 0.0)) * 100
print(f"2022:      CAGR={cagr_2022:.2f}%, MaxDD={maxdd_2022:.2f}%")

# V7 baseline comparison
cfg_v7_2022 = BacktestConfig(
    start_date="2022-01-01", end_date="2022-12-31",
    label="validate_v7_2022_compare",
    **COMMON,
    vix_velocity_gate_enabled=False,
)
r_v7_2022 = run_strategy_backtest(cfg_v7_2022)
cagr_v7_2022 = float(r_v7_2022.metrics.get("cagr", 0.0)) * 100
maxdd_v7_2022 = float(r_v7_2022.metrics.get("max_drawdown", 0.0)) * 100
print(f"V7 2022 (no velocity gate): CAGR={cagr_v7_2022:.2f}%, MaxDD={maxdd_v7_2022:.2f}%")

results["check_e"] = {
    "2007_2010_cagr": round(cagr_2008, 2),
    "2007_2010_maxdd": round(maxdd_2008, 2),
    "2022_cagr": round(cagr_2022, 2),
    "2022_maxdd": round(maxdd_2022, 2),
    "v7_2022_cagr": round(cagr_v7_2022, 2),
    "v7_2022_maxdd": round(maxdd_v7_2022, 2),
}

# ── Check F: Architecture sanity ─────────────────────────────────────────
print("\n=== CHECK F: Architectural sanity ===")
# How often is velocity_ok True when VIX < 18 (TQQQ era only)
vix_t = vix_post2010
vc = (vix_t - vix_t.shift(3)) / 3
vel_ok_tqqq = vc < 0.5
vix_below18_tqqq = (vix_t < 18.0)
days_where_vix_below18 = vix_below18_tqqq.sum()
days_where_vel_ok_given_below18 = (vix_below18_tqqq & vel_ok_tqqq).sum()
pct_vel_ok_given_below18 = 100.0 * days_where_vel_ok_given_below18 / max(days_where_vix_below18, 1)
print(f"Post-2010 (TQQQ era):")
print(f"  Days where VIX < 18: {days_where_vix_below18}")
print(f"  Of those, velocity_ok (avg_rise/3d < 0.5): {days_where_vel_ok_given_below18} ({pct_vel_ok_given_below18:.1f}%)")
print(f"  => V13 fires on {pct_vel_ok_given_below18:.1f}% of days V7 would lever")
print(f"  => VIX rising <0.5/day over 3d is common: most VIX<18 periods are stable/falling")

# Distribution of VIX 3d change/day in the VIX<18 zone
below18_changes = vc[vix_below18_tqqq].dropna()
pct_under_05 = 100.0 * (below18_changes < 0.5).sum() / max(len(below18_changes), 1)
pct_under_10 = 100.0 * (below18_changes < 1.0).sum() / max(len(below18_changes), 1)
pct_neg = 100.0 * (below18_changes < 0.0).sum() / max(len(below18_changes), 1)
print(f"\nVIX 3-day avg change distribution (when VIX<18, post-2010):")
print(f"  < 0    (falling): {pct_neg:.1f}%")
print(f"  < 0.5  (gate):    {pct_under_05:.1f}%")
print(f"  < 1.0:            {pct_under_10:.1f}%")
print(f"  Median: {below18_changes.median():.3f}")

results["check_f"] = {
    "post2010_vix_below18_days": int(days_where_vix_below18),
    "post2010_vel_ok_given_below18": int(days_where_vel_ok_given_below18),
    "pct_vel_ok_when_below18": round(pct_vel_ok_given_below18, 1),
    "pct_change_under_05": round(pct_under_05, 1),
    "pct_change_under_10": round(pct_under_10, 1),
    "pct_change_negative": round(pct_neg, 1),
    "median_3d_change_per_day": round(float(below18_changes.median()), 3),
}

# ── Save results JSON ────────────────────────────────────────────────────
results["metadata"] = {
    "winner_hash": "81fb7517",
    "winner_config": {
        "vix_velocity_mode": "max_rise",
        "vix_velocity_lookback_days": 3,
        "vix_velocity_max_rise_per_day": 0.5,
        "leveraged_etf_ticker": "TQQQ",
        "leveraged_etf_sleeve_pct": 0.55,
        "leveraged_etf_vix_max": 18.0,
    },
    "claimed_30yr": {"cagr": 44.86, "sharpe": 2.71, "maxdd": -10.93},
    "timestamp": datetime.now().isoformat(),
}

out_file = OUT / "v13_validation_raw.json"
out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"\nRaw results saved to {out_file}")
print("\n=== VALIDATION COMPLETE ===")
