"""validate_v11_6c4618b1.py — Independent validation of v11 top TQQQ survivor.

Target: hash 6c4618b1 (TQQQ sleeve=0.60, vix_max=20.0, decay=3bps/day)
Claimed: 30yr CAGR 39.56% / Sharpe 2.10 / MaxDD -17.18% / W6 CAGR 97.29%
"""
from __future__ import annotations

import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from strategy_backtest import BacktestConfig, run_strategy_backtest

ROOT = Path(__file__).parent

# ── Baseline params (V5 backbone + V6 leveraged ETF layer) ───────────────────
BACKBONE = {
    "cash_buffer_band_low":  -0.5,
    "cash_buffer_band_mid":  0.0,
    "cash_buffer_band_high": 0.5,
    "inst_threshold":        0.04,
    "position_size_pct":     0.08,
    "trend_override_spy_ma_pct":   0.05,
    "trend_override_vix_max":      16.0,
    "trend_override_relaxed_inst": 0.005,
    "per_ticker_momentum_ma_window":    100,
    "per_ticker_momentum_pct":          0.08,
    "per_ticker_momentum_relaxed_inst": 0.005,
}

UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]


def make_config(start: str, end: str, sleeve: float, ticker: str,
                vix_max: float, decay_bps: float) -> BacktestConfig:
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        initial_capital=100_000.0,
        rebalance_frequency="weekly",
        cash_buffer_enabled=True,
        vix_threshold=18.0,
        cash_buffer_mode="graduated",
        cash_buffer_band_low=float(BACKBONE["cash_buffer_band_low"]),
        cash_buffer_band_mid=float(BACKBONE["cash_buffer_band_mid"]),
        cash_buffer_band_high=float(BACKBONE["cash_buffer_band_high"]),
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=float(BACKBONE["inst_threshold"]),
        enable_recovery_mode=True,
        position_size_pct=float(BACKBONE["position_size_pct"]),
        position_sizing_mode="flat",
        sizing_kelly_multiplier=0.2,
        cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0,
        transaction_cost_bps=5.0,
        commission_per_trade=0.0,
        trend_override_enabled=True,
        trend_override_spy_ma_pct=float(BACKBONE["trend_override_spy_ma_pct"]),
        trend_override_vix_max=float(BACKBONE["trend_override_vix_max"]),
        trend_override_relaxed_inst=float(BACKBONE["trend_override_relaxed_inst"]),
        per_ticker_momentum_override_enabled=True,
        per_ticker_momentum_ma_window=int(BACKBONE["per_ticker_momentum_ma_window"]),
        per_ticker_momentum_pct=float(BACKBONE["per_ticker_momentum_pct"]),
        per_ticker_momentum_relaxed_inst=float(BACKBONE["per_ticker_momentum_relaxed_inst"]),
        leveraged_etf_enabled=True,
        leveraged_etf_vix_max=vix_max,
        leveraged_etf_sleeve_pct=sleeve,
        leveraged_etf_ticker=ticker,
        leveraged_etf_decay_bps_per_day=decay_bps,
    )


def run_window(label: str, start: str, end: str, sleeve: float, ticker: str,
               vix_max: float, decay_bps: float) -> dict:
    print(f"  Running {label} ({start} to {end}, {ticker} sleeve={sleeve}, vix<{vix_max}, decay={decay_bps}bps)...",
          flush=True)
    cfg = make_config(start, end, sleeve, ticker, vix_max, decay_bps)
    try:
        result = run_strategy_backtest(cfg)
        nav = result.equity_curve
        # CAGR
        n_years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
        total_return = nav.iloc[-1] / nav.iloc[0] - 1.0
        cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0
        # MaxDD
        roll_max = nav.cummax()
        dd = (nav - roll_max) / roll_max
        maxdd = dd.min()
        # Sharpe (daily returns, annualized)
        daily_ret = nav.pct_change().dropna()
        sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252) if daily_ret.std() > 0 else 0
        final_val = nav.iloc[-1]
        return {
            "label": label, "start": start, "end": end,
            "cagr": float(cagr), "sharpe": float(sharpe),
            "maxdd": float(maxdd), "final_val": float(final_val),
            "total_return": float(total_return),
        }
    except Exception as e:
        print(f"    ERROR: {e}", flush=True)
        return {"label": label, "start": start, "end": end, "error": str(e)}


def main():
    results = {}
    print("\n" + "="*70, flush=True)
    print("V11 VALIDATION: hash 6c4618b1 (TQQQ sleeve=0.60, vix_max=20, decay=3bps)", flush=True)
    print("="*70, flush=True)

    # ── CHECK 1: Full 30yr reproduction ──────────────────────────────────────
    print("\n[CHECK 1] Full 30yr reproduction (1995-2025)", flush=True)
    r = run_window("30yr_repro", "1995-01-01", "2025-12-31", 0.60, "TQQQ", 20.0, 3.0)
    results["30yr_repro"] = r
    print(f"    CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}  Final=${r.get('final_val', 0):,.0f}", flush=True)

    # ── CHECK 2: Post-TQQQ-inception only (2010-02-09 to 2025-12-31) ─────────
    print("\n[CHECK 2] Post-TQQQ-inception window (2010-02-10 to 2025-12-31)", flush=True)
    r = run_window("post2010", "2010-02-10", "2025-12-31", 0.60, "TQQQ", 20.0, 3.0)
    results["post2010"] = r
    print(f"    CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}  Final=${r.get('final_val', 0):,.0f}", flush=True)

    # ── CHECK 3: Pre-2010 era alone (1995-2010-02-08) ─────────────────────────
    print("\n[CHECK 3] Pre-TQQQ era (1995-2010, unleveraged fallback)", flush=True)
    r = run_window("pre2010", "1995-01-01", "2010-02-05", 0.60, "TQQQ", 20.0, 3.0)
    results["pre2010"] = r
    print(f"    CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}  Final=${r.get('final_val', 0):,.0f}", flush=True)

    # ── CHECK 4: V6 baseline (SSO 0.5, vix16) from 2013-01-01 to 2026-06-08 ──
    print("\n[CHECK 4] V6 baseline (7657c2ac: SSO 0.5, vix16, 3bps) 2013-2026", flush=True)
    r = run_window("v6_baseline_2013", "2013-01-01", "2026-06-08", 0.50, "SSO", 16.0, 3.0)
    results["v6_baseline_2013"] = r
    print(f"    CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}", flush=True)

    # ── CHECK 5: 6c4618b1 from same 2013-2026 window ─────────────────────────
    print("\n[CHECK 5] 6c4618b1 (TQQQ 0.6, vix20, 3bps) 2013-2026", flush=True)
    r = run_window("6c4618b1_2013", "2013-01-01", "2026-06-08", 0.60, "TQQQ", 20.0, 3.0)
    results["6c4618b1_2013"] = r
    print(f"    CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}", flush=True)

    # ── CHECK 6: Decay stress tests ───────────────────────────────────────────
    print("\n[CHECK 6] Decay stress tests (30yr, TQQQ 0.6, vix20)", flush=True)
    for bps in [5.0, 10.0, 20.0]:
        r = run_window(f"decay_{int(bps)}bps", "1995-01-01", "2025-12-31", 0.60, "TQQQ", 20.0, bps)
        results[f"decay_{int(bps)}bps"] = r
        print(f"    {int(bps)}bps: CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}", flush=True)

    # ── CHECK 7: W6 window reproduction ───────────────────────────────────────
    print("\n[CHECK 7] W6 window (2022-04-01 to 2025-04-01) reproduction", flush=True)
    r = run_window("W6_repro", "2022-04-01", "2025-04-01", 0.60, "TQQQ", 20.0, 3.0)
    results["W6_repro"] = r
    print(f"    CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}", flush=True)

    # ── CHECK 8: 2022 MaxDD trace ─────────────────────────────────────────────
    print("\n[CHECK 8] 2022 MaxDD trace (with VIX exposure analysis)", flush=True)
    r_2022 = run_window("2022_trace", "2022-01-01", "2022-12-31", 0.60, "TQQQ", 20.0, 3.0)
    results["2022_trace"] = r_2022
    print(f"    2022 annual return: {r_2022.get('total_return', 'ERR'):.1%}  MaxDD={r_2022.get('maxdd', 'ERR'):.1%}", flush=True)

    # ── CHECK 9: d33c0240 comparison (UPRO 0.6, vix16, 3bps) ─────────────────
    print("\n[CHECK 9] Compare d33c0240 (UPRO 0.6, vix16, 3bps) 30yr", flush=True)
    r = run_window("d33c0240_30yr", "1995-01-01", "2025-12-31", 0.60, "UPRO", 16.0, 3.0)
    results["d33c0240_30yr"] = r
    print(f"    CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}", flush=True)

    # ── CHECK 10: Frontier rank-1 comparison (SSO 0.5, vix14, 5bps) ──────────
    print("\n[CHECK 10] Frontier rank-1 (f6de782f: SSO 0.5, vix14, 5bps) 30yr", flush=True)
    r = run_window("f6de782f_30yr", "1995-01-01", "2025-12-31", 0.50, "SSO", 14.0, 5.0)
    results["f6de782f_30yr"] = r
    print(f"    CAGR={r.get('cagr', 'ERR'):.1%}  Sharpe={r.get('sharpe', 'ERR'):.2f}  MaxDD={r.get('maxdd', 'ERR'):.1%}", flush=True)

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = ROOT / "output" / "v11_validation_raw_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nRaw results saved to {out_path}", flush=True)
    return results


if __name__ == "__main__":
    main()
