"""Conviction-weighted position sizing experiment.

Tests 4 sizing modes (flat, linear, rank, sqrt) on W2 + W3 + W6 windows
and computes paired bootstrap CI on Sharpe delta vs flat baseline.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from dataclasses import asdict

# Force ASCII-safe stdout on Windows cp1252 default.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

from strategy_backtest import BacktestConfig, run_strategy_backtest

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Same universe as exp8/exp11 (winner config calibrated on it).
UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01"),
    ("W3", "2019-01-01", "2022-01-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

MODES = ["flat", "linear", "rank", "sqrt"]


def _make_cfg(mode: str, start: str, end: str) -> BacktestConfig:
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        max_positions=16,
        position_size_pct=0.08,
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        position_sizing_mode=mode,
        position_sizing_min=0.04,
        position_sizing_max=0.16,
        position_sizing_k_linear=2.5,
        position_sizing_k_sqrt=0.45,
        label=f"conviction_{mode}",
    )


def _summarize(result, mode: str, window_id: str) -> dict:
    m = result.metrics
    eq = result.equity_curve
    # Estimate avg leverage: invested capital / portfolio value at rebalance days
    trades = [t for t in result.trades if t.action == "BUY"]
    spy_m = result.benchmark_metrics.get("SPY", {})
    return {
        "mode": mode,
        "window": window_id,
        "sharpe": float(m.get("sharpe", float("nan"))),
        "cagr": float(m.get("cagr", float("nan"))),
        "max_drawdown": float(m.get("max_drawdown", float("nan"))),
        "win_rate": float(m.get("win_rate", float("nan"))),
        "trade_count": len(result.trades),
        "buy_count": sum(1 for t in result.trades if t.action == "BUY"),
        "spy_sharpe": float(spy_m.get("sharpe", float("nan"))),
        "spy_cagr": float(spy_m.get("cagr", float("nan"))),
    }


def _equity_curve(result) -> pd.Series:
    return result.equity_curve.copy()


def paired_bootstrap_sharpe(
    eq_a: pd.Series, eq_b: pd.Series, n_boot: int = 1000, seed: int = 11
) -> dict:
    """Paired bootstrap on daily-return Sharpe delta (eq_b - eq_a)."""
    a = eq_a.pct_change().dropna()
    b = eq_b.pct_change().dropna()
    common = a.index.intersection(b.index)
    a, b = a.loc[common].values, b.loc[common].values
    if len(a) < 30:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": len(a)}
    rng = np.random.default_rng(seed)
    n = len(a)
    deltas = np.empty(n_boot, dtype=float)
    ann = math.sqrt(252)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ra, rb = a[idx], b[idx]
        sa = (ra.mean() / ra.std()) * ann if ra.std() > 0 else 0.0
        sb = (rb.mean() / rb.std()) * ann if rb.std() > 0 else 0.0
        deltas[k] = sb - sa
    point_a = (a.mean() / a.std()) * ann if a.std() > 0 else 0.0
    point_b = (b.mean() / b.std()) * ann if b.std() > 0 else 0.0
    return {
        "delta": float(point_b - point_a),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "n": int(n),
        "point_a_sharpe": float(point_a),
        "point_b_sharpe": float(point_b),
    }


def main():
    summary_rows = []
    eq_curves: dict = {}    # (mode, window) -> pd.Series

    for mode in MODES:
        for win_id, start, end in WINDOWS:
            out_path = OUTPUT_DIR / f"exp_conviction_{mode}_{win_id}.json"
            eq_path = OUTPUT_DIR / f"exp_conviction_{mode}_{win_id}_eq.parquet"
            if out_path.exists() and eq_path.exists():
                print(f"[SKIP] {mode}/{win_id}")
                with open(out_path) as f:
                    summary = json.load(f)
                eq = pd.read_parquet(eq_path)["equity"]
            else:
                print(f"[RUN]  {mode}/{win_id}  {start} -> {end}")
                cfg = _make_cfg(mode, start, end)
                result = run_strategy_backtest(cfg)
                summary = _summarize(result, mode, win_id)
                eq = _equity_curve(result)
                with open(out_path, "w") as f:
                    json.dump(summary, f, indent=2, default=str)
                pd.DataFrame({"equity": eq}).to_parquet(eq_path)
            summary_rows.append(summary)
            eq_curves[(mode, win_id)] = eq
            print(f"        Sharpe={summary['sharpe']:.3f}  CAGR={summary['cagr']*100:.1f}%  "
                  f"MDD={summary['max_drawdown']*100:.1f}%  buys={summary['buy_count']}")

    # Bootstrap CI per non-flat mode vs flat per window + pooled.
    boot_rows = []
    for mode in [m for m in MODES if m != "flat"]:
        per_win = []
        for win_id, _, _ in WINDOWS:
            eq_flat = eq_curves[("flat", win_id)]
            eq_mode = eq_curves[(mode, win_id)]
            stats = paired_bootstrap_sharpe(eq_flat, eq_mode, n_boot=1000, seed=11)
            stats["mode"] = mode
            stats["window"] = win_id
            boot_rows.append(stats)
            per_win.append(stats)
            print(f"  BOOT {mode} vs flat / {win_id}: delta={stats['delta']:+.3f} "
                  f"CI=[{stats['ci_low']:+.3f},{stats['ci_high']:+.3f}]")
        # Pooled: concat returns
        a_all = pd.concat([eq_curves[("flat", w)].pct_change().dropna() for w, _, _ in WINDOWS])
        b_all = pd.concat([eq_curves[(mode, w)].pct_change().dropna() for w, _, _ in WINDOWS])
        # Re-use bootstrap on synthetic series — wrap as cumulative
        pooled = paired_bootstrap_sharpe(
            (1 + a_all).cumprod(), (1 + b_all).cumprod(), n_boot=1000, seed=11
        )
        pooled["mode"] = mode
        pooled["window"] = "POOLED"
        boot_rows.append(pooled)
        print(f"  BOOT {mode} vs flat / POOLED: delta={pooled['delta']:+.3f} "
              f"CI=[{pooled['ci_low']:+.3f},{pooled['ci_high']:+.3f}]")

    # Save raw bundle
    bundle = {
        "summary": summary_rows,
        "bootstrap": boot_rows,
        "modes": MODES,
        "windows": [w[0] for w in WINDOWS],
    }
    with open(OUTPUT_DIR / "exp_conviction_results.json", "w") as f:
        json.dump(bundle, f, indent=2, default=str)
    print("\n[OK] wrote output/exp_conviction_results.json")
    return bundle


if __name__ == "__main__":
    main()
