"""inst_supports_buy_threshold sweep experiment.

Sweeps the binary BUY gate across [0.020, 0.025, 0.030, 0.035, 0.040, 0.050]
on W2 / W3 / W6 windows. Bootstraps paired Sharpe deltas vs baseline 0.03.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

from strategy_backtest import BacktestConfig, run_strategy_backtest

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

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

THRESHOLDS = [0.020, 0.025, 0.030, 0.035, 0.040, 0.050]
BASELINE = 0.030


def _tag(thr: float) -> str:
    return f"{int(round(thr * 1000)):03d}"


def _make_cfg(thr: float, start: str, end: str) -> BacktestConfig:
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        max_positions=16,
        position_size_pct=0.08,
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=thr,
        label=f"inst_thr_{_tag(thr)}",
    )


def _summarize(result, thr: float, window_id: str) -> dict:
    m = result.metrics
    spy_m = result.benchmark_metrics.get("SPY", {})
    buys = [t for t in result.trades if t.action == "BUY"]
    sells = [t for t in result.trades if t.action == "SELL"]
    # avg holding days: pair BUYs with SELLs per ticker FIFO
    hold_days = []
    open_by_t: dict = {}
    for t in result.trades:
        if t.action == "BUY":
            open_by_t.setdefault(t.ticker, []).append(t.date)
        elif t.action == "SELL" and open_by_t.get(t.ticker):
            buy_date = open_by_t[t.ticker].pop(0)
            try:
                hold_days.append((pd.to_datetime(t.date) - pd.to_datetime(buy_date)).days)
            except Exception:
                pass
    avg_hold = float(np.mean(hold_days)) if hold_days else float("nan")
    return {
        "threshold": thr,
        "window": window_id,
        "sharpe": float(m.get("sharpe", float("nan"))),
        "cagr": float(m.get("cagr", float("nan"))),
        "max_drawdown": float(m.get("max_drawdown", float("nan"))),
        "win_rate": float(m.get("win_rate", float("nan"))),
        "trade_count": len(result.trades),
        "buy_count": len(buys),
        "sell_count": len(sells),
        "avg_hold_days": avg_hold,
        "spy_sharpe": float(spy_m.get("sharpe", float("nan"))),
        "spy_cagr": float(spy_m.get("cagr", float("nan"))),
    }


def paired_bootstrap_sharpe(eq_a: pd.Series, eq_b: pd.Series, n_boot: int = 1000, seed: int = 13) -> dict:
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
    eq_curves: dict = {}

    for thr in THRESHOLDS:
        for win_id, start, end in WINDOWS:
            tag = _tag(thr)
            out_path = OUTPUT_DIR / f"exp_inst_threshold_{tag}_{win_id}.json"
            eq_path = OUTPUT_DIR / f"exp_inst_threshold_{tag}_{win_id}_eq.parquet"
            if out_path.exists() and eq_path.exists():
                print(f"[SKIP] thr={thr:.3f} {win_id}")
                with open(out_path) as f:
                    summary = json.load(f)
                eq = pd.read_parquet(eq_path)["equity"]
            else:
                print(f"[RUN]  thr={thr:.3f} {win_id}  {start} -> {end}")
                cfg = _make_cfg(thr, start, end)
                result = run_strategy_backtest(cfg)
                summary = _summarize(result, thr, win_id)
                eq = result.equity_curve.copy()
                with open(out_path, "w") as f:
                    json.dump(summary, f, indent=2, default=str)
                pd.DataFrame({"equity": eq}).to_parquet(eq_path)
            summary_rows.append(summary)
            eq_curves[(thr, win_id)] = eq
            print(f"        Sharpe={summary['sharpe']:.3f}  CAGR={summary['cagr']*100:.1f}%  "
                  f"MDD={summary['max_drawdown']*100:.1f}%  BUYs={summary['buy_count']}  "
                  f"win%={summary['win_rate']*100:.1f}  hold={summary['avg_hold_days']:.0f}d")

    boot_rows = []
    for thr in THRESHOLDS:
        if abs(thr - BASELINE) < 1e-9:
            continue
        for win_id, _, _ in WINDOWS:
            eq_base = eq_curves[(BASELINE, win_id)]
            eq_thr = eq_curves[(thr, win_id)]
            stats = paired_bootstrap_sharpe(eq_base, eq_thr, n_boot=1000, seed=13)
            stats["threshold"] = thr
            stats["window"] = win_id
            boot_rows.append(stats)
            print(f"  BOOT thr={thr:.3f} vs 0.030 / {win_id}: delta={stats['delta']:+.3f} "
                  f"CI=[{stats['ci_low']:+.3f},{stats['ci_high']:+.3f}]")
        # Pooled
        a_all = pd.concat([eq_curves[(BASELINE, w)].pct_change().dropna() for w, _, _ in WINDOWS])
        b_all = pd.concat([eq_curves[(thr, w)].pct_change().dropna() for w, _, _ in WINDOWS])
        pooled = paired_bootstrap_sharpe(
            (1 + a_all).cumprod(), (1 + b_all).cumprod(), n_boot=1000, seed=13
        )
        pooled["threshold"] = thr
        pooled["window"] = "POOLED"
        boot_rows.append(pooled)
        print(f"  BOOT thr={thr:.3f} vs 0.030 / POOLED: delta={pooled['delta']:+.3f} "
              f"CI=[{pooled['ci_low']:+.3f},{pooled['ci_high']:+.3f}]")

    bundle = {
        "summary": summary_rows,
        "bootstrap": boot_rows,
        "thresholds": THRESHOLDS,
        "baseline": BASELINE,
        "windows": [w[0] for w in WINDOWS],
    }
    with open(OUTPUT_DIR / "exp_inst_threshold_results.json", "w") as f:
        json.dump(bundle, f, indent=2, default=str)
    print("\n[OK] wrote output/exp_inst_threshold_results.json")
    return bundle


if __name__ == "__main__":
    main()
