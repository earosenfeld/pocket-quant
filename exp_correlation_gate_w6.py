"""
exp_correlation_gate — measure W6 backtest impact of the position
correlation gate. Single window (W6: 2022-04-01 to 2025-04-01, rate shock
+ partial AI rally — same window the exp8/exp11 winner was selected on).

Compares baseline production config vs production+gate (threshold=0.7).
Reports Sharpe delta, CAGR delta, max-drawdown delta, trade-count delta.
"""

from __future__ import annotations

import json
from pathlib import Path

from strategy_backtest import BacktestConfig, run_strategy_backtest

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

W6_START, W6_END = "2022-04-01", "2025-04-01"


def _base_cfg(label: str, gate: bool) -> BacktestConfig:
    return BacktestConfig(
        start_date=W6_START,
        end_date=W6_END,
        universe=UNIVERSE,
        max_positions=16,
        position_size_pct=0.08,
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        enable_correlation_gate=gate,
        correlation_gate_threshold=0.7,
        correlation_gate_lookback=120,
        label=label,
    )


def _summary(res) -> dict:
    m = res.metrics
    bm = res.benchmark_metrics or {}
    spy = bm.get("SPY", bm.get("spy", {}))
    return {
        "sharpe": m.get("sharpe"),
        "cagr": m.get("cagr"),
        "max_drawdown": m.get("max_drawdown"),
        "win_rate": m.get("win_rate"),
        "trade_count": len(res.trades),
        "spy_sharpe": spy.get("sharpe"),
        "alpha": (m.get("sharpe", 0) - spy.get("sharpe", 0))
                 if (m.get("sharpe") is not None and spy.get("sharpe") is not None) else None,
    }


def main():
    print("[W6] running BASELINE (no correlation gate)")
    base = run_strategy_backtest(_base_cfg("w6_base_no_gate", gate=False))
    print("[W6] running GATE (correlation_gate_threshold=0.7)")
    gated = run_strategy_backtest(_base_cfg("w6_with_gate_070", gate=True))

    b = _summary(base)
    g = _summary(gated)

    def _d(k):
        if b.get(k) is None or g.get(k) is None:
            return None
        return round(g[k] - b[k], 4)

    delta = {k: _d(k) for k in ("sharpe", "cagr", "max_drawdown", "win_rate", "trade_count", "alpha")}

    report = {
        "window": "W6",
        "start": W6_START,
        "end": W6_END,
        "threshold": 0.7,
        "lookback": 120,
        "baseline": b,
        "with_gate": g,
        "delta_gate_minus_base": delta,
    }
    out = OUTPUT_DIR / "exp_correlation_gate_w6.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    print()
    print("=" * 60)
    print("Correlation gate W6 impact (production config + gate vs base)")
    print("=" * 60)
    print(f"Baseline Sharpe={b['sharpe']:.3f}  CAGR={b['cagr']:.3f}  "
          f"MDD={b['max_drawdown']:.3f}  trades={b['trade_count']}")
    print(f"Gate     Sharpe={g['sharpe']:.3f}  CAGR={g['cagr']:.3f}  "
          f"MDD={g['max_drawdown']:.3f}  trades={g['trade_count']}")
    print(f"Delta    Sharpe={delta['sharpe']:+.3f}  CAGR={delta['cagr']:+.3f}  "
          f"MDD={delta['max_drawdown']:+.3f}  trades={delta['trade_count']:+d}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
