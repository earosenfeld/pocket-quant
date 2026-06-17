"""
Backtest realism delta run — exp8/exp11 winner config on W6 holdout.

Produces output/backtest_realism_delta.md with:
  - Before (no extra slippage) vs After (3bps + $0 commission)
  - Sensitivity table at 0, 3, 5, 10 bps
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
from pathlib import Path
from strategy_backtest import BacktestConfig, run_strategy_backtest, save_result

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

UNIVERSE = [
    "AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA","JPM","V","UNH",
    "XOM","WMT","JNJ","PG","MA","HD","CVX","MRK","ABBV","PEP",
    "KO","LLY","AVGO","COST","TMO","MCD","ACN","DHR","NEE","IBM",
    "INTC","PLTR","POET","SYRE","NIO","MELI","BND","EDV","GLD","TLT",
]

W6_START = "2022-04-01"
W6_END   = "2025-04-01"

BASE_KWARGS = dict(
    start_date=W6_START,
    end_date=W6_END,
    universe=UNIVERSE,
    initial_capital=100_000.0,
    rebalance_frequency="weekly",
    max_positions=16,
    position_size_pct=0.08,
    transaction_cost_bps=5.0,
    enable_composite_gate=False,
    enable_ml_confirm=False,
    enable_13f=True,
    enable_crash_filter=True,
    enable_earnings_filter=True,
    enable_caps=True,
    enable_etf_routing=True,
    enable_real_inst_score=True,
    inst_supports_buy_threshold=0.03,
    commission_per_trade=0.0,
    borrow_cost_bps_annual=40.0,
    # Recovery mode defaults (exp26 winner)
    enable_recovery_mode=True,
    recovery_bypass_crash_filter=True,
)

SCENARIOS = [
    ("no_costs",  {"slippage_bps_per_side": 0.0}),
    ("3bps",      {"slippage_bps_per_side": 3.0}),
    ("5bps",      {"slippage_bps_per_side": 5.0}),
    ("10bps",     {"slippage_bps_per_side": 10.0}),
]

print(f"Running {len(SCENARIOS)} scenarios on W6 holdout ({W6_START} -> {W6_END})...")
print(f"Universe: {len(UNIVERSE)} tickers\n")

results = {}
for name, extras in SCENARIOS:
    cache_path = OUTPUT_DIR / f"backtest_realism_{name}.json"
    if cache_path.exists():
        print(f"[CACHE] {name}")
        with open(cache_path) as f:
            data = json.load(f)
        results[name] = data["metrics"]
        continue

    print(f"[RUN]   {name} ...", end="", flush=True)
    cfg = BacktestConfig(**{**BASE_KWARGS, "label": f"realism_{name}", **extras})
    r = run_strategy_backtest(cfg)
    save_result(r, cache_path)
    results[name] = r.metrics
    m = r.metrics
    print(f" Sharpe={m['sharpe']:.2f} CAGR={m['cagr']*100:.1f}% Win={m['win_rate']*100:.0f}% MDD={m['max_drawdown']*100:.1f}%")

# Write markdown report
lines = []
lines.append("# Backtest Realism Delta — Slippage + Commission Impact")
lines.append("")
lines.append(f"**Window:** W6 holdout {W6_START} → {W6_END} (exp8/exp11 winner config)")
lines.append(f"**Universe:** {len(UNIVERSE)} tickers | 5 bps spread + slippage (per side)")
lines.append("")
lines.append("## Before vs After")
lines.append("")
lines.append("| Metric | Before (no extra slippage) | After (3bps + $0 commission) | Delta |")
lines.append("|---|---|---|---|")

b = results["no_costs"]
a = results["3bps"]
rows = [
    ("Sharpe",   f"{b['sharpe']:.2f}",         f"{a['sharpe']:.2f}",         f"{a['sharpe']-b['sharpe']:+.2f}"),
    ("CAGR",     f"{b['cagr']*100:.1f}%",       f"{a['cagr']*100:.1f}%",       f"{(a['cagr']-b['cagr'])*100:+.2f}pp"),
    ("Win Rate", f"{b['win_rate']*100:.1f}%",   f"{a['win_rate']*100:.1f}%",   f"{(a['win_rate']-b['win_rate'])*100:+.1f}pp"),
    ("Max DD",   f"{b['max_drawdown']*100:.1f}%",f"{a['max_drawdown']*100:.1f}%",f"{(a['max_drawdown']-b['max_drawdown'])*100:+.1f}pp"),
    ("Trades",   str(b['n_trades']),             str(a['n_trades']),            "—"),
]
for r in rows:
    lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |")

lines.append("")
lines.append("## Sensitivity Table: Slippage Impact")
lines.append("")
lines.append("| Slippage (bps/side) | Sharpe | CAGR | Win Rate | Max DD |")
lines.append("|---|---|---|---|---|")
for name, _ in SCENARIOS:
    m = results[name]
    slip = {"no_costs": 0, "3bps": 3, "5bps": 5, "10bps": 10}[name]
    lines.append(
        f"| {slip} | {m['sharpe']:.2f} | {m['cagr']*100:.1f}% | "
        f"{m['win_rate']*100:.0f}% | {m['max_drawdown']*100:.1f}% |"
    )

lines.append("")
lines.append("**Notes:**")
lines.append("- All scenarios include the existing `transaction_cost_bps=5` (spread/market-impact),")
lines.append("  applied per leg via `close * (1 +/- tc_bps/10000)` on each execution.")
lines.append("- `slippage_bps_per_side` is ADDITIVE: total cost per side = tc_bps + slip_bps.")
lines.append("- Schwab US equity commissions are $0; `commission_per_trade=0.0` throughout.")
lines.append("- Win rate is computed on fill prices (slippage-adjusted), not close prices.")
lines.append("- Generated: 2026-05-19")

md_path = OUTPUT_DIR / "backtest_realism_delta.md"
md_path.write_text("\n".join(lines), encoding="utf-8")
print(f"\nReport written to {md_path}")
print("\nSummary:")
print(f"  Before (0bps):  Sharpe={b['sharpe']:.2f}  CAGR={b['cagr']*100:.1f}%  Win={b['win_rate']*100:.0f}%  MDD={b['max_drawdown']*100:.1f}%")
print(f"  After  (3bps):  Sharpe={a['sharpe']:.2f}  CAGR={a['cagr']*100:.1f}%  Win={a['win_rate']*100:.0f}%  MDD={a['max_drawdown']*100:.1f}%")
