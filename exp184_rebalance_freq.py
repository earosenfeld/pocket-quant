"""exp184 — Rebalance-frequency optimization on the V4 graduated cash-buffer strategy.

Tests 5 rebalance cadences on W6 (2022-04-01 → 2025-04-01) with V4 graduated
cash-buffer + regime-conditioned costs. If a non-current frequency beats the
current default (weekly) by Sharpe >= 0.1 with reasonable turnover, re-run the
winner on W3 (2019-04-01 → 2022-04-01) as exp184a OOS validation.

Standalone harness (per AGENT_NOTES standalone pattern). Does NOT change defaults.

Run:  python exp184_rebalance_freq.py
"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from strategy_backtest import (
    BacktestConfig,
    run_strategy_backtest,
    _load_price_panel,
    _rebalance_indices,
)

# exp158 universe (29 names)
UNIVERSE = [
    "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

FREQUENCIES = {
    "V_WEEKLY": "weekly",          # current production default
    "V_BIWEEKLY": "biweekly",
    "V_MONTHLY": "monthly",
    "V_QUARTERLY": "quarterly",
    "V_SIGNAL_DRIVEN": "signal_driven",
}

WINDOWS = {
    "W6": ("2022-04-01", "2025-04-01"),
    "W3": ("2019-04-01", "2022-04-01"),
}

CURRENT_FREQ = "V_WEEKLY"
SHARPE_DEPLOY_DELTA = 0.10


def _v4_config(start: str, end: str, frequency: str, label: str) -> BacktestConfig:
    """V4 graduated cash-buffer + regime-conditioned costs config."""
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        rebalance_frequency=frequency,
        cash_buffer_enabled=True,
        cash_buffer_mode="graduated",
        cost_regime_mode="regime_conditioned",
        label=label,
    )


def _spy_beat_years(equity: pd.Series, spy: pd.Series) -> tuple[int, int]:
    """Return (years strategy beat SPY, total years compared)."""
    eq_yr = equity.resample("YE").last().pct_change().dropna()
    spy_yr = spy.reindex(equity.index).ffill().resample("YE").last().pct_change().dropna()
    beats = 0
    total = 0
    for ts, eq_ret in eq_yr.items():
        # match by calendar year
        match = spy_yr[spy_yr.index.year == ts.year]
        if match.empty:
            continue
        total += 1
        if eq_ret > float(match.iloc[0]):
            beats += 1
    return beats, total


def _cost_drag_pct(trades, avg_aum: float) -> float:
    """Crude total cost drag estimate as % of avg AUM.

    Uses a representative round-trip of ~8 bps (3 bps slippage/side + ~5 bps
    spread) on traded notional. Regime-conditioned costs vary by date; this is
    a turnover-scaled comparison proxy, not an exact figure.
    """
    traded = sum(t.dollars for t in trades)  # buy + sell notional
    if avg_aum <= 0:
        return 0.0
    return (traded * 0.0008) / avg_aum * 100.0


def run_variant(window: str, variant: str, freq: str, spy: pd.Series) -> dict:
    start, end = WINDOWS[window]
    cfg = _v4_config(start, end, freq, f"{variant}_{window}")
    res = run_strategy_backtest(cfg)
    m = res.metrics
    eq = res.equity_curve

    # Count rebalances that actually fire (i >= 200 guard in the engine loop)
    dates = list(eq.index)
    rb_idx = _rebalance_indices(dates, freq)
    n_rebalances = sum(1 for i in rb_idx if i >= 200)

    beats, total_yrs = _spy_beat_years(eq, spy)
    avg_aum = float(eq.mean())

    return {
        "variant": variant,
        "window": window,
        "frequency": freq,
        "sharpe": m.get("sharpe"),
        "cagr": m.get("cagr"),
        "max_drawdown": m.get("max_drawdown"),
        "calmar": m.get("calmar"),
        "n_rebalances": n_rebalances,
        "n_trades": m.get("n_trades"),
        "n_buys": m.get("n_buys"),
        "annual_turnover": m.get("annual_turnover"),
        "est_cost_drag_pct": round(_cost_drag_pct(res.trades, avg_aum), 3),
        "spy_beat_years": f"{beats}/{total_yrs}",
        "win_rate": m.get("win_rate"),
    }


def main() -> None:
    out: dict = {
        "experiment": "exp184",
        "title": "V4 graduated cash-buffer rebalance-frequency optimization",
        "generated": datetime.now().isoformat(),
        "universe_size": len(UNIVERSE),
        "cost_regime": "regime_conditioned + graduated cash buffer",
        "current_frequency": CURRENT_FREQ,
        "deploy_threshold": f"non-current beats {CURRENT_FREQ} by Sharpe >= {SHARPE_DEPLOY_DELTA}",
        "results": {},
    }

    # W6 sweep across all 5 frequencies
    print("=== W6 sweep ===")
    spy_w6 = _load_price_panel(["SPY"], *WINDOWS["W6"])["SPY"]
    w6: dict[str, dict] = {}
    for variant, freq in FREQUENCIES.items():
        print(f"  running {variant} ({freq}) ...")
        r = run_variant("W6", variant, freq, spy_w6)
        w6[variant] = r
        print(f"    Sharpe={r['sharpe']} CAGR={r['cagr']} MaxDD={r['max_drawdown']} "
              f"rebal={r['n_rebalances']} trades={r['n_trades']} turn={r['annual_turnover']}")
    out["results"]["W6"] = w6

    # Decide W6 winner
    cur_sharpe = w6[CURRENT_FREQ]["sharpe"]
    best_variant, best_sharpe = CURRENT_FREQ, cur_sharpe
    for v, r in w6.items():
        if v == CURRENT_FREQ:
            continue
        if r["sharpe"] is not None and r["sharpe"] > best_sharpe:
            best_variant, best_sharpe = v, r["sharpe"]

    delta = (best_sharpe - cur_sharpe) if best_sharpe is not None else 0.0
    survives_w6 = (best_variant != CURRENT_FREQ) and (delta >= SHARPE_DEPLOY_DELTA)
    out["w6_winner"] = best_variant
    out["w6_delta_vs_current"] = round(delta, 3)
    out["survives_w6"] = survives_w6
    print(f"\nW6 best non-current: {best_variant} Sharpe={best_sharpe} "
          f"(delta vs {CURRENT_FREQ}={delta:+.3f}) survives_w6={survives_w6}")

    # OOS on W3 if a non-current frequency cleared the W6 bar
    if survives_w6:
        print("\n=== W3 OOS (exp184a) ===")
        spy_w3 = _load_price_panel(["SPY"], *WINDOWS["W3"])["SPY"]
        w3: dict[str, dict] = {}
        for variant in (CURRENT_FREQ, best_variant):
            freq = FREQUENCIES[variant]
            print(f"  running {variant} ({freq}) ...")
            r = run_variant("W3", variant, freq, spy_w3)
            w3[variant] = r
            print(f"    Sharpe={r['sharpe']} CAGR={r['cagr']} MaxDD={r['max_drawdown']} "
                  f"turn={r['annual_turnover']}")
        out["results"]["W3"] = w3
        w3_delta = (w3[best_variant]["sharpe"] - w3[CURRENT_FREQ]["sharpe"])
        out["w3_delta_vs_current"] = round(w3_delta, 3)
        out["survives_oos"] = w3_delta >= SHARPE_DEPLOY_DELTA
        print(f"\nW3 OOS delta ({best_variant} vs {CURRENT_FREQ}) = {w3_delta:+.3f} "
              f"survives_oos={out['survives_oos']}")
    else:
        out["survives_oos"] = False

    verdict = "SURVIVES" if out.get("survives_oos") else "KILL"
    out["verdict"] = verdict

    with open("output/exp184_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nVERDICT: {verdict}")
    print("Wrote output/exp184_results.json")
    _write_findings(out)


def _write_findings(out: dict) -> None:
    lines = []
    lines.append("# exp184 — V4 graduated cash-buffer rebalance-frequency optimization\n")
    lines.append(f"**Generated**: {out['generated']}")
    lines.append(f"**Universe** ({out['universe_size']}): exp158 29-name large-cap set")
    lines.append(f"**Cost regime**: {out['cost_regime']}")
    lines.append(f"**Current frequency**: {out['current_frequency']} (production default)")
    lines.append(f"**Deploy threshold**: {out['deploy_threshold']}\n")

    lines.append("## W6 (2022-04-01 → 2025-04-01) sweep\n")
    lines.append("| Variant | Freq | Sharpe | CAGR | MaxDD | Calmar | #Rebal | #Trades | Turnover | Cost drag % | SPY-beat yrs |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v, r in out["results"]["W6"].items():
        flag = " ⭐" if v == out.get("w6_winner") and out.get("survives_w6") else ""
        cur = " *(current)*" if v == out["current_frequency"] else ""
        lines.append(
            f"| {v}{cur}{flag} | {r['frequency']} | {r['sharpe']} | "
            f"{r['cagr']:.2%} | {r['max_drawdown']:.2%} | {r['calmar']} | "
            f"{r['n_rebalances']} | {r['n_trades']} | {r['annual_turnover']} | "
            f"{r['est_cost_drag_pct']} | {r['spy_beat_years']} |"
        )
    lines.append("")
    lines.append(f"**W6 best non-current**: {out['w6_winner']} "
                 f"(Δ Sharpe vs {out['current_frequency']} = {out['w6_delta_vs_current']:+.3f})")
    lines.append(f"**Cleared W6 deploy bar**: {out['survives_w6']}\n")

    if out.get("survives_w6") and "W3" in out["results"]:
        lines.append("## W3 (2019-04-01 → 2022-04-01) OOS — exp184a\n")
        lines.append("| Variant | Freq | Sharpe | CAGR | MaxDD | Turnover | SPY-beat yrs |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for v, r in out["results"]["W3"].items():
            lines.append(
                f"| {v} | {r['frequency']} | {r['sharpe']} | {r['cagr']:.2%} | "
                f"{r['max_drawdown']:.2%} | {r['annual_turnover']} | {r['spy_beat_years']} |"
            )
        lines.append("")
        lines.append(f"**W3 OOS Δ Sharpe** ({out['w6_winner']} vs {out['current_frequency']}) "
                     f"= {out['w3_delta_vs_current']:+.3f}\n")

    lines.append("## Verdict\n")
    lines.append(f"### **{out['verdict']}**\n")
    if out["verdict"] == "SURVIVES":
        lines.append(f"{out['w6_winner']} beats current {out['current_frequency']} by "
                     f"Sharpe ≥ {SHARPE_DEPLOY_DELTA} on BOTH W6 and W3 OOS. "
                     f"Candidate to flip `rebalance_frequency` default.")
    else:
        if not out.get("survives_w6"):
            lines.append(f"No non-current frequency beat {out['current_frequency']} by "
                         f"Sharpe ≥ {SHARPE_DEPLOY_DELTA} on W6. Current weekly cadence "
                         f"is optimal for V4 — KILL, keep default.")
        else:
            lines.append(f"W6 winner {out['w6_winner']} failed OOS on W3 "
                         f"(Δ {out.get('w3_delta_vs_current')}). W6 edge was overfit — "
                         f"KILL, keep weekly default.")
    lines.append("")
    lines.append("## Caveats\n")
    lines.append("- yfinance-only universe (survivorship-biased).")
    lines.append("- signal_driven == daily evaluation: the engine only trades on a signal "
                 "*change*, so daily evaluation is the act-when-signal-fires cadence.")
    lines.append("- Cost drag % is a turnover-scaled ~8 bps round-trip proxy for cross-variant "
                 "comparison, not the exact regime-conditioned figure baked into returns.")

    with open("output/exp184_findings.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote output/exp184_findings.md")


if __name__ == "__main__":
    main()
