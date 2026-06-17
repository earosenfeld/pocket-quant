"""
Experiment 35 -- Multi-strategy ensemble.

Hypothesis: PBO=57.4% (exp19) means selecting any single config is unstable.
Ensembling 3 configs (each individually OK) gives more stable returns at modest
Sharpe cost.

Configs:
  A - Production current (recovery=True, V-recovery defaults, threshold=0.03, pos=0.08, max=16)
  B - Production WITHOUT V-recovery (recovery=False, otherwise same as A)
  C - t40_ml1 baseline (composite_gate=True, threshold=40, ml_confirm=True,
      recovery=False, pos=0.06, max=12 = exp1 winner)

Windows: W2 (2017-2020), W3 (2019-2022), W6 (2022-2025)

Ensemble: average of the 3 equity curves (each rebased to 100 at window start)
          aligned to a common daily date index.

Outputs: output/exp35_findings.md, output/exp35_results.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from strategy_backtest import BacktestConfig, BacktestResult, run_strategy_backtest, save_result

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

TRADING_DAYS = 252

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


# ---------------------------------------------------------------------------
# Metrics from equity curve (pd.Series of portfolio $)
# ---------------------------------------------------------------------------

def _returns(eq: pd.Series) -> np.ndarray:
    r = eq.pct_change().dropna()
    return r.values.astype(float)


def _sharpe(r: np.ndarray) -> float:
    if r.size < 2 or r.std(ddof=1) < 1e-12:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * math.sqrt(TRADING_DAYS))


def _cagr(r: np.ndarray) -> float:
    n = r.size
    if n < 2:
        return float("nan")
    total = float((1.0 + r).prod())
    if total <= 0:
        return float("nan")
    years = n / TRADING_DAYS
    return float(total ** (1.0 / years) - 1.0)


def _mdd(eq: pd.Series) -> float:
    arr = eq.values.astype(float)
    peak = np.maximum.accumulate(arr)
    dd = arr / peak - 1.0
    return float(dd.min())


def _calmar(r: np.ndarray, mdd: float) -> float:
    c = _cagr(r)
    if abs(mdd) < 1e-8:
        return float("nan")
    return c / abs(mdd)


def metrics_from_curve(eq: pd.Series) -> dict:
    r = _returns(eq)
    mdd = _mdd(eq)
    return {
        "sharpe": _sharpe(r),
        "cagr": _cagr(r),
        "mdd": mdd,
        "calmar": _calmar(r, mdd),
    }


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------

def config_A(wname: str, start: str, end: str) -> BacktestConfig:
    """Production current — recovery ON."""
    return BacktestConfig(
        label=f"exp35_A_{wname}",
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        max_positions=16,
        position_size_pct=0.08,
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        enable_recovery_mode=True,
        # all other recovery knobs use current production defaults
    )


def config_B(wname: str, start: str, end: str) -> BacktestConfig:
    """Production without V-recovery."""
    return BacktestConfig(
        label=f"exp35_B_{wname}",
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        max_positions=16,
        position_size_pct=0.08,
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        enable_recovery_mode=False,
    )


def config_C(wname: str, start: str, end: str) -> BacktestConfig:
    """t40_ml1 baseline (exp1 winner): composite gate + ML confirm, no recovery."""
    return BacktestConfig(
        label=f"exp35_C_{wname}",
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        max_positions=12,
        position_size_pct=0.06,
        enable_composite_gate=True,
        composite_threshold=40.0,
        enable_ml_confirm=True,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        enable_recovery_mode=False,
    )


# ---------------------------------------------------------------------------
# Run or load cached
# ---------------------------------------------------------------------------

def run_or_load(cfg: BacktestConfig) -> tuple[BacktestResult, dict]:
    """Run backtest or reload from cache. Returns (result, summary_metrics)."""
    cache = OUTPUT_DIR / f"{cfg.label}.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        m = raw.get("metrics", {})
        bm = raw.get("benchmark_metrics", {}).get("SPY", {})
        summary = {
            "sharpe": m.get("sharpe", float("nan")),
            "cagr": m.get("cagr", float("nan")),
            "mdd": m.get("max_drawdown", float("nan")),
            "calmar": m.get("calmar", float("nan")),
            "spy_sharpe": bm.get("sharpe", float("nan")),
            "n_trades": m.get("n_trades", 0),
            "cached": True,
        }
        print(f"    [CACHED] {cfg.label}: sharpe={summary['sharpe']:.3f}"
              f"  cagr={summary['cagr']*100:.1f}%  mdd={summary['mdd']*100:.1f}%"
              f"  calmar={summary['calmar']:.2f}  trades={summary['n_trades']}")
        # For cached runs we don't have the equity curve — must re-run to get it
        # Re-run if we also need the curve (for ensemble computation)
        result = run_strategy_backtest(cfg)
        return result, summary
    result = run_strategy_backtest(cfg)
    save_result(result, cache)
    m = result.metrics
    bm = result.benchmark_metrics.get("SPY", {})
    summary = {
        "sharpe": m.get("sharpe", float("nan")),
        "cagr": m.get("cagr", float("nan")),
        "mdd": m.get("max_drawdown", float("nan")),
        "calmar": m.get("calmar", float("nan")),
        "spy_sharpe": bm.get("sharpe", float("nan")),
        "n_trades": m.get("n_trades", 0),
        "cached": False,
    }
    print(f"    [NEW]    {cfg.label}: sharpe={summary['sharpe']:.3f}"
          f"  cagr={summary['cagr']*100:.1f}%  mdd={summary['mdd']*100:.1f}%"
          f"  calmar={summary['calmar']:.2f}  trades={summary['n_trades']}")
    return result, summary


# ---------------------------------------------------------------------------
# Ensemble construction
# ---------------------------------------------------------------------------

def build_ensemble(curves: list[pd.Series]) -> pd.Series:
    """Average N equity curves after rebasing each to 100 on the common start date."""
    # Align to common index
    common_idx = curves[0].index
    for c in curves[1:]:
        common_idx = common_idx.intersection(c.index)
    rebased = []
    for c in curves:
        s = c.reindex(common_idx).ffill()
        s = s / s.iloc[0] * 100.0
        rebased.append(s)
    df = pd.concat(rebased, axis=1)
    ensemble = df.mean(axis=1)
    return ensemble


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n=== EXP35: Multi-Strategy Ensemble ===\n")
    print("Configs: A=prod+recovery  B=prod-recovery  C=t40_ml1_baseline")
    print(f"Windows: {[w[0] for w in WINDOWS]}\n")

    all_results: dict[str, dict] = {}  # window -> {"A": {...}, "B": ..., "C": ..., "ENS": ...}
    window_sharpes: dict[str, list[float]] = {"A": [], "B": [], "C": [], "ENS": []}

    for wname, wstart, wend in WINDOWS:
        print(f"\n--- Window {wname} ({wstart} -> {wend}) ---")

        cfgA = config_A(wname, wstart, wend)
        cfgB = config_B(wname, wstart, wend)
        cfgC = config_C(wname, wstart, wend)

        print("  Config A (prod+recovery):")
        resA, smA = run_or_load(cfgA)
        print("  Config B (prod-recovery):")
        resB, smB = run_or_load(cfgB)
        print("  Config C (t40+ml_confirm):")
        resC, smC = run_or_load(cfgC)

        # Build ensemble
        ensemble_curve = build_ensemble([resA.equity_curve, resB.equity_curve, resC.equity_curve])
        ens_m = metrics_from_curve(ensemble_curve)

        spy_sharpe = smA["spy_sharpe"]  # same SPY for all (same window)

        all_results[wname] = {
            "A": {
                "sharpe": smA["sharpe"],
                "cagr": smA["cagr"],
                "mdd": smA["mdd"],
                "calmar": smA["calmar"],
                "spy_sharpe": spy_sharpe,
                "n_trades": smA["n_trades"],
            },
            "B": {
                "sharpe": smB["sharpe"],
                "cagr": smB["cagr"],
                "mdd": smB["mdd"],
                "calmar": smB["calmar"],
                "spy_sharpe": spy_sharpe,
                "n_trades": smB["n_trades"],
            },
            "C": {
                "sharpe": smC["sharpe"],
                "cagr": smC["cagr"],
                "mdd": smC["mdd"],
                "calmar": smC["calmar"],
                "spy_sharpe": spy_sharpe,
                "n_trades": smC["n_trades"],
            },
            "ENS": {
                "sharpe": ens_m["sharpe"],
                "cagr": ens_m["cagr"],
                "mdd": ens_m["mdd"],
                "calmar": ens_m["calmar"],
                "spy_sharpe": spy_sharpe,
            },
        }

        for label, m in [("A", smA), ("B", smB), ("C", smC)]:
            window_sharpes[label].append(m["sharpe"])
        window_sharpes["ENS"].append(ens_m["sharpe"])

        # Print per-window table
        print(f"\n  {wname} results:")
        print(f"  {'Config':<8} {'Sharpe':>7} {'CAGR':>7} {'MDD':>7} {'Calmar':>7} {'SPY_Sh':>7}")
        print(f"  {'-'*48}")
        for lbl, d in all_results[wname].items():
            spy_str = f"{d['spy_sharpe']:.3f}" if lbl == "A" else "      "
            print(f"  {lbl:<8} {d['sharpe']:>7.3f} {d['cagr']*100:>6.1f}% {d['mdd']*100:>6.1f}% {d['calmar']:>7.2f} {spy_str:>7}")

    # ---------------------------------------------------------------------------
    # Pooled summary across windows
    # ---------------------------------------------------------------------------
    print("\n\n=== POOLED ACROSS W2, W3, W6 ===\n")

    pooled: dict[str, dict] = {}
    for label in ["A", "B", "C", "ENS"]:
        sh = window_sharpes[label]
        valid = [s for s in sh if not math.isnan(s)]
        pooled[label] = {
            "mean_sharpe": float(np.mean(valid)) if valid else float("nan"),
            "std_sharpe": float(np.std(valid, ddof=1)) if len(valid) > 1 else float("nan"),
            "min_sharpe": float(np.min(valid)) if valid else float("nan"),
            "max_sharpe": float(np.max(valid)) if valid else float("nan"),
            "sharpe_by_window": sh,
        }

    print(f"  {'Config':<8} {'MeanSh':>8} {'StdSh':>7} {'MinSh':>7} {'MaxSh':>7}  W2/W3/W6")
    print(f"  {'-'*60}")
    for lbl in ["A", "B", "C", "ENS"]:
        p = pooled[lbl]
        sh_str = "  ".join(f"{s:.3f}" for s in p["sharpe_by_window"])
        std_str = f"{p['std_sharpe']:.3f}" if not math.isnan(p["std_sharpe"]) else "  N/A"
        print(f"  {lbl:<8} {p['mean_sharpe']:>8.3f} {std_str:>7} {p['min_sharpe']:>7.3f} {p['max_sharpe']:>7.3f}  {sh_str}")

    # ---------------------------------------------------------------------------
    # Verdict logic
    # ---------------------------------------------------------------------------
    best_single_sharpe = max(pooled[l]["mean_sharpe"] for l in ["A", "B", "C"])
    ens_sharpe = pooled["ENS"]["mean_sharpe"]
    ens_std = pooled["ENS"]["std_sharpe"]
    best_std = min(
        pooled[l]["std_sharpe"] for l in ["A", "B", "C"]
        if not math.isnan(pooled[l]["std_sharpe"])
    )

    sharpe_gap_pct = (best_single_sharpe - ens_sharpe) / best_single_sharpe if best_single_sharpe > 0 else 99.0
    std_reduced = (ens_std < best_std) if not math.isnan(ens_std) else False

    print(f"\n  Best single-config pooled Sharpe: {best_single_sharpe:.3f}")
    print(f"  Ensemble pooled Sharpe:           {ens_sharpe:.3f}")
    print(f"  Sharpe gap: {sharpe_gap_pct*100:.1f}%  (threshold for PROMOTE: <=5%)")
    print(f"  Best single Sharpe std: {best_std:.3f}")
    print(f"  Ensemble Sharpe std:    {ens_std:.3f}")
    print(f"  Ensemble Sharpe variance lower: {std_reduced}")

    if sharpe_gap_pct <= 0.05 and std_reduced:
        verdict = "ENSEMBLE_PROMOTE"
    elif ens_sharpe > best_single_sharpe:
        verdict = "ENSEMBLE_PROMOTE"
    elif sharpe_gap_pct > 0.15:
        verdict = "ENSEMBLE_UNDERPERFORMS"
    else:
        verdict = "TIE"

    print(f"\n  VERDICT: {verdict}")

    # Recommended exp36
    if verdict == "ENSEMBLE_PROMOTE":
        exp36_rec = ("Exp36: Walk-forward composite weight refitting. "
                     "Ensemble is stable — next step is adaptive weighting "
                     "(fit ensemble weights per trailing window rather than equal-weight).")
    elif verdict == "ENSEMBLE_UNDERPERFORMS":
        exp36_rec = ("Exp36: Focus on Config A refinement alone. "
                     "Ensemble drag too large — single best config is Config A. "
                     "Exp36 candidate: regime-conditional V-recovery boost (exp21b follow-up).")
    else:
        exp36_rec = ("Exp36: Walk-forward composite weight refitting. "
                     "Ensemble is close to parity; test adaptive weighting "
                     "to see if it can match or beat best single config.")

    print(f"\n  Recommended exp36: {exp36_rec}")

    # ---------------------------------------------------------------------------
    # Save results JSON
    # ---------------------------------------------------------------------------
    results_json = {
        "experiment": "exp35",
        "windows": WINDOWS,
        "configs": {
            "A": "production + V-recovery (current)",
            "B": "production - V-recovery",
            "C": "t40_ml1_baseline (exp1 winner)",
        },
        "per_window": all_results,
        "pooled": pooled,
        "best_single_mean_sharpe": best_single_sharpe,
        "ensemble_mean_sharpe": ens_sharpe,
        "sharpe_gap_pct": sharpe_gap_pct,
        "ensemble_std_sharpe": ens_std,
        "verdict": verdict,
        "recommended_exp36": exp36_rec,
    }
    out_json = OUTPUT_DIR / "exp35_results.json"
    out_json.write_text(json.dumps(results_json, indent=2, default=str))
    print(f"\n  Results saved: {out_json}")

    # ---------------------------------------------------------------------------
    # Write findings markdown
    # ---------------------------------------------------------------------------
    md_lines = [
        "# Exp35 — Multi-Strategy Ensemble Findings",
        "",
        "## Setup",
        "",
        "| Config | Description |",
        "|--------|-------------|",
        "| A | Production current (recovery_mode=True, inst_threshold=0.03, pos=0.08, max=16) |",
        "| B | Production WITHOUT V-recovery (recovery_mode=False, otherwise same) |",
        "| C | t40_ml1 baseline: composite_gate=True, threshold=40, ml_confirm=True, pos=0.06, max=12 |",
        "",
        "**Ensemble:** avg(eq_A, eq_B, eq_C) with each curve rebased to 100 at window start.",
        "",
    ]

    for wname, wstart, wend in WINDOWS:
        md_lines += [
            f"## Window {wname} ({wstart} → {wend})",
            "",
            "| Config | Sharpe | CAGR | MDD | Calmar |",
            "|--------|--------|------|-----|--------|",
        ]
        for lbl in ["A", "B", "C", "ENS"]:
            d = all_results[wname][lbl]
            md_lines.append(
                f"| {lbl} | {d['sharpe']:.3f} | {d['cagr']*100:.1f}% "
                f"| {d['mdd']*100:.1f}% | {d['calmar']:.2f} |"
            )
        md_lines.append("")

    md_lines += [
        "## Pooled Summary (W2 + W3 + W6)",
        "",
        "| Config | Mean Sharpe | Std Sharpe | Min | Max |",
        "|--------|-------------|------------|-----|-----|",
    ]
    for lbl in ["A", "B", "C", "ENS"]:
        p = pooled[lbl]
        std_s = f"{p['std_sharpe']:.3f}" if not math.isnan(p["std_sharpe"]) else "N/A"
        md_lines.append(
            f"| {lbl} | {p['mean_sharpe']:.3f} | {std_s} "
            f"| {p['min_sharpe']:.3f} | {p['max_sharpe']:.3f} |"
        )

    md_lines += [
        "",
        "## Verdict",
        "",
        f"**{verdict}**",
        "",
        f"- Best single-config pooled Sharpe: {best_single_sharpe:.3f}",
        f"- Ensemble pooled Sharpe: {ens_sharpe:.3f}",
        f"- Sharpe gap: {sharpe_gap_pct*100:.1f}% (promote threshold: <=5%)",
        f"- Best single Sharpe std: {best_std:.3f}",
        f"- Ensemble Sharpe std: {ens_std:.3f}",
        f"- Sharpe variance reduced by ensemble: {std_reduced}",
        "",
        "## Recommended Exp36",
        "",
        exp36_rec,
        "",
    ]

    out_md = OUTPUT_DIR / "exp35_findings.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"  Findings saved: {out_md}")

    print(f"\n=== EXP35 COMPLETE: verdict={verdict} ===\n")
    return results_json


if __name__ == "__main__":
    main()
