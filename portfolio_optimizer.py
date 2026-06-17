"""Multi-strategy portfolio optimizer.

Combines production strategy + form4 insider sleeve + SPY buy-and-hold via
mean-variance optimization. Sweeps an efficient frontier across target
volatilities and reports recommended weights.

Inputs (defaults under output/):
    - production_path: parquet with daily equity for the production strategy
      (e.g. output/exp_inst_threshold_030_W6_eq.parquet, column 'equity').
    - sleeve_path: parquet with daily equity for the form4 sleeve
      (output/form4_sleeve_120_12_05_eq.parquet, column 'equity').
    - spy_path: parquet with daily SPY price (output/form4_sleeve_spy_cache.parquet).

Outputs:
    - output/portfolio_optimizer_report.md
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252
DEFAULT_OUTPUT = Path("output")
DEFAULT_VOL_TARGETS = (0.10, 0.12, 0.15)
STRATEGY_LABELS = ("production", "form4_sleeve", "spy_buyhold")


@dataclass
class OptimizerInputs:
    production_path: Path = DEFAULT_OUTPUT / "exp_inst_threshold_030_W6_eq.parquet"
    sleeve_path: Path = DEFAULT_OUTPUT / "form4_sleeve_120_12_05_eq.parquet"
    spy_path: Path = DEFAULT_OUTPUT / "form4_sleeve_spy_cache.parquet"


def _read_price_series(path: Path, prefer_col: str | None = None) -> pd.Series:
    df = pd.read_parquet(path)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.to_datetime(df.index)
    if prefer_col and prefer_col in df.columns:
        s = df[prefer_col]
    else:
        s = df.iloc[:, 0]
    s = s.astype(float).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s


def load_returns(inputs: OptimizerInputs | None = None) -> pd.DataFrame:
    """Load aligned daily simple returns across the three strategies.

    Empty rows where all strategies are flat are dropped to avoid biasing
    covariance toward warm-up days.
    """
    inp = inputs or OptimizerInputs()
    prod = _read_price_series(inp.production_path, prefer_col="equity")
    sleeve = _read_price_series(inp.sleeve_path, prefer_col="equity")
    spy = _read_price_series(inp.spy_path, prefer_col="SPY")
    aligned = pd.concat(
        [prod.rename("production"), sleeve.rename("form4_sleeve"), spy.rename("spy_buyhold")],
        axis=1,
    ).dropna()
    rets = aligned.pct_change().dropna()
    rets = rets.loc[(rets != 0).any(axis=1)]
    return rets


def compute_moments(returns: pd.DataFrame, annualize: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """Return (mean, cov). Annualized by default (252 trading days)."""
    if returns.empty:
        raise ValueError("returns frame is empty")
    mean = returns.mean()
    cov = returns.cov()
    if annualize:
        mean = mean * TRADING_DAYS
        cov = cov * TRADING_DAYS
    return mean, cov


def _portfolio_stats(weights: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> tuple[float, float, float]:
    ret = float(weights @ mean)
    var = float(weights @ cov @ weights)
    vol = float(np.sqrt(max(var, 0.0)))
    sharpe = ret / vol if vol > 1e-12 else 0.0
    return ret, vol, sharpe


def _bounds(n: int, weight_cap: float | None) -> list[tuple[float, float]]:
    upper = weight_cap if weight_cap is not None else 1.0
    if not 0.0 < upper <= 1.0:
        raise ValueError(f"weight_cap must be in (0, 1], got {weight_cap}")
    return [(0.0, upper)] * n


def optimize_max_sharpe(
    mean: pd.Series,
    cov: pd.DataFrame,
    weight_cap: float | None = None,
) -> dict:
    """Maximize Sharpe ratio under sum=1, w>=0 (and optional per-asset cap)."""
    n = len(mean)
    m = mean.to_numpy()
    c = cov.to_numpy()

    def neg_sharpe(w: np.ndarray) -> float:
        _, vol, sharpe = _portfolio_stats(w, m, c)
        if vol <= 1e-12:
            return 1e6
        return -sharpe

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        neg_sharpe, w0, method="SLSQP",
        bounds=_bounds(n, weight_cap), constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500},
    )
    w = res.x
    ret, vol, sharpe = _portfolio_stats(w, m, c)
    return {
        "weights": pd.Series(w, index=mean.index),
        "expected_return": ret,
        "expected_vol": vol,
        "sharpe": sharpe,
        "success": bool(res.success),
    }


def optimize_target_vol(
    mean: pd.Series,
    cov: pd.DataFrame,
    target_vol: float,
    weight_cap: float | None = None,
) -> dict:
    """Maximize expected return subject to portfolio vol <= target_vol.

    Inequality lets the optimizer choose a less-risky portfolio when the
    target is above the minimum achievable; suitable for an efficient
    frontier sweep.
    """
    if target_vol <= 0:
        raise ValueError(f"target_vol must be > 0, got {target_vol}")
    n = len(mean)
    m = mean.to_numpy()
    c = cov.to_numpy()

    def neg_ret(w: np.ndarray) -> float:
        return -float(w @ m)

    def vol_slack(w: np.ndarray) -> float:
        return target_vol - float(np.sqrt(max(w @ c @ w, 0.0)))

    constraints = (
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": vol_slack},
    )
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        neg_ret, w0, method="SLSQP",
        bounds=_bounds(n, weight_cap), constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500},
    )
    w = res.x
    ret, vol, sharpe = _portfolio_stats(w, m, c)
    return {
        "weights": pd.Series(w, index=mean.index),
        "expected_return": ret,
        "expected_vol": vol,
        "sharpe": sharpe,
        "target_vol": target_vol,
        "vol_binding": vol >= target_vol - 1e-4,
        "success": bool(res.success),
    }


def efficient_frontier(
    mean: pd.Series,
    cov: pd.DataFrame,
    vol_targets: Iterable[float],
    weight_cap: float | None = None,
) -> list[dict]:
    return [optimize_target_vol(mean, cov, v, weight_cap=weight_cap) for v in vol_targets]


def sensitivity_analysis(
    returns: pd.DataFrame,
    vol_target: float,
    n_iter: int = 50,
    block_size: int = 21,
    weight_cap: float | None = None,
    seed: int = 7,
) -> pd.DataFrame:
    """Block-bootstrap weight stability for a given vol target.

    Resamples contiguous 21-day (~1mo) blocks to preserve serial structure,
    re-fits the target-vol optimizer, and returns a DataFrame of weights.
    """
    rng = np.random.default_rng(seed)
    n_obs = len(returns)
    if n_obs <= block_size:
        raise ValueError("not enough observations for block bootstrap")
    n_blocks = max(1, n_obs // block_size)
    samples = []
    for _ in range(n_iter):
        starts = rng.integers(0, n_obs - block_size, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])
        sample = returns.iloc[idx]
        m, c = compute_moments(sample)
        try:
            r = optimize_target_vol(m, c, vol_target, weight_cap=weight_cap)
            samples.append(r["weights"])
        except Exception:
            continue
    if not samples:
        raise RuntimeError("sensitivity_analysis: all bootstrap fits failed")
    return pd.DataFrame(samples).reset_index(drop=True)


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _fmt_weight_row(weights: pd.Series) -> str:
    return " | ".join(_fmt_pct(weights.get(k, 0.0)) for k in STRATEGY_LABELS)


def build_report(
    returns: pd.DataFrame,
    mean: pd.Series,
    cov: pd.DataFrame,
    max_sharpe: dict,
    frontier: Sequence[dict],
    sensitivity: dict[float, pd.DataFrame] | None = None,
    weight_cap: float | None = None,
) -> str:
    n_obs = len(returns)
    start, end = returns.index.min().date(), returns.index.max().date()
    lines: list[str] = []
    lines.append("# Multi-Strategy Portfolio Optimizer")
    lines.append("")
    lines.append(f"- Window: {start} - {end} ({n_obs} trading days)")
    lines.append(f"- Strategies: {', '.join(STRATEGY_LABELS)}")
    lines.append(f"- Weight cap: {('none' if weight_cap is None else _fmt_pct(weight_cap))}")
    lines.append("")
    lines.append("## Per-strategy stand-alone stats (annualized)")
    lines.append("")
    lines.append("| Strategy | Mean | Vol | Sharpe |")
    lines.append("|---|---|---|---|")
    diag = np.sqrt(np.diag(cov.to_numpy()))
    for i, k in enumerate(STRATEGY_LABELS):
        mu = mean[k]
        vol = float(diag[i])
        sharpe = mu / vol if vol > 1e-12 else 0.0
        lines.append(f"| {k} | {_fmt_pct(mu)} | {_fmt_pct(vol)} | {sharpe:.2f} |")
    lines.append("")
    corr = returns.corr()
    lines.append("## Pairwise correlation (daily returns)")
    lines.append("")
    lines.append("| | " + " | ".join(STRATEGY_LABELS) + " |")
    lines.append("|---|" + "|".join(["---"] * len(STRATEGY_LABELS)) + "|")
    for k in STRATEGY_LABELS:
        row = " | ".join(f"{corr.loc[k, j]:.2f}" for j in STRATEGY_LABELS)
        lines.append(f"| {k} | {row} |")
    lines.append("")
    lines.append("## Tangency (max-Sharpe) portfolio")
    lines.append("")
    lines.append(f"- Expected return: {_fmt_pct(max_sharpe['expected_return'])}")
    lines.append(f"- Expected vol:    {_fmt_pct(max_sharpe['expected_vol'])}")
    lines.append(f"- Sharpe:          {max_sharpe['sharpe']:.2f}")
    lines.append("")
    lines.append("| " + " | ".join(STRATEGY_LABELS) + " |")
    lines.append("|" + "|".join(["---"] * len(STRATEGY_LABELS)) + "|")
    lines.append(f"| {_fmt_weight_row(max_sharpe['weights'])} |")
    lines.append("")
    lines.append("## Efficient frontier (target-vol sweep)")
    lines.append("")
    lines.append("| Target vol | Realized vol | Expected return | Sharpe | "
                 + " | ".join(STRATEGY_LABELS) + " |")
    lines.append("|" + "|".join(["---"] * (4 + len(STRATEGY_LABELS))) + "|")
    for r in frontier:
        lines.append(
            f"| {_fmt_pct(r['target_vol'])} | {_fmt_pct(r['expected_vol'])} | "
            f"{_fmt_pct(r['expected_return'])} | {r['sharpe']:.2f} | "
            f"{_fmt_weight_row(r['weights'])} |"
        )
    lines.append("")
    if sensitivity:
        lines.append("## Sensitivity (block-bootstrap weight stability)")
        lines.append("")
        for vt, df in sensitivity.items():
            mean_w = df.mean()
            std_w = df.std(ddof=1)
            lines.append(f"### Target vol {_fmt_pct(vt)}  (n_iter={len(df)})")
            lines.append("")
            lines.append("| Strategy | Mean weight | Std weight |")
            lines.append("|---|---|---|")
            for k in STRATEGY_LABELS:
                lines.append(f"| {k} | {_fmt_pct(mean_w.get(k, 0.0))} | "
                             f"{_fmt_pct(std_w.get(k, 0.0))} |")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run(
    inputs: OptimizerInputs | None = None,
    vol_targets: Sequence[float] = DEFAULT_VOL_TARGETS,
    weight_cap: float | None = None,
    report_path: Path | None = None,
    sensitivity_iters: int = 50,
) -> dict:
    """End-to-end: load -> optimize -> write report.

    Returns the structured result dict; the markdown report is written to
    report_path (default output/portfolio_optimizer_report.md).
    """
    returns = load_returns(inputs)
    mean, cov = compute_moments(returns)
    max_sharpe = optimize_max_sharpe(mean, cov, weight_cap=weight_cap)
    frontier = efficient_frontier(mean, cov, vol_targets, weight_cap=weight_cap)
    sensitivity: dict[float, pd.DataFrame] = {}
    if sensitivity_iters > 0:
        for vt in vol_targets:
            try:
                sensitivity[vt] = sensitivity_analysis(
                    returns, vt, n_iter=sensitivity_iters, weight_cap=weight_cap,
                )
            except Exception:
                continue
    report = build_report(returns, mean, cov, max_sharpe, frontier, sensitivity, weight_cap)
    out = report_path or DEFAULT_OUTPUT / "portfolio_optimizer_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="ascii")
    return {
        "returns": returns,
        "mean": mean,
        "cov": cov,
        "max_sharpe": max_sharpe,
        "frontier": frontier,
        "sensitivity": sensitivity,
        "report_path": out,
    }


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--production", type=Path,
                   default=OptimizerInputs.production_path)
    p.add_argument("--sleeve", type=Path,
                   default=OptimizerInputs.sleeve_path)
    p.add_argument("--spy", type=Path,
                   default=OptimizerInputs.spy_path)
    p.add_argument("--vol-targets", type=float, nargs="+",
                   default=list(DEFAULT_VOL_TARGETS))
    p.add_argument("--weight-cap", type=float, default=None,
                   help="Per-asset cap in (0, 1], e.g. 0.6")
    p.add_argument("--report", type=Path,
                   default=DEFAULT_OUTPUT / "portfolio_optimizer_report.md")
    p.add_argument("--sensitivity-iters", type=int, default=50)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    inputs = OptimizerInputs(
        production_path=args.production,
        sleeve_path=args.sleeve,
        spy_path=args.spy,
    )
    result = run(
        inputs=inputs,
        vol_targets=args.vol_targets,
        weight_cap=args.weight_cap,
        report_path=args.report,
        sensitivity_iters=args.sensitivity_iters,
    )
    summary = {
        "report_path": str(result["report_path"]),
        "max_sharpe": {
            "sharpe": round(result["max_sharpe"]["sharpe"], 3),
            "weights": {k: round(float(v), 4)
                        for k, v in result["max_sharpe"]["weights"].items()},
        },
        "frontier": [
            {
                "target_vol": r["target_vol"],
                "expected_vol": round(r["expected_vol"], 4),
                "expected_return": round(r["expected_return"], 4),
                "sharpe": round(r["sharpe"], 3),
                "weights": {k: round(float(v), 4) for k, v in r["weights"].items()},
            }
            for r in result["frontier"]
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
