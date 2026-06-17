"""
Backtest overfitting diagnostics.

deflated_sharpe  — Bailey & Lopez de Prado (2014)
                   Adjusts Sharpe for multiple-testing bias from skew/kurtosis.
combinatorially_symmetric_cv — Bailey-Borwein-Lopez de Prado-Zhu (2017)
                   Probability of Backtest Overfitting via CSCV.

Both functions are pure numpy/scipy — no I/O, no state.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Optional

import numpy as np
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649
TRADING_DAYS = 252


def deflated_sharpe(
    sharpe: float,
    T: int,
    n_trials: int,
    skew: float,
    kurt: float,
) -> dict:
    """
    Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    Adjusts for the multiple-testing bias introduced by selecting the best
    strategy from n_trials candidates.  Sharpe is annualized; internally
    converted to per-period using TRADING_DAYS=252.

    Args:
        sharpe:   Annualized Sharpe ratio of the selected strategy.
        T:        Number of daily return observations.
        n_trials: Number of strategy variants evaluated before selection.
                  Use 1 to skip the multiple-testing penalty (collapses to
                  standard SR significance test against SR*=0).
        skew:     Skewness of daily returns.
        kurt:     Excess kurtosis (Fisher convention; Gaussian = 0).

    Returns dict:
        sr_observed_ann   — input Sharpe (annualized)
        sr_star_ann       — expected max SR under null (annualized)
        dsr_z             — test statistic
        p_value           — P(strategy edge is selection noise)
        n_trials, T, skew, kurt — inputs echoed back
    """
    if T < 2:
        raise ValueError("T must be >= 2")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")

    sr_daily = sharpe / math.sqrt(TRADING_DAYS)

    # SR* = expected max SR under null of zero true edge.
    # V_SR uses the analytical estimator: Var(SR_hat) ~ (1 + SR^2/2) / T
    # (standard result for iid normal; skew/kurt enter only in the denominator).
    # When n_trials == 1, SR* = 0 (no multiple-testing penalty).
    if n_trials == 1:
        sr_star_daily = 0.0
    else:
        v_sr = (1.0 + sr_daily ** 2 / 2.0) / T
        sd_sr = math.sqrt(v_sr)
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr_star_daily = sd_sr * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    sr_star_ann = sr_star_daily * math.sqrt(TRADING_DAYS)

    # Test statistic — corrected for non-normality (skew, kurt).
    # kurt here is excess kurtosis; BLP formula uses raw kurtosis = kurt + 3.
    kurt_raw = kurt + 3.0
    denom_sq = 1.0 - skew * sr_daily + (kurt_raw - 1.0) / 4.0 * sr_daily ** 2
    denom_sq = max(denom_sq, 1e-12)
    z_stat = (sr_daily - sr_star_daily) * math.sqrt(T - 1) / math.sqrt(denom_sq)
    p_val = 1.0 - float(norm.cdf(z_stat))

    return {
        "sr_observed_ann": round(sharpe, 4),
        "sr_star_ann": round(sr_star_ann, 4),
        "dsr_z": round(z_stat, 4),
        "p_value": round(p_val, 6),
        "n_trials": int(n_trials),
        "T": int(T),
        "skew": round(float(skew), 4),
        "kurt": round(float(kurt), 4),
    }


def combinatorially_symmetric_cv(
    returns_matrix: np.ndarray,
    num_partitions: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """
    Probability of Backtest Overfitting via CSCV
    (Bailey-Borwein-Lopez de Prado-Zhu 2017).

    For each of C(S, S/2) splits of S sub-blocks into IS and OOS halves:
    - pick the strategy with best IS Sharpe
    - measure its rank in OOS Sharpes
    - PBO = P(OOS rank < median)

    High PBO (>0.5) means in-sample winner reliably underperforms OOS —
    evidence of overfitting.  Low PBO (<0.3) means the IS-best tends to
    stay near the top OOS — edge is likely real.

    Args:
        returns_matrix: Shape (T, M) — T periods x M strategy return series.
        num_partitions: S, number of disjoint sub-blocks (rounded up to even).
        rng:            Optional numpy Generator for reproducibility.

    Returns dict:
        pbo          — fraction of splits where IS winner underperforms OOS median
        n_splits     — number of valid IS/OOS splits evaluated
        logit_mean   — mean logit of OOS rank fraction (diagnostic)
        logit_std    — std of logit
        m_strategies — M
        s_blocks     — S used
    """
    if rng is None:
        rng = np.random.default_rng(42)

    arr = np.asarray(returns_matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError("returns_matrix must be 2D (T x M)")
    T, M = arr.shape
    if M < 2:
        raise ValueError("Need at least 2 strategies (M >= 2)")

    S = num_partitions if num_partitions % 2 == 0 else num_partitions + 1
    if T < S:
        raise ValueError(f"T={T} must be >= num_partitions={S}")

    rows_per = T // S
    blocks = [arr[i * rows_per:(i + 1) * rows_per] for i in range(S)]

    def _sr(r: np.ndarray) -> float:
        if r.size < 2:
            return float("nan")
        std = float(r.std(ddof=1))
        return float(r.mean() / std * math.sqrt(TRADING_DAYS)) if std > 0 else float("nan")

    all_pairs = list(combinations(range(S), S // 2))
    if len(all_pairs) > 5000:
        idx_sample = rng.choice(len(all_pairs), 5000, replace=False)
        all_pairs = [all_pairs[int(i)] for i in idx_sample]

    logits: list[float] = []
    for is_idx in all_pairs:
        oos_idx = [i for i in range(S) if i not in is_idx]
        is_data = np.vstack([blocks[i] for i in is_idx])
        oos_data = np.vstack([blocks[i] for i in oos_idx])

        is_sr = np.array([_sr(is_data[:, k]) for k in range(M)])
        oos_sr = np.array([_sr(oos_data[:, k]) for k in range(M)])

        if np.all(np.isnan(is_sr)):
            continue
        best = int(np.nanargmax(is_sr))
        oos_rank = int(np.sum(oos_sr < oos_sr[best]))
        frac = float(np.clip((oos_rank + 0.5) / M, 1e-6, 1.0 - 1e-6))
        logits.append(math.log(frac / (1.0 - frac)))

    if not logits:
        return {
            "pbo": float("nan"),
            "n_splits": 0,
            "logit_mean": float("nan"),
            "logit_std": float("nan"),
            "m_strategies": int(M),
            "s_blocks": int(S),
        }

    logits_arr = np.array(logits)
    return {
        "pbo": round(float((logits_arr < 0).mean()), 4),
        "n_splits": int(len(logits_arr)),
        "logit_mean": round(float(logits_arr.mean()), 4),
        "logit_std": round(float(logits_arr.std()), 4),
        "m_strategies": int(M),
        "s_blocks": int(S),
    }
