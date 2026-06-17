"""
Experiment 19 — Bootstrap CI + Deflated Sharpe Ratio.

Question: After multiple-testing adjustment, is exp8/exp11 winner's edge over SPY
statistically real, or selection bias?

Methodology:
  1) Re-run winner config over exp11's 6 windows, capturing daily equity.
  2) Circular block bootstrap (Politis-Romano, block_size=20) -> 95% CI on Sharpe,
     pooled Sharpe across windows, and alpha (strategy - SPY excess return).
  3) Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) with N = trials in the
     search process that produced the winner.
  4) PBO via CSCV (Bailey-Borwein-Lopez de Prado-Zhu 2017) on exp8's 14 in-sample
     cells across S=16 sub-blocks of the in-sample window.
  5) Synthesize: real / fragile / unclear.

Outputs:
  output/exp19_results.json   — all numbers
  output/exp19_findings.md    — narrative + verdict
"""

from __future__ import annotations

import json
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from scipy.stats import norm

from strategy_backtest import BacktestConfig, run_strategy_backtest

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

RNG = np.random.default_rng(42)
TRADING_DAYS = 252
BLOCK_SIZE = 20         # ~ 1 trading month, per Politis-Romano heuristic
N_BOOTSTRAP = 1000
EULER_MASCHERONI = 0.5772156649

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

WINDOWS = [
    ("W1", "2015-01-01", "2018-01-01", "grind-up bull, low vol"),
    ("W2", "2017-01-01", "2020-01-01", "bull + Q4-2018 vol spike"),
    ("W3", "2019-01-01", "2022-01-01", "COVID crash + V recovery"),
    ("W4", "2020-01-01", "2023-01-01", "recovery + 2022 rate shock"),
    ("W5", "2021-01-01", "2024-01-01", "rate shock + AI rally"),
    ("W6", "2022-04-01", "2025-04-01", "rate shock + AI rally (OOS)"),
]

WINNER_CFG = dict(
    max_positions=16,
    position_size_pct=0.08,
    enable_composite_gate=False,
    enable_ml_confirm=False,
    enable_real_inst_score=True,
    inst_supports_buy_threshold=0.03,
)


# ───────────────────────────────────────────────────────────────────────────
# 1. Run backtests + fetch SPY
# ───────────────────────────────────────────────────────────────────────────

def fetch_spy_returns(start: str, end: str) -> pd.Series:
    spy = yf.Ticker("SPY").history(start=start, end=end, auto_adjust=True)
    if spy.empty:
        raise RuntimeError(f"SPY empty for {start}..{end}")
    px = spy["Close"]
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    return px.pct_change().dropna()


def run_window(label: str, start: str, end: str) -> dict:
    cache = OUTPUT_DIR / f"exp19_eq_{label}.parquet"
    if cache.exists():
        print(f"  [cache] reusing {cache.name}")
        eq = pd.read_parquet(cache)["equity"]
        eq.index = pd.to_datetime(eq.index)
    else:
        t0 = time.time()
        cfg = BacktestConfig(
            start_date=start, end_date=end,
            universe=UNIVERSE,
            label=f"exp19_{label}",
            **WINNER_CFG,
        )
        res = run_strategy_backtest(cfg)
        eq = res.equity_curve
        eq.index = pd.to_datetime(eq.index).tz_localize(None).normalize()
        eq.name = "equity"
        eq.to_frame().to_parquet(cache)
        print(f"  ran in {time.time()-t0:.1f}s, n={len(eq)}")

    strat_ret = eq.pct_change().dropna()

    spy_cache = OUTPUT_DIR / f"exp19_spy_{label}.parquet"
    if spy_cache.exists():
        spy_ret = pd.read_parquet(spy_cache)["spy_ret"]
        spy_ret.index = pd.to_datetime(spy_ret.index)
    else:
        spy_ret = fetch_spy_returns(start, end)
        spy_ret.name = "spy_ret"
        spy_ret.to_frame().to_parquet(spy_cache)

    # Align
    common = strat_ret.index.intersection(spy_ret.index)
    strat_ret = strat_ret.loc[common]
    spy_ret = spy_ret.loc[common]

    return {
        "label": label,
        "start": start,
        "end": end,
        "strat_ret": strat_ret,
        "spy_ret": spy_ret,
    }


# ───────────────────────────────────────────────────────────────────────────
# 2. Bootstrap (circular block, Politis-Romano)
# ───────────────────────────────────────────────────────────────────────────

def sharpe(r: np.ndarray, periods: int = TRADING_DAYS) -> float:
    if r.size < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * math.sqrt(periods))


def circular_block_indices(n: int, block: int, rng) -> np.ndarray:
    """Return indices of one circular block bootstrap resample of length n."""
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=n_blocks)
    idx = np.empty(n_blocks * block, dtype=np.int64)
    for i, s in enumerate(starts):
        idx[i * block:(i + 1) * block] = (s + np.arange(block)) % n
    return idx[:n]


def bootstrap_sharpe_ci(r: np.ndarray, block: int = BLOCK_SIZE,
                        n_boot: int = N_BOOTSTRAP, alpha: float = 0.05,
                        rng=None) -> dict:
    rng = rng or RNG
    n = r.size
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = circular_block_indices(n, block, rng)
        boots[b] = sharpe(r[idx])
    boots = boots[~np.isnan(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {
        "sharpe": sharpe(r),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "boot_mean": float(boots.mean()),
        "boot_std": float(boots.std()),
        "n": int(n),
    }


def bootstrap_alpha_ci(strat: np.ndarray, spy: np.ndarray,
                       block: int = BLOCK_SIZE, n_boot: int = N_BOOTSTRAP,
                       alpha: float = 0.05, rng=None) -> dict:
    """Bootstrap CI on annualized mean(strat - spy) [Excess return alpha]."""
    rng = rng or RNG
    diff = strat - spy
    n = diff.size
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = circular_block_indices(n, block, rng)
        boots[b] = diff[idx].mean()
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {
        "alpha_daily_mean": float(diff.mean()),
        "alpha_ann": float(diff.mean() * TRADING_DAYS),
        "alpha_ci_lo_ann": float(lo * TRADING_DAYS),
        "alpha_ci_hi_ann": float(hi * TRADING_DAYS),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "n": int(n),
    }


# ───────────────────────────────────────────────────────────────────────────
# 3. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
# ───────────────────────────────────────────────────────────────────────────

def deflated_sharpe(sr_observed: float, sr_variance: float, n_trials: int,
                    skew: float, kurt: float, t: int) -> dict:
    """
    DSR (annualized Sharpe inputs).

    SR* = E[max{SR_n}] under null of zero true SR:
        SR* ≈ sqrt(V_SR) * ( (1-γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e)) )
    where V_SR = variance of the trial SRs, γ = Euler-Mascheroni.

    Then DSR test statistic:
        z = (SR - SR*) * sqrt(T-1) / sqrt(1 - skew*SR + (kurt-1)/4 * SR^2)
        p = 1 - Φ(z)

    SR inputs are *per-period* (annualized -> divide by sqrt(252) before passing,
    OR keep annualized but use T = number of years; we use annualized + T_years
    convention common in BLP papers).
    """
    if n_trials < 2:
        return {"error": "need N >= 2 trials"}
    v_sr = max(sr_variance, 1e-12)
    sd_sr = math.sqrt(v_sr)
    z1 = norm.ppf(1 - 1.0 / n_trials)
    z2 = norm.ppf(1 - 1.0 / (n_trials * math.e))
    sr_star = sd_sr * ((1 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    denom_sq = 1.0 - skew * sr_observed + (kurt - 1.0) / 4.0 * sr_observed ** 2
    denom_sq = max(denom_sq, 1e-12)
    z_stat = (sr_observed - sr_star) * math.sqrt(t - 1) / math.sqrt(denom_sq)
    p = 1.0 - norm.cdf(z_stat)
    return {
        "sr_observed": sr_observed,
        "sr_star_null_max": sr_star,
        "v_sr": v_sr,
        "z": z_stat,
        "p_value": p,
        "n_trials": n_trials,
        "skew": skew,
        "kurt": kurt,
        "t_periods": t,
    }


# ───────────────────────────────────────────────────────────────────────────
# 4. Probability of Backtest Overfitting (CSCV) — on exp8 in-sample
# ───────────────────────────────────────────────────────────────────────────

def cscv_pbo(returns_matrix: np.ndarray, s: int = 16,
             rng=None) -> dict:
    """
    Bailey-Borwein-Lopez de Prado-Zhu (2017) Combinatorially Symmetric CV.

    returns_matrix: shape (T, M) of daily returns; M strategies, T periods.
    s: number of disjoint sub-blocks (must be even).

    For each combination of s/2 sub-blocks as IS, the remaining s/2 form OOS.
    Best strategy by IS Sharpe -> check its rank in OOS Sharpes.
    PBO = P(OOS rank < median).
    """
    rng = rng or RNG
    t, m = returns_matrix.shape
    if s % 2:
        s += 1
    rows_per_block = t // s
    blocks = [returns_matrix[i * rows_per_block:(i + 1) * rows_per_block]
              for i in range(s)]

    pairs = list(combinations(range(s), s // 2))
    if len(pairs) > 5000:
        pairs = [pairs[i] for i in rng.choice(len(pairs), 5000, replace=False)]

    logits = []
    for is_idx in pairs:
        oos_idx = [i for i in range(s) if i not in is_idx]
        is_data = np.vstack([blocks[i] for i in is_idx])
        oos_data = np.vstack([blocks[i] for i in oos_idx])

        is_sr = np.array([sharpe(is_data[:, k]) for k in range(m)])
        oos_sr = np.array([sharpe(oos_data[:, k]) for k in range(m)])

        if np.all(np.isnan(is_sr)):
            continue
        best_is = int(np.nanargmax(is_sr))
        # OOS rank of the IS-best (0 = worst, m-1 = best)
        oos_rank = int(np.sum(oos_sr < oos_sr[best_is]))
        rank_frac = (oos_rank + 0.5) / m   # add 1/2 to avoid log(0/1)
        rank_frac = min(max(rank_frac, 1e-6), 1 - 1e-6)
        logits.append(math.log(rank_frac / (1 - rank_frac)))

    logits = np.array(logits)
    pbo = float((logits < 0).mean())
    return {
        "pbo": pbo,
        "n_splits": int(len(logits)),
        "logit_mean": float(logits.mean()),
        "logit_std": float(logits.std()),
        "m_strategies": int(m),
        "s_blocks": int(s),
    }


# ───────────────────────────────────────────────────────────────────────────
# 5. Driver
# ───────────────────────────────────────────────────────────────────────────

def step1_run_windows():
    print("\n[STEP 1] Running 6 windows + fetching SPY")
    rows = []
    for w, start, end, regime in WINDOWS:
        print(f" {w} {start}..{end}")
        rows.append(run_window(w, start, end))
    return rows


def step2_per_window_stats(rows: list[dict]) -> list[dict]:
    print("\n[STEP 2] Per-window Sharpe + alpha CIs (bootstrap)")
    results = []
    for r in rows:
        s = r["strat_ret"].values
        b = r["spy_ret"].values
        strat_sr = bootstrap_sharpe_ci(s, rng=np.random.default_rng(42))
        spy_sr = bootstrap_sharpe_ci(b, rng=np.random.default_rng(42))
        alpha = bootstrap_alpha_ci(s, b, rng=np.random.default_rng(42))
        sharpe_alpha = strat_sr["sharpe"] - spy_sr["sharpe"]
        skew = float(stats.skew(s))
        kurt = float(stats.kurtosis(s, fisher=False))   # raw kurt (3 = normal)
        results.append({
            "label": r["label"],
            "start": r["start"],
            "end": r["end"],
            "n_days": int(s.size),
            "strat": strat_sr,
            "spy": spy_sr,
            "sharpe_alpha": sharpe_alpha,
            "alpha_excess": alpha,
            "skew": skew,
            "kurt": kurt,
        })
        print(f"  {r['label']}: SR={strat_sr['sharpe']:.2f} "
              f"[{strat_sr['ci_lo']:.2f},{strat_sr['ci_hi']:.2f}]  "
              f"SPY={spy_sr['sharpe']:.2f}  "
              f"alpha_ann={alpha['alpha_ann']*100:.2f}% "
              f"[{alpha['alpha_ci_lo_ann']*100:.2f},{alpha['alpha_ci_hi_ann']*100:.2f}]"
              f"{'  EXCL_0' if alpha['excludes_zero'] else ''}")
    return results


def step3_pooled_and_dsr(rows: list[dict], per_window: list[dict]) -> dict:
    print("\n[STEP 3] Pooled bootstrap + Deflated Sharpe Ratio")

    # Pool daily excess returns across all windows (with embargo / no overlap)
    # Windows overlap, so we concatenate disjoint pieces or just stack raw -
    # for pooled Sharpe we stack daily series (treat as separate samples).
    strat_all = np.concatenate([r["strat_ret"].values for r in rows])
    spy_all = np.concatenate([r["spy_ret"].values for r in rows])

    pooled_strat = bootstrap_sharpe_ci(strat_all)
    pooled_spy = bootstrap_sharpe_ci(spy_all)
    pooled_alpha = bootstrap_alpha_ci(strat_all, spy_all)
    pooled_skew = float(stats.skew(strat_all))
    pooled_kurt = float(stats.kurtosis(strat_all, fisher=False))

    # ── DSR inputs ──
    # N_trials = # of distinct configs explored before picking winner
    #   exp1 grid (composite × ml × inst_threshold): ~25 cells
    #   exp8 grid (inst × ml): 14 cells
    #   exp11 walk-forward: 6 windows  -> 6 evaluations
    #   plus exp2,3,5,6,7,10,12,13,14 each tested  ~5-15 configs
    # Conservative estimate: ~80 distinct (param, dataset) trials evaluated
    # for in-sample Sharpe before promotion.
    N_TRIALS = 80

    # V_SR: variance of trial Sharpes across the 14 exp8 in-sample cells
    # (the actual selection step). This is the canonical BLP V_SR input.
    sr_trial = []
    for fname in (OUTPUT_DIR.glob("exp8_*.json")):
        try:
            d = json.load(open(fname))
            sr_trial.append(d.get("metrics", {}).get("sharpe"))
        except Exception:
            pass
    sr_trial = np.array([x for x in sr_trial if x is not None], dtype=float)
    v_sr_trials = float(sr_trial.var(ddof=1)) if sr_trial.size > 1 else 0.25

    # Per-window DSR (annualized Sharpe, T = n_days)
    per_window_dsr = []
    for pw in per_window:
        sr = pw["strat"]["sharpe"]
        # Daily SR for DSR moments
        sr_daily = sr / math.sqrt(TRADING_DAYS)
        # V_SR also rescaled (variance scales with periods)
        v_sr_daily = v_sr_trials / TRADING_DAYS
        dsr = deflated_sharpe(
            sr_observed=sr_daily,
            sr_variance=v_sr_daily,
            n_trials=N_TRIALS,
            skew=pw["skew"],
            kurt=pw["kurt"],
            t=pw["n_days"],
        )
        per_window_dsr.append({"label": pw["label"], **dsr})
        print(f"  {pw['label']} DSR: z={dsr['z']:.2f}  p={dsr['p_value']:.4f}  "
              f"SR*={dsr['sr_star_null_max']*math.sqrt(TRADING_DAYS):.2f}/yr")

    # Pooled DSR
    sr_pooled_daily = pooled_strat["sharpe"] / math.sqrt(TRADING_DAYS)
    pooled_dsr = deflated_sharpe(
        sr_observed=sr_pooled_daily,
        sr_variance=v_sr_trials / TRADING_DAYS,
        n_trials=N_TRIALS,
        skew=pooled_skew,
        kurt=pooled_kurt,
        t=strat_all.size,
    )
    print(f"  POOLED DSR: z={pooled_dsr['z']:.2f}  p={pooled_dsr['p_value']:.4f}  "
          f"SR*={pooled_dsr['sr_star_null_max']*math.sqrt(TRADING_DAYS):.2f}/yr")

    return {
        "pooled_strat": pooled_strat,
        "pooled_spy": pooled_spy,
        "pooled_alpha": pooled_alpha,
        "pooled_skew": pooled_skew,
        "pooled_kurt": pooled_kurt,
        "v_sr_trials_ann": v_sr_trials,
        "n_trials": N_TRIALS,
        "exp8_trial_sharpes": sr_trial.tolist(),
        "per_window_dsr": per_window_dsr,
        "pooled_dsr": pooled_dsr,
    }


def step4_pbo() -> dict:
    """
    CSCV PBO on exp8 in-sample window (2022-04 to 2025-04) using 14 cells
    as candidate strategies.

    Since exp8 outputs don't have equity_curves, we approximate by re-running
    the 14 exp8 cells over the in-sample window and using their daily returns
    as the candidate-strategy matrix.
    """
    print("\n[STEP 4] PBO via CSCV on exp8 in-sample (14 cells)")
    cache = OUTPUT_DIR / "exp19_exp8_returns_matrix.parquet"
    if cache.exists():
        print(f"  [cache] reusing {cache.name}")
        df = pd.read_parquet(cache)
    else:
        # exp8 grid: inst ∈ {3,5,8,10,12,15,20}, ml ∈ {False, True} -> 14 cells
        configs = []
        for inst in [3, 5, 8, 10, 12, 15, 20]:
            for ml in [False, True]:
                configs.append((inst, ml))

        in_sample_start = "2022-04-01"
        in_sample_end = "2025-04-01"

        all_eq = {}
        for inst, ml in configs:
            label = f"inst{inst}_ml{int(ml)}"
            eq_cache = OUTPUT_DIR / f"exp19_exp8_{label}.parquet"
            if eq_cache.exists():
                print(f"  [cache] {label}")
                eq = pd.read_parquet(eq_cache)["equity"]
                eq.index = pd.to_datetime(eq.index)
            else:
                t0 = time.time()
                cfg = BacktestConfig(
                    start_date=in_sample_start, end_date=in_sample_end,
                    universe=UNIVERSE,
                    max_positions=16,
                    position_size_pct=0.08,
                    enable_composite_gate=False,
                    enable_ml_confirm=ml,
                    enable_real_inst_score=True,
                    inst_supports_buy_threshold=inst / 100.0,
                    label=f"exp19_pbo_{label}",
                )
                res = run_strategy_backtest(cfg)
                eq = res.equity_curve
                eq.index = pd.to_datetime(eq.index).tz_localize(None).normalize()
                eq.name = "equity"
                eq.to_frame().to_parquet(eq_cache)
                print(f"  {label}: {time.time()-t0:.1f}s")
            all_eq[label] = eq

        # Align to common index, return daily returns
        eq_df = pd.DataFrame(all_eq).sort_index()
        eq_df = eq_df.dropna(how="any")
        ret_df = eq_df.pct_change().dropna()
        ret_df.to_parquet(cache)
        df = ret_df

    print(f"  Returns matrix: {df.shape} (T x M)")
    pbo_res = cscv_pbo(df.values, s=16, rng=np.random.default_rng(42))
    print(f"  PBO = {pbo_res['pbo']:.3f}  (n_splits={pbo_res['n_splits']})")
    return pbo_res


def step5_verdict(per_window, pooled, pbo) -> dict:
    dsr = pooled["pooled_dsr"]
    alpha_ci = pooled["pooled_alpha"]
    # Verdict logic
    if dsr["p_value"] < 0.05 and alpha_ci["excludes_zero"] and pbo["pbo"] < 0.30:
        verdict = "REAL"
        v_str = ("Edge is statistically robust after multiple-testing adjustment: "
                 "DSR p<0.05, alpha CI excludes zero, PBO<30%.")
    elif dsr["p_value"] < 0.10 and alpha_ci["alpha_ann"] > 0 and pbo["pbo"] < 0.50:
        verdict = "FRAGILE_BUT_POSITIVE"
        v_str = ("Edge is suggestive but not air-tight: borderline DSR, alpha "
                 "positive but CI may straddle zero, PBO 30-50%. Promote with "
                 "caveats and continued OOS monitoring.")
    else:
        verdict = "FRAGILE_LIKELY_OVERFIT"
        v_str = ("Edge is consistent with selection bias: DSR fails 5% test, "
                 "alpha CI overlaps zero, or PBO>50%. Defer promotion or rely on "
                 "live OOS performance only.")
    return {"verdict": verdict, "explanation": v_str}


def main():
    rows = step1_run_windows()
    per_window = step2_per_window_stats(rows)
    pooled = step3_pooled_and_dsr(rows, per_window)
    pbo = step4_pbo()
    verdict = step5_verdict(per_window, pooled, pbo)

    out = {
        "experiment": "exp19",
        "date": "2026-05-13",
        "config": {
            "n_bootstrap": N_BOOTSTRAP,
            "block_size_days": BLOCK_SIZE,
            "n_trials_dsr": pooled["n_trials"],
            "universe_size": len(UNIVERSE),
            "windows": [w[0] for w in WINDOWS],
        },
        "per_window": [
            {
                "label": pw["label"], "start": pw["start"], "end": pw["end"],
                "n_days": pw["n_days"],
                "strat_sharpe": pw["strat"]["sharpe"],
                "strat_ci_lo": pw["strat"]["ci_lo"],
                "strat_ci_hi": pw["strat"]["ci_hi"],
                "spy_sharpe": pw["spy"]["sharpe"],
                "spy_ci_lo": pw["spy"]["ci_lo"],
                "spy_ci_hi": pw["spy"]["ci_hi"],
                "sharpe_alpha": pw["sharpe_alpha"],
                "alpha_excess_ann": pw["alpha_excess"]["alpha_ann"],
                "alpha_ci_lo": pw["alpha_excess"]["alpha_ci_lo_ann"],
                "alpha_ci_hi": pw["alpha_excess"]["alpha_ci_hi_ann"],
                "alpha_excludes_zero": pw["alpha_excess"]["excludes_zero"],
                "skew": pw["skew"], "kurt": pw["kurt"],
            } for pw in per_window
        ],
        "per_window_dsr": pooled["per_window_dsr"],
        "pooled": {
            "strat_sharpe": pooled["pooled_strat"]["sharpe"],
            "strat_ci_lo": pooled["pooled_strat"]["ci_lo"],
            "strat_ci_hi": pooled["pooled_strat"]["ci_hi"],
            "spy_sharpe": pooled["pooled_spy"]["sharpe"],
            "spy_ci_lo": pooled["pooled_spy"]["ci_lo"],
            "spy_ci_hi": pooled["pooled_spy"]["ci_hi"],
            "alpha_ann": pooled["pooled_alpha"]["alpha_ann"],
            "alpha_ci_lo": pooled["pooled_alpha"]["alpha_ci_lo_ann"],
            "alpha_ci_hi": pooled["pooled_alpha"]["alpha_ci_hi_ann"],
            "alpha_excludes_zero": pooled["pooled_alpha"]["excludes_zero"],
            "skew": pooled["pooled_skew"], "kurt": pooled["pooled_kurt"],
            "dsr_z": pooled["pooled_dsr"]["z"],
            "dsr_p": pooled["pooled_dsr"]["p_value"],
            "sr_star_ann": pooled["pooled_dsr"]["sr_star_null_max"] * math.sqrt(TRADING_DAYS),
            "v_sr_trials_ann": pooled["v_sr_trials_ann"],
        },
        "pbo": pbo,
        "verdict": verdict,
    }

    with open(OUTPUT_DIR / "exp19_results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved exp19_results.json")
    return out


if __name__ == "__main__":
    main()
