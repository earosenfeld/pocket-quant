"""
exp94: Mean-variance optimization with Ledoit-Wolf shrinkage covariance.

Tests four MVO variants vs equal-weight, risk parity (exp85 V4), inst_score gate (exp11).

  V1 — Plain MVO:           sample covariance, target return = trailing mean
  V2 — Shrinkage MVO:       Ledoit-Wolf shrinkage cov, same target
  V3 — Shrinkage + tilt:    LW cov, expected return tilted by inst_score (+2% if >0.03)
  V4 — Min-variance:        LW cov, no return constraint (lowest-vol long-only portfolio)

Long-only, per-ticker cap 20%, monthly rebalance, W6 holdout (2022-04-01 -> 2025-04-01),
3 bps/side slippage on turnover.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
TRADING_DAYS = 252

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]
BENCH = ["SPY", "BND"]

START = "2020-01-01"
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")

COV_LOOKBACK_DAYS = 252
WEIGHT_CAP_PER_TICKER = 0.20
SLIPPAGE_BPS = 3.0
INST_TILT_BPS = 200  # +2% annual to expected return if inst_score > threshold
INST_TILT_THRESHOLD = 0.03

INST_WEIGHT = {
    "Berkshire Hathaway (Buffett)":   0.09,
    "Scion Asset Management (Burry)": 0.28,
    "Pershing Square (Ackman)":       0.03,
    "Icahn Associates":               0.03,
    "Third Point (Loeb)":             0.00,
    "Soros Fund Management":          0.03,
    "Renaissance Technologies":       0.24,
    "Bridgewater Associates (Dalio)": 0.20,
    "BlackRock":                      0.03,
    "Vanguard Group":                 0.03,
}

NAME_TO_TICKER = {
    "NVIDIA": "NVDA", "MICROSOFT": "MSFT", "APPLE": "AAPL", "ALPHABET": "GOOGL",
    "GOOGLE": "GOOGL", "META PLATFORMS": "META", "AMAZON": "AMZN",
    "ADVANCED MICRO": "AMD", "BROADCOM": "AVGO", "TESLA": "TSLA", "NETFLIX": "NFLX",
    "JPMORGAN": "JPM", "BANK OF AMERICA": "BAC", "GOLDMAN SACHS": "GS",
    "MASTERCARD": "MA", "VISA INC": "V",
    "JOHNSON & JOHNSON": "JNJ", "UNITEDHEALTH": "UNH", "PFIZER": "PFE",
    "MERCK": "MRK", "ELI LILLY": "LLY", "LILLY ELI": "LLY",
    "WALMART": "WMT", "HOME DEPOT": "HD", "COSTCO": "COST",
    "COCA-COLA": "KO", "COCA COLA": "KO", "PEPSICO": "PEP", "MCDONALD": "MCD",
    "EXXON": "XOM", "CHEVRON": "CVX",
    "BOEING": "BA", "WALT DISNEY": "DIS", "DISNEY": "DIS",
}


def load_holdings() -> dict:
    cache_path = OUTPUT_DIR / "exp69_filings_cache.json"
    if not cache_path.exists():
        logger.warning("No exp69 filings cache; inst_score tilt will be zero everywhere")
        return {}
    cache = json.loads(cache_path.read_text())
    out: dict = {}
    for inst_name, blob in cache.items():
        if not blob.get("filings"):
            continue
        per_period = {}
        for filing in blob["filings"]:
            period = filing["period"]
            agg: dict = {}
            for h in filing.get("holdings", []):
                name = h.get("nameOfIssuer", "").upper()
                ticker = None
                for frag, tk in NAME_TO_TICKER.items():
                    if frag in name:
                        ticker = tk
                        break
                if ticker is None or ticker not in UNIVERSE:
                    continue
                agg[ticker] = agg.get(ticker, 0) + int(h.get("shares", 0))
            per_period[period] = agg
        out[inst_name] = per_period
    return out


def inst_scores(holdings: dict, rb_date: pd.Timestamp) -> dict[str, float]:
    """Per-ticker inst_score on rb_date: weighted sum of institutions that INCREASED."""
    cutoff = rb_date - pd.Timedelta(days=45)
    score = {tk: 0.0 for tk in UNIVERSE}
    for inst_name, periods in holdings.items():
        w = INST_WEIGHT.get(inst_name, 0.0)
        if w <= 0:
            continue
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr, prev = periods[visible[-1]], periods[visible[-2]]
        for tk in UNIVERSE:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                score[tk] += w
    return score


# === Optimizers ===

def solve_mvo(mu: np.ndarray, cov: np.ndarray, target_return: float | None,
              cap: float = WEIGHT_CAP_PER_TICKER) -> np.ndarray:
    """Solve long-only MVO with per-ticker cap. If target_return is None, minimize variance."""
    n = len(mu)
    w0 = np.ones(n) / n

    def variance(w):
        return float(w @ cov @ w)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    if target_return is not None:
        cons.append({"type": "ineq", "fun": lambda w: float(w @ mu) - target_return})
    bounds = [(0.0, cap)] * n

    res = minimize(variance, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    if not res.success:
        # Fall back to minimum-variance (drop return constraint)
        res = minimize(variance, w0, method="SLSQP", bounds=bounds, constraints=cons[:1],
                       options={"maxiter": 500, "ftol": 1e-10})
    w = np.maximum(res.x, 0.0)
    s = w.sum()
    return w / s if s > 0 else np.ones(n) / n


def cov_sample(returns: pd.DataFrame) -> np.ndarray:
    return returns.cov().values * TRADING_DAYS


def cov_shrinkage(returns: pd.DataFrame) -> np.ndarray:
    """Ledoit-Wolf shrinkage on daily returns, scaled to annual."""
    lw = LedoitWolf().fit(returns.values)
    return lw.covariance_ * TRADING_DAYS


# === Backtest ===

def run_variant(prices: pd.DataFrame, holdings: dict, variant: str) -> dict:
    rets = prices.pct_change().dropna(how="all")
    test_rets = rets.loc[TEST_START:TEST_END]
    rebal_dates = sorted(set(
        test_rets.index[test_rets.index.searchsorted(d)]
        for d in test_rets.resample("MS").first().index
        if d <= test_rets.index[-1]
    ))
    logger.info("[%s] %d rebalance dates", variant, len(rebal_dates))

    daily_returns: list[tuple[pd.Timestamp, float]] = []
    weights_history = []
    turnover_history = []
    prev_w_universe = np.zeros(len(UNIVERSE))
    universe_idx = {tk: i for i, tk in enumerate(UNIVERSE)}

    for i, rb_date in enumerate(rebal_dates):
        tickers = [t for t in UNIVERSE if t in prices.columns]
        lookback_start = rb_date - pd.Timedelta(days=COV_LOOKBACK_DAYS * 2)
        lookback = rets.loc[lookback_start:rb_date][tickers].dropna()
        if len(lookback) < COV_LOOKBACK_DAYS // 2:
            continue
        lookback = lookback.iloc[-COV_LOOKBACK_DAYS:]

        # Trailing annualized mean return
        mu_trail = lookback.mean().values * TRADING_DAYS

        # Expected return per variant
        if variant == "V3_shrink_tilt":
            scores = inst_scores(holdings, rb_date)
            tilt = np.array([INST_TILT_BPS / 10000.0 if scores.get(t, 0.0) > INST_TILT_THRESHOLD else 0.0 for t in tickers])
            mu = mu_trail + tilt
        else:
            mu = mu_trail

        # Covariance per variant
        if variant == "V1_plain_mvo":
            cov = cov_sample(lookback)
        else:  # V2, V3, V4 all use shrinkage
            cov = cov_shrinkage(lookback)

        # Target return per variant
        if variant == "V4_min_var":
            target = None
        else:
            target = float(np.mean(mu_trail)) * 1.1

        w = solve_mvo(mu, cov, target)

        # Expand to universe
        w_universe = np.zeros(len(UNIVERSE))
        for tk, wi in zip(tickers, w):
            w_universe[universe_idx[tk]] = wi
        turnover = float(np.abs(w_universe - prev_w_universe).sum())

        eff_n = float(1.0 / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else 0.0
        weights_history.append({
            "date": rb_date.strftime("%Y-%m-%d"),
            "weights": {t: float(wi) for t, wi in zip(tickers, w) if wi > 1e-3},
            "turnover": turnover,
            "eff_n": eff_n,
        })
        turnover_history.append(turnover)

        end_date = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else test_rets.index[-1]
        period_rets = test_rets.loc[rb_date:end_date][tickers]
        if len(period_rets) <= 1:
            continue
        period_rets = period_rets.iloc[1:]
        port_rets = period_rets.values @ w
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period_rets.index, port_rets):
            daily_returns.append((d, float(r)))
        prev_w_universe = w_universe.copy()

    return {
        "daily_returns": daily_returns,
        "weights_history": weights_history,
        "turnover_avg": float(np.mean(turnover_history)) if turnover_history else 0.0,
        "eff_n_avg": float(np.mean([w["eff_n"] for w in weights_history])) if weights_history else 0.0,
    }


def run_equal_weight(prices: pd.DataFrame) -> dict:
    rets = prices.pct_change().dropna(how="all")
    test_rets = rets.loc[TEST_START:TEST_END]
    rebal_dates = sorted(set(
        test_rets.index[test_rets.index.searchsorted(d)]
        for d in test_rets.resample("MS").first().index
        if d <= test_rets.index[-1]
    ))
    daily_returns = []
    prev_w_universe = np.zeros(len(UNIVERSE))
    turnover_history = []
    universe_idx = {tk: i for i, tk in enumerate(UNIVERSE)}
    for i, rb_date in enumerate(rebal_dates):
        tickers = [t for t in UNIVERSE if t in prices.columns]
        w = np.ones(len(tickers)) / len(tickers)
        w_universe = np.zeros(len(UNIVERSE))
        for tk, wi in zip(tickers, w):
            w_universe[universe_idx[tk]] = wi
        turnover = float(np.abs(w_universe - prev_w_universe).sum())
        turnover_history.append(turnover)
        end_date = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else test_rets.index[-1]
        period_rets = test_rets.loc[rb_date:end_date][tickers]
        if len(period_rets) <= 1:
            continue
        period_rets = period_rets.iloc[1:]
        port_rets = period_rets.values @ w
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period_rets.index, port_rets):
            daily_returns.append((d, float(r)))
        prev_w_universe = w_universe.copy()
    return {
        "daily_returns": daily_returns,
        "turnover_avg": float(np.mean(turnover_history)) if turnover_history else 0.0,
        "eff_n_avg": float(len(UNIVERSE)),
    }


def compute_metrics(daily_returns, label: str) -> dict:
    if not daily_returns:
        return {"label": label, "n_days": 0}
    s = pd.Series([r for _, r in daily_returns], index=[d for d, _ in daily_returns]).dropna()
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = nav.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else 0
    sharpe = s.mean() / (s.std() + 1e-9) * np.sqrt(TRADING_DAYS) if s.std() > 0 else 0
    max_dd = (nav / nav.cummax() - 1).min()
    # gross approx: add back avg slippage drag (rough — assume turnover_avg from caller)
    return {
        "label": label,
        "n_days": int(len(s)),
        "sharpe_net": float(sharpe),
        "cagr_net": float(cagr),
        "max_dd": float(max_dd),
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


def spy_backtest(prices):
    s = prices["SPY"].pct_change().loc[TEST_START:TEST_END].dropna()
    return [(d, float(r)) for d, r in s.items()]


def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE + BENCH
    logger.info("Fetching %d tickers", len(tickers))
    df = yf.download(tickers, start=START, end="2025-04-15", progress=False, auto_adjust=True)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


def main() -> int:
    logger.info("=== exp94 MVO + Ledoit-Wolf shrinkage ===")
    holdings = load_holdings()
    logger.info("Loaded holdings for %d institutions", len(holdings))
    prices = fetch_prices()
    logger.info("Price coverage: %d x %d", *prices.shape)

    variants = ["V1_plain_mvo", "V2_shrink_mvo", "V3_shrink_tilt", "V4_min_var"]
    variant_results: dict[str, dict] = {}
    for v in variants:
        logger.info("--- Running %s ---", v)
        r = run_variant(prices, holdings, v)
        m = compute_metrics(r["daily_returns"], v)
        m["turnover_avg"] = r["turnover_avg"]
        m["eff_n_avg"] = r["eff_n_avg"]
        m["n_rebalances"] = len(r["weights_history"])
        # rough gross sharpe: add back slippage drag
        slip_drag_annual = r["turnover_avg"] * (SLIPPAGE_BPS / 10000.0) * 12
        m["cagr_gross_est"] = m["cagr_net"] + slip_drag_annual
        variant_results[v] = m
        logger.info("  %s: Sharpe=%.3f CAGR=%.1f%% MaxDD=%.1f%% EffN=%.1f Turnover=%.2f",
                    v, m["sharpe_net"], m["cagr_net"] * 100, m["max_dd"] * 100,
                    m["eff_n_avg"], m["turnover_avg"])

    logger.info("--- Running EW baseline ---")
    ew_r = run_equal_weight(prices)
    ew_m = compute_metrics(ew_r["daily_returns"], "EW")
    ew_m["turnover_avg"] = ew_r["turnover_avg"]
    ew_m["eff_n_avg"] = ew_r["eff_n_avg"]
    logger.info("  EW: Sharpe=%.3f CAGR=%.1f%% MaxDD=%.1f%%",
                ew_m["sharpe_net"], ew_m["cagr_net"] * 100, ew_m["max_dd"] * 100)

    spy_m = compute_metrics(spy_backtest(prices), "SPY")

    # Quoted baselines
    inst_gate = {"label": "inst_score_gate (CLAUDE.md W6 net)", "sharpe_net": 1.70,
                 "cagr_net": 0.216, "max_dd": -0.137,
                 "note": "quoted from CLAUDE.md, not re-computed"}
    rp_v4 = {"label": "exp85 V4 vol-targeted RP", "sharpe_net": 1.20,
             "note": "quoted from exp85 findings"}

    # Verdict
    best_v = max(variants, key=lambda v: variant_results[v]["sharpe_net"])
    best = variant_results[best_v]
    v3 = variant_results["V3_shrink_tilt"]

    v3_ships = v3["sharpe_net"] > 1.20 and v3["max_dd"] > ew_m["max_dd"]
    best_beats_inst = best["sharpe_net"] > inst_gate["sharpe_net"]

    if v3_ships:
        verdict = "SHIP"
        reason = f"V3 Sharpe {v3['sharpe_net']:.2f} > 1.20 and MaxDD {v3['max_dd']*100:.1f}% > EW {ew_m['max_dd']*100:.1f}% (better)"
    elif best_beats_inst:
        verdict = "SHIP"
        reason = f"Best ({best_v}) Sharpe {best['sharpe_net']:.2f} > inst_score baseline {inst_gate['sharpe_net']:.2f}"
    else:
        verdict = "NO-SHIP"
        reason = (f"V3 Sharpe {v3['sharpe_net']:.2f} (need >1.20), "
                  f"best ({best_v}) {best['sharpe_net']:.2f} <= inst {inst_gate['sharpe_net']:.2f}")

    results = {
        "generated": datetime.now().isoformat(),
        "config": {
            "universe_size": len(UNIVERSE),
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "cov_lookback_days": COV_LOOKBACK_DAYS,
            "weight_cap_per_ticker": WEIGHT_CAP_PER_TICKER,
            "slippage_bps_per_side": SLIPPAGE_BPS,
            "inst_tilt_bps_annual": INST_TILT_BPS,
            "rebalance": "monthly",
        },
        "variants": variant_results,
        "baselines": {
            "equal_weight": ew_m,
            "spy": spy_m,
            "inst_score_gate_quoted": inst_gate,
            "risk_parity_quoted": rp_v4,
        },
        "best_variant": best_v,
        "verdict": verdict,
        "verdict_reason": reason,
    }
    (OUTPUT_DIR / "exp94_results.json").write_text(json.dumps(results, indent=2, default=str))
    logger.info("Wrote output/exp94_results.json")

    def row(m):
        return (f"| {m['label']} | {m.get('sharpe_net', 0):.2f} | "
                f"{m.get('cagr_net', 0)*100:.1f}% | {m.get('max_dd', 0)*100:.1f}% | "
                f"{m.get('vol_annual', 0)*100:.1f}% | "
                f"{m.get('turnover_avg', 0):.2f} | {m.get('eff_n_avg', 0):.1f} |")
    fdoc = f"""# exp94 - MVO with Ledoit-Wolf Shrinkage

**Generated**: {results['generated']}
**Verdict**: **{verdict}**
**Reason**: {reason}

## Configuration
- Universe: {len(UNIVERSE)} large-cap tickers
- Window: {results['config']['test_start']} -> {results['config']['test_end']} (W6 holdout)
- Covariance lookback: {COV_LOOKBACK_DAYS} trading days
- Per-ticker weight cap: {WEIGHT_CAP_PER_TICKER*100:.0f}%
- Slippage: {SLIPPAGE_BPS} bps/side per rebalance trade
- inst_score tilt (V3): +{INST_TILT_BPS} bps annual expected return when inst_score > {INST_TILT_THRESHOLD}
- Rebalance: monthly first trading day

## Variants
- **V1 plain MVO**: sample covariance, target return = 1.1x trailing mean
- **V2 shrinkage MVO**: Ledoit-Wolf cov, same target
- **V3 shrinkage + inst tilt**: LW cov, expected return tilted by inst_score
- **V4 min-variance**: LW cov, no return constraint (lowest-vol long-only)

## Results (net of {SLIPPAGE_BPS} bps/side slippage)

| Variant | Sharpe | CAGR | MaxDD | Vol(ann) | Turnover | EffN |
|---|---:|---:|---:|---:|---:|---:|
{row(variant_results['V1_plain_mvo'])}
{row(variant_results['V2_shrink_mvo'])}
{row(variant_results['V3_shrink_tilt'])}
{row(variant_results['V4_min_var'])}
{row(ew_m)}
{row(spy_m)}
| inst_score gate (quoted) | 1.70 | 21.6% | -13.7% | - | - | - |
| exp85 V4 risk parity (quoted) | 1.20 | - | - | - | - | - |

Effective N = 1 / sum(w^2) - portfolio concentration (higher = more diversified).

## Best MVO variant: **{best_v}**
- Sharpe: {best['sharpe_net']:.3f}
- CAGR: {best['cagr_net']*100:.2f}%
- MaxDD: {best['max_dd']*100:.2f}%
- Avg turnover: {best['turnover_avg']:.3f}
- Effective N: {best['eff_n_avg']:.1f}
- Rebalances: {best['n_rebalances']}

## Interpretation
Mean-variance optimization is unstable when sample covariance is noisy and expected
returns are estimation-error-prone. Ledoit-Wolf shrinkage pulls the sample cov toward
a structured target (constant correlation), trading some bias for much lower variance.
V4 (min-variance + shrinkage) isolates the cov-stabilization benefit cleanly because it
removes the noisy expected-return input entirely.

If V3 (shrinkage + inst tilt) doesn't beat V4 by a clear margin, the inst_score-as-tilt
signal is too noisy to use as MVO input - the binary inst_score gate (exp11) is the
better way to use that information.

## Files
- `exp94_mvo_shrinkage.py` - backtest engine
- `output/exp94_results.json` - per-variant metrics
- `output/exp94_findings.md` - this report
"""
    (OUTPUT_DIR / "exp94_findings.md").write_text(fdoc, encoding="utf-8")
    logger.info("Wrote output/exp94_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Best: {best_v}  Sharpe={best['sharpe_net']:.3f}  CAGR={best['cagr_net']*100:.1f}%  MaxDD={best['max_dd']*100:.1f}%")
    print(f"V3:   Sharpe={v3['sharpe_net']:.3f}  CAGR={v3['cagr_net']*100:.1f}%  MaxDD={v3['max_dd']*100:.1f}%")
    print(f"EW:   Sharpe={ew_m['sharpe_net']:.3f}  CAGR={ew_m['cagr_net']*100:.1f}%  MaxDD={ew_m['max_dd']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
