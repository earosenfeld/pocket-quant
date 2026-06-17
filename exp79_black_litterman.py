"""
exp79: Black-Litterman portfolio allocation with 13F-derived views.

Methodology:
  Prior: equal-weight equilibrium (CAPM-implied returns via π = δΣw_eq)
  Views: at each rebalance, each ticker bought by ≥1 tracked institution in the
         most-recent filing-vs-prior-filing diff gets an absolute view:
         "E[r_X - r_f] = institution_edge × annualization"
         confidence ω = institution's historical edge variance (small for low edge,
         large for noisy/no edge).
  Posterior closed-form BL: E[R] = [(τΣ)^-1 + P'Ω^-1 P]^-1 [(τΣ)^-1 π + P'Ω^-1 Q]
  Optimization: long-only, sum=1, per-ticker cap 0.15, SLSQP max Sharpe on
                posterior mean / posterior covariance.
  Walk-forward: monthly rebalance, 2022-04-01 → 2025-04-01 (W6 holdout).
  Costs: 3 bps slippage/side at each rebalance trade (matches strategy_backtest default).

Comparison baselines:
  - Equal-weight top-30 (monthly rebalance)
  - SPY buy-and-hold
  - 60/40 SPY+BND (quarterly rebalance)
  - Inst_score gate production (W6 Sharpe 1.67 — quoted from CLAUDE.md)

Outputs: output/exp79_results.json, output/exp79_findings.md
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
TRADING_DAYS = 252

# Top-30 large-cap watchlist universe (broad sector mix, all liquid since 2010+)
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]
BENCH = ["SPY", "BND"]

# Backtest window
START = "2020-01-01"   # need 2yr lookback before 2022-04 for covariance
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")

# BL hyperparameters
RISK_AVERSION = 2.5          # δ — typical institutional value
TAU = 0.025                  # uncertainty on prior (Black-Litterman convention)
WEIGHT_CAP = 0.15            # max per-ticker
SLIPPAGE_BPS = 3.0           # per side

# Institution → historical edge (pp annualized) from output/institutional_backtest.json
# Edge is 90d outperformance → annualize × 4. Variance derived from edge magnitude.
INST_EDGE = {
    "Berkshire Hathaway (Buffett)":   {"edge_90d_pp": -0.21, "n": 76,  "weight": 0.09},
    "Scion Asset Management (Burry)": {"edge_90d_pp":  2.25, "n": 75,  "weight": 0.28},
    "Pershing Square (Ackman)":       {"edge_90d_pp":  1.60, "n": 31,  "weight": 0.03},
    "Icahn Associates":               {"edge_90d_pp":  5.69, "n": 17,  "weight": 0.03},
    "Third Point (Loeb)":             {"edge_90d_pp": -1.89, "n": 180, "weight": 0.00},
    "Soros Fund Management":          {"edge_90d_pp": -0.94, "n": 580, "weight": 0.03},
    "Renaissance Technologies":       {"edge_90d_pp":  1.47, "n": 1693,"weight": 0.24},
    "Bridgewater Associates (Dalio)": {"edge_90d_pp":  0.76, "n": 1884,"weight": 0.20},
    "BlackRock":                      {"edge_90d_pp":  2.12, "n": 113, "weight": 0.03},
    "Vanguard Group":                 {"edge_90d_pp":  0.80, "n": 217, "weight": 0.03},
}

# Name-fragment → ticker map (subset of sec_monitor._NAME_TO_TICKER for our universe)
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


def load_filings_cache() -> dict:
    path = OUTPUT_DIR / "exp69_filings_cache.json"
    return json.loads(path.read_text())


def institution_holdings_by_period(cache: dict) -> dict[str, dict[str, dict[str, int]]]:
    """Returns {institution: {period: {ticker: total_shares}}}, restricted to UNIVERSE."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for inst_name, blob in cache.items():
        if not blob.get("filings"):
            continue
        per_period: dict[str, dict[str, int]] = {}
        for filing in blob["filings"]:
            period = filing["period"]
            agg: dict[str, int] = {}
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


def buy_signals_for_rebalance(
    holdings: dict[str, dict[str, dict[str, int]]],
    rebalance_date: pd.Timestamp,
) -> dict[str, list[str]]:
    """For each ticker, return list of institutions that INCREASED holdings in the
    most-recent filing PRIOR to rebalance_date vs the filing before that.
    Assumes 45-day lag — only filings with period <= (rebalance_date - 45d) are visible."""
    cutoff = rebalance_date - pd.Timedelta(days=45)
    ticker_buyers: dict[str, list[str]] = {tk: [] for tk in UNIVERSE}

    for inst_name, periods in holdings.items():
        # Periods visible by cutoff
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr_period = visible[-1]
        prev_period = visible[-2]
        curr_h = periods[curr_period]
        prev_h = periods[prev_period]
        for tk in UNIVERSE:
            curr_sh = curr_h.get(tk, 0)
            prev_sh = prev_h.get(tk, 0)
            # NEW or INCREASED
            if curr_sh > prev_sh and curr_sh > 0:
                ticker_buyers[tk].append(inst_name)
    return ticker_buyers


def build_views(buyers: dict[str, list[str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Returns (P, Q, Omega, ticker_indices_with_views).
    For each ticker with ≥1 buyer:
      view = sum(weight_i × annualized_edge_i) / sum(weight_i)  (weighted-avg expected outperformance)
      ω    = (1 / (sum_buyer_weight × |edge|)) capped/floored — higher edge / more buyers → lower ω.
    """
    rows = []
    qs = []
    omegas = []
    idxs = []
    for i, tk in enumerate(UNIVERSE):
        bs = buyers[tk]
        if not bs:
            continue
        weights = [INST_EDGE[b]["weight"] for b in bs if b in INST_EDGE]
        edges = [INST_EDGE[b]["edge_90d_pp"] for b in bs if b in INST_EDGE]
        if not weights or sum(weights) <= 0:
            continue
        # Weighted avg annualized edge (90d → annualize × ~4)
        w_arr = np.array(weights)
        e_arr = np.array(edges)
        avg_edge_annual = float((w_arr * e_arr).sum() / w_arr.sum()) * 4.0 / 100.0  # to decimal
        # Confidence: higher total buyer weight × |edge| → smaller omega (more confident)
        confidence_signal = w_arr.sum() * (abs(avg_edge_annual) + 0.01)
        omega_diag = max(0.0001, 0.05 / confidence_signal)   # variance of view

        row = np.zeros(len(UNIVERSE))
        row[i] = 1.0
        rows.append(row)
        qs.append(avg_edge_annual)
        omegas.append(omega_diag)
        idxs.append(i)
    if not rows:
        return np.zeros((0, len(UNIVERSE))), np.zeros(0), np.zeros((0, 0)), []
    P = np.array(rows)
    Q = np.array(qs)
    Omega = np.diag(omegas)
    return P, Q, Omega, idxs


def black_litterman_posterior(
    sigma: np.ndarray, w_eq: np.ndarray, P: np.ndarray, Q: np.ndarray, Omega: np.ndarray,
    delta: float = RISK_AVERSION, tau: float = TAU,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (posterior_mean, posterior_cov)."""
    pi = delta * sigma @ w_eq
    if P.shape[0] == 0:
        return pi, sigma

    tau_sigma_inv = np.linalg.inv(tau * sigma)
    omega_inv = np.linalg.inv(Omega)

    A = tau_sigma_inv + P.T @ omega_inv @ P
    b = tau_sigma_inv @ pi + P.T @ omega_inv @ Q
    posterior_mean = np.linalg.solve(A, b)
    posterior_cov = sigma + np.linalg.inv(A)
    return posterior_mean, posterior_cov


def optimize_weights(mu: np.ndarray, sigma: np.ndarray, cap: float = WEIGHT_CAP) -> np.ndarray:
    """Long-only max Sharpe, sum=1, 0 <= w_i <= cap."""
    n = len(mu)

    def neg_sharpe(w):
        port_ret = float(w @ mu)
        port_vol = float(np.sqrt(w @ sigma @ w))
        return -port_ret / (port_vol + 1e-9)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(0.0, cap)] * n
    w0 = np.ones(n) / n
    res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-9})
    if not res.success:
        return w0
    w = np.maximum(res.x, 0)
    w = w / w.sum()
    return w


def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE + BENCH
    logger.info("Fetching prices for %d tickers (%s → today)", len(tickers), START)
    df = yf.download(tickers, start=START, end="2025-04-15", progress=False, auto_adjust=True)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    missing = [t for t in tickers if t not in df.columns]
    if missing:
        logger.warning("Missing prices: %s", missing)
    return df


def run_bl_backtest(prices: pd.DataFrame, holdings: dict) -> dict:
    """Monthly-rebalance Black-Litterman strategy on UNIVERSE."""
    universe = [t for t in UNIVERSE if t in prices.columns]
    px = prices[universe].dropna()
    rets = px.pct_change().dropna()

    # Monthly rebalance dates: first trading day of each month in test window
    test_rets = rets.loc[TEST_START:TEST_END]
    rebal_dates = test_rets.resample("MS").first().dropna(how="all").index
    rebal_dates = [d for d in rebal_dates if d in test_rets.index or d > test_rets.index[0]]
    # snap each to next available trading day
    rebal_dates = [test_rets.index[test_rets.index.searchsorted(d)] for d in rebal_dates
                   if d <= test_rets.index[-1]]
    rebal_dates = sorted(set(rebal_dates))
    logger.info("BL backtest: %d rebalance dates", len(rebal_dates))

    weights_history = []
    daily_returns = []
    turnover_history = []
    view_activation = []
    prev_w = np.zeros(len(universe))

    daily_w = None
    for i, rb_date in enumerate(rebal_dates):
        # 1yr lookback covariance
        lookback_start = rb_date - pd.Timedelta(days=365)
        lookback = rets.loc[lookback_start:rb_date][universe].dropna()
        if len(lookback) < 60:
            continue
        sigma = lookback.cov().values * TRADING_DAYS
        # Shrink covariance toward diagonal (Ledoit-Wolf style, simple shrinkage 0.2)
        diag = np.diag(np.diag(sigma))
        sigma = 0.8 * sigma + 0.2 * diag
        n = len(universe)
        w_eq = np.ones(n) / n

        # Views from 13F prior to rebal_date (built against current `universe` indexing)
        buyers = buy_signals_for_rebalance(holdings, rb_date)
        P_rows: list[np.ndarray] = []
        Q_list: list[float] = []
        O_list: list[float] = []
        for tk in universe:
            bs = buyers.get(tk, [])
            if not bs:
                continue
            weights = [INST_EDGE[b]["weight"] for b in bs if b in INST_EDGE]
            edges = [INST_EDGE[b]["edge_90d_pp"] for b in bs if b in INST_EDGE]
            if not weights or sum(weights) <= 0:
                continue
            w_arr = np.array(weights)
            e_arr = np.array(edges)
            avg_edge_annual = float((w_arr * e_arr).sum() / w_arr.sum()) * 4.0 / 100.0
            confidence_signal = w_arr.sum() * (abs(avg_edge_annual) + 0.01)
            omega_diag = max(0.0001, 0.05 / confidence_signal)
            row = np.zeros(n)
            row[universe.index(tk)] = 1.0
            P_rows.append(row)
            Q_list.append(avg_edge_annual)
            O_list.append(omega_diag)
        P = np.array(P_rows) if P_rows else np.zeros((0, n))
        Q = np.array(Q_list)
        Omega = np.diag(O_list) if O_list else np.zeros((0, 0))

        mu_post, sigma_post = black_litterman_posterior(sigma, w_eq, P, Q, Omega)
        w = optimize_weights(mu_post, sigma_post)
        turnover = float(np.abs(w - prev_w).sum())
        weights_history.append({"date": rb_date.strftime("%Y-%m-%d"),
                                "weights": {t: float(wt) for t, wt in zip(universe, w) if wt > 1e-4},
                                "n_views": int(P.shape[0]),
                                "turnover": turnover})
        view_activation.append(int(P.shape[0]) > 0 and float(np.abs(w - w_eq).max()) > 0.01)
        turnover_history.append(turnover)
        # Apply daily returns from rb_date to next rebalance (or end)
        end_date = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else test_rets.index[-1]
        period_rets = test_rets.loc[rb_date:end_date][universe]
        if len(period_rets) <= 1:
            continue
        # Skip first row (rebalance day return = 0 effectively)
        period_rets = period_rets.iloc[1:]
        port_rets = period_rets.values @ w
        # Apply slippage at rebalance
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period_rets.index, port_rets):
            daily_returns.append((d, r))
        prev_w = w.copy()

    return {
        "daily_returns": daily_returns,
        "weights_history": weights_history,
        "turnover_history": turnover_history,
        "view_activation_rate": float(np.mean(view_activation)) if view_activation else 0.0,
    }


def compute_metrics(daily_returns: list[tuple[pd.Timestamp, float]], label: str = "") -> dict:
    if not daily_returns:
        return {"label": label, "n": 0}
    s = pd.Series([r for _, r in daily_returns], index=[d for d, _ in daily_returns])
    s = s.dropna()
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = nav.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else 0
    sharpe = s.mean() / (s.std() + 1e-9) * np.sqrt(TRADING_DAYS) if s.std() > 0 else 0
    max_dd = (nav / nav.cummax() - 1).min()
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_dd": float(max_dd),
        "total_return": float(nav.iloc[-1] - 1),
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
    }


def equal_weight_backtest(prices: pd.DataFrame) -> list[tuple[pd.Timestamp, float]]:
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets = prices[universe].pct_change().loc[TEST_START:TEST_END]
    # Monthly rebalance to equal weight
    monthly = rets.resample("MS").first().index
    daily_rets: list[tuple[pd.Timestamp, float]] = []
    w = np.ones(len(universe)) / len(universe)
    last_rebal = None
    for d, row in rets.iterrows():
        if last_rebal is None or (d.month != last_rebal.month):
            # rebalance (no slippage for baseline simplicity)
            w = np.ones(len(universe)) / len(universe)
            last_rebal = d
        if row.notna().all():
            daily_rets.append((d, float(np.dot(row.values, w))))
    return daily_rets


def spy_backtest(prices: pd.DataFrame) -> list[tuple[pd.Timestamp, float]]:
    s = prices["SPY"].pct_change().loc[TEST_START:TEST_END].dropna()
    return [(d, float(r)) for d, r in s.items()]


def sixty_forty_backtest(prices: pd.DataFrame) -> list[tuple[pd.Timestamp, float]]:
    spy = prices["SPY"].pct_change().loc[TEST_START:TEST_END].dropna()
    bnd = prices["BND"].pct_change().loc[TEST_START:TEST_END].dropna()
    df = pd.concat([spy, bnd], axis=1, keys=["SPY", "BND"]).dropna()
    return [(d, 0.6 * row["SPY"] + 0.4 * row["BND"]) for d, row in df.iterrows()]


def sub_window_sharpes(daily_returns: list[tuple[pd.Timestamp, float]]) -> dict[str, float]:
    """Split test window into 6 equal sub-windows, compute Sharpe per."""
    if not daily_returns:
        return {}
    s = pd.Series([r for _, r in daily_returns], index=[d for d, _ in daily_returns]).dropna()
    n = len(s)
    out = {}
    for i in range(6):
        chunk = s.iloc[i * n // 6:(i + 1) * n // 6]
        if len(chunk) > 5 and chunk.std() > 0:
            sh = chunk.mean() / chunk.std() * np.sqrt(TRADING_DAYS)
            out[f"W{i+1}"] = float(sh)
    return out


def main() -> int:
    logger.info("=== exp79 Black-Litterman with 13F priors ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    logger.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    logger.info("Price coverage: %d × %d", *prices.shape)

    # Black-Litterman strategy
    bl_result = run_bl_backtest(prices, holdings)
    bl_metrics = compute_metrics(bl_result["daily_returns"], "BL_13F")
    bl_metrics["turnover_avg"] = float(np.mean(bl_result["turnover_history"])) if bl_result["turnover_history"] else 0
    bl_metrics["view_activation_rate"] = bl_result["view_activation_rate"]
    bl_metrics["sub_window_sharpes"] = sub_window_sharpes(bl_result["daily_returns"])

    # Baselines
    eq_metrics = compute_metrics(equal_weight_backtest(prices), "EqualWeight_30")
    eq_metrics["sub_window_sharpes"] = sub_window_sharpes(equal_weight_backtest(prices))
    spy_metrics = compute_metrics(spy_backtest(prices), "SPY")
    spy_metrics["sub_window_sharpes"] = sub_window_sharpes(spy_backtest(prices))
    sf_metrics = compute_metrics(sixty_forty_backtest(prices), "60_40")
    sf_metrics["sub_window_sharpes"] = sub_window_sharpes(sixty_forty_backtest(prices))

    last_weights = bl_result["weights_history"][-1] if bl_result["weights_history"] else {}
    top10 = sorted(last_weights.get("weights", {}).items(), key=lambda kv: -kv[1])[:10]

    # Verdict
    bl_sharpe = bl_metrics["sharpe"]
    inst_gate_sharpe = 1.67  # from CLAUDE.md exp8/exp11 gross
    inst_gate_net = 1.70
    if bl_sharpe > inst_gate_net and bl_metrics["max_dd"] > -0.14:
        verdict = "SHIP"
    elif bl_sharpe >= 1.2:
        verdict = "ENSEMBLE_CANDIDATE"
    else:
        verdict = "NO-SHIP"

    results = {
        "generated": datetime.now().isoformat(),
        "config": {
            "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "risk_aversion_delta": RISK_AVERSION,
            "tau": TAU,
            "weight_cap": WEIGHT_CAP,
            "slippage_bps_per_side": SLIPPAGE_BPS,
            "rebalance": "monthly",
        },
        "bl_13f": bl_metrics,
        "baselines": {
            "equal_weight_30": eq_metrics,
            "spy": spy_metrics,
            "60_40": sf_metrics,
            "inst_score_gate_quoted": {
                "label": "inst_score_gate (CLAUDE.md W6 net)",
                "sharpe": inst_gate_net,
                "cagr": 0.216,
                "max_dd": -0.137,
                "note": "quoted from CLAUDE.md, not re-computed here",
            },
        },
        "top10_last_rebalance": [{"ticker": t, "weight": float(w)} for t, w in top10],
        "n_rebalances": len(bl_result["weights_history"]),
        "verdict": verdict,
    }

    out_path = OUTPUT_DIR / "exp79_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    logger.info("Wrote %s", out_path)

    # Write findings markdown
    fdoc = f"""# exp79 — Black-Litterman with 13F priors

**Generated**: {results['generated']}
**Verdict**: **{verdict}**

## Configuration
- Universe: {results['config']['universe_size']} large-cap tickers
- Window: {results['config']['test_start']} → {results['config']['test_end']} (W6 holdout)
- δ (risk aversion): {RISK_AVERSION}, τ: {TAU}, weight cap: {WEIGHT_CAP}
- Rebalance: monthly, slippage {SLIPPAGE_BPS} bps/side
- Prior: equal-weight implied equilibrium π = δΣw_eq
- Views: absolute per-ticker views = weighted-avg annualized institutional edge
  for institutions that INCREASED position in the most-recent filing
- View confidence: ω ∝ 1 / (sum_buyer_weight × |avg_edge|)

## Results

| Strategy | Sharpe | CAGR | MaxDD | Vol(ann) | Total Return |
|---|---:|---:|---:|---:|---:|
| **BL 13F** | **{bl_metrics['sharpe']:.2f}** | {bl_metrics['cagr']*100:.1f}% | {bl_metrics['max_dd']*100:.1f}% | {bl_metrics['vol_annual']*100:.1f}% | {bl_metrics['total_return']*100:.1f}% |
| Equal-Weight 30 | {eq_metrics['sharpe']:.2f} | {eq_metrics['cagr']*100:.1f}% | {eq_metrics['max_dd']*100:.1f}% | {eq_metrics['vol_annual']*100:.1f}% | {eq_metrics['total_return']*100:.1f}% |
| SPY B&H | {spy_metrics['sharpe']:.2f} | {spy_metrics['cagr']*100:.1f}% | {spy_metrics['max_dd']*100:.1f}% | {spy_metrics['vol_annual']*100:.1f}% | {spy_metrics['total_return']*100:.1f}% |
| 60/40 | {sf_metrics['sharpe']:.2f} | {sf_metrics['cagr']*100:.1f}% | {sf_metrics['max_dd']*100:.1f}% | {sf_metrics['vol_annual']*100:.1f}% | {sf_metrics['total_return']*100:.1f}% |
| inst_score gate (quoted) | 1.70 | 21.6% | -13.7% | — | — |

## Sub-window Sharpes (BL_13F)
{json.dumps(bl_metrics['sub_window_sharpes'], indent=2)}

## Turnover / View activation
- Avg monthly turnover: {bl_metrics['turnover_avg']:.3f}
- View activation rate (≥1 view materially shifts weights): {bl_metrics['view_activation_rate']*100:.1f}%
- Total rebalances: {results['n_rebalances']}

## Top 10 weights at last rebalance
{chr(10).join(f"- {t['ticker']}: {t['weight']*100:.1f}%" for t in results['top10_last_rebalance'])}

## Verdict reasoning
- SHIP thresholds: Sharpe > 1.70 AND MaxDD better than -14%
- Ensemble candidate: Sharpe 1.2 – 1.7
- BL Sharpe = {bl_metrics['sharpe']:.2f}, MaxDD = {bl_metrics['max_dd']*100:.1f}%
- → **{verdict}**
"""
    (OUTPUT_DIR / "exp79_findings.md").write_text(fdoc, encoding="utf-8")
    logger.info("Wrote exp79_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"BL Sharpe={bl_metrics['sharpe']:.3f}  CAGR={bl_metrics['cagr']*100:.1f}%  MaxDD={bl_metrics['max_dd']*100:.1f}%")
    print(f"Baselines: EW={eq_metrics['sharpe']:.2f}  SPY={spy_metrics['sharpe']:.2f}  60/40={sf_metrics['sharpe']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
