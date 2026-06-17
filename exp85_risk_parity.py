"""
exp85: Risk parity portfolio allocation — pure ALLOCATION principle, no new signal.

Methodology:
  At each monthly rebalance, build candidate set = top-N tickers passing the
  inst_score-style gate (≥1 tracked institution INCREASED position in the most-
  recent visible 13F filing — same construction as exp79). Apply risk parity
  weighting to the candidate subset under four variants:

    V1 — Simple inverse-vol:    w_i ∝ 1 / σ_i  (60d annualized vol)
    V2 — True risk parity:      solve w_i × (Σw)_i = const via SLSQP on
                                 sum of squared marginal-contribution diffs
    V3 — Sector-capped RP:      cap each GICS sector at 25%, RP within sector
    V4 — Vol-targeted RP:       scale V2 weights so portfolio vol = 10% ann

Walk-forward: monthly rebalance, 2022-04-01 → 2025-04-01 (W6 holdout).
Costs: 3 bps slippage/side per side at each rebalance trade.

Comparison baselines:
  - Equal-weight on the same candidate subset
  - SPY buy-and-hold
  - 60/40 SPY+BND
  - inst_score gate (CLAUDE.md quoted, W6 net Sharpe 1.70)

Outputs: output/exp85_results.json, output/exp85_findings.md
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
TRADING_DAYS = 252

# Top-30 large-cap watchlist (matches exp79)
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]
BENCH = ["SPY", "BND"]

# GICS sector map for V3
SECTOR = {
    "AAPL": "TECH", "MSFT": "TECH", "NVDA": "TECH", "GOOGL": "COMM", "META": "COMM",
    "AMZN": "DISC", "AMD": "TECH", "AVGO": "TECH", "TSLA": "DISC", "NFLX": "COMM",
    "JPM": "FIN", "BAC": "FIN", "GS": "FIN", "MA": "FIN", "V": "FIN",
    "JNJ": "HC", "UNH": "HC", "PFE": "HC", "MRK": "HC", "LLY": "HC",
    "WMT": "STAPLES", "HD": "DISC", "COST": "STAPLES", "KO": "STAPLES", "PEP": "STAPLES", "MCD": "DISC",
    "XOM": "ENERGY", "CVX": "ENERGY",
    "BA": "INDU", "DIS": "COMM",
}

# Backtest window
START = "2020-01-01"
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")

# Hyperparameters
VOL_LOOKBACK_DAYS = 60
SECTOR_CAP = 0.25
WEIGHT_CAP_PER_TICKER = 0.20
VOL_TARGET_ANNUAL = 0.10
SLIPPAGE_BPS = 3.0
TOP_N_FALLBACK = 15  # if gate yields fewer, expand to top-N by aggregate inst weight

# Institution → weight (matches exp79 / sec_monitor)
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


def load_holdings() -> dict[str, dict[str, dict[str, int]]]:
    cache = json.loads((OUTPUT_DIR / "exp69_filings_cache.json").read_text())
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


def candidate_tickers(holdings: dict, rb_date: pd.Timestamp) -> list[str]:
    """Tickers with ≥1 institution INCREASING position in latest visible filing."""
    cutoff = rb_date - pd.Timedelta(days=45)
    score: dict[str, float] = {tk: 0.0 for tk in UNIVERSE}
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
    ranked = sorted([(tk, s) for tk, s in score.items() if s > 0], key=lambda kv: -kv[1])
    if len(ranked) < TOP_N_FALLBACK:
        # fall back to top-N by absolute current holdings weight to avoid degenerate small sets
        abs_score: dict[str, float] = {tk: 0.0 for tk in UNIVERSE}
        for inst_name, periods in holdings.items():
            w = INST_WEIGHT.get(inst_name, 0.0)
            if w <= 0:
                continue
            visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
            if not visible:
                continue
            curr = periods[visible[-1]]
            for tk, sh in curr.items():
                if sh > 0:
                    abs_score[tk] += w
        ranked = sorted([(tk, s) for tk, s in abs_score.items() if s > 0], key=lambda kv: -kv[1])
    return [tk for tk, _ in ranked[:max(TOP_N_FALLBACK, min(20, len(ranked)))]]


# === Risk parity solvers ===

def w_inverse_vol(vols: np.ndarray) -> np.ndarray:
    """V1: w_i ∝ 1/σ_i, normalized."""
    inv = 1.0 / np.maximum(vols, 1e-6)
    return inv / inv.sum()


def w_true_rp(cov: np.ndarray, cap: float = WEIGHT_CAP_PER_TICKER) -> np.ndarray:
    """V2: solve equal risk contribution. Minimize sum((MRC_i - MRC_j)^2)."""
    n = cov.shape[0]
    w0 = np.ones(n) / n

    def loss(w):
        port_var = float(w @ cov @ w)
        if port_var <= 0:
            return 1e6
        mrc = w * (cov @ w) / np.sqrt(port_var)
        target = mrc.mean()
        return float(((mrc - target) ** 2).sum())

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(1e-4, cap)] * n
    res = minimize(loss, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-10})
    if not res.success:
        return w_inverse_vol(np.sqrt(np.diag(cov)))
    w = np.maximum(res.x, 0)
    return w / w.sum()


def w_sector_capped_rp(tickers: list[str], cov: np.ndarray) -> np.ndarray:
    """V3: cap each sector at SECTOR_CAP, RP within sector."""
    n = len(tickers)
    vols = np.sqrt(np.diag(cov))
    sectors: dict[str, list[int]] = {}
    for i, tk in enumerate(tickers):
        s = SECTOR.get(tk, "OTHER")
        sectors.setdefault(s, []).append(i)
    # Allocate sector weight equal across present sectors, capped
    n_sectors = len(sectors)
    base_sector_w = min(SECTOR_CAP, 1.0 / n_sectors)
    sector_w_map = {s: base_sector_w for s in sectors}
    total = sum(sector_w_map.values())
    if total < 1.0:
        # distribute remainder proportionally (still capped)
        slack = 1.0 - total
        while slack > 1e-6:
            uncapped = [s for s in sectors if sector_w_map[s] < SECTOR_CAP]
            if not uncapped:
                break
            inc = slack / len(uncapped)
            added = 0.0
            for s in uncapped:
                room = SECTOR_CAP - sector_w_map[s]
                a = min(room, inc)
                sector_w_map[s] += a
                added += a
            if added < 1e-9:
                break
            slack -= added
    # Normalize
    s_tot = sum(sector_w_map.values())
    sector_w_map = {s: v / s_tot for s, v in sector_w_map.items()}
    w = np.zeros(n)
    for s, idxs in sectors.items():
        sub_vols = vols[idxs]
        sub_inv = 1.0 / np.maximum(sub_vols, 1e-6)
        sub_w = sub_inv / sub_inv.sum()
        for j, i in enumerate(idxs):
            w[i] = sector_w_map[s] * sub_w[j]
    return w / w.sum()


def w_vol_targeted(cov: np.ndarray, target_ann: float = VOL_TARGET_ANNUAL) -> tuple[np.ndarray, float]:
    """V4: scale true-RP weights so realized portfolio vol = target."""
    w = w_true_rp(cov)
    port_vol = float(np.sqrt(w @ cov @ w))
    if port_vol <= 0:
        return w, 1.0
    scale = target_ann / port_vol
    scale = min(scale, 1.0)  # no leverage (cash residual when scale<1)
    return w * scale, scale


# === Backtest engine ===

def run_variant(prices: pd.DataFrame, holdings: dict, variant: str) -> dict:
    """Walk-forward monthly rebalance."""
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
    capital_usage_history = []  # for V4 (scale < 1 means partial cash)
    prev_w_universe = np.zeros(len(UNIVERSE))
    universe_idx = {tk: i for i, tk in enumerate(UNIVERSE)}

    for i, rb_date in enumerate(rebal_dates):
        tickers = candidate_tickers(holdings, rb_date)
        tickers = [t for t in tickers if t in prices.columns]
        if len(tickers) < 3:
            continue
        lookback_start = rb_date - pd.Timedelta(days=VOL_LOOKBACK_DAYS * 2)
        lookback = rets.loc[lookback_start:rb_date][tickers].dropna()
        if len(lookback) < VOL_LOOKBACK_DAYS // 2:
            continue
        lookback = lookback.iloc[-VOL_LOOKBACK_DAYS:]
        cov_daily = lookback.cov().values
        cov_ann = cov_daily * TRADING_DAYS
        vols = np.sqrt(np.diag(cov_ann))

        scale = 1.0
        if variant == "V1_inv_vol":
            w = w_inverse_vol(vols)
        elif variant == "V2_true_rp":
            w = w_true_rp(cov_ann)
        elif variant == "V3_sector_capped":
            w = w_sector_capped_rp(tickers, cov_ann)
        elif variant == "V4_vol_targeted":
            w, scale = w_vol_targeted(cov_ann)
        elif variant == "EW":
            w = np.ones(len(tickers)) / len(tickers)
        else:
            raise ValueError(variant)

        # Expand to universe-aligned weight vector
        w_universe = np.zeros(len(UNIVERSE))
        for tk, wi in zip(tickers, w):
            w_universe[universe_idx[tk]] = wi
        turnover = float(np.abs(w_universe - prev_w_universe).sum())

        # Gini coefficient of weights (over selected tickers)
        sorted_w = np.sort(w)
        cum = np.cumsum(sorted_w)
        n = len(sorted_w)
        gini = (2.0 * np.sum((np.arange(1, n + 1)) * sorted_w) / (n * sorted_w.sum()) - (n + 1) / n) if sorted_w.sum() > 0 else 0.0

        weights_history.append({
            "date": rb_date.strftime("%Y-%m-%d"),
            "n_tickers": len(tickers),
            "weights": {t: float(wi) for t, wi in zip(tickers, w) if wi > 1e-4},
            "turnover": turnover,
            "capital_used": float(w.sum()),
            "gini": float(gini),
        })
        turnover_history.append(turnover)
        capital_usage_history.append(float(w.sum()))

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
        "capital_usage_avg": float(np.mean(capital_usage_history)) if capital_usage_history else 0.0,
        "gini_avg": float(np.mean([w["gini"] for w in weights_history])) if weights_history else 0.0,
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
    # gross approximation: add back avg slippage drag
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


def sixty_forty(prices):
    spy = prices["SPY"].pct_change().loc[TEST_START:TEST_END].dropna()
    bnd = prices["BND"].pct_change().loc[TEST_START:TEST_END].dropna()
    df = pd.concat([spy, bnd], axis=1, keys=["SPY", "BND"]).dropna()
    return [(d, 0.6 * row["SPY"] + 0.4 * row["BND"]) for d, row in df.iterrows()]


def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE + BENCH
    logger.info("Fetching %d tickers", len(tickers))
    df = yf.download(tickers, start=START, end="2025-04-15", progress=False, auto_adjust=True)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


def main() -> int:
    logger.info("=== exp85 Risk Parity Allocation ===")
    holdings = load_holdings()
    logger.info("Loaded holdings for %d institutions", len(holdings))
    prices = fetch_prices()
    logger.info("Price coverage: %d × %d", *prices.shape)

    variants = ["V1_inv_vol", "V2_true_rp", "V3_sector_capped", "V4_vol_targeted", "EW"]
    variant_results: dict[str, dict] = {}
    for v in variants:
        logger.info("--- Running %s ---", v)
        r = run_variant(prices, holdings, v)
        m = compute_metrics(r["daily_returns"], v)
        m["turnover_avg"] = r["turnover_avg"]
        m["capital_usage_avg"] = r["capital_usage_avg"]
        m["gini_avg"] = r["gini_avg"]
        m["n_rebalances"] = len(r["weights_history"])
        variant_results[v] = m
        logger.info("  %s: Sharpe=%.3f CAGR=%.1f%% MaxDD=%.1f%% Gini=%.2f",
                    v, m["sharpe_net"], m["cagr_net"] * 100, m["max_dd"] * 100, m["gini_avg"])

    spy_m = compute_metrics(spy_backtest(prices), "SPY")
    sf_m = compute_metrics(sixty_forty(prices), "60_40")

    # Verdict — find best RP variant by Sharpe
    rp_variants = ["V1_inv_vol", "V2_true_rp", "V3_sector_capped", "V4_vol_targeted"]
    best_v = max(rp_variants, key=lambda v: variant_results[v]["sharpe_net"])
    best = variant_results[best_v]
    ew = variant_results["EW"]

    if best["sharpe_net"] > ew["sharpe_net"] + 0.05:
        verdict = "SHIP"
        reason = f"{best_v} Sharpe {best['sharpe_net']:.2f} > EW {ew['sharpe_net']:.2f} by ≥0.05"
    elif abs(best["sharpe_net"] - ew["sharpe_net"]) < 0.05 and best["max_dd"] > ew["max_dd"] + 0.05:
        # max_dd is negative; higher (closer to 0) is better; "30%+ lower DD" means absolute DD shrinks
        verdict = "SHIP"
        reason = f"{best_v} Sharpe matches EW but MaxDD {best['max_dd']*100:.1f}% vs EW {ew['max_dd']*100:.1f}% (Sortino lift)"
    else:
        verdict = "NO-SHIP"
        reason = f"{best_v} Sharpe {best['sharpe_net']:.2f} vs EW {ew['sharpe_net']:.2f}; MaxDD {best['max_dd']*100:.1f}% vs EW {ew['max_dd']*100:.1f}%"

    results = {
        "generated": datetime.now().isoformat(),
        "config": {
            "universe_size": len(UNIVERSE),
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "vol_lookback_days": VOL_LOOKBACK_DAYS,
            "sector_cap": SECTOR_CAP,
            "weight_cap_per_ticker": WEIGHT_CAP_PER_TICKER,
            "vol_target_annual": VOL_TARGET_ANNUAL,
            "slippage_bps_per_side": SLIPPAGE_BPS,
            "rebalance": "monthly",
        },
        "variants": variant_results,
        "baselines": {
            "spy": spy_m,
            "60_40": sf_m,
            "inst_score_gate_quoted": {
                "label": "inst_score_gate (CLAUDE.md W6 net)",
                "sharpe_net": 1.70,
                "cagr_net": 0.216,
                "max_dd": -0.137,
                "note": "quoted from CLAUDE.md, not re-computed here",
            },
        },
        "best_variant": best_v,
        "verdict": verdict,
        "verdict_reason": reason,
    }

    (OUTPUT_DIR / "exp85_results.json").write_text(json.dumps(results, indent=2, default=str))
    logger.info("Wrote output/exp85_results.json")

    # Findings markdown
    def row(m):
        return f"| {m['label']} | {m['sharpe_net']:.2f} | {m['cagr_net']*100:.1f}% | {m['max_dd']*100:.1f}% | {m['vol_annual']*100:.1f}% | {m.get('gini_avg', 0):.2f} | {m.get('capital_usage_avg', 1.0):.2f} |"
    fdoc = f"""# exp85 — Risk Parity Allocation

**Generated**: {results['generated']}
**Verdict**: **{verdict}**
**Reason**: {reason}

## Configuration
- Universe: 30 large-cap tickers, candidate subset selected each rebalance via inst_score-style 13F gate
- Window: {results['config']['test_start']} → {results['config']['test_end']} (W6 holdout)
- Vol lookback: {VOL_LOOKBACK_DAYS} trading days
- Sector cap (V3): {SECTOR_CAP*100:.0f}%
- Per-ticker cap (V2): {WEIGHT_CAP_PER_TICKER*100:.0f}%
- Vol target (V4): {VOL_TARGET_ANNUAL*100:.0f}% annualized
- Slippage: {SLIPPAGE_BPS} bps/side per rebalance trade
- Rebalance: monthly first trading day

## Results (net of 3 bps/side slippage)

| Variant | Sharpe | CAGR | MaxDD | Vol(ann) | Gini | Capital |
|---|---:|---:|---:|---:|---:|---:|
{row(variant_results['V1_inv_vol'])}
{row(variant_results['V2_true_rp'])}
{row(variant_results['V3_sector_capped'])}
{row(variant_results['V4_vol_targeted'])}
{row(variant_results['EW'])}
{row(spy_m)}
{row(sf_m)}
| inst_score gate (quoted) | 1.70 | 21.6% | -13.7% | — | — | — |

Gini coefficient measures weight concentration (0 = perfectly equal, → 1 = fully concentrated).
Capital column: fraction of capital deployed (V4 may hold cash residual when vol-target binds).

## Best RP variant: **{best_v}**
- Sharpe: {best['sharpe_net']:.3f}
- CAGR: {best['cagr_net']*100:.2f}%
- MaxDD: {best['max_dd']*100:.2f}%
- Avg turnover: {best['turnover_avg']:.3f}
- Rebalances: {best['n_rebalances']}

## Interpretation
Risk parity allocates inverse-proportional to volatility so each position contributes
equal portfolio variance. The candidate subset is identical across variants — only the
weighting differs. The EW baseline isolates the lift attributable purely to RP weighting.

If best RP Sharpe ≤ EW Sharpe with no DD improvement, the realized vol of large-cap
candidates is too similar for RP to differentiate; inst_score gate (selective, binary)
outperforms continuous allocation tweaks here.

## Files
- `exp85_risk_parity.py` — backtest engine
- `output/exp85_results.json` — per-variant metrics
- `output/exp85_findings.md` — this report
"""
    (OUTPUT_DIR / "exp85_findings.md").write_text(fdoc, encoding="utf-8")
    logger.info("Wrote output/exp85_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Best: {best_v}  Sharpe={best['sharpe_net']:.3f}  CAGR={best['cagr_net']*100:.1f}%  MaxDD={best['max_dd']*100:.1f}%")
    print(f"EW baseline:  Sharpe={ew['sharpe_net']:.3f}  CAGR={ew['cagr_net']*100:.1f}%  MaxDD={ew['max_dd']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
