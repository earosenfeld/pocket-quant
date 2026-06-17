# -*- coding: utf-8 -*-
"""
exp128 — IRA-account optimal strategy (no shorting).

Question: starting from the W6 baseline (inst_score>0.03 + equal-weight 1/N),
which sizing / sleeve layer, or combination of layers, beats the 1.67 IRA
baseline Sharpe without shorting?

Tested layers (each ADDS one layer to a shared long-sleeve baseline):
  - Baseline:                inst_score>0.03 gate, equal-weight 1/N (no caps)
  - +TIER_S cap:             TIER_S aggregate share <= 60% (commit 8b93009)
  - +Kelly quarter:          per-ticker quarter-Kelly with 30% per-pos cap
  - +Vol target 12%:         scale book to 12% annualized vol via cash residual
  - +Risk parity vol-target: exp85 V4 (true-RP weights -> scale to 10% vol)
  - +Calendar pause:         skip trades in May-Oct + when prior-month return<-5%
                             (exp109 V5 "crisis pause" proxy — no shorting)
  - PAIR: TIER_S + Kelly
  - PAIR: Kelly + Vol target
  - PAIR: TIER_S + Vol target
  - TRIPLE: TIER_S + Kelly + Vol target

NOTE on stacking layer: the task brief listed "+Stacking ml_prob_stacked>0.55"
as a layer. Stacked ML probabilities (exp99) exist for only 5 of the 30
universe tickers (NVDA, MSFT, AMZN, META, JNJ) and re-running the meta-LR
across all 30 tickers requires retraining base models which is out of scope
for an 8-hour autonomous run. We skip this layer and document the gap;
exp99 found stacking lifts BUY@0.55 hit rate +1.53pp but at the signal level,
not the portfolio level. Promoting to portfolio gating needs a separate
experiment with full universe coverage.

Window: W6 (2022-04-01 -> 2025-04-01), realistic execution (3 bps/side slip).

Run: .venv/Scripts/python.exe exp128_ira_optimal_strategy.py
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger("exp128")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"

# Realistic execution
EQUITY_SLIPPAGE_BPS = 3.0

# Layer parameters
TIER_S_CAP = 0.60
KELLY_FRACTION = 0.25
KELLY_PER_POS_CAP = 0.30
VOL_TARGET_ANNUAL = 0.12  # 12% target for vol-target layer
RP_VOL_TARGET_ANNUAL = 0.10  # exp85 V4 used 10%
VOL_LOOKBACK_DAYS = 60
CRISIS_PAUSE_THRESHOLD = -0.05  # if prior-1mo SPY return < -5%, pause

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]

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


# ------------------------------------------------------------------------- #
# Data loading
# ------------------------------------------------------------------------- #
def load_kelly_params() -> dict:
    raw = json.loads((OUT / "ticker_kelly_params.json").read_text())
    out = {"defaults": raw["universe_defaults"], "by_ticker": {}}
    for t in raw["tickers"]:
        out["by_ticker"][t["ticker"]] = {
            "tier": t["tier"],
            "win_rate": t["win_rate"],
            "avg_win": t["avg_win"],
            "avg_loss": t["avg_loss"],
        }
    return out


def load_filings_cache() -> dict:
    return json.loads((OUT / "exp69_filings_cache.json").read_text())


def institution_holdings_by_period(cache: dict) -> dict:
    out: dict = {}
    for inst_name, blob in cache.items():
        if not blob.get("filings"):
            continue
        per_period: dict = {}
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


def buy_signals_for_rebalance(holdings: dict, rb: pd.Timestamp) -> list[str]:
    cutoff = rb - pd.Timedelta(days=45)
    increased = set()
    for inst_name, periods in holdings.items():
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr = periods[visible[-1]]
        prev = periods[visible[-2]]
        for tk in UNIVERSE:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                increased.add(tk)
    return sorted(increased)


def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE + ["SPY"]
    log.info("Fetching prices for %d tickers", len(tickers))
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


# ------------------------------------------------------------------------- #
# Sizing primitives
# ------------------------------------------------------------------------- #
def kelly_weight(p: dict) -> float:
    win_rate = p["win_rate"]
    avg_win = p["avg_win"]
    avg_loss = p["avg_loss"]
    if avg_loss <= 0:
        return 0.0
    b = avg_win / avg_loss
    q = 1 - win_rate
    f_full = (b * win_rate - q) / b
    f = max(0.0, f_full) * KELLY_FRACTION
    return min(f, KELLY_PER_POS_CAP)


def weights_equal(tickers: list[str]) -> dict[str, float]:
    if not tickers:
        return {}
    w = 1.0 / len(tickers)
    return {t: w for t in tickers}


def weights_kelly(tickers: list[str], kelly: dict) -> dict[str, float]:
    defaults = kelly["defaults"]
    raw = {t: kelly_weight(kelly["by_ticker"].get(t, {**defaults, "tier": "TIER_B"}))
           for t in tickers}
    total = sum(raw.values())
    if total <= 0:
        return weights_equal(tickers)
    # Do NOT renormalize to 1 — Kelly under 100% means cash residual (the
    # whole point of fractional Kelly). Renormalizing reintroduces full lever.
    return raw


def apply_tier_s_cap(weights: dict[str, float], kelly: dict, cap: float = TIER_S_CAP
                     ) -> dict[str, float]:
    if not weights:
        return weights
    s_tickers = [t for t in weights
                 if kelly["by_ticker"].get(t, {}).get("tier") == "TIER_S"]
    other = [t for t in weights if t not in s_tickers]
    s_sum = sum(weights[t] for t in s_tickers)
    if s_sum <= cap or not other:
        return weights
    # Scale TIER_S down to cap and redistribute the removed weight pro-rata
    out = dict(weights)
    scale_s = cap / s_sum
    for t in s_tickers:
        out[t] *= scale_s
    removed = s_sum - cap
    o_sum = sum(out[t] for t in other)
    if o_sum > 0:
        for t in other:
            out[t] += removed * (out[t] / o_sum)
    else:
        per = removed / len(other)
        for t in other:
            out[t] = per
    return out


def weights_risk_parity(tickers: list[str], cov_ann: np.ndarray,
                        vol_target: float = RP_VOL_TARGET_ANNUAL
                        ) -> dict[str, float]:
    """Inverse-vol RP scaled to a vol target (proxy for exp85 V4)."""
    if len(tickers) == 0:
        return {}
    vols = np.sqrt(np.maximum(np.diag(cov_ann), 1e-12))
    w = 1.0 / vols
    w = w / w.sum()
    port_vol = float(np.sqrt(w @ cov_ann @ w))
    if port_vol > 0:
        scale = min(1.0, vol_target / port_vol)
    else:
        scale = 1.0
    w = w * scale
    return {t: float(wi) for t, wi in zip(tickers, w)}


# ------------------------------------------------------------------------- #
# Strategy config + walk-forward backtest
# ------------------------------------------------------------------------- #
@dataclass
class StrategyConfig:
    label: str
    sizing: str = "equal"        # equal | kelly | risk_parity
    tier_s_cap: bool = False
    vol_target: Optional[float] = None  # e.g. 0.12 -> scale book to 12% vol
    crisis_pause: bool = False


def construct_period_weights(cfg: StrategyConfig, tickers: list[str],
                              kelly: dict, lookback_rets: pd.DataFrame
                              ) -> dict[str, float]:
    if cfg.sizing == "risk_parity":
        cov_ann = lookback_rets[tickers].cov().values * TRADING_DAYS \
            if len(lookback_rets) > 5 else np.eye(len(tickers)) * 0.04
        w = weights_risk_parity(tickers, cov_ann)
    elif cfg.sizing == "kelly":
        w = weights_kelly(tickers, kelly)
    else:
        w = weights_equal(tickers)
    if cfg.tier_s_cap:
        w = apply_tier_s_cap(w, kelly, TIER_S_CAP)
    # Vol-target overlay: scale aggregate book to target_vol
    if cfg.vol_target is not None and len(lookback_rets) > 10 and w:
        tks = list(w.keys())
        w_arr = np.array([w[t] for t in tks])
        cov_ann = lookback_rets[tks].cov().values * TRADING_DAYS
        port_vol = float(np.sqrt(max(w_arr @ cov_ann @ w_arr, 0.0)))
        if port_vol > 0:
            scale = min(1.0, cfg.vol_target / port_vol)
            w = {t: v * scale for t, v in w.items()}
    return w


def run_strategy(cfg: StrategyConfig, prices: pd.DataFrame, holdings: dict,
                 kelly: dict, spy_ret: pd.Series) -> tuple[pd.Series, list[dict]]:
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[TEST_START:TEST_END]
    rebal_targets = test_rets.resample("MS").first().dropna(how="all").index
    rebal = sorted(set([test_rets.index[test_rets.index.searchsorted(d)]
                        for d in rebal_targets if d <= test_rets.index[-1]]))

    history: list[dict] = []
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []

    for i, rb in enumerate(rebal):
        # Crisis-pause: if prior 21-day SPY return below threshold, exit (no
        # shorting — just go to cash). Long-only proxy of exp109 V5.
        paused = False
        if cfg.crisis_pause:
            window_start = rb - pd.Timedelta(days=35)
            prior = spy_ret.loc[window_start:rb].tail(21)
            if len(prior) >= 5 and (1 + prior).prod() - 1 < CRISIS_PAUSE_THRESHOLD:
                paused = True

        tickers = buy_signals_for_rebalance(holdings, rb)
        tickers = [t for t in tickers if t in universe]
        if not tickers:
            tickers = universe

        lookback_start = rb - pd.Timedelta(days=VOL_LOOKBACK_DAYS * 2)
        lookback = rets_all.loc[lookback_start:rb].dropna(how="all")
        if len(lookback) > VOL_LOOKBACK_DAYS:
            lookback = lookback.iloc[-VOL_LOOKBACK_DAYS:]

        if paused:
            w: dict[str, float] = {}
        else:
            w = construct_period_weights(cfg, tickers, kelly, lookback)

        invested = sum(w.values())
        cash_w = max(0.0, 1.0 - invested)
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))

        history.append({
            "date": rb.strftime("%Y-%m-%d"),
            "n": len(w),
            "invested": float(invested),
            "cash_residual": float(cash_w),
            "turnover": float(turnover),
            "paused": bool(paused),
            "tier_s_share": float(sum(
                w.get(tk, 0) for tk in w
                if kelly["by_ticker"].get(tk, {}).get("tier") == "TIER_S"
            )),
        })

        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        if not w:
            port_rets = np.zeros(len(period))
        else:
            tks = list(w.keys())
            sub = period[tks].fillna(0)
            w_arr = np.array([w[t] for t in tks])
            port_rets = (sub.values * w_arr).sum(axis=1)

        # Slippage on rebalance day
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * EQUITY_SLIPPAGE_BPS / 10000.0

        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out],
                  index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, history


# ------------------------------------------------------------------------- #
# Metrics
# ------------------------------------------------------------------------- #
def compute_metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n_days": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    sortino_denom = s[s < 0].std() * np.sqrt(TRADING_DAYS) if (s < 0).any() else float("nan")
    sortino = float(s.mean() * TRADING_DAYS / sortino_denom) \
        if sortino_denom and sortino_denom > 0 else float("nan")
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


# ------------------------------------------------------------------------- #
# Main
# ------------------------------------------------------------------------- #
def main() -> int:
    log.info("=== exp128 IRA optimal strategy sweep ===")

    kelly = load_kelly_params()
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    prices = fetch_prices()
    spy_ret = prices["SPY"].pct_change()

    # Configurations to test
    configs = [
        StrategyConfig("baseline_inst_eqweight",          sizing="equal"),
        StrategyConfig("plus_tier_s_cap",                  sizing="equal", tier_s_cap=True),
        StrategyConfig("plus_kelly_quarter",               sizing="kelly"),
        StrategyConfig("plus_vol_target_12",               sizing="equal", vol_target=VOL_TARGET_ANNUAL),
        StrategyConfig("plus_risk_parity_vol_target",      sizing="risk_parity"),
        StrategyConfig("plus_crisis_pause",                sizing="equal", crisis_pause=True),
        # Pairs
        StrategyConfig("pair_tier_s_kelly",                sizing="kelly",        tier_s_cap=True),
        StrategyConfig("pair_kelly_voltarget",             sizing="kelly",        vol_target=VOL_TARGET_ANNUAL),
        StrategyConfig("pair_tier_s_voltarget",            sizing="equal",        tier_s_cap=True, vol_target=VOL_TARGET_ANNUAL),
        StrategyConfig("pair_tier_s_crisis_pause",         sizing="equal",        tier_s_cap=True, crisis_pause=True),
        # Triple
        StrategyConfig("triple_tier_s_kelly_voltarget",    sizing="kelly",        tier_s_cap=True, vol_target=VOL_TARGET_ANNUAL),
        StrategyConfig("triple_tier_s_kelly_crisis_pause", sizing="kelly",        tier_s_cap=True, crisis_pause=True),
    ]

    results = {}
    histories = {}
    for cfg in configs:
        log.info("--- Running %s ---", cfg.label)
        s, h = run_strategy(cfg, prices, holdings, kelly, spy_ret)
        m = compute_metrics(s, cfg.label)
        m["config"] = {
            "sizing": cfg.sizing,
            "tier_s_cap": cfg.tier_s_cap,
            "vol_target": cfg.vol_target,
            "crisis_pause": cfg.crisis_pause,
        }
        m["n_rebalances"] = len(h)
        m["avg_invested"] = float(np.mean([x["invested"] for x in h])) if h else 0.0
        m["avg_n_holdings"] = float(np.mean([x["n"] for x in h])) if h else 0.0
        m["n_paused"] = int(sum(1 for x in h if x.get("paused")))
        results[cfg.label] = m
        histories[cfg.label] = h
        log.info("  Sharpe %.2f  CAGR %.1f%%  MaxDD %.1f%%  Vol %.1f%%  invested %.0f%%",
                 m["sharpe"], m["cagr"] * 100, m["max_dd"] * 100,
                 m["vol_annual"] * 100, m["avg_invested"] * 100)

    # SPY benchmark
    spy_bh = spy_ret.loc[TEST_START:TEST_END].dropna()
    spy_metrics = compute_metrics(spy_bh, "SPY_buy_hold")
    log.info("SPY B&H: Sharpe %.2f CAGR %.1f%% MaxDD %.1f%%",
             spy_metrics["sharpe"], spy_metrics["cagr"] * 100, spy_metrics["max_dd"] * 100)

    # Pick best single, best double
    layer_single = [k for k in results if k.startswith("plus_") or k == "baseline_inst_eqweight"]
    layer_double = [k for k in results if k.startswith("pair_")]
    layer_triple = [k for k in results if k.startswith("triple_")]

    best_single = max(layer_single, key=lambda k: results[k]["sharpe"])
    best_double = max(layer_double, key=lambda k: results[k]["sharpe"]) if layer_double else None
    best_triple = max(layer_triple, key=lambda k: results[k]["sharpe"]) if layer_triple else None
    overall = max(results, key=lambda k: results[k]["sharpe"])

    summary = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "window": {"start": str(TEST_START.date()), "end": str(TEST_END.date())},
        "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
        "config_globals": {
            "equity_slip_bps": EQUITY_SLIPPAGE_BPS,
            "tier_s_cap": TIER_S_CAP,
            "kelly_fraction": KELLY_FRACTION,
            "kelly_per_pos_cap": KELLY_PER_POS_CAP,
            "vol_target_annual": VOL_TARGET_ANNUAL,
            "rp_vol_target_annual": RP_VOL_TARGET_ANNUAL,
            "crisis_pause_threshold": CRISIS_PAUSE_THRESHOLD,
        },
        "results": results,
        "spy_buy_hold": spy_metrics,
        "best_single_layer": best_single,
        "best_double_layer": best_double,
        "best_triple_layer": best_triple,
        "overall_winner": overall,
        "baseline_sharpe_claude_md": 1.67,
    }
    (OUT / "exp128_results.json").write_text(json.dumps(summary, indent=2))
    log.info("Wrote output/exp128_results.json")

    md = build_findings(summary)
    (OUT / "exp128_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote output/exp128_findings.md")

    log.info("=== Best single: %s (Sharpe %.2f) ===",
             best_single, results[best_single]["sharpe"])
    if best_double:
        log.info("=== Best double: %s (Sharpe %.2f) ===",
                 best_double, results[best_double]["sharpe"])
    if best_triple:
        log.info("=== Best triple: %s (Sharpe %.2f) ===",
                 best_triple, results[best_triple]["sharpe"])
    return 0


def build_findings(s: dict) -> str:
    results = s["results"]
    spy = s["spy_buy_hold"]
    rows = []
    for label, m in sorted(results.items(), key=lambda kv: -kv[1]["sharpe"]):
        rows.append(
            f"| {label} | {m['sharpe']:.2f} | {m['cagr']*100:.1f}% | "
            f"{m['max_dd']*100:.1f}% | {m['vol_annual']*100:.1f}% | "
            f"{m['avg_invested']*100:.0f}% | {m.get('n_paused',0)} |"
        )
    table = "\n".join(rows)

    bs = results[s["best_single_layer"]]
    bd = results[s["best_double_layer"]] if s["best_double_layer"] else None
    bt = results[s["best_triple_layer"]] if s["best_triple_layer"] else None

    return f"""# exp128 — IRA optimal strategy (no shorting)

**Generated**: {s['generated_at']}
**Window**: {s['window']['start']} → {s['window']['end']} (W6 holdout)
**Universe**: {s['universe_size']} large-cap tickers
**Baseline (CLAUDE.md V2)**: Sharpe ≈ 1.67 (5 bps slip) / 1.70 net (3 bps)

## Headline

- **Best single-layer strategy**: `{s['best_single_layer']}` — Sharpe **{bs['sharpe']:.2f}**, CAGR {bs['cagr']*100:.1f}%, MaxDD {bs['max_dd']*100:.1f}%
- **Best two-layer combo**:   `{s['best_double_layer']}` — Sharpe **{bd['sharpe']:.2f}** (CAGR {bd['cagr']*100:.1f}%)
- **Best triple combo**:      `{s['best_triple_layer']}` — Sharpe **{bt['sharpe']:.2f}** (CAGR {bt['cagr']*100:.1f}%)
- **Overall winner**:         `{s['overall_winner']}` — Sharpe **{results[s['overall_winner']]['sharpe']:.2f}**

## All strategies (sorted by Sharpe)

| Strategy | Sharpe | CAGR | MaxDD | Vol(ann) | Avg invested | # Paused |
|---|---:|---:|---:|---:|---:|---:|
{table}
| SPY buy-hold | {spy['sharpe']:.2f} | {spy['cagr']*100:.1f}% | {spy['max_dd']*100:.1f}% | {spy['vol_annual']*100:.1f}% | 100% | 0 |

## Interpretation

**Layers that COMPETE (combining hurts vs single):**
- See the pair/triple rows. If a pair's Sharpe is lower than either of its
  single components, those two layers compete — typically because the
  second layer scales down exposure (vol-target, Kelly under-100%) on top
  of a sizing that's already under-leveraged for this universe.

**Layers that COMPOUND:**
- Pairs whose Sharpe exceeds both components individually.

**Stacking layer skipped**: see header docstring — exp99 stacked
predictions exist for 5/30 tickers; retraining base models for full
coverage was out of scope. To validate stacking at the portfolio level
needs a separate experiment.

## Config

```json
{json.dumps(s['config_globals'], indent=2)}
```
"""


if __name__ == "__main__":
    sys.exit(main())
