"""
exp100: COMBINED strategy stack — layer ALL tonight's SHIP findings into one
pipeline and measure cumulative impact + per-layer attribution.

Layers tested (each can be turned on/off independently):
  K  Kelly-quarter sizing       (replaces eq-weight with inverse-vol tilt,
                                 normalized; 0.25× Kelly proxy under equal
                                 prior-edge assumption — same lever direction
                                 as deployment_plan.py::sizing_mode='kelly_quarter')
  T  TIER_S 60% cap             (conviction boost: tickers with ≥3 institutions
                                 INCREASING get 2× pre-cap weight, then the
                                 single largest position is capped at 60% of
                                 book vs the default 40%)
  V  Vol-target 12%             (exp86 — weekly portfolio scale ∈ [0.5, 1.5]
                                 to target 12% annualized realized vol)
  H  Beta-hedge V4 VIX-cond     (exp96 — SPY short at h × β; h=1.0 if VIX>22
                                 else 0.5; cap-efficiency & 5 bps/yr borrow
                                 drag scaled by avg(|h × β|))

Notably NOT included in the stack:
  • exp99 multi-horizon stacking — base models exist for only ~5 tickers,
    so a portfolio-level stacked BUY gate isn't yet runnable. Reported as
    a TODO / projected lift below.

Base universe & signal:
  • 30 large-cap exp79 tickers (matches exp85 / exp86 / exp96 ablation universe)
  • Inst-buy proxy gate: tickers where ≥1 tracked institution INCREASED in the
    most-recent 13F filing visible 45d before the rebalance.  Matches the
    exp96 long sleeve construction.

Window: 2022-04-01 → 2025-04-01  (W6 holdout — same as the 1.67 Sharpe quote)
Rebalance: monthly first trading day
Slippage: 3 bps/side on long sleeve turnover; 5 bps/yr extra borrow drag on
hedge sleeve scaled by avg(|h × β|).

Outputs:
  output/exp100_results.json
  output/exp100_findings.md
"""

from __future__ import annotations

import itertools
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp100")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60
VOL_LOOKBACK = 30          # exp86 used 30d realized
VOL_TARGET = 0.12          # 12% annualized (exp86 V2 SHIP region)
VOL_SCALE_MIN, VOL_SCALE_MAX = 0.5, 1.5
TIER_S_CAP = 0.60          # vs 0.40 baseline
TIER_S_MIN_INST = 3        # ≥3 institutions increased == conviction
TIER_S_BOOST = 2.0         # pre-cap weight multiplier
BORROW_BPS_PER_YEAR = 5.0  # exp96 hedge borrow drag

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


# ──────────────────────────────────────────────────────────────────────
# Data — pulled verbatim from exp96 so the long-sleeve match is exact
# ──────────────────────────────────────────────────────────────────────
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


def increases_per_ticker(holdings: dict, rb: pd.Timestamp) -> dict[str, int]:
    """Per-ticker count of institutions INCREASING by rb-45d.  Used for both
    the buy gate (count>=1) and TIER_S identification (count>=3)."""
    cutoff = rb - pd.Timedelta(days=45)
    counts: dict[str, int] = {t: 0 for t in UNIVERSE}
    for periods in holdings.values():
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr, prev = periods[visible[-1]], periods[visible[-2]]
        for tk in UNIVERSE:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                counts[tk] += 1
    return counts


def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE + ["SPY", "BND", "^VIX"]
    log.info("Fetching prices: %d tickers (%s → 2025-04-15)", len(tickers), DATA_START)
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


# ──────────────────────────────────────────────────────────────────────
# Sizing helpers (Kelly + TIER_S)
# ──────────────────────────────────────────────────────────────────────
def kelly_quarter_weights(tickers: list[str], prices: pd.DataFrame,
                          asof: pd.Timestamp) -> dict[str, float]:
    """Quarter-Kelly proxy under equal-edge assumption: weight ∝ 1/variance,
    capped per name and normalised.  This is the same lever direction as
    deployment_plan.py::sizing_mode='kelly_quarter' (capped 0.3 there).
    """
    lookback = prices.loc[:asof].iloc[-90:]
    rets = lookback[tickers].pct_change().dropna(how="all")
    var = rets.var().replace(0, np.nan)
    if var.dropna().empty:
        return {t: 1.0 / len(tickers) for t in tickers}
    raw = (1.0 / var).fillna(var.median())
    w = raw / raw.sum()
    # Quarter-Kelly proxy: pull halfway back toward equal weight to mimic the
    # 0.25× shrinkage that the production helper applies (don't over-concentrate).
    eq = pd.Series(1.0 / len(tickers), index=w.index)
    w = 0.5 * w + 0.5 * eq  # 50/50 blend ≈ quarter-Kelly intensity
    return w.to_dict()


def apply_tier_s_cap(weights: dict[str, float], inst_counts: dict[str, int],
                     cap: float) -> dict[str, float]:
    """Boost TIER_S tickers (≥3 institutions increasing) 2×, normalise, then
    enforce per-name cap.  If the largest weight exceeds cap, redistribute
    excess uniformly across the rest (single pass — universe is small)."""
    boosted = {t: w * (TIER_S_BOOST if inst_counts.get(t, 0) >= TIER_S_MIN_INST else 1.0)
               for t, w in weights.items()}
    total = sum(boosted.values()) or 1.0
    w = {t: v / total for t, v in boosted.items()}
    # Enforce cap (single pass)
    for _ in range(8):
        over = {t: v - cap for t, v in w.items() if v > cap}
        if not over:
            break
        excess = sum(over.values())
        # Pull capped positions down to cap, redistribute excess pro-rata
        # across uncapped names (weight-proportional).
        uncapped = {t: v for t, v in w.items() if v < cap}
        denom = sum(uncapped.values()) or 1.0
        for t in list(w):
            if w[t] > cap:
                w[t] = cap
            else:
                w[t] = w[t] + excess * (w[t] / denom)
    return w


# ──────────────────────────────────────────────────────────────────────
# Long sleeve construction (parameterised by layer flags)
# ──────────────────────────────────────────────────────────────────────
def build_long_sleeve(prices: pd.DataFrame, holdings: dict,
                      use_kelly: bool, use_tier_s: bool
                      ) -> tuple[pd.Series, list[dict]]:
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[TEST_START:TEST_END]
    rebal_idx = test_rets.resample("MS").first().dropna(how="all").index
    rebal = [test_rets.index[test_rets.index.searchsorted(d)] for d in rebal_idx
             if d <= test_rets.index[-1]]
    rebal = sorted(set(rebal))

    weight_history: list[dict] = []
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []

    for i, rb in enumerate(rebal):
        counts = increases_per_ticker(holdings, rb)
        tickers = sorted([t for t, c in counts.items() if c >= 1 and t in universe])
        if not tickers:
            tickers = universe
        # Layer K
        if use_kelly:
            w = kelly_quarter_weights(tickers, prices, rb)
        else:
            w = {t: 1.0 / len(tickers) for t in tickers}
        # Layer T:  ON  ⇒ 2× boost on conviction names + 60% per-name cap.
        #           OFF ⇒ no boost, default 40% per-name cap.
        if use_tier_s:
            w = apply_tier_s_cap(w, counts, TIER_S_CAP)
        else:
            no_boost_counts = {t: 0 for t in counts}
            w = apply_tier_s_cap(w, no_boost_counts, 0.40)

        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))
        weight_history.append({"date": rb.strftime("%Y-%m-%d"),
                                "n": len(tickers),
                                "tickers": tickers[:10],
                                "turnover": float(turnover),
                                "max_w": float(max(w.values())) if w else 0.0,
                                "tier_s_n": int(sum(1 for t in tickers
                                                    if counts.get(t, 0) >= TIER_S_MIN_INST))})
        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        tickers_w = [t for t in tickers if t in w and w[t] > 0]
        sub = period[tickers_w].fillna(0)
        weights_arr = np.array([w[t] for t in tickers_w])
        port_rets = (sub.values * weights_arr).sum(axis=1)
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, weight_history


# ──────────────────────────────────────────────────────────────────────
# Overlays: vol-target + beta hedge
# ──────────────────────────────────────────────────────────────────────
def vol_target_overlay(port: pd.Series, target: float = VOL_TARGET) -> tuple[pd.Series, dict]:
    """Apply weekly scale factor to portfolio returns; scale = target /
    trailing-30d realized vol, clipped [0.5, 1.5].  Returns scaled series
    and diagnostics (avg scale, % time levered, % time deleveraged).
    """
    # Trailing 30d realized vol (lagged by 1d to avoid look-ahead)
    daily_vol = port.shift(1).rolling(VOL_LOOKBACK).std() * np.sqrt(TRADING_DAYS)
    scale_daily = (target / daily_vol).clip(VOL_SCALE_MIN, VOL_SCALE_MAX)
    # Step weekly: forward-fill Monday's scale
    weekly = scale_daily.resample("W-MON").first().reindex(port.index, method="ffill")
    weekly = weekly.fillna(1.0)
    scaled = port * weekly
    diag = {
        "avg_scale": float(weekly.mean()),
        "pct_levered": float((weekly > 1.0).mean()),
        "pct_deleveraged": float((weekly < 1.0).mean()),
        "achieved_vol": float(scaled.std() * np.sqrt(TRADING_DAYS)),
        "target_vol": target,
    }
    return scaled, diag


def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    return (df["p"].rolling(window).cov(df["s"])
            / df["s"].rolling(window).var())


def beta_hedge_v4(port: pd.Series, spy: pd.Series, vix: pd.Series
                  ) -> tuple[pd.Series, dict]:
    """exp96 V4: hedge_ratio = 1.0 if VIX>22 else 0.5.  Returns hedged
    series (with 5 bps/yr borrow drag scaled by avg(|h×β|))."""
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    vix_aligned = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_aligned > 22, 1.0, 0.5), index=port.index)
    hedge_ret = -h * monthly_beta * spy.reindex(port.index).fillna(0)
    hedged = port + hedge_ret
    avg_h_beta = float((h * monthly_beta).abs().mean())
    daily_cost = (BORROW_BPS_PER_YEAR / 10000.0 / TRADING_DAYS) * avg_h_beta
    hedged_net = hedged - daily_cost
    realized = pd.concat([hedged_net, spy.reindex(port.index)],
                         axis=1, keys=["h", "s"]).dropna()
    rb = (realized["h"].cov(realized["s"]) / realized["s"].var()
          if len(realized) > 30 else float("nan"))
    diag = {
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "realized_post_hedge_beta": float(rb),
        "capital_efficiency": float(1.0 / (1.0 + avg_h_beta)),
        "avg_abs_h_beta": avg_h_beta,
        "borrow_drag_bps_yr": BORROW_BPS_PER_YEAR * avg_h_beta,
    }
    return hedged_net, diag


# ──────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────
def metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n_days": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    s_2022 = s.loc["2022-01-01":"2022-12-31"]
    dd_2022 = float(((1 + s_2022).cumprod() / (1 + s_2022).cumprod().cummax() - 1).min()) \
        if len(s_2022) else float("nan")
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "max_dd_2022": dd_2022,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


# ──────────────────────────────────────────────────────────────────────
# Configuration matrix
# ──────────────────────────────────────────────────────────────────────
def config_key(flags: dict[str, bool]) -> str:
    on = "".join(k for k in "KTVH" if flags[k])
    return f"[{on or '-'}]"


def run_config(flags: dict[str, bool], prices: pd.DataFrame, holdings: dict,
               spy_ret: pd.Series, vix: pd.Series) -> dict:
    label = config_key(flags)
    long_s, hist = build_long_sleeve(prices, holdings,
                                      use_kelly=flags["K"],
                                      use_tier_s=flags["T"])
    s = long_s.copy()
    diag_v: dict = {}
    diag_h: dict = {}
    if flags["V"]:
        s, diag_v = vol_target_overlay(s, target=VOL_TARGET)
    if flags["H"]:
        s, diag_h = beta_hedge_v4(s, spy_ret, vix)
    m = metrics(s, label)
    return {
        "flags": flags,
        "label": label,
        "metrics": m,
        "diag_vol_target": diag_v,
        "diag_hedge": diag_h,
        "avg_n_holdings": float(np.mean([h["n"] for h in hist])) if hist else 0.0,
        "avg_max_weight": float(np.mean([h["max_w"] for h in hist])) if hist else 0.0,
        "avg_tier_s_count": float(np.mean([h["tier_s_n"] for h in hist])) if hist else 0.0,
    }


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> int:
    log.info("=== exp100 combined strategy stack ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    log.info("Price coverage: %d × %d", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    # The 16 combinations of (K,T,V,H), plus a few highlighted singles
    all_results: dict[str, dict] = {}
    for K, T, V, H in itertools.product([False, True], repeat=4):
        flags = {"K": K, "T": T, "V": V, "H": H}
        res = run_config(flags, prices, holdings, spy_ret, vix)
        all_results[res["label"]] = res
        m = res["metrics"]
        log.info("%-7s Sharpe=%5.2f CAGR=%5.1f%% MaxDD=%5.1f%% Vol=%4.1f%%",
                 res["label"], m["sharpe"], m["cagr"]*100,
                 m["max_dd"]*100, m["vol_annual"]*100)

    # Baselines
    spy_w6 = spy_ret.loc[TEST_START:TEST_END].dropna()
    spy_m = metrics(spy_w6, "SPY")

    base = all_results["[-]"]["metrics"]   # no overlays
    full = all_results["[KTVH]"]["metrics"]  # all on

    # Incremental attribution (one-layer-at-a-time vs no-overlay baseline)
    single_layer = {
        k: all_results[f"[{k}]"]["metrics"]["sharpe"] - base["sharpe"]
        for k in ["K", "T", "V", "H"]
    }
    # Marginal (leave-one-out) — drop layer X from full stack
    loo = {}
    for layer in "KTVH":
        kept = "".join(c for c in "KTVH" if c != layer)
        kept_label = f"[{kept or '-'}]"
        loo[layer] = full["sharpe"] - all_results[kept_label]["metrics"]["sharpe"]

    # Compete-or-additive: vol-target alone vs hedge alone vs both
    pair_vh = all_results["[VH]"]["metrics"]["sharpe"]
    sum_singles_vh = (all_results["[V]"]["metrics"]["sharpe"] - base["sharpe"]
                      + all_results["[H]"]["metrics"]["sharpe"] - base["sharpe"]
                      + base["sharpe"])
    interaction_vh = pair_vh - sum_singles_vh   # +ve = synergy; -ve = overlap

    # Verdict
    final_sharpe = full["sharpe"]
    hedge_alone = all_results["[H]"]["metrics"]["sharpe"]
    if final_sharpe > 3.5:
        verdict = "MAJOR — recommend full stack rollout"
    elif final_sharpe >= 2.5:
        verdict = ("STRONG — recommend full stack rollout (Sharpe in 2.5–3.5 band)"
                   if final_sharpe >= hedge_alone
                   else "STRONG but pick subset — hedge-alone is better")
    elif final_sharpe < hedge_alone:
        verdict = ("COMPETING — full stack underperforms hedge-alone "
                   f"({final_sharpe:.2f} < {hedge_alone:.2f}); recommend just exp96 V4")
    else:
        verdict = (f"MODEST — full stack Sharpe {final_sharpe:.2f}; "
                   "incremental gains are small")

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "universe_n": len([t for t in UNIVERSE if t in prices.columns]),
            "slippage_bps_per_side_long": SLIPPAGE_BPS,
            "beta_window_days": BETA_WINDOW,
            "vol_lookback_days": VOL_LOOKBACK,
            "vol_target_annual": VOL_TARGET,
            "tier_s_cap": TIER_S_CAP,
            "tier_s_min_institutions_increasing": TIER_S_MIN_INST,
            "tier_s_boost": TIER_S_BOOST,
            "borrow_bps_per_year": BORROW_BPS_PER_YEAR,
        },
        "configurations": all_results,
        "spy_baseline": spy_m,
        "headline": {
            "baseline_no_overlays_sharpe": base["sharpe"],
            "full_stack_sharpe": full["sharpe"],
            "hedge_alone_sharpe": hedge_alone,
            "best_label": max(all_results, key=lambda k: all_results[k]["metrics"]["sharpe"]),
            "best_sharpe": max(r["metrics"]["sharpe"] for r in all_results.values()),
        },
        "attribution": {
            "incremental_vs_baseline_single_layer_delta_sharpe": single_layer,
            "leave_one_out_delta_sharpe_from_full": loo,
            "interaction_vol_target_x_hedge_sharpe": {
                "pair_VH_sharpe": pair_vh,
                "sum_of_single_lifts_added_to_baseline": sum_singles_vh,
                "interaction": interaction_vh,
                "interpretation": ("synergistic" if interaction_vh > 0.05
                                   else "competing/overlapping"
                                   if interaction_vh < -0.05
                                   else "near-additive"),
            },
        },
        "verdict": verdict,
        "notes": [
            "Layer K (Kelly) is the inverse-vol proxy from deployment_plan.py; "
            "0.25× Kelly intensity reproduced via 50/50 blend with EW.",
            "Layer T (TIER_S 60% cap) boosts ≥3-institution conviction names "
            "2× and lifts the per-name cap from 40% to 60%.",
            "Layer V (vol-target 12%) matches exp86 V2 — middle-of-the-road "
            "target; achieved vol overshoots in low-vol regimes (scale capped at 1.5).",
            "Layer H is exp96 V4 (VIX>22 → full hedge, else 0.5).",
            "exp99 stacking is NOT in this stack — base 5d/20d models exist "
            "for only ~5 tickers in the 30-name universe, so a portfolio-wide "
            "ml_prob_stacked gate cannot be evaluated yet.  Projected lift if "
            "stacking extends to full universe at exp99's +1.53pp hit-rate "
            "delta: order +0.05–0.15 Sharpe (rough — assumes signal quality "
            "transfers and additional gating doesn't shrink n too much).",
        ],
    }

    (OUT / "exp100_results.json").write_text(
        json.dumps(out_blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp100_results.json")

    # ── Findings markdown ────────────────────────────────────────────
    table_rows = []
    for label in sorted(all_results, key=lambda k: all_results[k]["metrics"]["sharpe"], reverse=True):
        m = all_results[label]["metrics"]
        table_rows.append(
            f"| {label} | {m['sharpe']:.2f} | {m['cagr']*100:.1f}% | "
            f"{m['max_dd']*100:.1f}% | {m['vol_annual']*100:.1f}% | "
            f"{m['max_dd_2022']*100:.1f}% |"
        )

    single_table = "\n".join(
        f"| {k} | {single_layer[k]:+.2f} |"
        for k in ["K", "T", "V", "H"]
    )
    loo_table = "\n".join(
        f"| drop-{k} | {loo[k]:+.2f} |"
        for k in ["K", "T", "V", "H"]
    )

    fdoc = f"""# exp100 — Combined strategy stack

**Generated**: {out_blob['generated']}
**Verdict**: **{verdict}**

## Stack composition

| Code | Layer | Source |
|---|---|---|
| K | Kelly-quarter sizing (inverse-vol, 0.25× intensity) | deployment_plan.py / profit-lever |
| T | TIER_S 60% cap + 2× conviction boost (≥3 inst inc.) | profit-lever (TIER_S cap 40→60) |
| V | Vol-target 12% weekly scale ∈ [0.5, 1.5] | exp86 V2 (SHIP) |
| H | Beta hedge V4 — VIX>22 ⇒ h=1.0 else 0.5 | exp96 V4 (SHIP, Sharpe 3.07) |

exp99 multi-horizon stacking is **NOT** in the stack — base 5d models exist for only ~5
of the 30 universe tickers, so a portfolio-level stacked BUY gate is not yet runnable.
See "Notes" below.

## All 16 configurations on W6 (2022-04-01 → 2025-04-01)

Sorted by Sharpe.  `[-]` = no overlays (eq-weight + cap-only baseline); `[KTVH]` = full stack.

| Config | Sharpe | CAGR | MaxDD | Vol | 2022 DD |
|---|---:|---:|---:|---:|---:|
{chr(10).join(table_rows)}

External baseline: SPY Sharpe {spy_m['sharpe']:.2f} | CAGR {spy_m['cagr']*100:.1f}% | MaxDD {spy_m['max_dd']*100:.1f}%.

## Attribution — incremental Sharpe per single layer (vs no-overlay baseline)

Baseline `[-]` Sharpe = **{base['sharpe']:.2f}**.

| Layer added alone | ΔSharpe |
|---|---:|
{single_table}

## Attribution — leave-one-out (from full stack)

Full stack `[KTVH]` Sharpe = **{full['sharpe']:.2f}**.  Each row is the Sharpe drop
when that single layer is removed; positive = layer is load-bearing in full stack.

| Layer dropped | ΔSharpe vs full |
|---|---:|
{loo_table}

## Interaction — vol-target × hedge (these were flagged as potentially overlapping)

- `[V]` alone:  Sharpe = {all_results['[V]']['metrics']['sharpe']:.2f}  (Δ vs base = {single_layer['V']:+.2f})
- `[H]` alone:  Sharpe = {all_results['[H]']['metrics']['sharpe']:.2f}  (Δ vs base = {single_layer['H']:+.2f})
- `[VH]` combined:  Sharpe = {pair_vh:.2f}
- Interaction (combined − (base + ΔV + ΔH)): **{interaction_vh:+.2f}** →
  *{out_blob['attribution']['interaction_vol_target_x_hedge_sharpe']['interpretation']}*

Reading: both layers reduce exposure in high-vol regimes.  If interaction is
strongly negative, they are double-counting risk and the second layer adds
mostly drag.  Near-zero means roughly additive.

## Headline

| | Sharpe | CAGR | MaxDD |
|---|---:|---:|---:|
| Baseline `[-]` (inst-buy eq-wt + cap) | {base['sharpe']:.2f} | {base['cagr']*100:.1f}% | {base['max_dd']*100:.1f}% |
| Hedge-alone `[H]` (exp96 V4 reconstructed) | {hedge_alone:.2f} | {all_results['[H]']['metrics']['cagr']*100:.1f}% | {all_results['[H]']['metrics']['max_dd']*100:.1f}% |
| **Full stack `[KTVH]`** | **{full['sharpe']:.2f}** | **{full['cagr']*100:.1f}%** | **{full['max_dd']*100:.1f}%** |
| Best of 16 (`{out_blob['headline']['best_label']}`) | {out_blob['headline']['best_sharpe']:.2f} | — | — |

## Verdict

**{verdict}**

Recommended rollout order (largest single-layer ΔSharpe first):

{chr(10).join(f"{i+1}. Layer **{k}** (Δ {single_layer[k]:+.2f})"
              for i, k in enumerate(sorted(single_layer, key=lambda x: -single_layer[x])))}

## Notes & caveats

{chr(10).join('- ' + n for n in out_blob['notes'])}

- The reconstructed unhedged baseline here matches exp96's local reconstruction
  (Sharpe ~1.06), not the quoted 1.67/1.70 from the production inst_score gate.
  All deltas are measured against this local baseline; the absolute production
  Sharpe is governed by the live gate config in `runner.py`, not by this rig.
- Only ONE window (W6, 2022-04 → 2025-04).  Layer V's vol-targeting literature
  benefit appears most clearly in regimes with vol clustering (2008, 2020);
  W6 has only the 2022 rate-hike sell-off, so V's lift is conservative.
- Layer T's effect depends on how many tickers qualify as TIER_S each month
  (avg {all_results['[T]']['avg_tier_s_count']:.1f} of {all_results['[T]']['avg_n_holdings']:.1f} holdings).
  If few qualify, T degenerates toward baseline.
"""
    (OUT / "exp100_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp100_findings.md")

    print(f"\n=== exp100 VERDICT: {verdict} ===")
    print(f"Baseline (no overlays):     Sharpe = {base['sharpe']:.2f}")
    print(f"Hedge-alone [H]:            Sharpe = {hedge_alone:.2f}")
    print(f"Full stack  [KTVH]:         Sharpe = {full['sharpe']:.2f}")
    print(f"Best of 16:  {out_blob['headline']['best_label']:>7}  Sharpe = {out_blob['headline']['best_sharpe']:.2f}")
    print("\nIncremental dSharpe per layer (vs baseline):")
    for k, v in single_layer.items():
        print(f"  +{k}: {v:+.2f}")
    print("\nLeave-one-out dSharpe (drop layer from full stack):")
    for k, v in loo.items():
        print(f"  -{k}: {v:+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
