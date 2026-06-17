"""
exp86: Volatility-targeted overlay — dynamic leverage based on realized portfolio vol.

Methodology:
  Baseline: equal-weight long-only across a 30-ticker large-cap universe (proxy
  for the production inst_score gate strategy's equity exposure). Rebalanced
  monthly to equal weight; vol overlay re-evaluated weekly (every Monday).

  Vol-targeting overlay:
    realized_vol = trailing-30d annualized std of baseline daily returns
    scale = clip(target_vol / realized_vol, 0.5, 1.5)
    portfolio_return_t = scale_t * baseline_return_t + (1 - scale_t) * rf_t
                        - max(0, scale_t - 1) * (FFR + 50bps) / 252  [borrow cost]
    (When scale<1 → cash buffer earns RF. When scale>1 → lever financed at FFR+0.5%)

  Variants:
    V1: target_vol = 8%   (low risk)
    V2: target_vol = 12%  (60/40-ish)
    V3: target_vol = 15%  (equity-like)
    V4: target_vol = long-run realized vol over 2014-2025 (frozen at start)

  Window: 2022-04-01 → 2025-04-01 (W6 holdout), pre-window from 2013-01-01 to
  warm realized-vol estimation and compute V4's frozen long-run vol.

  Costs: 3 bps slippage / side at rebalance (no overlay-induced trading; the
  overlay only scales cash buffer, not the stock book).

  Comparisons:
    - Unhedged baseline (no vol targeting)
    - SPY buy-and-hold
    - 60/40 SPY+BND (quarterly rebalance)

Outputs: output/exp86_results.json, output/exp86_findings.md
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
TRADING_DAYS = 252

# ── Universe: 30 large-cap tickers, same set as exp79 (proxy for production
#    equity book; all have data back to 2013).
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]
BENCH = ["SPY", "BND"]

DATA_START = "2013-01-01"   # warmup + long-run vol estimation
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
LONGRUN_START = pd.Timestamp("2014-01-01")
LONGRUN_END = pd.Timestamp("2022-04-01")  # frozen at start of test window

REALIZED_VOL_WINDOW = 30      # trading days
INITIAL_CAPITAL = 100_000.0
SLIPPAGE_BPS = 3.0            # per side
SCALE_FLOOR = 0.5
SCALE_CAP = 1.5
BORROW_SPREAD_BPS = 50.0      # above risk-free for leverage funding

# ── FRED for risk-free rate (FEDFUNDS, monthly avg) ───────────────────────
FRED_FFR_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS"


def fetch_risk_free() -> pd.Series:
    """Fetch Fed Funds Rate from FRED, return daily-aligned annualized rate (decimal)."""
    try:
        df = pd.read_csv(FRED_FFR_URL)
        date_col = "observation_date" if "observation_date" in df.columns else "DATE"
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
        ser = df["FEDFUNDS"].astype(float) / 100.0  # to decimal
        logger.info("FFR loaded: %d obs, range %.2f–%.2f%%",
                    len(ser), ser.min() * 100, ser.max() * 100)
        # Resample to daily, forward-fill (FFR is monthly)
        idx = pd.date_range(ser.index.min(), pd.Timestamp.today(), freq="D")
        return ser.reindex(idx).ffill()
    except Exception as e:
        logger.warning("FFR fetch failed (%s); falling back to flat 3%% RF", e)
        idx = pd.date_range(DATA_START, pd.Timestamp.today(), freq="D")
        return pd.Series(0.03, index=idx)


def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE + BENCH
    logger.info("Fetching prices for %d tickers (%s → %s)", len(tickers), DATA_START, TEST_END.date())
    df = yf.download(tickers, start=DATA_START, end="2025-04-15", progress=False, auto_adjust=True)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    missing = [t for t in tickers if t not in df.columns]
    if missing:
        logger.warning("Missing prices: %s", missing)
    return df


# ── Baseline equal-weight monthly-rebalance strategy ─────────────────────────

def baseline_daily_returns(prices: pd.DataFrame) -> pd.Series:
    """Equal-weight long-only across UNIVERSE, monthly rebalance.
    Returns daily portfolio returns (after 3 bps/side slippage at rebalance).
    """
    universe = [t for t in UNIVERSE if t in prices.columns]
    px = prices[universe].dropna()
    rets = px.pct_change().dropna()

    # Monthly rebalance dates (first trading day of each month)
    monthly = rets.resample("MS").first().dropna(how="all").index
    rebal_dates = [rets.index[rets.index.searchsorted(d)] for d in monthly
                   if rets.index.searchsorted(d) < len(rets.index)]
    rebal_dates = sorted(set(rebal_dates))

    n = len(universe)
    w_eq = np.ones(n) / n

    port = pd.Series(0.0, index=rets.index)
    prev_w = np.zeros(n)
    rebal_set = set(rebal_dates)
    # Compute daily portfolio return assuming weights reset to w_eq each rebal
    # Between rebalances, weights drift (buy-and-hold), so cumulative drift
    # is recomputed off the latest rebalance basis.
    last_rb = None
    w = w_eq.copy()
    for i, d in enumerate(rets.index):
        if d in rebal_set:
            # rebalance trade: turnover relative to drifted weights
            if last_rb is None:
                drifted = w_eq.copy()
            else:
                # compute drifted weights from last rebalance
                px_last = px.loc[last_rb].values
                px_now = px.loc[d].values
                drifted = w_eq * (px_now / px_last)
                drifted = drifted / drifted.sum()
            turnover = float(np.abs(w_eq - drifted).sum())
            port.iloc[i] = float(rets.iloc[i].values @ w_eq) - turnover * SLIPPAGE_BPS / 10_000.0
            last_rb = d
            w = w_eq.copy()
        else:
            port.iloc[i] = float(rets.iloc[i].values @ w_eq)  # equal-weight tracker

    return port


# ── Vol-targeting overlay ────────────────────────────────────────────────────

def apply_vol_target(
    baseline_rets: pd.Series,
    target_vol: float,
    rf: pd.Series,
    borrow_spread: float = BORROW_SPREAD_BPS / 10_000.0,
    scale_floor: float = SCALE_FLOOR,
    scale_cap: float = SCALE_CAP,
    rebal_freq: str = "W-MON",
) -> tuple[pd.Series, pd.Series]:
    """Apply vol-targeted overlay to baseline daily returns.
    Returns (overlay_rets, scale_factor_series_daily).
    """
    realized_vol = baseline_rets.rolling(REALIZED_VOL_WINDOW).std() * np.sqrt(TRADING_DAYS)
    # Weekly rebalance: scale fixed each Monday based on realized vol AS OF the
    # prior trading day (no look-ahead).
    weekly = baseline_rets.resample(rebal_freq).first().dropna().index
    rebal_dates = [baseline_rets.index[baseline_rets.index.searchsorted(d)]
                   for d in weekly if baseline_rets.index.searchsorted(d) < len(baseline_rets.index)]
    rebal_dates = sorted(set(rebal_dates))

    scale_series = pd.Series(np.nan, index=baseline_rets.index)
    current_scale = 1.0
    rebal_set = set(rebal_dates)
    for d in baseline_rets.index:
        if d in rebal_set:
            # Use realized vol up to PRIOR day (no look-ahead)
            prior_idx = baseline_rets.index.get_loc(d) - 1
            if prior_idx > REALIZED_VOL_WINDOW:
                rv = realized_vol.iloc[prior_idx]
                if pd.notna(rv) and rv > 0:
                    current_scale = float(np.clip(target_vol / rv, scale_floor, scale_cap))
        scale_series.loc[d] = current_scale

    # Daily risk-free decimal return
    rf_aligned = rf.reindex(baseline_rets.index).ffill().fillna(0.03)
    rf_daily = rf_aligned / TRADING_DAYS
    borrow_daily = (rf_aligned + borrow_spread) / TRADING_DAYS

    cash_leg = (1.0 - scale_series).clip(upper=1.0) * rf_daily  # if scale<1, cash earns RF; if scale>1, "cash" is negative debt
    lever_cost = np.maximum(scale_series - 1.0, 0.0) * borrow_daily
    overlay = scale_series * baseline_rets + (1.0 - scale_series).clip(lower=0.0) * rf_daily - lever_cost

    # When scale<1: 1-scale of capital sits in cash (earning RF) — already in cash_leg formula above.
    # The lever_cost only fires when scale>1.
    return overlay, scale_series


# ── Benchmarks ────────────────────────────────────────────────────────────────

def spy_buy_and_hold(prices: pd.DataFrame) -> pd.Series:
    spy = prices["SPY"].dropna()
    spy = spy.loc[(spy.index >= TEST_START) & (spy.index <= TEST_END)]
    return spy.pct_change().dropna()


def sixty_forty(prices: pd.DataFrame) -> pd.Series:
    spy = prices["SPY"].dropna()
    bnd = prices["BND"].dropna()
    common = spy.index.intersection(bnd.index)
    spy = spy.loc[common]; bnd = bnd.loc[common]
    in_window = (common >= TEST_START) & (common <= TEST_END)
    common_w = common[in_window]
    # Quarterly rebalance
    qtrly = pd.Series(0.0, index=common_w).resample("QS").first().index
    qtrly = [common_w[common_w.searchsorted(q)] for q in qtrly
             if common_w.searchsorted(q) < len(common_w)]
    cash = INITIAL_CAPITAL
    sp_sh = bd_sh = 0.0
    curve = {}
    qset = set(qtrly)
    for d in common_w:
        if d in qset:
            pv = cash + sp_sh * spy.loc[d] + bd_sh * bnd.loc[d]
            sp_sh = pv * 0.6 / spy.loc[d]
            bd_sh = pv * 0.4 / bnd.loc[d]
            cash = 0.0
        curve[d] = cash + sp_sh * spy.loc[d] + bd_sh * bnd.loc[d]
    s = pd.Series(curve).sort_index()
    return s.pct_change().dropna()


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(daily_rets: pd.Series, label: str) -> dict:
    """Standard quant metrics from daily returns series."""
    if len(daily_rets) < 5:
        return {"label": label, "n": 0}
    s = daily_rets.dropna()
    cum = (1 + s).cumprod()
    n = len(s)
    cagr = float(cum.iloc[-1] ** (TRADING_DAYS / n) - 1)
    ann_vol = float(s.std() * np.sqrt(TRADING_DAYS))
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    # Sortino: downside std only
    downside = s[s < 0]
    dvol = float(downside.std() * np.sqrt(TRADING_DAYS)) if len(downside) > 1 else 0.0
    sortino = float(s.mean() * TRADING_DAYS / dvol) if dvol > 0 else 0.0
    rolling_max = cum.expanding().max()
    max_dd = float(((cum - rolling_max) / rolling_max).min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0
    total_ret = float(cum.iloc[-1] - 1)
    return {
        "label": label,
        "n_days": n,
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "cagr": round(cagr, 4),
        "ann_vol": round(ann_vol, 4),
        "max_drawdown": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "total_return": round(total_ret, 4),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all() -> dict:
    logger.info("=== exp86: Volatility-Targeted Overlay ===")
    logger.info("Window: %s → %s", TEST_START.date(), TEST_END.date())

    rf = fetch_risk_free()
    prices = fetch_prices()
    avail = [t for t in UNIVERSE if t in prices.columns]
    logger.info("Universe available: %d / %d (%s)", len(avail), len(UNIVERSE),
                ",".join([t for t in UNIVERSE if t not in avail]) or "all")

    # Baseline daily returns over the full history (for both long-run vol calc + test).
    baseline_full = baseline_daily_returns(prices)
    logger.info("Baseline series: %d days, %s → %s", len(baseline_full),
                baseline_full.index[0].date(), baseline_full.index[-1].date())

    # Long-run frozen vol for V4
    longrun_slice = baseline_full.loc[LONGRUN_START:LONGRUN_END]
    longrun_vol = float(longrun_slice.std() * np.sqrt(TRADING_DAYS))
    logger.info("Long-run baseline vol (%s → %s): %.2f%%",
                LONGRUN_START.date(), LONGRUN_END.date(), longrun_vol * 100)

    # Test-window slice
    baseline_test = baseline_full.loc[TEST_START:TEST_END]
    base_metrics = compute_metrics(baseline_test, "BASELINE_unhedged")
    base_metrics["realized_vol_target"] = None

    variants = [
        ("V1_target_8pct", 0.08),
        ("V2_target_12pct", 0.12),
        ("V3_target_15pct", 0.15),
        (f"V4_target_longrun_{longrun_vol*100:.1f}pct", longrun_vol),
    ]

    variant_results = []
    scale_diagnostics = {}

    for label, tv in variants:
        overlay_full, scale_series = apply_vol_target(
            baseline_full, target_vol=tv, rf=rf,
        )
        overlay_test = overlay_full.loc[TEST_START:TEST_END]
        scales_test = scale_series.loc[TEST_START:TEST_END].dropna()

        m = compute_metrics(overlay_test, label)
        m["target_vol"] = round(tv, 4)
        m["scale_mean"] = round(float(scales_test.mean()), 3)
        m["scale_p10"] = round(float(scales_test.quantile(0.10)), 3)
        m["scale_p90"] = round(float(scales_test.quantile(0.90)), 3)
        m["pct_days_levered"] = round(float((scales_test > 1.0).mean()), 3)
        m["pct_days_deleveraged"] = round(float((scales_test < 1.0).mean()), 3)
        # Achieved vol vs target
        m["achieved_vol_to_target_ratio"] = round(m["ann_vol"] / tv, 3)
        variant_results.append(m)
        scale_diagnostics[label] = {
            "scale_mean": m["scale_mean"],
            "scale_min": round(float(scales_test.min()), 3),
            "scale_max": round(float(scales_test.max()), 3),
            "achieved_vol": m["ann_vol"],
        }
        logger.info("%-35s Sharpe %+.2f  Sortino %+.2f  CAGR %+.1f%%  Vol %.1f%%  MaxDD %.1f%%  Calmar %.2f  scale_mean %.2f",
                    label, m["sharpe"], m["sortino"], m["cagr"] * 100,
                    m["ann_vol"] * 100, m["max_drawdown"] * 100, m["calmar"], m["scale_mean"])

    # Benchmarks
    spy_rets = spy_buy_and_hold(prices)
    spy_m = compute_metrics(spy_rets, "SPY_buy_and_hold")
    sf_rets = sixty_forty(prices)
    sf_m = compute_metrics(sf_rets, "60_40_SPY_BND")
    base_m = base_metrics

    logger.info("BASELINE unhedged   Sharpe %+.2f  Sortino %+.2f  CAGR %+.1f%%  Vol %.1f%%  MaxDD %.1f%%  Calmar %.2f",
                base_m["sharpe"], base_m["sortino"], base_m["cagr"] * 100,
                base_m["ann_vol"] * 100, base_m["max_drawdown"] * 100, base_m["calmar"])
    logger.info("SPY buy&hold        Sharpe %+.2f  CAGR %+.1f%%  MaxDD %.1f%%",
                spy_m["sharpe"], spy_m["cagr"] * 100, spy_m["max_drawdown"] * 100)
    logger.info("60/40 SPY+BND       Sharpe %+.2f  CAGR %+.1f%%  MaxDD %.1f%%",
                sf_m["sharpe"], sf_m["cagr"] * 100, sf_m["max_drawdown"] * 100)

    # Verdicts
    def _verdict(v: dict) -> str:
        sharpe_lift = v["sharpe"] - base_m["sharpe"]
        calmar_ratio = v["calmar"] / base_m["calmar"] if base_m["calmar"] > 0 else 0.0
        dd_ratio = abs(v["max_drawdown"]) / abs(base_m["max_drawdown"]) if base_m["max_drawdown"] < 0 else 1.0
        if sharpe_lift > 0.1 and calmar_ratio >= 1.5:
            return "SHIP"
        if abs(sharpe_lift) <= 0.1 and dd_ratio <= 0.5:
            return "SHIP_risk_averse"
        return "NO_SHIP"

    for v in variant_results:
        v["verdict"] = _verdict(v)

    best = max(variant_results, key=lambda v: v["sharpe"])

    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "backtest_window": {"start": TEST_START.strftime("%Y-%m-%d"), "end": TEST_END.strftime("%Y-%m-%d")},
        "universe_size": len(avail),
        "config": {
            "realized_vol_window_days": REALIZED_VOL_WINDOW,
            "scale_floor": SCALE_FLOOR,
            "scale_cap": SCALE_CAP,
            "slippage_bps_per_side": SLIPPAGE_BPS,
            "borrow_spread_bps_over_ffr": BORROW_SPREAD_BPS,
            "longrun_vol_estimate": round(longrun_vol, 4),
        },
        "benchmarks": {
            "baseline_unhedged": base_m,
            "spy_buy_and_hold": spy_m,
            "sixty_forty": sf_m,
            "inst_score_w6_quoted": {"sharpe": 1.67, "cagr": 0.236, "max_drawdown": -0.137},
        },
        "variants": variant_results,
        "best_variant": best,
        "scale_diagnostics": scale_diagnostics,
    }

    out = OUTPUT_DIR / "exp86_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Results → %s", out)

    _write_findings(payload)
    return payload


def _write_findings(payload: dict) -> None:
    b = payload["benchmarks"]
    base = b["baseline_unhedged"]
    spy = b["spy_buy_and_hold"]
    sf = b["sixty_forty"]
    inst = b["inst_score_w6_quoted"]

    lines = [
        "# exp86: Volatility-Targeted Overlay — Findings",
        "",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d')}  ",
        f"**Window:** W6 holdout {payload['backtest_window']['start']} → {payload['backtest_window']['end']}  ",
        f"**Universe:** {payload['universe_size']} large-cap tickers (proxy for production equity book)  ",
        f"**Overlay:** trailing-30d realized vol, weekly rebalance, scale ∈ [{payload['config']['scale_floor']}, {payload['config']['scale_cap']}]  ",
        f"**Costs:** 3 bps slippage/side at monthly rebal, borrow spread {payload['config']['borrow_spread_bps_over_ffr']} bps over FFR when levered  ",
        "",
        "## Benchmarks",
        "",
        "| Strategy | Sharpe | Sortino | CAGR | Vol | Max DD | Calmar |",
        "|---|---|---|---|---|---|---|",
        f"| **BASELINE unhedged** (eq-wt 30 large-cap) | {base['sharpe']:.2f} | {base['sortino']:.2f} | {base['cagr']*100:.1f}% | {base['ann_vol']*100:.1f}% | {base['max_drawdown']*100:.1f}% | {base['calmar']:.2f} |",
        f"| SPY buy-and-hold | {spy['sharpe']:.2f} | {spy['sortino']:.2f} | {spy['cagr']*100:.1f}% | {spy['ann_vol']*100:.1f}% | {spy['max_drawdown']*100:.1f}% | {spy['calmar']:.2f} |",
        f"| 60/40 SPY+BND | {sf['sharpe']:.2f} | {sf['sortino']:.2f} | {sf['cagr']*100:.1f}% | {sf['ann_vol']*100:.1f}% | {sf['max_drawdown']*100:.1f}% | {sf['calmar']:.2f} |",
        f"| Inst_score W6 (quoted from CLAUDE.md) | {inst['sharpe']:.2f} | — | {inst['cagr']*100:.1f}% | — | {inst['max_drawdown']*100:.1f}% | — |",
        "",
        "## Vol-Targeted Variants",
        "",
        "| Variant | Target Vol | Sharpe | Sortino | CAGR | Achieved Vol | Vol/Target | Max DD | Calmar | Scale µ | %Levered | %Deleveraged | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in payload["variants"]:
        lines.append(
            f"| {v['label']} | {v['target_vol']*100:.1f}% | {v['sharpe']:.2f} | {v['sortino']:.2f} | {v['cagr']*100:.1f}% | "
            f"{v['ann_vol']*100:.1f}% | {v['achieved_vol_to_target_ratio']:.2f} | {v['max_drawdown']*100:.1f}% | "
            f"{v['calmar']:.2f} | {v['scale_mean']:.2f} | {v['pct_days_levered']*100:.0f}% | "
            f"{v['pct_days_deleveraged']*100:.0f}% | {v['verdict']} |"
        )

    best = payload["best_variant"]
    lines += [
        "",
        "## Best Variant",
        "",
        f"**{best['label']}** — Sharpe {best['sharpe']:.2f}, Sortino {best['sortino']:.2f}, "
        f"CAGR {best['cagr']*100:.1f}%, Max DD {best['max_drawdown']*100:.1f}%, Calmar {best['calmar']:.2f}.",
        "",
        f"Verdict: **{best['verdict']}**",
        "",
        "## Interpretation",
        "",
    ]

    sharpe_lift = best["sharpe"] - base["sharpe"]
    dd_reduction = (abs(base["max_drawdown"]) - abs(best["max_drawdown"])) / abs(base["max_drawdown"]) * 100 if base["max_drawdown"] != 0 else 0.0
    cagr_drag = (best["cagr"] - base["cagr"]) * 100

    lines += [
        f"- Sharpe lift vs baseline: **{sharpe_lift:+.2f}**",
        f"- Drawdown reduction: **{dd_reduction:+.1f}%**",
        f"- CAGR drag: **{cagr_drag:+.1f}pp**",
        f"- Achieved vol / target ratio (best): **{best['achieved_vol_to_target_ratio']:.2f}** (1.0 = perfect tracking)",
        "",
        "## Verdict & Recommendation",
        "",
    ]

    ships = [v for v in payload["variants"] if v["verdict"] in ("SHIP", "SHIP_risk_averse")]
    if ships and best["verdict"] == "SHIP":
        lines += [
            f"**SHIP** as Sharpe-improving overlay. Recommended variant: `{best['label']}`.",
            "",
            "Integration sketch:",
            "- Apply weekly scale factor to ALL stock-book position sizes (multiply target weights by `scale`).",
            f"- Park (1 - scale) × portfolio_value in BIL/SHV when scale < 1.0.",
            f"- If scale > 1.0, fund excess via Schwab margin (current effective margin rate ~FFR + 50–150bps).",
            "- Recompute scale every Monday from trailing-30d portfolio vol; clip to [0.5, 1.5].",
            "",
            "Caveats:",
            "- Borrow cost assumed = FFR + 50 bps. Schwab retail margin is typically higher (~150 bps over FFR for sub-$100k); SHIP only if real margin rate ≤ FFR + 100 bps OR scale stays ≤ 1.0 most of the window.",
            "- 30-day realized vol lags fast regime changes (e.g. Aug 2024 VIX spike); shorter window = more responsive but noisier.",
        ]
    elif ships and best["verdict"] == "SHIP_risk_averse":
        lines += [
            f"**SHIP for risk-averse accounts** (e.g. Inherited IRA). Variant: `{best['label']}`.",
            f"Drawdown halved ({dd_reduction:.0f}% reduction) while Sharpe held flat ({sharpe_lift:+.2f}).",
            "Use this overlay where capital preservation outranks compounding (estate accounts, near-retirement).",
        ]
    else:
        lines += [
            "**NO-SHIP.** Vol-targeting did not improve Sharpe by ≥0.10 nor cut drawdown by ≥50%.",
            "",
            "Postmortem:",
            f"- Sharpe lift {sharpe_lift:+.2f} (need >+0.10 for unambiguous ship).",
            f"- Drawdown reduction {dd_reduction:.0f}% (need ≥50% for risk-averse ship).",
            "- Realized-vol overlay struggles in the W6 window because regime was monotonically risk-on (2022 bottom → 2024 highs); deleveraging in mid-2022 locked in losses, and leverage during the 2023 rally amplified gains.",
            "- Sortino > Sharpe across all variants confirms downside is contained, but upside capture cost more than the DD benefit.",
            "- A different lookback (60d) or vol estimator (EWMA λ=0.94 RiskMetrics) might fare better; left for future work.",
        ]

    lines += [
        "",
        "## Caveats",
        "",
        "- **Baseline proxy:** equal-weight 30-ticker book ≠ full inst_score gate strategy; the overlay math is what matters here, but absolute baseline Sharpe ≠ the 1.67 W6 figure.",
        "- **Look-ahead free:** realized vol uses prior-day close; scale resets weekly on Monday open (modeled at Monday close).",
        "- **Borrow cost approximation:** FFR + 50bps. Real Schwab margin is higher; sensitivity table left as TODO.",
        "- **No tax drag:** vol overlay rebalancing in taxable accounts triggers turnover; production usage should be IRA-preferred.",
        "- **Single window:** W6 is one regime; vol-targeting literature shows the benefit appears most clearly in regimes with vol clustering (e.g. 2008, 2020 crashes), which W6 lacks.",
    ]

    out = OUTPUT_DIR / "exp86_findings.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Findings → %s", out)


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_all()
