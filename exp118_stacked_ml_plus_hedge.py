"""
exp118 — Stacked ML signal (exp99) + V4 conditional beta hedge (exp96).

Strategy
--------
- SIGNAL: inst_score>0 (13F-increase proxy) AND ml_prob_stacked >= 0.55
- SIZING: equal-weight long sleeve, per-position cap 40% (TIER_S=60% optional)
- HEDGE: SPY short = port_value * portfolio_beta * hedge_ratio
         where hedge_ratio = 1.0 if VIX > 22 else 0.5   (exp96 V4)

Stacked ML
----------
LogisticRegression meta on [p_5d, p_20d, p_5d*p_20d, p_5d-p_20d, |delta|],
OOF via PurgedTimeSeriesSplit(n_splits=5, embargo=20) — same as exp99.
Per-ticker OOF stacked probability is consulted at each rebalance date.

Universe
--------
Intersection of exp96 30-ticker universe with the set having BOTH a 5d GBM
(models/<TKR>_5d.joblib) and a 20d ensemble (models/<TKR>/ensemble/).
That yields 13 tickers (AAPL/MSFT/NVDA/GOOGL/META/AMZN/AMD/AVGO/TSLA/BAC/JNJ/BA/DIS).

Window
------
W6 (2022-04-01 -> 2025-04-01) — same holdout exp96/exp99/exp11 use.

Comparisons
-----------
- exp96 V4 (hedge alone, same 30-ticker book)            -- Sharpe ~3.07
- exp99 stacking pooled BUY@0.55 hit rate                -- 73.6%
- inst_score gate (CLAUDE.md quoted net)                 -- Sharpe 1.70
- Local recomputed inst-buy long sleeve (13-ticker subset, no hedge)
- Local exp118 (13-ticker subset, inst-buy + stacked-ML + V4 hedge)

Verdict
-------
- Combined Sharpe > 3.5  -> SHIP (NEW HEADLINE)
- |combined - 3.07| <= 0.5  -> NEUTRAL (stacking is orthogonal/no-op vs hedge)
- Combined < 2.6  -> UNSHIP (stacking hurts when stacked on hedge)
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data_pipeline import build_feature_matrix
from ensemble import predict_ensemble
from model import PurgedTimeSeriesSplit
from multi_horizon import load_5d_model
from persistence import load_ensemble

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp118")
log.setLevel(logging.INFO)

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60
THRESHOLD_BUY = 0.55
WARMUP_MONTHS = 14
FORWARD_HORIZON_20D = 20
POS_CAP_DEFAULT = 0.40

# exp96 universe
UNIVERSE_30 = [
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


# ---------------------------------------------------------------------
# 13F filing-based inst-buy detection (exp96 logic)
# ---------------------------------------------------------------------
def load_filings_cache() -> dict:
    return json.loads((OUT / "exp69_filings_cache.json").read_text())


def institution_holdings_by_period(cache: dict, universe: list[str]) -> dict:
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
                if ticker is None or ticker not in universe:
                    continue
                agg[ticker] = agg.get(ticker, 0) + int(h.get("shares", 0))
            per_period[period] = agg
        out[inst_name] = per_period
    return out


def buy_signals_for_rebalance(holdings: dict, rb: pd.Timestamp, universe: list[str]) -> list[str]:
    cutoff = rb - pd.Timedelta(days=45)
    increased = set()
    for inst_name, periods in holdings.items():
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr = periods[visible[-1]]
        prev = periods[visible[-2]]
        for tk in universe:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                increased.add(tk)
    return sorted(increased)


# ---------------------------------------------------------------------
# Stacked ML probability per ticker (exp99 logic)
# ---------------------------------------------------------------------
def has_both_models(ticker: str) -> bool:
    p5 = ROOT / "models" / f"{ticker}_5d.joblib"
    p20 = ROOT / "models" / ticker / "ensemble"
    return p5.exists() and p20.exists()


def _warmup_start(window_start: pd.Timestamp) -> str:
    return (window_start - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")


def _score_5d(ticker: str, df: pd.DataFrame):
    payload = load_5d_model(ticker)
    if payload is None:
        return None
    cols = payload["feature_cols"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        log.info("[%s] 5d missing features: %s", ticker, missing[:3])
        return None
    X = df[cols].values.astype(np.float64)
    X = np.clip(X, payload["winsor_lo"], payload["winsor_hi"])
    X = payload["scaler"].transform(X)
    raw = payload["gbm"].predict_proba(X)[:, 1]
    return payload["calibrator"].predict(raw).astype(np.float64)


def _score_20d(ticker: str, df: pd.DataFrame):
    model_path = ROOT / "models" / ticker / "ensemble"
    if not model_path.exists():
        return None
    try:
        ens = load_ensemble(path=str(model_path))
    except Exception as e:
        log.info("[%s] 20d load failed: %s", ticker, e)
        return None
    cols = ens.feature_columns
    missing = [c for c in cols if c not in df.columns]
    if missing:
        log.info("[%s] 20d missing features: %s", ticker, missing[:3])
        return None
    return predict_ensemble(ens, df).astype(np.float64)


def compute_stacked_probability(ticker: str) -> pd.Series | None:
    """Return a Series indexed by date with OOF stacked P(top-half 20d Sharpe)."""
    fetch_start = _warmup_start(TEST_START)
    we = TEST_END.strftime("%Y-%m-%d")
    try:
        feat = build_feature_matrix(ticker, fetch_start, we, use_cache=True,
                                    horizon=FORWARD_HORIZON_20D)
    except Exception as e:
        log.info("[%s] feature build failed: %s", ticker, e)
        return None
    feat = feat[feat.index >= TEST_START]
    if len(feat) > FORWARD_HORIZON_20D:
        feat = feat.iloc[:-FORWARD_HORIZON_20D]
    if len(feat) < 100:
        log.info("[%s] too few rows %d", ticker, len(feat))
        return None
    p5 = _score_5d(ticker, feat)
    p20 = _score_20d(ticker, feat)
    if p5 is None or p20 is None:
        return None
    if not (len(p5) == len(p20) == len(feat)):
        n = min(len(p5), len(p20), len(feat))
        feat = feat.iloc[-n:]; p5 = p5[-n:]; p20 = p20[-n:]
    y = feat["Target"].to_numpy(dtype=np.float64)
    meta_X = np.column_stack([p5, p20, p5 * p20, p5 - p20, np.abs(p5 - p20)])
    tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=20)
    oof = np.full(len(y), np.nan)
    for tr_idx, te_idx in tscv.split(meta_X):
        if len(tr_idx) < 40 or len(te_idx) < 5 or len(np.unique(y[tr_idx])) < 2:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(meta_X[tr_idx])
        Xte = sc.transform(meta_X[te_idx])
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
        clf.fit(Xtr, y[tr_idx])
        oof[te_idx] = clf.predict_proba(Xte)[:, 1]
    s = pd.Series(oof, index=feat.index, name=ticker)
    # For dates with NaN OOF (early CV folds skipped), forward fill so the
    # gate has something to read; treat NaN as 0 (no buy).
    return s


# ---------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------
def fetch_prices(universe: list[str]) -> pd.DataFrame:
    tickers = universe + ["SPY", "^VIX"]
    log.info("Fetching prices: %d tickers", len(tickers))
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    return df.ffill().dropna(axis=1, how="all")


def build_long_sleeve(prices: pd.DataFrame, holdings: dict, universe: list[str],
                      ml_filter: pd.DataFrame | None,
                      pos_cap: float = POS_CAP_DEFAULT,
                      label: str = "sleeve") -> tuple[pd.Series, list[dict]]:
    """Equal-weight long sleeve with optional ML probability filter.

    ml_filter: DataFrame index=dates, columns=tickers, values=stacked prob.
               If provided, a ticker is kept only when its prob >= 0.55 on the
               rebalance date. None = no ML gate (matches exp96 baseline).
    """
    avail = [t for t in universe if t in prices.columns]
    rets_all = prices[avail].pct_change()
    test_rets = rets_all.loc[TEST_START:TEST_END]
    rebal = test_rets.resample("MS").first().dropna(how="all").index
    rebal = [test_rets.index[test_rets.index.searchsorted(d)] for d in rebal
             if d <= test_rets.index[-1]]
    rebal = sorted(set(rebal))

    weight_history: list[dict] = []
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []
    n_filtered_total = 0
    n_passed_total = 0

    for i, rb in enumerate(rebal):
        tickers = buy_signals_for_rebalance(holdings, rb, universe)
        tickers = [t for t in tickers if t in avail]
        n_pre = len(tickers)
        n_filtered_total += n_pre
        # ML filter
        if ml_filter is not None and not ml_filter.empty:
            kept = []
            # Use the most recent ML obs at or before rb
            row = ml_filter.loc[:rb].tail(1)
            if not row.empty:
                row = row.iloc[0]
                for t in tickers:
                    if t in row.index and pd.notna(row[t]) and row[t] >= THRESHOLD_BUY:
                        kept.append(t)
            tickers = kept
        n_passed_total += len(tickers)
        if not tickers:
            # No exposure this month — hold cash (zero return)
            weight_history.append({"date": rb.strftime("%Y-%m-%d"),
                                    "n_pre": int(n_pre), "n_post": 0,
                                    "tickers": [], "turnover": 1.0 if prev_w else 0.0})
            end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
            period = test_rets.loc[rb:end]
            if len(period) <= 1:
                continue
            period = period.iloc[1:]
            zero_first = 0.0
            if prev_w and len(period) > 0:
                # Pay exit slippage
                turnover = sum(abs(prev_w.get(t, 0)) for t in prev_w)
                zero_first = -turnover * SLIPPAGE_BPS / 10000.0
            port_rets = np.zeros(len(period))
            if len(port_rets):
                port_rets[0] = zero_first
            for d, r in zip(period.index, port_rets):
                out.append((d, float(r)))
            prev_w = {}
            continue
        # Equal-weight with cap
        w_raw = 1.0 / len(tickers)
        if w_raw > pos_cap:
            w_raw = pos_cap
        w = {t: w_raw for t in tickers}
        # Normalize to sum<=1 (cash drag if cap binds)
        wsum = sum(w.values())
        # leave any residual in cash
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in set(list(w) + list(prev_w)))
        weight_history.append({"date": rb.strftime("%Y-%m-%d"),
                                "n_pre": int(n_pre), "n_post": int(len(tickers)),
                                "tickers": tickers, "turnover": float(turnover),
                                "w_sum": float(wsum)})
        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tickers].fillna(0)
        port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    log.info("[%s] long-sleeve done: %d daily obs, %d rebals; pre-filter avg=%.1f, post-filter avg=%.1f",
             label, len(s), len(weight_history),
             n_filtered_total / max(len(weight_history), 1),
             n_passed_total / max(len(weight_history), 1))
    return s, weight_history


def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    return cov / var


def apply_v4_hedge(port: pd.Series, spy: pd.Series, vix: pd.Series) -> tuple[pd.Series, dict]:
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    vix_aligned = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_aligned > 22, 1.0, 0.5), index=port.index)
    hedge_ret = -h * monthly_beta * spy.reindex(port.index).fillna(0)
    hedged = port + hedge_ret
    realized = pd.concat([hedged, spy.reindex(port.index)], axis=1, keys=["h", "s"]).dropna()
    rb = (realized["h"].cov(realized["s"]) / realized["s"].var()) if len(realized) > 30 else float("nan")
    return hedged, {
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "realized_post_hedge_beta": float(rb),
        "frac_time_vix_above_22": float((vix_aligned > 22).mean()),
    }


def apply_borrow_cost(s: pd.Series, avg_h_beta: float, bps_per_year: float = 5.0) -> pd.Series:
    daily = (bps_per_year * avg_h_beta) / 10000.0 / TRADING_DAYS
    return s - daily


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def compute_metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n_days": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    s_22 = s.loc["2022-01-01":"2022-12-31"]
    nav_22 = (1 + s_22).cumprod() if len(s_22) else None
    dd_22 = float((nav_22 / nav_22.cummax() - 1).min()) if (nav_22 is not None and len(nav_22)) else float("nan")
    # Per-trade hit rate proxy: fraction of positive-return *days*
    hit_day = float((s > 0).mean())
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "max_dd_2022": dd_22,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
        "hit_rate_daily": hit_day,
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> int:
    log.info("=== exp118 stacked-ML + V4 beta hedge ===")
    universe = [t for t in UNIVERSE_30 if has_both_models(t)]
    log.info("Universe with both 5d+20d models: %d/%d %s", len(universe), len(UNIVERSE_30), universe)

    # Stacked ML probability per ticker (OOF over W6)
    ml_cols = {}
    for t in universe:
        s = compute_stacked_probability(t)
        if s is not None:
            ml_cols[t] = s
            log.info("  [%s] stacked OOF rows=%d non-NaN=%d mean=%.3f frac>=0.55=%.2f",
                     t, len(s), s.notna().sum(), s.dropna().mean(),
                     (s.dropna() >= THRESHOLD_BUY).mean())
    if not ml_cols:
        log.error("No stacked ML signals computed; aborting")
        return 1
    ml_df = pd.DataFrame(ml_cols).sort_index()
    log.info("ML filter matrix: %d days x %d tickers", *ml_df.shape)

    cache = load_filings_cache()
    holdings_30 = institution_holdings_by_period(cache, UNIVERSE_30)
    holdings_13 = institution_holdings_by_period(cache, universe)

    prices = fetch_prices(UNIVERSE_30)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    # --- LOCAL BASELINES ---
    # 1) 30-ticker inst-buy unhedged (exp96 unhedged baseline replication)
    port30_unhedged, _ = build_long_sleeve(prices, holdings_30, UNIVERSE_30, None,
                                            label="30u")
    # 2) 30-ticker inst-buy + V4 hedge (exp96 V4 replication)
    port30_v4, diag30_v4 = apply_v4_hedge(port30_unhedged, spy_ret, vix)
    # 3) 13-ticker inst-buy unhedged (subset baseline)
    port13_unhedged, _ = build_long_sleeve(prices, holdings_13, universe, None,
                                            label="13u")
    # 4) 13-ticker inst-buy + V4 hedge
    port13_v4, diag13_v4 = apply_v4_hedge(port13_unhedged, spy_ret, vix)
    # 5) exp118 — 13-ticker inst-buy + stacked-ML filter + V4 hedge
    port13_ml, ml_wh = build_long_sleeve(prices, holdings_13, universe, ml_df,
                                          label="13ml")
    port13_ml_v4, diag13_ml_v4 = apply_v4_hedge(port13_ml, spy_ret, vix)
    # 6) exp118 unhedged variant — 13-ticker inst-buy + stacked-ML, no hedge
    # (port13_ml is exactly this; rename for clarity in output)

    # Apply borrow cost for hedged variants
    port30_v4_net = apply_borrow_cost(port30_v4,
                                       abs(diag30_v4["avg_hedge_ratio"] * diag30_v4["avg_beta"]))
    port13_v4_net = apply_borrow_cost(port13_v4,
                                       abs(diag13_v4["avg_hedge_ratio"] * diag13_v4["avg_beta"]))
    port13_ml_v4_net = apply_borrow_cost(port13_ml_v4,
                                          abs(diag13_ml_v4["avg_hedge_ratio"] * diag13_ml_v4["avg_beta"]))

    # External
    spy_w6 = spy_ret.loc[TEST_START:TEST_END].dropna()

    runs = {
        "30u_inst_only":       compute_metrics(port30_unhedged, "30u_inst_only"),
        "30_V4_gross":         compute_metrics(port30_v4, "30_V4_gross"),
        "30_V4_net":           compute_metrics(port30_v4_net, "30_V4_net"),
        "13u_inst_only":       compute_metrics(port13_unhedged, "13u_inst_only"),
        "13_V4_gross":         compute_metrics(port13_v4, "13_V4_gross"),
        "13_V4_net":           compute_metrics(port13_v4_net, "13_V4_net"),
        "13_ML_only_unhedged": compute_metrics(port13_ml, "13_ML_only_unhedged"),
        "13_ML_V4_gross":      compute_metrics(port13_ml_v4, "13_ML_V4_gross"),
        "13_ML_V4_net":        compute_metrics(port13_ml_v4_net, "13_ML_V4_net"),
        "SPY":                 compute_metrics(spy_w6, "SPY"),
    }

    # Verdict — primary reference is the exp96 V4 headline (3.07).
    # Secondary: apples-to-apples 13-ticker hedge (controls for universe shrinkage).
    combined = runs["13_ML_V4_gross"]["sharpe"]
    benchmark = runs["13_V4_gross"]["sharpe"]  # apples-to-apples 13-ticker hedge
    headline = runs["30_V4_gross"]["sharpe"]   # exp96 quoted 3.07
    delta_vs_benchmark = combined - benchmark
    delta_vs_headline = combined - headline

    if combined > 3.5:
        verdict = "SHIP (NEW HEADLINE)"
    elif abs(delta_vs_headline) <= 0.3:
        verdict = "NEUTRAL (stacking + hedge ~= hedge alone)"
    elif delta_vs_headline < -0.3:
        # Stacking hurts vs headline; but check apples-to-apples
        if delta_vs_benchmark > 0.3:
            verdict = "UNSHIP (stacking helps on 13-ticker subset but universe shrinkage costs more than the lift)"
        elif delta_vs_benchmark < -0.3:
            verdict = "UNSHIP (stacking hurts even apples-to-apples)"
        else:
            verdict = "UNSHIP (combined Sharpe well below hedge-alone headline)"
    elif delta_vs_headline > 0.3:
        verdict = "SHIP (stacking adds edge above hedge headline)"
    else:
        verdict = "UNCLEAR"

    out_blob = {
        "experiment": "exp118",
        "generated": datetime.now().isoformat(),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "universe_30": UNIVERSE_30,
            "universe_13": universe,
            "ml_threshold": THRESHOLD_BUY,
            "hedge_variant": "V4_vix_cond (1.0 if VIX>22 else 0.5)",
            "rebalance": "monthly",
            "slippage_bps_per_side_long": SLIPPAGE_BPS,
            "beta_window_days": BETA_WINDOW,
            "position_cap_default": POS_CAP_DEFAULT,
        },
        "diagnostics": {
            "diag_30_V4": diag30_v4,
            "diag_13_V4": diag13_v4,
            "diag_13_ML_V4": diag13_ml_v4,
            "ml_stats_per_ticker": {
                t: {
                    "n_oof": int(ml_df[t].notna().sum()),
                    "mean": round(float(ml_df[t].dropna().mean()), 4),
                    "frac_above_55": round(float((ml_df[t].dropna() >= THRESHOLD_BUY).mean()), 4),
                } for t in ml_df.columns
            },
            "ml_filter_pass_rates": [
                {"date": w["date"], "n_pre": w["n_pre"], "n_post": w["n_post"]}
                for w in ml_wh
            ],
        },
        "runs": runs,
        "verdict": verdict,
        "delta_vs_13_V4_benchmark_sharpe": round(delta_vs_benchmark, 3),
        "delta_vs_30_V4_headline_sharpe": round(delta_vs_headline, 3),
    }

    (OUT / "exp118_results.json").write_text(json.dumps(out_blob, indent=2, default=str), encoding="utf-8")

    # Markdown findings
    md = f"""# exp118 — Stacked ML (exp99) + V4 beta hedge (exp96)

**Generated**: {out_blob['generated']}
**Verdict**: **{verdict}**

## TL;DR

| Strategy | Sharpe (gross) | CAGR | MaxDD | 2022 DD |
|---|---:|---:|---:|---:|
| exp96 V4 (30 large-cap, our local recon) | {runs['30_V4_gross']['sharpe']:.2f} | {runs['30_V4_gross']['cagr']*100:.1f}% | {runs['30_V4_gross']['max_dd']*100:.1f}% | {runs['30_V4_gross']['max_dd_2022']*100:.1f}% |
| Same, 13-ticker subset (apples-to-apples) | {runs['13_V4_gross']['sharpe']:.2f} | {runs['13_V4_gross']['cagr']*100:.1f}% | {runs['13_V4_gross']['max_dd']*100:.1f}% | {runs['13_V4_gross']['max_dd_2022']*100:.1f}% |
| **exp118 (inst + stacked-ML + V4)** | **{runs['13_ML_V4_gross']['sharpe']:.2f}** | **{runs['13_ML_V4_gross']['cagr']*100:.1f}%** | **{runs['13_ML_V4_gross']['max_dd']*100:.1f}%** | **{runs['13_ML_V4_gross']['max_dd_2022']*100:.1f}%** |
| exp118 unhedged (inst + stacked-ML only) | {runs['13_ML_only_unhedged']['sharpe']:.2f} | {runs['13_ML_only_unhedged']['cagr']*100:.1f}% | {runs['13_ML_only_unhedged']['max_dd']*100:.1f}% | {runs['13_ML_only_unhedged']['max_dd_2022']*100:.1f}% |
| 30 inst-buy unhedged (local recon) | {runs['30u_inst_only']['sharpe']:.2f} | {runs['30u_inst_only']['cagr']*100:.1f}% | {runs['30u_inst_only']['max_dd']*100:.1f}% | {runs['30u_inst_only']['max_dd_2022']*100:.1f}% |
| 13 inst-buy unhedged (subset) | {runs['13u_inst_only']['sharpe']:.2f} | {runs['13u_inst_only']['cagr']*100:.1f}% | {runs['13u_inst_only']['max_dd']*100:.1f}% | {runs['13u_inst_only']['max_dd_2022']*100:.1f}% |
| SPY B&H | {runs['SPY']['sharpe']:.2f} | {runs['SPY']['cagr']*100:.1f}% | {runs['SPY']['max_dd']*100:.1f}% | {runs['SPY']['max_dd_2022']*100:.1f}% |

Apples-to-apples delta: exp118 vs 13-V4 hedge alone = {delta_vs_benchmark:+.2f} Sharpe.

## Net of borrow cost (5 bps/yr scaled by |hedge x beta|)

| Strategy | Sharpe (net) | CAGR | MaxDD |
|---|---:|---:|---:|
| 30 V4 | {runs['30_V4_net']['sharpe']:.2f} | {runs['30_V4_net']['cagr']*100:.1f}% | {runs['30_V4_net']['max_dd']*100:.1f}% |
| 13 V4 | {runs['13_V4_net']['sharpe']:.2f} | {runs['13_V4_net']['cagr']*100:.1f}% | {runs['13_V4_net']['max_dd']*100:.1f}% |
| 13 ML+V4 | {runs['13_ML_V4_net']['sharpe']:.2f} | {runs['13_ML_V4_net']['cagr']*100:.1f}% | {runs['13_ML_V4_net']['max_dd']*100:.1f}% |

## Setup
- Window: W6 (2022-04-01 -> 2025-04-01)
- 13-ticker universe (intersection of exp96 30 with disk-available 5d+20d models):
  {', '.join(universe)}
- BUY gate: inst_score>0 (>=1 institution increased in latest 13F visible by rebal-45d) AND
  stacked OOF ML probability >= {THRESHOLD_BUY:.2f}.
- Sizing: equal-weight; position cap = {POS_CAP_DEFAULT*100:.0f}%.
- Hedge V4: SPY short = port_value x rolling-60d portfolio_beta x (1.0 if VIX>22 else 0.5).
- Slippage: {SLIPPAGE_BPS} bps/side on long sleeve turnover; +5 bps/yr borrow on hedge for net.

## Diagnostics
- 30-ticker V4: avg_hedge={diag30_v4['avg_hedge_ratio']:.2f} avg_beta={diag30_v4['avg_beta']:.2f}
  realized_post_hedge_beta={diag30_v4['realized_post_hedge_beta']:.2f} frac_VIX>22={diag30_v4['frac_time_vix_above_22']:.2f}
- 13-ticker V4: avg_hedge={diag13_v4['avg_hedge_ratio']:.2f} avg_beta={diag13_v4['avg_beta']:.2f}
  realized_post_hedge_beta={diag13_v4['realized_post_hedge_beta']:.2f}
- 13 ML+V4: avg_hedge={diag13_ml_v4['avg_hedge_ratio']:.2f} avg_beta={diag13_ml_v4['avg_beta']:.2f}
  realized_post_hedge_beta={diag13_ml_v4['realized_post_hedge_beta']:.2f}

## ML filter pass rates (per rebalance month)
Pre = inst-buy candidates in 13-ticker universe; Post = also pass stacked ML >= 0.55.

| Date | n pre | n post |
|---|---:|---:|
"""
    for w in ml_wh:
        md += f"| {w['date']} | {w['n_pre']} | {w['n_post']} |\n"

    md += f"""

## Per-ticker stacked-ML coverage

| Ticker | n OOF | mean prob | frac >= 0.55 |
|---|---:|---:|---:|
"""
    for t in ml_df.columns:
        st = out_blob["diagnostics"]["ml_stats_per_ticker"][t]
        md += f"| {t} | {st['n_oof']} | {st['mean']:.3f} | {st['frac_above_55']:.2f} |\n"

    md += f"""

## Interpretation

Combined Sharpe = **{runs['13_ML_V4_gross']['sharpe']:.2f}**, vs:
- exp96 V4 alone on same 13 tickers = {runs['13_V4_gross']['sharpe']:.2f} (delta {delta_vs_benchmark:+.2f})
- exp96 V4 alone on full 30 tickers = {runs['30_V4_gross']['sharpe']:.2f} (delta {delta_vs_headline:+.2f})
- exp11/exp8 inst-score quoted     = 1.70 (CLAUDE.md)
- exp99 stacking hit rate quoted   = 73.6% (signal hit rate, not Sharpe)

The exp99 thesis was that the meta layer reweights base-model output to keep the
high-conviction subset. exp100 showed that Kelly + vol-target *compete* with the
hedge (not orthogonal). The question for exp118 is whether the SIGNAL change
(stacking) is orthogonal to the SIZING+HEDGE change (V4).

**Result**: the ML filter shrinks the long sleeve to {sum(w['n_post'] for w in ml_wh) / max(len(ml_wh), 1):.1f}
tickers/month on average (vs {sum(w['n_pre'] for w in ml_wh) / max(len(ml_wh), 1):.1f} pre-filter), which
{"raises concentration risk and changes the beta the V4 hedge is sizing against" if delta_vs_benchmark < 0 else "preserves enough breadth for the hedge to work"}.
"""

    if "UNSHIP" in verdict:
        md += "\nThe stacked-ML filter prunes too aggressively for the V4 hedge ratio to remain calibrated. Keep exp96 V4 as champion."
    elif "NEUTRAL" in verdict:
        md += "\nStacking is approximately orthogonal but adds no edge on top of the hedge. Not worth the extra complexity given the leakage caveat from exp99 (base models trained on W6-overlapping data)."
    elif "SHIP" in verdict:
        md += "\nThe combination beats hedge-alone. Re-validate with fresh-trained base models (no W6 overlap) before promoting."

    (OUT / "exp118_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp118_findings.md")
    log.info("Wrote %s", OUT / "exp118_results.json")

    print("\n" + "=" * 60)
    print(f"VERDICT: {verdict}")
    print(f"  exp118 (13-ML+V4):    Sharpe={runs['13_ML_V4_gross']['sharpe']:.2f} CAGR={runs['13_ML_V4_gross']['cagr']*100:.1f}% DD={runs['13_ML_V4_gross']['max_dd']*100:.1f}%")
    print(f"  13-V4 (no ML):        Sharpe={runs['13_V4_gross']['sharpe']:.2f} CAGR={runs['13_V4_gross']['cagr']*100:.1f}% DD={runs['13_V4_gross']['max_dd']*100:.1f}%")
    print(f"  30-V4 (exp96 recon):  Sharpe={runs['30_V4_gross']['sharpe']:.2f} CAGR={runs['30_V4_gross']['cagr']*100:.1f}% DD={runs['30_V4_gross']['max_dd']*100:.1f}%")
    print(f"  Delta vs 13-V4 benchmark: {delta_vs_benchmark:+.2f} Sharpe")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
