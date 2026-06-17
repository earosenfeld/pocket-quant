"""
Exp70 — Validate the SELL path edge on W6 holdout.

ML's actual production role is SELL gating (not BUY). This experiment directly
measures each SELL layer's predictive edge on the W6 holdout (2022-04-01 → 2025-04-01).

SELL trigger conditions (any ONE fires = SELL/SELL_REVIEW):
  - ml_sell: P(up) <= 0.42  (SELL_ML_THRESHOLD from runner.py)
  - trailing_stop_triggered: simulated 90d-rolling-peak vol-tier trailing stop
  - inst_exit: inst_score <= -0.10  (same threshold as production)
  - composite_below_40: price-momentum proxy composite < 40

A SELL trigger is "correct" if the forward return is NEGATIVE (selling avoided a loss).

Baseline: fraction of all W6 ticker-date observations with negative forward returns.

Run: .venv/Scripts/python.exe exp70_sell_path_edge.py
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────────

TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AMD", "NFLX", "JPM"]

W6_START = "2022-04-01"
W6_END   = "2025-04-01"
TRAIN_START = "2009-01-01"
TRAIN_END   = W6_START

HORIZON = 20           # ML feature horizon (days)
WARMUP_MONTHS = 14     # warmup window before W6 for feature computation
HOLD_SHORT = 5         # 5-day forward return
HOLD_LONG  = 20        # 20-day forward return

ML_SELL_THRESHOLD    = 0.42   # production SELL_ML_THRESHOLD from runner.py
INST_EXIT_THRESHOLD  = -0.10  # inst_score <= this → inst_exit
COMPOSITE_THRESHOLD  = 40.0   # momentum-proxy composite < 40 → composite layer fires

RF_PARAMS = dict(
    n_estimators=200, max_depth=8, min_samples_split=20,
    min_samples_leaf=10, max_features="sqrt", random_state=42, n_jobs=-1,
)


# ── Layer helpers ──────────────────────────────────────────────────────────────

def _build_feature_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    """Fetch OHLCV and compute features for a given window."""
    fetch_start = (
        pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    ).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] feature build error: {e}", flush=True)
        return None
    return feat[feat.index >= pd.Timestamp(window_start)].copy()


def _get_Xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime")]
    X = df[cols].to_numpy(dtype=np.float64)
    y = df["Target"].to_numpy(dtype=int)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), y


def _winsorize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = np.percentile(X, 1, axis=0)
    hi = np.percentile(X, 99, axis=0)
    return np.clip(X, lo, hi), lo, hi


def _trail_for_volatility(daily_vol_pct: float) -> float:
    """Vol-tier trail widths from trailing_stops.py (read-only replica)."""
    if daily_vol_pct < 1.0: return 0.10
    if daily_vol_pct < 1.8: return 0.13
    if daily_vol_pct < 2.5: return 0.16
    if daily_vol_pct < 3.5: return 0.20
    if daily_vol_pct < 5.0: return 0.25
    return 0.30


def compute_momentum_proxy(close: pd.Series, idx: int) -> float:
    """
    Price-only momentum composite [0-100] at close index `idx`.
    Replicates multi_factor._momentum_score() using only OHLCV:
      above-200MA (35%), 21d-return (25%), 63d-return (25%), RSI (15%).
    Sector momentum omitted — not computable without live fetches.
    """
    if idx < 200:
        return 50.0

    cur = float(close.iloc[idx])

    ma200 = float(close.iloc[max(0, idx - 200):idx].mean())
    pct_above = (cur - ma200) / ma200 * 100 if ma200 > 0 else 0.0
    # Map ±25pp → 0–100 (centred at 50)
    ma_score = float(np.clip(50.0 + pct_above * 2.0, 0.0, 100.0))

    ret21 = ((cur / float(close.iloc[idx - 21])) - 1) * 100 if idx >= 21 else 0.0
    r21_score = float(np.clip(50.0 + ret21 * 3.0, 0.0, 100.0))

    ret63 = ((cur / float(close.iloc[idx - 63])) - 1) * 100 if idx >= 63 else 0.0
    r63_score = float(np.clip(50.0 + ret63 * 1.5, 0.0, 100.0))

    if idx >= 15:
        diffs = close.iloc[max(0, idx - 15):idx + 1].diff().dropna()
        gain = float(diffs.clip(lower=0.0).mean())
        loss = float(-diffs.clip(upper=0.0).mean())
        rsi = 100.0 - 100.0 / (1.0 + gain / (loss + 1e-10))
        # High RSI = overbought = momentum peaking = low sell-momentum score
        # Invert so that high RSI → low score (bearish for sell signal)
        rsi_score = float(np.clip(100.0 - rsi, 0.0, 100.0))
    else:
        rsi_score = 50.0

    return round(0.35 * ma_score + 0.25 * r21_score + 0.25 * r63_score + 0.15 * rsi_score, 1)


# ── Inst exit layer ────────────────────────────────────────────────────────────

def load_inst_period_scores() -> dict[str, dict[str, float]]:
    """
    Load period_scores from exp69 filings cache (keyed by visibility_date → ticker → score).
    Falls back to empty dict if cache not found.
    """
    filings_cache = OUT / "exp69_filings_cache.json"
    if not filings_cache.exists():
        print("  [inst] exp69_filings_cache.json not found — inst_exit layer skipped", flush=True)
        return {}

    with open(filings_cache, encoding="utf-8") as f:
        all_data = json.load(f)

    try:
        from sec_monitor import INSTITUTION_WEIGHTS, _match_ticker
    except Exception as e:
        print(f"  [inst] sec_monitor import failed: {e}", flush=True)
        return {}

    CHANGE_THRESH = 0.05
    dir_score = {"NEW": 1.0, "INCREASED": 0.5, "DECREASED": -0.5, "EXITED": -1.0}

    period_scores: dict[str, dict[str, float]] = {}

    for inst_name, inst_data in all_data.items():
        name_lower = inst_name.lower()
        weight = next(
            (w for key, w in INSTITUTION_WEIGHTS.items() if key in name_lower), 0.02
        )
        if weight == 0.0:
            continue

        filings = inst_data.get("filings", [])
        for i in range(len(filings) - 1):
            curr_f = filings[i]
            prev_f = filings[i + 1]
            period = curr_f.get("period", "")
            if not period:
                continue
            try:
                period_d = pd.Timestamp(period)
            except Exception:
                continue

            visible = (period_d + pd.DateOffset(days=45)).strftime("%Y-%m-%d")
            if visible not in period_scores:
                period_scores[visible] = {}

            prev_map = {h.get("nameOfIssuer", ""): int(h.get("value", 0)) for h in prev_f["holdings"]}
            curr_map = {h.get("nameOfIssuer", ""): int(h.get("value", 0)) for h in curr_f["holdings"]}

            for name_field in set(curr_map) | set(prev_map):
                cv = curr_map.get(name_field, 0)
                pv = prev_map.get(name_field, 0)
                if cv == 0 and pv == 0:
                    continue
                if pv == 0 and cv > 0:
                    direction = "NEW"
                elif cv == 0 and pv > 0:
                    direction = "EXITED"
                else:
                    chg = (cv - pv) / pv if pv > 0 else 0.0
                    if chg >= CHANGE_THRESH:
                        direction = "INCREASED"
                    elif chg <= -CHANGE_THRESH:
                        direction = "DECREASED"
                    else:
                        continue

                ticker = _match_ticker(name_field)
                if not ticker:
                    continue

                period_scores[visible][ticker] = (
                    period_scores[visible].get(ticker, 0.0) + weight * dir_score[direction]
                )

    # Clamp to [-1, 1]
    for vis in period_scores:
        for tk in list(period_scores[vis]):
            period_scores[vis][tk] = round(max(-1.0, min(1.0, period_scores[vis][tk])), 4)

    return period_scores


def build_inst_score_map(period_scores: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """
    Convert period_scores {vis_date: {ticker: score}} into
    {ticker: {vis_date: score}} for fast per-ticker lookup.
    """
    result: dict[str, dict[str, float]] = {}
    for vis_date in sorted(period_scores):
        for ticker, score in period_scores[vis_date].items():
            if ticker not in result:
                result[ticker] = {}
            result[ticker][vis_date] = score
    return result


def get_inst_score_at(ticker_map: dict[str, dict[str, float]], ticker: str, date_str: str) -> float:
    """Most recent inst_score available at or before date_str (sticky)."""
    dates = sorted(d for d in ticker_map.get(ticker, {}) if d <= date_str)
    return ticker_map[ticker][dates[-1]] if dates else 0.0


# ── Statistical helpers ────────────────────────────────────────────────────────

def layer_stats(hits: list[int], baseline_p: float) -> dict:
    """One-sided proportion z-test: hit_rate vs baseline_p."""
    n = len(hits)
    if n == 0:
        return {"hit_rate_pct": None, "n": 0, "p_value": None,
                "baseline_pct": round(baseline_p * 100, 1), "verdict": "INSUFFICIENT_DATA"}

    rate = sum(hits) / n
    se = (baseline_p * (1.0 - baseline_p) / n) ** 0.5
    z = (rate - baseline_p) / se if se > 0 else 0.0
    p_val = float(stats.norm.sf(z))  # one-tailed: rate > baseline

    if rate > 0.55 and p_val < 0.10:
        verdict = "GREEN"
    elif rate > 0.50:
        verdict = "YELLOW"
    else:
        verdict = "RED"

    return {
        "hit_rate_pct": round(rate * 100, 1),
        "n": n,
        "p_value": round(p_val, 4),
        "baseline_pct": round(baseline_p * 100, 1),
        "verdict": verdict,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> dict:
    print("=" * 72)
    print("Exp70 — SELL Path Edge Validation (W6 2022-04-01 → 2025-04-01)")
    print("=" * 72)

    # Load inst scores
    print("\n[Phase 1] Loading institutional exit signals …")
    period_scores = load_inst_period_scores()
    inst_map = build_inst_score_map(period_scores)
    print(f"  Found {len(period_scores)} visibility dates, "
          f"{sum(len(v) for v in period_scores.values())} ticker-date scores", flush=True)

    # Accumulators per layer, per horizon
    layers = ["ml_sell", "trailing_stop", "inst_exit", "composite_below_40", "any_trigger"]
    acc: dict[str, dict[str, list[int]]] = {
        layer: {"5d": [], "20d": []} for layer in layers
    }
    all_fwd5: list[float] = []
    all_fwd20: list[float] = []

    per_ticker_summary: dict[str, dict] = {}

    for ticker in TICKERS:
        print(f"\n[{ticker}]", flush=True)

        # Fetch full price history: TRAIN start → W6 end + 25 days (for forward returns)
        fetch_end = (pd.Timestamp(W6_END) + pd.DateOffset(days=30)).strftime("%Y-%m-%d")
        try:
            raw_full = fetch_ohlcv(ticker, TRAIN_START, fetch_end, use_cache=True)
        except Exception as e:
            print(f"  fetch error: {e}", flush=True)
            continue

        close_full = raw_full["Close"].squeeze()

        # W6 window dates (trading days only, within the holdout)
        w6_dates = close_full.index[
            (close_full.index >= pd.Timestamp(W6_START)) &
            (close_full.index < pd.Timestamp(W6_END))
        ]
        if len(w6_dates) < 50:
            print(f"  insufficient W6 data ({len(w6_dates)} days)", flush=True)
            continue

        # Forward returns from W6 dates (using full series so we can look forward)
        fwd5_full  = (close_full.shift(-HOLD_SHORT) / close_full - 1).reindex(close_full.index)
        fwd20_full = (close_full.shift(-HOLD_LONG) / close_full - 1).reindex(close_full.index)

        fwd5_w6  = fwd5_full.reindex(w6_dates).dropna()
        fwd20_w6 = fwd20_full.reindex(w6_dates).dropna()

        all_fwd5.extend(fwd5_w6.tolist())
        all_fwd20.extend(fwd20_w6.tolist())

        # ── ML SELL layer ──────────────────────────────────────────────────────
        print(f"  Training ML model …", flush=True)
        ml_prob_map: dict[str, float] = {}
        try:
            train_df = _build_feature_matrix(ticker, TRAIN_START, TRAIN_END)
            w6_df    = _build_feature_matrix(ticker, W6_START, W6_END)

            if train_df is not None and w6_df is not None and len(train_df) >= 200 and len(w6_df) >= 10:
                X_tr, y_tr = _get_Xy(train_df)
                X_w6, _    = _get_Xy(w6_df)

                X_tr_w, lo, hi = _winsorize(X_tr)
                X_w6_w = np.clip(X_w6, lo, hi)

                scaler = RobustScaler()
                X_tr_s = scaler.fit_transform(X_tr_w)
                X_w6_s = scaler.transform(X_w6_w)

                rf = RandomForestClassifier(**RF_PARAMS)
                rf.fit(X_tr_s, y_tr)

                # In-sample isotonic calibration (Config A = production bug/setup from exp67)
                train_raw = rf.predict_proba(X_tr_s)[:, 1]
                cal = IsotonicRegression(out_of_bounds="clip")
                cal.fit(train_raw, y_tr)

                raw_w6 = rf.predict_proba(X_w6_s)[:, 1]
                cal_w6 = cal.predict(raw_w6)

                ml_prob_map = {
                    d.strftime("%Y-%m-%d"): float(p)
                    for d, p in zip(w6_df.index, cal_w6)
                }
                print(f"  ML model: {len(ml_prob_map)} W6 predictions, "
                      f"sell_rate={sum(1 for p in ml_prob_map.values() if p <= ML_SELL_THRESHOLD)/len(ml_prob_map)*100:.1f}%",
                      flush=True)
            else:
                print(f"  ML model: insufficient data", flush=True)
        except Exception as e:
            print(f"  ML model failed: {e}", flush=True)

        # ── Pre-compute trailing stop and composite for all W6 dates ──────────
        ts_triggered: dict[pd.Timestamp, bool] = {}
        comp_scores: dict[pd.Timestamp, float] = {}

        full_idx = close_full.index

        for date in w6_dates:
            pos = full_idx.get_loc(date)
            if not isinstance(pos, (int, np.integer)):
                # get_loc may return slice or array on duplicates
                pos = int(np.where(full_idx == date)[0][0])
            pos = int(pos)

            # Trailing stop: 90d rolling peak vs vol-tier trail (no lookahead)
            if pos >= 90:
                past = close_full.iloc[max(0, pos - 90):pos]
                peak_90d = float(past.max())
                returns_30 = close_full.iloc[max(0, pos - 30):pos].pct_change().dropna()
                daily_vol = float(returns_30.std() * 100) if len(returns_30) >= 5 else 2.5
                trail = _trail_for_volatility(daily_vol)
                stop_level = peak_90d * (1.0 - trail)
                current = float(close_full.iloc[pos])
                ts_triggered[date] = current <= stop_level
            else:
                ts_triggered[date] = False

            # Momentum composite proxy
            comp_scores[date] = compute_momentum_proxy(close_full, pos)

        ts_trigger_count = sum(1 for v in ts_triggered.values() if v)
        comp_fire_count  = sum(1 for v in comp_scores.values() if v < COMPOSITE_THRESHOLD)
        print(f"  trailing_stop fires: {ts_trigger_count}/{len(w6_dates)} days", flush=True)
        print(f"  composite<40 fires:  {comp_fire_count}/{len(w6_dates)} days", flush=True)

        # ── Aggregate hits for each layer ──────────────────────────────────────
        ml_5d_hits, ml_20d_hits = [], []
        ts_5d_hits, ts_20d_hits = [], []
        ie_5d_hits, ie_20d_hits = [], []
        cp_5d_hits, cp_20d_hits = [], []
        an_5d_hits, an_20d_hits = [], []

        for date in w6_dates:
            date_str = date.strftime("%Y-%m-%d")
            has_fwd5  = date in fwd5_w6.index
            has_fwd20 = date in fwd20_w6.index
            fwd5_val  = float(fwd5_w6.get(date, float("nan")))
            fwd20_val = float(fwd20_w6.get(date, float("nan")))

            ml_fires   = ml_prob_map.get(date_str, 1.0) <= ML_SELL_THRESHOLD
            ts_fires   = ts_triggered.get(date, False)
            inst_fires = get_inst_score_at(inst_map, ticker, date_str) <= INST_EXIT_THRESHOLD
            comp_fires = comp_scores.get(date, 50.0) < COMPOSITE_THRESHOLD
            any_fires  = ml_fires or ts_fires or inst_fires or comp_fires

            if ml_fires and has_fwd5:
                ml_5d_hits.append(int(fwd5_val < 0))
            if ml_fires and has_fwd20:
                ml_20d_hits.append(int(fwd20_val < 0))

            if ts_fires and has_fwd5:
                ts_5d_hits.append(int(fwd5_val < 0))
            if ts_fires and has_fwd20:
                ts_20d_hits.append(int(fwd20_val < 0))

            if inst_fires and has_fwd5:
                ie_5d_hits.append(int(fwd5_val < 0))
            if inst_fires and has_fwd20:
                ie_20d_hits.append(int(fwd20_val < 0))

            if comp_fires and has_fwd5:
                cp_5d_hits.append(int(fwd5_val < 0))
            if comp_fires and has_fwd20:
                cp_20d_hits.append(int(fwd20_val < 0))

            if any_fires and has_fwd5:
                an_5d_hits.append(int(fwd5_val < 0))
            if any_fires and has_fwd20:
                an_20d_hits.append(int(fwd20_val < 0))

        for layer, (h5, h20) in [
            ("ml_sell",          (ml_5d_hits, ml_20d_hits)),
            ("trailing_stop",    (ts_5d_hits, ts_20d_hits)),
            ("inst_exit",        (ie_5d_hits, ie_20d_hits)),
            ("composite_below_40", (cp_5d_hits, cp_20d_hits)),
            ("any_trigger",      (an_5d_hits, an_20d_hits)),
        ]:
            acc[layer]["5d"].extend(h5)
            acc[layer]["20d"].extend(h20)

        per_ticker_summary[ticker] = {
            "ml_sell":  {"n_5d": len(ml_5d_hits), "hits_5d": sum(ml_5d_hits)},
            "trailing_stop": {"n_5d": len(ts_5d_hits), "hits_5d": sum(ts_5d_hits)},
            "inst_exit":{"n_5d": len(ie_5d_hits), "hits_5d": sum(ie_5d_hits)},
            "composite": {"n_5d": len(cp_5d_hits), "hits_5d": sum(cp_5d_hits)},
            "any":       {"n_5d": len(an_5d_hits), "hits_5d": sum(an_5d_hits)},
        }
        print(f"  ml={len(ml_5d_hits)} ts={len(ts_5d_hits)} "
              f"inst={len(ie_5d_hits)} comp={len(cp_5d_hits)} any={len(an_5d_hits)} signals (5d)",
              flush=True)

    # ── Compute baselines and final stats ──────────────────────────────────────
    baseline_5d  = sum(1 for r in all_fwd5  if r < 0) / max(len(all_fwd5), 1)
    baseline_20d = sum(1 for r in all_fwd20 if r < 0) / max(len(all_fwd20), 1)

    print(f"\nBaseline: 5d={baseline_5d*100:.1f}%, 20d={baseline_20d*100:.1f}% of W6 days negative",
          flush=True)

    layer_results: dict[str, dict] = {}
    for layer in layers:
        h5  = acc[layer]["5d"]
        h20 = acc[layer]["20d"]
        layer_results[layer] = {
            "5d":  layer_stats(h5,  baseline_5d),
            "20d": layer_stats(h20, baseline_20d),
        }

    # ── Print summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("RESULTS BY LAYER")
    print("=" * 72)
    for layer in layers:
        r = layer_results[layer]
        s5  = r["5d"]
        s20 = r["20d"]
        n5  = s5["n"]
        n20 = s20["n"]
        hr5  = f"{s5['hit_rate_pct']}%" if s5["hit_rate_pct"] is not None else "n/a"
        hr20 = f"{s20['hit_rate_pct']}%" if s20["hit_rate_pct"] is not None else "n/a"
        p5   = f"{s5['p_value']:.4f}"  if s5["p_value"]  is not None else "n/a"
        p20  = f"{s20['p_value']:.4f}" if s20["p_value"] is not None else "n/a"
        print(f"\n  {layer}:")
        print(f"    5d:  hit={hr5} (n={n5}, p={p5}) vs baseline {s5['baseline_pct']}%  → {s5['verdict']}")
        print(f"    20d: hit={hr20} (n={n20}, p={p20}) vs baseline {s20['baseline_pct']}% → {s20['verdict']}")

    # ── Save JSON ──────────────────────────────────────────────────────────────
    output = {
        "config": {
            "W6_START": W6_START, "W6_END": W6_END,
            "ml_sell_threshold": ML_SELL_THRESHOLD,
            "inst_exit_threshold": INST_EXIT_THRESHOLD,
            "composite_threshold": COMPOSITE_THRESHOLD,
            "tickers": TICKERS,
        },
        "baseline": {
            "5d_negative_pct":  round(baseline_5d  * 100, 1),
            "20d_negative_pct": round(baseline_20d * 100, 1),
            "n_ticker_date_obs_5d":  len(all_fwd5),
            "n_ticker_date_obs_20d": len(all_fwd20),
        },
        "layers": layer_results,
        "per_ticker": per_ticker_summary,
    }

    with open(OUT / "exp70_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → output/exp70_results.json", flush=True)

    return output


# ── Findings report ────────────────────────────────────────────────────────────

VERDICT_EMOJI = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴", "INSUFFICIENT_DATA": "⚪"}


def write_findings(results: dict) -> None:
    layers = results["layers"]
    baseline = results["baseline"]
    cfg = results["config"]

    def _row(layer: str, hz: str) -> str:
        s = layers[layer][hz]
        emoji = VERDICT_EMOJI.get(s["verdict"], "")
        hr = f"{s['hit_rate_pct']}%" if s["hit_rate_pct"] is not None else "n/a"
        p  = f"{s['p_value']:.4f}" if s["p_value"] is not None else "n/a"
        return (f"| {layer} | {hz} | {s['n']} | {s['baseline_pct']}% "
                f"| {hr} | {p} | {emoji} {s['verdict']} |")

    # Determine overall verdict labels for summary
    def _v(layer: str) -> str:
        v5  = layers[layer]["5d"]["verdict"]
        v20 = layers[layer]["20d"]["verdict"]
        if "GREEN" in (v5, v20):
            return "GREEN"
        if "YELLOW" in (v5, v20):
            return "YELLOW"
        if "RED" in (v5, v20):
            return "RED"
        return "INSUFFICIENT_DATA"

    # Determine the "doing the work" layer
    def _best_layer() -> str:
        best, best_hr = "none", 0.0
        for layer in ["ml_sell", "trailing_stop", "inst_exit", "composite_below_40"]:
            for hz in ("5d", "20d"):
                hr = layers[layer][hz].get("hit_rate_pct") or 0.0
                if hr > best_hr:
                    best_hr = hr
                    best = layer
        return best

    best = _best_layer()

    lines = [
        "# Exp70 — SELL Path Edge Validation (W6 Holdout)",
        "_Generated by exp70_sell_path_edge.py_",
        "",
        "## Setup",
        "",
        f"- **Holdout window**: W6 ({cfg['W6_START']} → {cfg['W6_END']})",
        f"- **Universe**: 10 W6 large-cap tickers",
        f"- **ML SELL threshold**: P(up) ≤ {cfg['ml_sell_threshold']} (production SELL_ML_THRESHOLD)",
        f"- **inst_exit threshold**: inst_score ≤ {cfg['inst_exit_threshold']}",
        f"- **composite threshold**: momentum proxy < {cfg['composite_threshold']}",
        f"- **Baseline 5d negative returns**: {baseline['5d_negative_pct']}% "
        f"(n={baseline['n_ticker_date_obs_5d']} ticker-date obs)",
        f"- **Baseline 20d negative returns**: {baseline['20d_negative_pct']}%",
        "",
        "## Results by Layer",
        "",
        "| Layer | Horizon | n | Baseline | Hit Rate | p-value | Verdict |",
        "|-------|---------|---|----------|----------|---------|---------|",
    ]

    for layer in ["ml_sell", "trailing_stop", "inst_exit", "composite_below_40", "any_trigger"]:
        lines.append(_row(layer, "5d"))
        lines.append(_row(layer, "20d"))

    lines += [
        "",
        "**Verdict criteria**: GREEN = hit rate > 55% AND p < 0.10 vs baseline; "
        "YELLOW = 50–55%; RED = ≤ 50%; ⚪ = n < 10",
        "",
        "## Per-Layer Verdicts",
        "",
    ]

    for layer in ["ml_sell", "trailing_stop", "inst_exit", "composite_below_40", "any_trigger"]:
        s5  = layers[layer]["5d"]
        s20 = layers[layer]["20d"]
        v5  = VERDICT_EMOJI.get(s5["verdict"], "") + " " + s5["verdict"]
        v20 = VERDICT_EMOJI.get(s20["verdict"], "") + " " + s20["verdict"]
        hr5  = f"{s5['hit_rate_pct']}%" if s5["hit_rate_pct"] is not None else "n/a"
        hr20 = f"{s20['hit_rate_pct']}%" if s20["hit_rate_pct"] is not None else "n/a"
        lines.append(f"- **{layer}**: 5d {v5} ({hr5}, n={s5['n']}) | 20d {v20} ({hr20}, n={s20['n']})")

    # Which layer is doing the actual work?
    lines += [
        "",
        "## Key Insight: Which Layer Does the Work?",
        "",
        f"Best-performing layer by hit rate: **{best}**",
        "",
    ]

    # Add interpretation
    for layer in ["ml_sell", "trailing_stop", "inst_exit", "composite_below_40"]:
        v = _v(layer)
        if v == "GREEN":
            lines.append(f"- **{layer}**: {VERDICT_EMOJI['GREEN']} REAL EDGE — keep in production SELL path")
        elif v == "YELLOW":
            lines.append(f"- **{layer}**: {VERDICT_EMOJI['YELLOW']} MARGINAL — worth keeping; monitor")
        elif v == "RED":
            lines.append(f"- **{layer}**: {VERDICT_EMOJI['RED']} NO EDGE — consider retiring from SELL path")
        else:
            lines.append(f"- **{layer}**: {VERDICT_EMOJI['INSUFFICIENT_DATA']} INSUFFICIENT DATA — cannot validate")

    lines += [
        "",
        "## Methodology Notes",
        "",
        "- ML layer uses Config A (RF + in-sample isotonic calibration) from exp67 — "
        "exactly production setup",
        "- Trailing stop uses 90d rolling peak + vol-tier trail, same formulas as "
        "`trailing_stops.py` (read-only replica)",
        "- inst_exit layer uses exp69's cached 13F filing data; scores are sticky "
        "(apply from visibility date until next filing)",
        "- Composite layer uses a price-only momentum proxy (above-200MA/21d-ret/63d-ret/RSI) "
        "— quality/value/earnings factors not reconstructed for historical dates",
        "- SELL 'correct' = forward return < 0 (price fell → selling avoided a loss)",
        "- Baseline = fraction of all W6 ticker-date observations with negative forward return",
        "",
        "## Files",
        "",
        "- `exp70_sell_path_edge.py` — this script",
        "- `output/exp70_results.json` — numeric results",
        "- `output/exp70_findings.md` — this report",
    ]

    report = "\n".join(lines) + "\n"
    path = OUT / "exp70_findings.md"
    path.write_text(report, encoding="utf-8")
    print(f"Saved → output/exp70_findings.md", flush=True)


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    results = main()
    write_findings(results)

    # Print final verdict summary
    print("\n" + "=" * 72)
    print("FINAL VERDICT SUMMARY")
    print("=" * 72)
    layers_order = ["ml_sell", "trailing_stop", "inst_exit", "composite_below_40", "any_trigger"]
    for layer in layers_order:
        r = results["layers"][layer]
        v5  = r["5d"]["verdict"]
        v20 = r["20d"]["verdict"]
        hr5  = r["5d"]["hit_rate_pct"]
        hr20 = r["20d"]["hit_rate_pct"]
        emoji5  = VERDICT_EMOJI.get(v5, "")
        emoji20 = VERDICT_EMOJI.get(v20, "")
        print(f"  {layer:<25} 5d:{emoji5}{hr5}% {v5:20s}  "
              f"20d:{emoji20}{hr20}% {v20}")
