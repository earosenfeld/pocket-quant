"""
exp222 — GARCH / realized-volatility features vs GBM ceiling (58.9% W6 BUY@0.55)

The production GBM ingests returns + technicals (RSI/MACD/Bollinger/ATR + 5/10/20d
rolling-return std). It has NO proper volatility-PROCESS features: no GARCH
conditional-variance forecast, no vol-of-vol, no vol term structure, no range-based
estimators, no vol-regime z-score/percentile. The 20d target is a Sharpe-like
risk-adjusted label (forward-return / trailing-vol vs rolling median), so the
DENOMINATOR is volatility — features that model the volatility process are directly
relevant to the label and are a legitimately-new information class (6 prior
techniques only reshuffled the existing return/technical information).

New feature class (all causal — no look-ahead):
  - GARCH(1,1) conditional vol (VOLF_garch_cv): params estimated on TRAIN returns
    only, then the variance recursion h_t = omega + alpha*r_{t-1}^2 + beta*h_{t-1}
    is run forward over each window's own returns (h_t known at start of day t).
  - GARCH h-step-ahead vol forecast (VOLF_garch_fcast20): mean-reverting 20d-ahead
    expected vol — distinct from cond_vol, encodes alpha+beta persistence.
  - GARCH vol premium (VOLF_garch_premium): cond_vol / realized_vol_21.
  - Realized vol multi-window (VOLF_rv5/10/21/63): rolling std of daily returns.
  - Vol-of-vol (VOLF_volofvol): rolling std of the short realized-vol series.
  - Vol term structure (VOLF_term): short/long realized-vol ratio (5d/63d).
  - Parkinson (VOLF_park) + Garman-Klass (VOLF_gk) range-based estimators (use H/L/O/C).
  - Vol regime: z-score vs trailing (VOLF_vz) + 252d percentile rank (VOLF_vrank).

GARCH params are estimated on each window's TRAIN returns (a model component, like
the GBM itself which is refit per window) — W3 is therefore genuinely OOS (nothing
from the W6 window leaks into it).

Protocol mirrors exp215 / exp216 / exp72 so numbers are comparable:
  - forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - W6 holdout 2022-04-01..2025-04-01, 12yr train lookback
  - per-ticker GBM, N-weighted BUY@0.55 hit-rate + AUC
  - in-experiment baseline GBM (no vol features) on identical samples so the
    +vol comparison is apples-to-apples, not just vs the documented 58.9%.

OOS: re-validate on W3 (2019-04-01..2022-04-01).

DECISION: SHIP if +vol beats baseline on W6 (Δ≥+0.01) AND holds on W3 (Δ≥-0.005);
else NO-SHIP.

Run: .venv/Scripts/python.exe exp222_garch_vol.py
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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

try:
    from arch import arch_model
    HAVE_ARCH = True
except Exception:  # pragma: no cover - fallback path
    HAVE_ARCH = False

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ──────────────────────────────────────────────────────────────────
TICKERS = ["AAPL", "MSFT", "JPM", "KO", "JNJ", "AMZN", "GOOGL", "NVDA", "XOM", "WMT"]

HORIZON = 20
WARMUP_MONTHS = 14
LOOKBACK_YEARS = 12
RANDOM_STATE = 42
FCAST_H = 20

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


# ── GARCH(1,1): estimate params on train, filter causally on any window ──────

def fit_garch_params(returns_pct: np.ndarray) -> dict:
    """Estimate GARCH(1,1) mean/omega/alpha/beta on TRAIN returns (in pct units).

    Falls back to EWMA-like params (alpha=0.05, beta=0.94, omega from sample var)
    if the optimizer fails or `arch` is unavailable, so the feature always exists.
    """
    r = returns_pct[np.isfinite(returns_pct)]
    var = float(np.var(r)) if len(r) > 1 else 1.0
    fallback = dict(mu=float(np.mean(r)) if len(r) else 0.0,
                    omega=max(var * 0.05, 1e-6), alpha=0.05, beta=0.94, ok=False)
    if not HAVE_ARCH or len(r) < 100:
        return fallback
    try:
        am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1,
                        dist="normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        p = res.params
        out = dict(
            mu=float(p.get("mu", 0.0)),
            omega=float(p["omega"]),
            alpha=float(p["alpha[1]"]),
            beta=float(p["beta[1]"]),
            ok=True,
        )
        # sanity: degenerate / non-stationary fits fall back
        if not all(np.isfinite(v) for v in (out["omega"], out["alpha"], out["beta"])):
            return fallback
        if out["omega"] <= 0 or out["alpha"] < 0 or out["beta"] < 0:
            return fallback
        return out
    except Exception:
        return fallback


def garch_series(returns_pct: np.ndarray, params: dict, hh: int = FCAST_H):
    """Causal conditional vol + hh-step-ahead mean-reverting vol forecast.

    h_t = omega + alpha*resid_{t-1}^2 + beta*h_{t-1}, so cond_vol[t] uses only
    information through t-1 (known at the open of day t). The forecast at t,
    E[h_{t+k}] = uncond + persist^k*(h_t - uncond), likewise uses only h_t.
    Both returned in the same (pct) units as the input returns.
    """
    mu = params["mu"]; omega = params["omega"]
    alpha = params["alpha"]; beta = params["beta"]
    persist = alpha + beta
    n = len(returns_pct)
    var = float(np.nanvar(returns_pct)) if n > 1 else 1.0
    uncond = omega / (1.0 - persist) if 0.0 < persist < 1.0 else var
    if not np.isfinite(uncond) or uncond <= 0:
        uncond = max(var, 1e-6)

    resid = returns_pct - mu
    h = np.empty(n)
    h[0] = uncond
    for t in range(1, n):
        h[t] = omega + alpha * resid[t - 1] ** 2 + beta * h[t - 1]
        if not np.isfinite(h[t]) or h[t] <= 0:
            h[t] = uncond
    cond_vol = np.sqrt(h)

    if 0.0 < persist < 1.0:
        ks = np.arange(1, hh + 1)
        coef = float(np.mean(persist ** ks))
        fcast_var = uncond + coef * (h - uncond)
    else:
        fcast_var = h.copy()
    fcast_var = np.clip(fcast_var, 1e-9, None)
    return cond_vol, np.sqrt(fcast_var)


def compute_vol_features(raw: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Volatility-process feature block, indexed like `raw`. All causal."""
    idx = raw.index
    close = raw["Close"].astype(float)
    high = raw["High"].astype(float)
    low = raw["Low"].astype(float)
    open_ = raw["Open"].astype(float)
    ret_pct = close.pct_change() * 100.0

    out = pd.DataFrame(index=idx)
    for w in (5, 10, 21, 63):
        out[f"VOLF_rv{w}"] = ret_pct.rolling(w).std()
    out["VOLF_volofvol"] = out["VOLF_rv5"].rolling(21).std()
    out["VOLF_term"] = out["VOLF_rv5"] / (out["VOLF_rv63"] + 1e-9)
    out["VOLF_vz"] = (
        (out["VOLF_rv21"] - out["VOLF_rv21"].rolling(63).mean())
        / (out["VOLF_rv21"].rolling(63).std() + 1e-9)
    )
    out["VOLF_vrank"] = out["VOLF_rv21"].rolling(252).apply(
        lambda x: float((x[-1] >= x).mean()), raw=True
    )

    # range-based estimators
    ln_hl = np.log(high / low)
    out["VOLF_park"] = np.sqrt(
        (1.0 / (4.0 * np.log(2.0))) * (ln_hl ** 2).rolling(20).mean()
    ) * 100.0
    ln_co = np.log(close / open_)
    gk = 0.5 * ln_hl ** 2 - (2.0 * np.log(2.0) - 1.0) * ln_co ** 2
    out["VOLF_gk"] = np.sqrt(gk.rolling(20).mean().clip(lower=0)) * 100.0

    # GARCH conditional vol + forecast (params estimated on train)
    rp = np.nan_to_num(ret_pct.to_numpy(np.float64), nan=0.0)
    cv, fc = garch_series(rp, params)
    out["VOLF_garch_cv"] = cv
    out["VOLF_garch_fcast20"] = fc
    out["VOLF_garch_premium"] = out["VOLF_garch_cv"] / (out["VOLF_rv21"] + 1e-9)
    return out


# ── Data helpers (mirror exp215/216) ────────────────────────────────────────

def _fetch_raw(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        return fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
    except Exception as e:
        print(f"  [{ticker}] fetch failed: {e}", flush=True)
        return None


def build_matrix(raw: pd.DataFrame, window_start: str,
                 params: dict | None = None) -> pd.DataFrame | None:
    """Baseline features + (optional) vol-feature block, trimmed to window."""
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  build failed: {e}", flush=True)
        return None

    if params is not None:
        # vol features computed on the FULL fetched raw (warmup+window) — causal,
        # so the warmup is consumed by the rolling/recursion warmup, not leaked.
        vol_df = compute_vol_features(raw, params)
        feat = feat.join(vol_df, how="left")

    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]  # last HORIZON rows: forward return not observable
    feat = feat.dropna()
    if len(feat) < 80:
        return None
    return feat


def feature_cols(df: pd.DataFrame, include_vol: bool) -> list[str]:
    cols = [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")]
    if not include_vol:
        cols = [c for c in cols if not c.startswith("VOLF_")]
    return cols


def metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auc = float("nan")
    m55 = probs >= 0.55
    n55 = int(m55.sum())
    hit55 = float(y_true[m55].mean()) if n55 > 0 else float("nan")
    return {
        "auc": round(auc, 4) if not np.isnan(auc) else None,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "base_rate": round(float(y_true.mean()), 4),
        "n_total": int(len(y_true)),
    }


def fit_gbm(Xtr, ytr, Xte, cols):
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    sc = RobustScaler().fit(np.clip(Xtr, lo, hi))
    gbm = GradientBoostingClassifier(**GBM_PARAMS)
    gbm.fit(sc.transform(np.clip(Xtr, lo, hi)), ytr)
    p = gbm.predict_proba(sc.transform(np.clip(Xte, lo, hi)))[:, 1]
    return p, gbm


def agg_hit55(per_ticker: dict, key: str) -> tuple[float | None, int]:
    tc, tn = 0.0, 0
    for d in per_ticker.values():
        m = d.get(key)
        if not m:
            continue
        h, n = m.get("buy_hit_55"), m.get("buy_n_55", 0)
        if h is not None and n > 0:
            tc += h * n
            tn += n
    return (tc / tn if tn else None), tn


# ── Window runner ───────────────────────────────────────────────────────────

def run_window(win_start: str, win_end: str, label: str) -> dict:
    train_start = (pd.Timestamp(win_start) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    print(f"\n{'='*64}\n[{label}] holdout {win_start}..{win_end}  train from {train_start}\n{'='*64}", flush=True)

    per_ticker: dict[str, dict] = {}
    vol_importance_rows = []

    for tk in TICKERS:
        raw_tr = _fetch_raw(tk, train_start, win_start)
        raw_te = _fetch_raw(tk, win_start, win_end)
        if raw_tr is None or raw_te is None:
            print(f"  [{tk}] skipped (missing raw)", flush=True)
            continue

        # ── GARCH params from TRAIN returns only ──
        ret_tr_pct = raw_tr["Close"].pct_change().to_numpy(np.float64) * 100.0
        params = fit_garch_params(ret_tr_pct)

        df_tr = build_matrix(raw_tr, train_start, params=params)
        df_te = build_matrix(raw_te, win_start, params=params)
        if df_tr is None or df_te is None:
            print(f"  [{tk}] skipped (missing matrix)", flush=True)
            continue

        cols_base = [c for c in feature_cols(df_tr, include_vol=False) if c in df_te.columns]
        cols_vol = [c for c in feature_cols(df_tr, include_vol=True) if c in df_te.columns]
        y_tr = df_tr["Target"].to_numpy(np.float64)
        y_te = df_te["Target"].to_numpy(np.float64)
        if len(y_te) < 20:
            continue

        # ── baseline GBM (no vol features) ──
        Xtr_b = df_tr[cols_base].to_numpy(np.float64)
        Xte_b = df_te[cols_base].to_numpy(np.float64)
        p_b, _ = fit_gbm(Xtr_b, y_tr, Xte_b, cols_base)
        m_base = metrics(y_te, p_b)

        # ── +vol GBM ──
        Xtr_v = df_tr[cols_vol].to_numpy(np.float64)
        Xte_v = df_te[cols_vol].to_numpy(np.float64)
        p_v, gbm_v = fit_gbm(Xtr_v, y_tr, Xte_v, cols_vol)
        m_vol = metrics(y_te, p_v)

        # vol feature importance (share of total + best rank)
        imp = gbm_v.feature_importances_
        order = np.argsort(imp)[::-1]
        rank_of = {cols_vol[idx]: int(r) for r, idx in enumerate(order)}
        vol_imp = {c: float(imp[cols_vol.index(c)]) for c in cols_vol if c.startswith("VOLF_")}
        vol_imp_share = round(sum(vol_imp.values()), 4)
        vol_best_rank = min((rank_of[c] for c in vol_imp), default=None)
        top_vol = max(vol_imp.items(), key=lambda kv: kv[1])[0] if vol_imp else None
        vol_importance_rows.append((tk, vol_imp_share, vol_best_rank, len(cols_vol)))

        per_ticker[tk] = {
            "baseline": m_base, "vol": m_vol,
            "garch_ok": bool(params.get("ok")),
            "garch_persist": round(params["alpha"] + params["beta"], 4),
            "vol_importance_share": vol_imp_share,
            "vol_best_rank": vol_best_rank,
            "vol_top_feature": top_vol,
            "n_features_vol": len(cols_vol),
        }
        print(f"  [{tk}] base BUY@.55={m_base['buy_hit_55']}(n={m_base['buy_n_55']}) AUC={m_base['auc']}"
              f" | +VOL={m_vol['buy_hit_55']}(n={m_vol['buy_n_55']}) AUC={m_vol['auc']}"
              f" | garch_ok={params.get('ok')} VOLimp={vol_imp_share} rank={vol_best_rank} top={top_vol}", flush=True)

    base_agg, base_n = agg_hit55(per_ticker, "baseline")
    vol_agg, vol_n = agg_hit55(per_ticker, "vol")
    mean_vol_imp = round(float(np.mean([r[1] for r in vol_importance_rows])), 4) if vol_importance_rows else None
    print(f"[{label}] BASELINE agg BUY@.55={round(base_agg,4) if base_agg else None} (n={base_n}) | "
          f"+VOL agg={round(vol_agg,4) if vol_agg else None} (n={vol_n}) | mean VOL imp share={mean_vol_imp}",
          flush=True)

    return {
        "label": label,
        "window": [win_start, win_end],
        "train_start": train_start,
        "per_ticker": per_ticker,
        "baseline_agg": round(base_agg, 4) if base_agg else None,
        "baseline_n": base_n,
        "vol_agg": round(vol_agg, 4) if vol_agg else None,
        "vol_n": vol_n,
        "mean_vol_importance_share": mean_vol_imp,
    }


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    results = {"experiment": "exp222_garch_vol", "horizon": HORIZON,
               "have_arch": HAVE_ARCH, "fcast_h": FCAST_H,
               "gbm_documented_baseline_w6_buy55": 0.589, "tickers": TICKERS}

    w6 = run_window(W6_START, W6_END, "W6")
    results["W6"] = w6

    w3 = run_window(W3_START, W3_END, "W3")
    results["W3"] = w3

    base_w6 = w6["baseline_agg"] or 0
    vol_w6 = w6["vol_agg"] or 0
    base_w3 = w3["baseline_agg"] or 0
    vol_w3 = w3["vol_agg"] or 0

    delta_w6 = round(vol_w6 - base_w6, 4)
    delta_w3 = round(vol_w3 - base_w3, 4)

    beats_w6 = vol_w6 > base_w6 and delta_w6 >= 0.01
    holds_w3 = delta_w3 >= -0.005
    decision = "SHIP" if (beats_w6 and holds_w3) else "NO-SHIP"

    results["decision"] = {
        "verdict": decision,
        "baseline_w6": base_w6, "vol_w6": vol_w6, "delta_w6": delta_w6,
        "baseline_w3": base_w3, "vol_w3": vol_w3, "delta_w3": delta_w3,
        "beats_w6": beats_w6, "holds_w3": holds_w3,
        "doc_baseline_w6": 0.589,
    }
    print(f"\n{'='*64}\n[VERDICT] {decision}\n"
          f"  W6: base={base_w6:.4f} +VOL={vol_w6:.4f} (Δ{delta_w6:+.4f})\n"
          f"  W3: base={base_w3:.4f} +VOL={vol_w3:.4f} (Δ{delta_w3:+.4f})\n{'='*64}", flush=True)

    (OUT / "exp222_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT/'exp222_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
