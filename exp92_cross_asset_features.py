"""
exp92 — Cross-asset features: do macro/rates/USD features lift per-ticker ML?

Hypothesis: per-ticker GBMs are saturated on own-OHLCV-derived features.
Cross-asset features (10Y yield, 2Y yield, curve, HY spread, DXY, VIX, gold/SPY,
real yield) carry orthogonal economic information. Adding them may break the
58.9% W6 BUY@0.55 ceiling.

Method: for 5 tickers, build base feature matrix (51 features). Build a
"cross-asset block" indexed by date from FRED + yfinance, forward-fill, join.
Compare PurgedTimeSeriesSplit CV ROC-AUC and BUY@0.55 precision for base vs
base+cross. Also test 2 interactions (HY × ticker beta, YC inversion × is_tech).
SHAP-ish: GBM feature_importances_ for the cross-asset block.

Window: W6 = 2022-04-01 .. 2025-04-01, 20yr fetch for cache reuse.
"""
from __future__ import annotations

import json
import logging
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data_pipeline import build_feature_matrix, get_feature_columns
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)

W6_START, W6_END = "2022-04-01", "2025-04-01"
FETCH_START = "2004-01-01"  # 20y warmup

TICKERS = ["NVDA", "MSFT", "AMZN", "GOOGL", "NIO"]
TECH_TICKERS = {"NVDA", "MSFT", "AMZN", "GOOGL"}

FRED_SERIES = {
    "DGS10": "10Y yield",
    "DGS2": "2Y yield",
    "BAMLH0A0HYM2": "HY spread",
    "DFII10": "Real yield 10Y",
    "WALCL": "Fed liquidity (assets)",
}


def _fetch_fred_full(series_id: str) -> pd.Series:
    """FRED CSV with on-disk cache, full history."""
    path = CACHE_DIR / f"exp92_fred_{series_id}.parquet"
    if path.exists():
        try:
            df = pd.read_parquet(path)
            s = df.iloc[:, 0]
            s.index = pd.to_datetime(s.index)
            return s
        except Exception:
            pass
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    raw = pd.read_csv(StringIO(resp.text))
    date_col = next(c for c in raw.columns if "date" in c.lower())
    raw[date_col] = pd.to_datetime(raw[date_col])
    raw = raw.set_index(date_col).replace(".", np.nan)
    raw = raw.apply(pd.to_numeric, errors="coerce").dropna()
    s = raw.iloc[:, 0].sort_index()
    try:
        s.to_frame().to_parquet(path)
    except Exception:
        pass
    return s


def _fetch_yf(ticker: str, start: str, end: str) -> pd.Series:
    path = CACHE_DIR / f"exp92_yf_{ticker.replace('^','_')}.parquet"
    if path.exists():
        try:
            df = pd.read_parquet(path)
            s = df.iloc[:, 0]
            s.index = pd.to_datetime(s.index)
            return s
        except Exception:
            pass
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.index = pd.to_datetime(s.index)
    try:
        s.to_frame(name="Close").to_parquet(path)
    except Exception:
        pass
    return s


def build_cross_asset_block(start: str, end: str) -> pd.DataFrame:
    """Daily-indexed cross-asset features, forward-filled to trading-day grid."""
    print("  fetching cross-asset series...")
    series = {}
    for sid in FRED_SERIES:
        try:
            series[sid] = _fetch_fred_full(sid)
            print(f"    FRED {sid}: {len(series[sid])} obs")
        except Exception as e:
            print(f"    FRED {sid} FAILED: {e}")
            series[sid] = pd.Series(dtype=float)

    for yf_sym, key in [("^VIX", "VIX"), ("DX-Y.NYB", "DXY"),
                        ("GLD", "GLD"), ("SPY", "SPY")]:
        try:
            series[key] = _fetch_yf(yf_sym, "2003-01-01", end)
            print(f"    yf {yf_sym}: {len(series[key])} obs")
        except Exception as e:
            print(f"    yf {yf_sym} FAILED: {e}")
            series[key] = pd.Series(dtype=float)

    # Build trading-day index from SPY
    idx = series["SPY"].index
    idx = idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]
    out = pd.DataFrame(index=idx)

    def _align(s: pd.Series) -> pd.Series:
        return s.reindex(idx, method="ffill")

    dgs10 = _align(series["DGS10"])
    dgs2 = _align(series["DGS2"])
    hy = _align(series["BAMLH0A0HYM2"])
    real = _align(series["DFII10"])
    walcl = _align(series["WALCL"])
    vix = _align(series["VIX"])
    dxy = _align(series["DXY"])
    gld = _align(series["GLD"])
    spy = _align(series["SPY"])

    # 10Y yield
    out["xa_dgs10"] = dgs10
    out["xa_dgs10_d5"] = dgs10.diff(5)
    out["xa_dgs10_d20"] = dgs10.diff(20)
    out["xa_dgs10_z252"] = (dgs10 - dgs10.rolling(252).mean()) / (dgs10.rolling(252).std() + 1e-6)

    # 2Y yield
    out["xa_dgs2"] = dgs2
    out["xa_dgs2_d5"] = dgs2.diff(5)

    # Curve
    curve = dgs10 - dgs2
    out["xa_curve"] = curve
    out["xa_curve_d5"] = curve.diff(5)
    out["xa_curve_inverted"] = (curve < 0).astype(int)

    # HY spread
    out["xa_hy"] = hy
    out["xa_hy_d5"] = hy.diff(5)

    # DXY
    out["xa_dxy_r20"] = dxy.pct_change(20)

    # VIX
    out["xa_vix"] = vix
    out["xa_vix_z20"] = (vix - vix.rolling(20).mean()) / (vix.rolling(20).std() + 1e-6)

    # Gold/SPY 20d slope
    gld_spy = gld / spy
    out["xa_gld_spy_slope20"] = gld_spy.pct_change(20)

    # Real yield
    out["xa_real_d10"] = real
    out["xa_real_d10_d5"] = real.diff(5)

    # Fed liquidity (weekly): forward-fill, take z-score
    out["xa_walcl_z52w"] = (walcl - walcl.rolling(252).mean()) / (walcl.rolling(252).std() + 1e-6)

    return out


def _cv_eval(X: np.ndarray, y: np.ndarray, feat_names: list[str]
             ) -> tuple[float, float, dict]:
    """Return (mean AUC, mean BUY@0.55 precision, importances dict)."""
    splitter = PurgedTimeSeriesSplit(n_splits=4, embargo=20)
    aucs, precs = [], []
    importances = np.zeros(X.shape[1])
    n_folds = 0
    for tr, te in splitter.split(X):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=42)
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], prob))
        buys = prob >= 0.55
        precs.append(float(y[te][buys].mean()) if buys.sum() else np.nan)
        importances += clf.feature_importances_
        n_folds += 1
    if n_folds:
        importances /= n_folds
    imp_dict = dict(zip(feat_names, importances.tolist()))
    return (
        float(np.mean(aucs)) if aucs else float("nan"),
        float(np.nanmean(precs)) if precs else float("nan"),
        imp_dict,
    )


def _ticker_beta(ticker_close: pd.Series, spy_close: pd.Series, window: int = 60) -> pd.Series:
    r_t = ticker_close.pct_change()
    r_s = spy_close.pct_change()
    cov = r_t.rolling(window).cov(r_s)
    var = r_s.rolling(window).var()
    return cov / (var + 1e-10)


def main() -> None:
    print(f"exp92: cross-asset features on {len(TICKERS)} tickers, window {W6_START}..{W6_END}")
    cross = build_cross_asset_block(FETCH_START, W6_END)
    print(f"  cross-asset block: {cross.shape} ({list(cross.columns)})")

    spy_close = _fetch_yf("SPY", "2003-01-01", W6_END)

    rows = []
    per_ticker_imp = {}
    for tk in TICKERS:
        print(f"\n[{tk}]")
        try:
            base = build_feature_matrix(tk, FETCH_START, W6_END)
        except Exception as e:
            print(f"  fetch FAILED: {e}")
            continue
        base = base[base.index >= W6_START]
        if len(base) < 200:
            print(f"  too few rows {len(base)} — skip")
            continue
        feat_cols = [c for c in get_feature_columns(base) if not c.startswith("cluster")]
        X_base = np.nan_to_num(base[feat_cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = base["Target"].to_numpy(int)

        # Joined
        beta = _ticker_beta(base["Close"], spy_close.reindex(base.index, method="ffill"))
        merged = base.join(cross, how="left")
        # interactions
        is_tech = 1 if tk in TECH_TICKERS else 0
        merged["xa_int_hy_beta"] = merged["xa_hy"] * beta
        merged["xa_int_curveinv_tech"] = merged["xa_curve_inverted"] * is_tech
        xa_cols = [c for c in merged.columns if c.startswith("xa_")]
        full_cols = feat_cols + xa_cols
        merged = merged.dropna(subset=full_cols)
        X_full = np.nan_to_num(merged[full_cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_full = merged["Target"].to_numpy(int)

        b_auc, b_prec, _ = _cv_eval(X_base, y, feat_cols)
        e_auc, e_prec, imp = _cv_eval(X_full, y_full, full_cols)

        # Top cross-asset features by importance
        xa_imp = {k: v for k, v in imp.items() if k.startswith("xa_")}
        top_xa = sorted(xa_imp.items(), key=lambda kv: kv[1], reverse=True)[:5]
        per_ticker_imp[tk] = top_xa

        rows.append({
            "ticker": tk, "n_base": int(len(base)), "n_full": int(len(merged)),
            "base_auc": b_auc, "full_auc": e_auc, "auc_delta": e_auc - b_auc,
            "base_prec": b_prec, "full_prec": e_prec,
            "prec_delta_pp": (e_prec - b_prec) * 100,
            "top_xa": top_xa,
        })
        print(f"  AUC {b_auc:.4f} -> {e_auc:.4f}  (delta {e_auc - b_auc:+.4f})")
        print(f"  BUY@0.55 {b_prec:.3f} -> {e_prec:.3f}  (delta {(e_prec-b_prec)*100:+.2f}pp)")
        print(f"  top xa imp: " + ", ".join(f"{k}={v:.3f}" for k, v in top_xa[:3]))

    if not rows:
        print("no rows — aborting")
        sys.exit(1)

    d_auc = np.mean([r["auc_delta"] for r in rows])
    d_prec = np.nanmean([r["prec_delta_pp"] for r in rows])
    base_auc = np.mean([r["base_auc"] for r in rows])
    full_auc = np.mean([r["full_auc"] for r in rows])
    base_prec = np.nanmean([r["base_prec"] for r in rows])
    full_prec = np.nanmean([r["full_prec"] for r in rows])

    # Verdict
    if d_prec > 2.0:
        verdict = "SHIP"
    elif d_prec > 0.5:
        verdict = "PARTIAL"
    else:
        verdict = "NO-SHIP"

    print(f"\nAGGREGATE ({len(rows)} tickers):")
    print(f"  AUC      {base_auc:.4f} -> {full_auc:.4f}  ({d_auc:+.4f})")
    print(f"  BUY@.55  {base_prec:.3f} -> {full_prec:.3f}  ({d_prec:+.2f}pp)")
    print(f"  VERDICT: {verdict}")

    result = {
        "experiment": "exp92_cross_asset_features",
        "window": "W6 (2022-04-01..2025-04-01)",
        "tickers": rows,
        "aggregate": {
            "n_tickers": len(rows),
            "base_auc": base_auc,
            "full_auc": full_auc,
            "auc_delta": d_auc,
            "base_buy_prec": base_prec,
            "full_buy_prec": full_prec,
            "buy_prec_delta_pp": d_prec,
        },
        "verdict": verdict,
    }
    (OUT / "exp92_results.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {OUT / 'exp92_results.json'}")


if __name__ == "__main__":
    main()
