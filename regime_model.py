"""
Exp45 -- Regime-conditional ML: separate GBT models per bull/bear/recovery regime.

Hypothesis: a model trained only on bull-market data performs better in bull markets,
and vice versa. Labels training rows as BULL / NEUTRAL / BEAR using a crash-risk proxy
built from SPY (200MA, 60d drawdown) + VIX level, then trains a separate
GradientBoostingClassifier per regime per ticker at horizon=20.

At inference time the row's contemporaneous regime routes to the matching model;
if a regime has too few training rows (<MIN_ROWS) the all-data fallback is used.

Run: .venv/Scripts/python.exe regime_model.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
TICKERS = ["INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
           "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT"]

WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}
WARMUP_MONTHS = 14
HORIZON = 20
TEST_FRACTION = 0.20

# Regime thresholds (matching CLAUDE.md crash_risk bands)
BULL_THRESHOLD = 40    # crash_proxy < 40  -> BULL
BEAR_THRESHOLD = 60    # crash_proxy > 60  -> BEAR

MIN_ROWS = 100         # minimum train rows to fit a regime-specific model

GBT_PARAMS = dict(
    n_estimators=100, max_depth=4, learning_rate=0.10,
    subsample=0.8, min_samples_leaf=10, random_state=42,
)

# Fetch proxy data once for all windows: 2014-01-01 covers W1-W6 warmup
GLOBAL_START = "2014-01-01"
GLOBAL_END = "2025-06-01"


# ------------------------------------------------------------------
# Crash-risk proxy
# ------------------------------------------------------------------

def build_crash_proxy(spy_close: pd.Series, vix_close: pd.Series) -> pd.Series:
    """Build a crash-risk proxy [0..100] from SPY and VIX.

    Components (sums to 100 max):
      - VIX component   (0-50 pts): scales linearly from 15->40
      - SPY 200MA       (0-30 pts): pct below 200d SMA, saturates at -10%
      - SPY 60d drawdown (0-20 pts): pct below 60d peak, saturates at -10%
    """
    # VIX: 0 at vix=15, 50 at vix=40+
    vix_score = ((vix_close - 15.0) / 25.0).clip(0, 1) * 50.0

    # SPY vs 200MA: 0 when above, 30 at -10% below
    spy_200ma = spy_close.rolling(200, min_periods=60).mean()
    pct_below_ma = ((spy_200ma - spy_close) / spy_200ma.replace(0, np.nan)).fillna(0).clip(0, 1)
    ma_score = (pct_below_ma * 300.0).clip(0, 30.0)

    # SPY 60d drawdown: 0 at peak, 20 at -10% below peak
    spy_peak = spy_close.rolling(60, min_periods=20).max()
    drawdown = ((spy_close - spy_peak) / spy_peak.replace(0, np.nan)).fillna(0).clip(-1, 0)
    dd_score = (-drawdown * 200.0).clip(0, 20.0)

    proxy = (vix_score + ma_score + dd_score).clip(0, 100)
    proxy.name = "crash_proxy"
    return proxy


def label_regime(crash_score: float) -> str:
    if crash_score < BULL_THRESHOLD:
        return "BULL"
    elif crash_score <= BEAR_THRESHOLD:
        return "NEUTRAL"
    else:
        return "BEAR"


# ------------------------------------------------------------------
# Per-ticker regime-conditional model
# ------------------------------------------------------------------

class RegimeConditionalModel:
    """Trains one GBT per regime per ticker; routes at inference by regime."""

    def __init__(self, ticker: str):
        self.ticker = ticker
        self.models: dict[str, GradientBoostingClassifier | None] = {}
        self.scalers: dict[str, RobustScaler] = {}
        self.fallback_model: GradientBoostingClassifier | None = None
        self.fallback_scaler: RobustScaler | None = None
        self._lo: np.ndarray | None = None
        self._hi: np.ndarray | None = None
        self.regime_train_counts: dict[str, int] = {}

    def fit(self, X: np.ndarray, y: np.ndarray, regimes: np.ndarray) -> None:
        """Fit regime-specific + fallback models.

        Args:
            X: feature matrix (n_samples, n_features)
            y: binary target
            regimes: string array of "BULL"/"NEUTRAL"/"BEAR" per row
        """
        # Global winsorization bounds from training data
        self._lo = np.percentile(X, 1, axis=0)
        self._hi = np.percentile(X, 99, axis=0)
        X_clip = np.clip(X, self._lo, self._hi)

        # Fallback: all-data GBT
        fs = RobustScaler()
        X_fall = fs.fit_transform(X_clip)
        self.fallback_scaler = fs
        self.fallback_model = GradientBoostingClassifier(**GBT_PARAMS).fit(X_fall, y)

        # Per-regime models
        for regime in ("BULL", "NEUTRAL", "BEAR"):
            mask = regimes == regime
            n = int(mask.sum())
            self.regime_train_counts[regime] = n
            if n >= MIN_ROWS:
                rs = RobustScaler()
                Xr = rs.fit_transform(X_clip[mask])
                model = GradientBoostingClassifier(**GBT_PARAMS).fit(Xr, y[mask])
                self.models[regime] = model
                self.scalers[regime] = rs
            else:
                self.models[regime] = None

    def predict_proba_regime(self, X: np.ndarray, regimes: np.ndarray) -> np.ndarray:
        """Regime-routed probability predictions."""
        X_clip = np.clip(X, self._lo, self._hi)
        probs = np.empty(len(X))
        probs[:] = np.nan

        for regime in ("BULL", "NEUTRAL", "BEAR"):
            mask = regimes == regime
            if not mask.any():
                continue
            model = self.models.get(regime)
            if model is not None:
                Xr = self.scalers[regime].transform(X_clip[mask])
                probs[mask] = model.predict_proba(Xr)[:, 1]
            else:
                # fallback
                Xf = self.fallback_scaler.transform(X_clip[mask])
                probs[mask] = self.fallback_model.predict_proba(Xf)[:, 1]

        # Safety: any remaining NaN -> fallback
        nan_mask = np.isnan(probs)
        if nan_mask.any():
            Xf = self.fallback_scaler.transform(X_clip[nan_mask])
            probs[nan_mask] = self.fallback_model.predict_proba(Xf)[:, 1]

        return probs

    def predict_proba_baseline(self, X: np.ndarray) -> np.ndarray:
        """Non-regime-conditional prediction using the all-data fallback model."""
        X_clip = np.clip(X, self._lo, self._hi)
        Xs = self.fallback_scaler.transform(X_clip)
        return self.fallback_model.predict_proba(Xs)[:, 1]


# ------------------------------------------------------------------
# Data loading helpers
# ------------------------------------------------------------------

def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def load_proxy_series() -> tuple[pd.Series, pd.Series]:
    """Fetch SPY and VIX daily close, tz-stripped to date index."""
    spy_raw = yf.download("SPY", start=GLOBAL_START, end=GLOBAL_END,
                          progress=False, auto_adjust=True)
    vix_raw = yf.download("^VIX", start=GLOBAL_START, end=GLOBAL_END,
                          progress=False, auto_adjust=True)
    for df in (spy_raw, vix_raw):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    spy_close = spy_raw["Close"]
    vix_close = vix_raw["Close"]

    # Strip timezone (VIX = Chicago, SPY = New_York — must be tz-naive before reindex)
    if spy_close.index.tz is not None:
        spy_close.index = spy_close.index.tz_localize(None)
    if vix_close.index.tz is not None:
        vix_close.index = vix_close.index.tz_localize(None)

    # Align VIX to SPY calendar
    vix_close = vix_close.reindex(spy_close.index, method="ffill")

    return spy_close, vix_close


# ------------------------------------------------------------------
# BUY hit-rate helper
# ------------------------------------------------------------------

def buy_hit(preds: np.ndarray, labels: np.ndarray, thresh: float) -> tuple[float, int]:
    mask = preds >= thresh
    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    return float(labels[mask].mean()), n


# ------------------------------------------------------------------
# Per-ticker evaluation
# ------------------------------------------------------------------

def evaluate_ticker(
    ticker: str,
    window_start: str,
    window_end: str,
    crash_proxy: pd.Series,
) -> dict | None:
    """Fetch + split + train + evaluate one ticker. Returns metrics dict or None."""
    fetch_start = _warmup_start(window_start)
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"    [{ticker}] skipped: {e}", flush=True)
        return None

    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()

    # Drop last HORIZON rows — forward return not yet observable
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 80:
        return None

    # Align crash proxy to feature index (tz-naive)
    feat_idx = feat.index
    if feat_idx.tz is not None:
        feat_idx_naive = feat_idx.tz_localize(None)
    else:
        feat_idx_naive = feat_idx

    proxy_aligned = crash_proxy.reindex(feat_idx_naive, method="ffill").fillna(50.0)
    regime_labels = proxy_aligned.map(label_regime).values

    feat_cols = [c for c in get_feature_columns(feat)
                 if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
                 and not c.startswith("cluster")]

    X = feat[feat_cols].to_numpy(dtype=np.float64)
    y = feat["Target"].to_numpy(dtype=np.float64)

    split = int(len(X) * (1.0 - TEST_FRACTION))
    Xtr, Xte = X[:split], X[split:]
    ytr, yte = y[:split], y[split:]
    rtr, rte = regime_labels[:split], regime_labels[split:]

    if len(Xtr) < 80 or len(Xte) < 20:
        return None

    model = RegimeConditionalModel(ticker)
    model.fit(Xtr, ytr, rtr)

    preds_regime = model.predict_proba_regime(Xte, rte)
    preds_base = model.predict_proba_baseline(Xte)

    holdout_auc_regime = float(roc_auc_score(yte, preds_regime)) if len(np.unique(yte)) > 1 else float("nan")
    holdout_auc_base = float(roc_auc_score(yte, preds_base)) if len(np.unique(yte)) > 1 else float("nan")

    regime_test_dist = {r: int((rte == r).sum()) for r in ("BULL", "NEUTRAL", "BEAR")}

    return {
        "ticker": ticker,
        "n_train": len(Xtr),
        "n_test": len(Xte),
        "base_rate": float(yte.mean()),
        "regime_train_counts": model.regime_train_counts,
        "regime_test_dist": regime_test_dist,
        "holdout_auc_regime": round(holdout_auc_regime, 4),
        "holdout_auc_base": round(holdout_auc_base, 4),
        "preds_regime": preds_regime,
        "preds_base": preds_base,
        "yte": yte,
        "rte": rte,
    }


# ------------------------------------------------------------------
# Window-level evaluation
# ------------------------------------------------------------------

def evaluate_window(window: str, crash_proxy: pd.Series) -> dict:
    ws, we = WINDOWS[window]
    print(f"\n  === {window} ({ws} to {we}) ===", flush=True)

    ticker_results = []
    for tk in TICKERS:
        r = evaluate_ticker(tk, ws, we, crash_proxy)
        if r is not None:
            ticker_results.append(r)
            print(f"    [{tk}] n_test={r['n_test']} AUC_regime={r['holdout_auc_regime']:.4f} "
                  f"AUC_base={r['holdout_auc_base']:.4f} "
                  f"regime_dist={r['regime_test_dist']}", flush=True)

    if not ticker_results:
        return {"window": window, "error": "no usable tickers"}

    # Pool predictions across all tickers
    all_preds_regime = np.concatenate([r["preds_regime"] for r in ticker_results])
    all_preds_base = np.concatenate([r["preds_base"] for r in ticker_results])
    all_yte = np.concatenate([r["yte"] for r in ticker_results])
    all_rte = np.concatenate([r["rte"] for r in ticker_results])

    # Aggregate metrics
    hit50_r, n50_r = buy_hit(all_preds_regime, all_yte, 0.50)
    hit55_r, n55_r = buy_hit(all_preds_regime, all_yte, 0.55)
    hit50_b, n50_b = buy_hit(all_preds_base, all_yte, 0.50)
    hit55_b, n55_b = buy_hit(all_preds_base, all_yte, 0.55)

    # Per-regime breakdown
    per_regime = {}
    for regime in ("BULL", "NEUTRAL", "BEAR"):
        rmask = all_rte == regime
        if rmask.sum() == 0:
            per_regime[regime] = None
            continue
        rh50, rn50 = buy_hit(all_preds_regime[rmask], all_yte[rmask], 0.50)
        rh55, rn55 = buy_hit(all_preds_regime[rmask], all_yte[rmask], 0.55)
        per_regime[regime] = {
            "n_test": int(rmask.sum()),
            "buy_hit_50": round(rh50, 4) if not np.isnan(rh50) else None,
            "buy_n_50": rn50,
            "buy_hit_55": round(rh55, 4) if not np.isnan(rh55) else None,
            "buy_n_55": rn55,
        }

    print(f"\n  {window} AGGREGATE:")
    print(f"    regime BUY@0.50={hit50_r:.4f} (n={n50_r}) | BUY@0.55={hit55_r:.4f} (n={n55_r})")
    print(f"    base   BUY@0.50={hit50_b:.4f} (n={n50_b}) | BUY@0.55={hit55_b:.4f} (n={n55_b})")

    return {
        "window": window,
        "n_tickers": len(ticker_results),
        "n_total_test_rows": int(len(all_yte)),
        "test_base_rate": round(float(all_yte.mean()), 4),
        "regime_dist_test": {r: int((all_rte == r).sum()) for r in ("BULL", "NEUTRAL", "BEAR")},
        "regime_model": {
            "buy_hit_50": round(hit50_r, 4) if not np.isnan(hit50_r) else None,
            "buy_n_50": n50_r,
            "buy_hit_55": round(hit55_r, 4) if not np.isnan(hit55_r) else None,
            "buy_n_55": n55_r,
        },
        "baseline_model": {
            "buy_hit_50": round(hit50_b, 4) if not np.isnan(hit50_b) else None,
            "buy_n_50": n50_b,
            "buy_hit_55": round(hit55_b, 4) if not np.isnan(hit55_b) else None,
            "buy_n_55": n55_b,
        },
        "per_regime": per_regime,
        "ticker_details": [
            {k: v for k, v in r.items() if k not in ("preds_regime", "preds_base", "yte", "rte")}
            for r in ticker_results
        ],
    }


# ------------------------------------------------------------------
# Verdict
# ------------------------------------------------------------------

def compute_verdict(results: list[dict]) -> tuple[str, dict]:
    w6 = next((r for r in results if r.get("window") == "W6"), {})
    regime_hit = w6.get("regime_model", {}).get("buy_hit_55")
    base_hit = w6.get("baseline_model", {}).get("buy_hit_55")
    exp41_baseline = 0.589

    if regime_hit is None:
        return "NO-SHIP", {"reason": "no W6 result"}

    delta_vs_base = (regime_hit - base_hit) if base_hit is not None else None
    delta_vs_exp41 = regime_hit - exp41_baseline

    if regime_hit > 0.60:
        v = "SHIP"
    elif regime_hit > 0.55:
        v = "PARK"
    else:
        v = "NO-SHIP"

    return v, {
        "w6_regime_buy55": regime_hit,
        "w6_baseline_buy55": base_hit,
        "delta_vs_baseline": round(delta_vs_base, 4) if delta_vs_base is not None else None,
        "delta_vs_exp41": round(delta_vs_exp41, 4),
        "exp41_reference": exp41_baseline,
    }


# ------------------------------------------------------------------
# Findings writer
# ------------------------------------------------------------------

def write_findings(results: list[dict], verdict: str, vinfo: dict) -> None:
    lines = [
        "# Exp45 -- Regime-conditional ML (BULL/BEAR/NEUTRAL)",
        "",
        f"**VERDICT: {verdict}**",
        "",
        "## Hypothesis",
        "",
        "A model trained only on bull-market data performs better in bull markets, "
        "and vice versa. Crash-risk proxy (SPY 200MA + SPY 60d drawdown + VIX) labels "
        "each row BULL (<40), NEUTRAL (40-60), or BEAR (>60). Separate GBTs trained "
        "per regime per ticker at horizon=20.",
        "",
        "## Results",
        "",
    ]

    for r in results:
        w = r.get("window", "?")
        if "error" in r:
            lines.append(f"### {w}: ERROR — {r['error']}")
            continue

        lines.append(f"### {w}")
        lines.append("")
        lines.append(f"Tickers: {r['n_tickers']} | Test rows: {r['n_total_test_rows']} | "
                     f"Base rate: {r['test_base_rate']:.3f}")
        lines.append(f"Regime dist (test): {r['regime_dist_test']}")
        lines.append("")

        rm = r["regime_model"]
        bm = r["baseline_model"]
        lines.append("| Model | BUY@0.50 (n) | BUY@0.55 (n) |")
        lines.append("|---|---|---|")
        lines.append(f"| Regime-conditional | {rm['buy_hit_50']:.3f} ({rm['buy_n_50']}) | "
                     f"{rm['buy_hit_55']:.3f} ({rm['buy_n_55']}) |")
        lines.append(f"| Baseline (no regime) | {bm['buy_hit_50']:.3f} ({bm['buy_n_50']}) | "
                     f"{bm['buy_hit_55']:.3f} ({bm['buy_n_55']}) |")
        lines.append("")

        lines.append("Per-regime breakdown (regime-conditional model):")
        lines.append("")
        lines.append("| Regime | n_test | BUY@0.50 (n) | BUY@0.55 (n) |")
        lines.append("|---|---|---|---|")
        for regime in ("BULL", "NEUTRAL", "BEAR"):
            rd = r["per_regime"].get(regime)
            if rd is None:
                lines.append(f"| {regime} | 0 | — | — |")
            else:
                h50 = f"{rd['buy_hit_50']:.3f} ({rd['buy_n_50']})" if rd['buy_hit_50'] is not None else "—"
                h55 = f"{rd['buy_hit_55']:.3f} ({rd['buy_n_55']})" if rd['buy_hit_55'] is not None else "—"
                lines.append(f"| {regime} | {rd['n_test']} | {h50} | {h55} |")
        lines.append("")

    lines += [
        "## Verdict",
        "",
        f"W6 regime BUY@0.55: **{vinfo.get('w6_regime_buy55', 'n/a')}** "
        f"(baseline: {vinfo.get('w6_baseline_buy55', 'n/a')}, "
        f"exp41 ref: {vinfo.get('exp41_reference', 0.589)})",
        "",
        f"Delta vs exp41 pooled baseline: {vinfo.get('delta_vs_exp41', 'n/a'):+.4f}"
        if isinstance(vinfo.get("delta_vs_exp41"), float) else "",
        f"Delta vs internal baseline: {vinfo.get('delta_vs_baseline', 'n/a'):+.4f}"
        if isinstance(vinfo.get("delta_vs_baseline"), float) else "",
        "",
        f"**VERDICT: {verdict}**",
        "SHIP if W6 BUY@0.55 > 60%; PARK if 55-60%; NO-SHIP otherwise.",
    ]

    (OUT / "exp45_findings.md").write_text("\n".join(lines), encoding="utf-8")

    # Save JSON (exclude numpy arrays)
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()
                    if k not in ("preds_regime", "preds_base", "yte", "rte")}
        if isinstance(obj, list):
            return [_clean(i) for i in obj]
        if isinstance(obj, (np.floating, float)):
            return None if np.isnan(obj) else round(float(obj), 6)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        return obj

    payload = {"results": [_clean(r) for r in results], "verdict": verdict, "verdict_info": vinfo}
    (OUT / "exp45_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nFindings: {OUT / 'exp45_findings.md'}", flush=True)
    print(f"Results:  {OUT / 'exp45_results.json'}", flush=True)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    print("Exp45: Regime-conditional ML", flush=True)
    print("Loading SPY + VIX for crash proxy...", flush=True)

    spy_close, vix_close = load_proxy_series()
    crash_proxy = build_crash_proxy(spy_close, vix_close)

    # Quick sanity: show regime distribution over full period
    all_regimes = crash_proxy.map(label_regime)
    dist = all_regimes.value_counts()
    print(f"Regime distribution 2014-2025: {dist.to_dict()}", flush=True)

    results = []
    for window in ("W5", "W6"):
        try:
            r = evaluate_window(window, crash_proxy)
            results.append(r)
        except Exception as e:
            print(f"  {window} FAILED: {e}", flush=True)
            results.append({"window": window, "error": str(e)})

    verdict, vinfo = compute_verdict(results)
    print(f"\nVERDICT: {verdict}", flush=True)
    print(f"  {vinfo}", flush=True)

    write_findings(results, verdict, vinfo)


if __name__ == "__main__":
    main()
