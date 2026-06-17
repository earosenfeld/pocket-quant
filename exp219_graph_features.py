"""
exp219 — Cross-ticker network / graph features.

Every prior per-ticker model treats each stock in isolation. Stocks move in
correlated clusters; a ticker's most-correlated neighbors carry predictive
information (lead-lag spillover, cohort momentum). exp62-68 tried cross-sectional
RANKS (little help). This is different: explicit NETWORK features derived from a
rolling correlation graph.

Per (ticker, date), all strictly causal (neighbor graph rebuilt from a trailing
60d window ending BEFORE the segment; neighbor returns are lagged or end at/before
the row date; the target is forward 20d):

  (a) nbr_ret_5d        — avg 5d momentum of the top-5 most-correlated neighbors
  (b) nbr_lag1 / nbr_lag2 — lead-lag: avg neighbor daily return at t-1 and t-2
  (c) centrality        — degree centrality (fraction of |corr|>0.5 neighbors)
  (d) sector_cohort_mom — avg trailing 20d momentum of same-GICS-sector cohort

Harness mirrors exp41 (the per-ticker 20d GBM champion that set the W6 BUY@0.55
= 58.9% baseline): pooled 14-ticker matrix, horizon=20, 80/20 chronological
split, winsorize + RobustScale, RF+XGB ensemble. We train BASELINE (base
features only) and TREATMENT (base + network) on the SAME split for an
apples-to-apples comparison, on W6 (discovery) and W3 (OOS).

SHIP rule (reliability-first, OOS-validated): TREATMENT beats BASELINE by
>= +1.0pp BUY@0.55 on BOTH W6 and W3, AND W6 treatment > 0.589 (published
champion). Otherwise NO-SHIP.

Deliverables: output/exp219_findings.md, output/exp219_results.json, this file.
Run: .venv/Scripts/python.exe exp219_graph_features.py
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import date
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

HORIZON = 20
WINDOWS = {
    "W6": ("2022-04-01", "2025-04-01"),  # discovery / primary eval
    "W3": ("2019-04-01", "2022-04-01"),  # OOS validation
}
WARMUP_MONTHS = 14
PUBLISHED_CHAMPION_W6_55 = 0.589

# Same 14-ticker pool as exp41 (which set the 58.9% baseline).
TICKERS = ["INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
           "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT"]

SECTOR_MAP = {
    "INTC": "SEMI", "AMD": "SEMI", "NVDA": "SEMI",
    "MSFT": "TECH", "AAPL": "TECH",
    "AMZN": "CONS_DISC", "DIS": "COMM", "META": "COMM", "GOOGL": "COMM",
    "JNJ": "HEALTH", "KO": "STAPLES", "WMT": "STAPLES",
    "JPM": "FIN", "XOM": "ENERGY",
}

NET_FEATURES = ["nbr_ret_5d", "nbr_lag1", "nbr_lag2", "centrality", "sector_cohort_mom"]

TEST_FRACTION = 0.20
N_SPLITS_CV = 5
EMBARGO_DAYS = 20
CORR_WIN = 60   # trailing days for correlation graph
REBAL = 21      # rebuild neighbor graph every ~month
TOPK = 5        # top-K most-correlated neighbors

RF_PARAMS = dict(n_estimators=150, max_depth=8, min_samples_split=20,
                 min_samples_leaf=10, max_features="sqrt", random_state=42, n_jobs=-1)
XGB_PARAMS = dict(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, reg_alpha=0.1,
                  reg_lambda=1.0, random_state=42, eval_metric="logloss", verbosity=0)


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def fetch_all_closes(fetch_start: str, end: str) -> dict[str, pd.DataFrame]:
    raws: dict[str, pd.DataFrame] = {}
    for tk in TICKERS:
        try:
            raws[tk] = fetch_ohlcv(tk, fetch_start, end, use_cache=True)
        except Exception as e:  # pragma: no cover - network/cache dependent
            print(f"  [{tk}] fetch skipped: {e}", flush=True)
    return raws


def build_panels(raws: dict[str, pd.DataFrame]):
    """Aligned daily-return / 5d-mom / 20d-mom panels across tickers."""
    ret, m5, m20 = {}, {}, {}
    for tk, raw in raws.items():
        close = raw["Close"].astype(float)
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        ret[tk] = close.pct_change()
        m5[tk] = close.pct_change(5)
        m20[tk] = close.pct_change(20)
    ret_panel = pd.DataFrame(ret).sort_index()
    m5_panel = pd.DataFrame(m5).sort_index()
    m20_panel = pd.DataFrame(m20).sort_index()
    return ret_panel, m5_panel, m20_panel


def compute_network_features(ret_panel, m5_panel, m20_panel, ticker) -> pd.DataFrame:
    """Strictly-causal per-ticker network features merged on date."""
    dates = ret_panel.index
    n = len(dates)
    nbr_ret_5d = pd.Series(index=dates, dtype=float)
    nbr_lag1 = pd.Series(index=dates, dtype=float)
    nbr_lag2 = pd.Series(index=dates, dtype=float)
    centrality = pd.Series(index=dates, dtype=float)

    # sector cohort momentum (avg 20d mom of same-sector OTHER tickers)
    sec = SECTOR_MAP.get(ticker)
    cohort = [c for c in ret_panel.columns
              if c != ticker and SECTOR_MAP.get(c) == sec]
    if cohort:
        sector_mom = m20_panel[cohort].mean(axis=1).reindex(dates)
    else:
        sector_mom = pd.Series(0.0, index=dates)

    neighbors: list[str] = []
    centrality_val = 0.0
    i = 0
    while i < n:
        lo = max(0, i - CORR_WIN)
        win = ret_panel.iloc[lo:i]  # strictly before date[i]
        if len(win) >= 20 and ticker in win.columns:
            c = win.corr()[ticker].drop(ticker).dropna()
            if len(c) > 0:
                neighbors = c.sort_values(ascending=False).head(TOPK).index.tolist()
                centrality_val = float((c.abs() > 0.5).sum()) / float(len(c))
            else:
                neighbors, centrality_val = [], 0.0
        seg_dates = dates[i:min(i + REBAL, n)]
        if neighbors:
            nbr_daily = ret_panel[neighbors].mean(axis=1)
            nbr_mom5 = m5_panel[neighbors].mean(axis=1)
            nbr_ret_5d.loc[seg_dates] = nbr_mom5.reindex(seg_dates).values
            nbr_lag1.loc[seg_dates] = nbr_daily.shift(1).reindex(seg_dates).values
            nbr_lag2.loc[seg_dates] = nbr_daily.shift(2).reindex(seg_dates).values
        else:
            nbr_ret_5d.loc[seg_dates] = 0.0
            nbr_lag1.loc[seg_dates] = 0.0
            nbr_lag2.loc[seg_dates] = 0.0
        centrality.loc[seg_dates] = centrality_val
        i += REBAL

    return pd.DataFrame({
        "nbr_ret_5d": nbr_ret_5d,
        "nbr_lag1": nbr_lag1,
        "nbr_lag2": nbr_lag2,
        "centrality": centrality,
        "sector_cohort_mom": sector_mom,
    }).fillna(0.0)


def build_pooled_matrix(raws, ret_panel, m5_panel, m20_panel,
                        window_start, window_end) -> pd.DataFrame:
    frames = []
    for tk, raw in raws.items():
        try:
            feat = compute_features(raw, horizon=HORIZON)
        except Exception as e:  # pragma: no cover
            print(f"    [{tk}] features skipped: {e}", flush=True)
            continue
        net = compute_network_features(ret_panel, m5_panel, m20_panel, tk)
        feat = feat.join(net, how="left")
        feat[NET_FEATURES] = feat[NET_FEATURES].fillna(0.0)
        feat = feat[feat.index >= pd.Timestamp(window_start)]
        feat = feat[feat.index < pd.Timestamp(window_end)]
        if len(feat) > HORIZON:
            feat = feat.iloc[:-HORIZON]
        if len(feat) < 60:
            continue
        feat = feat.copy()
        feat["_ticker"] = tk
        frames.append(feat)
    if not frames:
        raise RuntimeError("no usable ticker matrices")
    return pd.concat(frames).sort_index()


def _train_eval(pooled, feat_cols) -> dict:
    X = pooled[feat_cols].to_numpy(dtype=np.float64)
    y = pooled["Target"].to_numpy(dtype=np.float64)

    split = int(len(X) * (1.0 - TEST_FRACTION))
    Xtr_raw, Xte_raw = X[:split], X[split:]
    ytr, yte = y[:split], y[split:]

    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))

    tscv = PurgedTimeSeriesSplit(n_splits=N_SPLITS_CV, embargo=EMBARGO_DAYS)
    cv_scores = cross_val_score(RandomForestClassifier(**RF_PARAMS), Xtr, ytr,
                                cv=tscv, scoring="roc_auc")
    cv_auc = float(cv_scores.mean())

    rf = RandomForestClassifier(**RF_PARAMS).fit(Xtr, ytr)
    preds = rf.predict_proba(Xte)[:, 1]
    if HAS_XGB:
        xgb = XGBClassifier(**XGB_PARAMS).fit(Xtr, ytr)
        preds = (preds + xgb.predict_proba(Xte)[:, 1]) / 2.0

    holdout_auc = float(roc_auc_score(yte, preds))

    def buy_hit(t):
        m = preds >= t
        n = int(m.sum())
        return (float(yte[m].mean()) if n else float("nan")), n

    h50, n50 = buy_hit(0.50)
    h55, n55 = buy_hit(0.55)

    importances = dict(zip(feat_cols, [float(v) for v in rf.feature_importances_]))
    return {
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "test_base_rate": round(float(yte.mean()), 4),
        "cv_auc": round(cv_auc, 4), "holdout_auc": round(holdout_auc, 4),
        "buy_hit_50": None if np.isnan(h50) else round(h50, 4), "buy_n_50": n50,
        "buy_hit_55": None if np.isnan(h55) else round(h55, 4), "buy_n_55": n55,
        "importances": importances,
    }


def evaluate_window(window, raws, ret_panel, m5_panel, m20_panel) -> dict:
    ws, we = WINDOWS[window]
    print(f"  {window} {ws}->{we} ...", flush=True)
    pooled = build_pooled_matrix(raws, ret_panel, m5_panel, m20_panel, ws, we)

    base_cols = [c for c in get_feature_columns(pooled)
                 if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
                 and not c.startswith("cluster")
                 and c not in NET_FEATURES]
    treat_cols = base_cols + NET_FEATURES

    base = _train_eval(pooled, base_cols)
    treat = _train_eval(pooled, treat_cols)
    net_imp = {k: round(treat["importances"][k], 4) for k in NET_FEATURES}
    print(f"    BASELINE  BUY@.55={base['buy_hit_55']} (n={base['buy_n_55']}) AUC={base['holdout_auc']}", flush=True)
    print(f"    TREATMENT BUY@.55={treat['buy_hit_55']} (n={treat['buy_n_55']}) AUC={treat['holdout_auc']}", flush=True)
    print(f"    net feature importances: {net_imp}", flush=True)
    return {"window": window, "baseline": base, "treatment": treat, "net_importances": net_imp}


def decide(results: dict) -> tuple[str, dict]:
    w6, w3 = results["W6"], results["W3"]
    b6 = w6["baseline"]["buy_hit_55"]
    t6 = w6["treatment"]["buy_hit_55"]
    b3 = w3["baseline"]["buy_hit_55"]
    t3 = w3["treatment"]["buy_hit_55"]
    lift6 = (t6 - b6) * 100 if (t6 is not None and b6 is not None) else None
    lift3 = (t3 - b3) * 100 if (t3 is not None and b3 is not None) else None
    ship = bool(
        lift6 is not None and lift3 is not None
        and lift6 >= 1.0 and lift3 >= 1.0
        and t6 is not None and t6 > PUBLISHED_CHAMPION_W6_55
    )
    return ("SHIP" if ship else "NO-SHIP"), {
        "w6_baseline_55": b6, "w6_treatment_55": t6, "w6_lift_pp": None if lift6 is None else round(lift6, 2),
        "w3_baseline_55": b3, "w3_treatment_55": t3, "w3_lift_pp": None if lift3 is None else round(lift3, 2),
        "published_champion_w6_55": PUBLISHED_CHAMPION_W6_55,
    }


def write_outputs(results, verdict, vinfo):
    payload = {
        "experiment": "exp219_cross_ticker_graph_features",
        "date": date.today().isoformat(),
        "windows": WINDOWS, "horizon": HORIZON, "tickers": TICKERS,
        "net_features": NET_FEATURES,
        "graph_params": {"corr_win": CORR_WIN, "rebal": REBAL, "topk": TOPK},
        "results": results, "verdict": verdict, "verdict_info": vinfo,
        "ship_rule": "treatment beats baseline by >=+1.0pp BUY@0.55 on BOTH W6 and W3, AND W6 treatment > 0.589",
        "has_xgb": HAS_XGB,
    }
    (OUT / "exp219_results.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

    L = ["# exp219 — Cross-Ticker Network / Graph Features", ""]
    L.append(f"**VERDICT: {verdict}**")
    L.append("")
    L.append("Explicit correlation-graph features (neighbor momentum, lead-lag, centrality, "
             "sector-cohort momentum) added to the per-ticker 20d GBM/RF+XGB harness. "
             "Distinct from exp62-68 (cross-sectional ranks). Strictly causal: neighbor graph "
             "rebuilt from a trailing 60d window ending before each segment; neighbor returns "
             "lagged or ending at/before the row date; target is forward 20d.")
    L.append("")
    L.append(f"- Pool: {len(TICKERS)} tickers (same as exp41 baseline)")
    L.append(f"- Graph: top-{TOPK} neighbors, {CORR_WIN}d corr window, rebuilt every {REBAL}d")
    L.append(f"- Net features: {', '.join(NET_FEATURES)}")
    L.append(f"- XGBoost available: {HAS_XGB}")
    L.append("")
    L.append("## Results — baseline (no graph) vs treatment (+graph), same 80/20 split")
    L.append("")
    L.append("| Window | Variant | CV AUC | Holdout AUC | BUY@0.50 (n) | BUY@0.55 (n) | base rate |")
    L.append("|---|---|---|---|---|---|---|")
    for w in ("W6", "W3"):
        for variant in ("baseline", "treatment"):
            r = results[w][variant]
            h50 = f"{r['buy_hit_50']:.3f} ({r['buy_n_50']})" if r['buy_hit_50'] is not None else "— (0)"
            h55 = f"{r['buy_hit_55']:.3f} ({r['buy_n_55']})" if r['buy_hit_55'] is not None else "— (0)"
            L.append(f"| {w} | {variant} | {r['cv_auc']:.3f} | {r['holdout_auc']:.3f} | "
                     f"{h50} | {h55} | {r['test_base_rate']:.3f} |")
    L.append("")
    L.append(f"Published per-ticker champion W6 BUY@0.55 = **{PUBLISHED_CHAMPION_W6_55:.3f}** (exp41).")
    L.append("")
    L.append("## Network feature importances (RF, treatment model)")
    L.append("")
    L.append("| feature | W6 importance | W3 importance |")
    L.append("|---|---:|---:|")
    for f in NET_FEATURES:
        L.append(f"| {f} | {results['W6']['net_importances'][f]:.4f} | {results['W3']['net_importances'][f]:.4f} |")
    L.append("")
    L.append("## Verdict")
    L.append("")
    L.append(f"- W6: baseline {vinfo['w6_baseline_55']} -> treatment {vinfo['w6_treatment_55']} "
             f"= **{vinfo['w6_lift_pp']:+}pp**" if vinfo['w6_lift_pp'] is not None else "- W6: n/a")
    L.append(f"- W3 (OOS): baseline {vinfo['w3_baseline_55']} -> treatment {vinfo['w3_treatment_55']} "
             f"= **{vinfo['w3_lift_pp']:+}pp**" if vinfo['w3_lift_pp'] is not None else "- W3: n/a")
    L.append("")
    L.append(f"**SHIP DECISION: {verdict}.** Rule: treatment beats baseline by >=+1.0pp BUY@0.55 "
             "on BOTH W6 and W3, AND W6 treatment > 0.589.")
    L.append("")
    if verdict == "NO-SHIP":
        L.append("Cross-ticker correlation-graph features do not produce a reliable, OOS-validated "
                 "lift over the isolated per-ticker model. Consistent with exp62-68: cross-sectional "
                 "structure adds little forecastable signal on free OHLCV data. Keep per-ticker models.")
    else:
        L.append("Graph features clear the reliability bar on both windows — candidate for the "
                 "per-ticker feature set pending a 3rd-window confirmation.")
    L.append("")
    L.append(f"- Experiment date: {date.today().isoformat()}")
    (OUT / "exp219_findings.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    # one fetch spanning both windows + warmup
    fetch_start = _warmup_start(WINDOWS["W3"][0])
    fetch_end = WINDOWS["W6"][1]
    print(f"Fetching {len(TICKERS)} tickers {fetch_start}->{fetch_end} ...", flush=True)
    raws = fetch_all_closes(fetch_start, fetch_end)
    if len(raws) < 8:
        print(f"Too few tickers fetched ({len(raws)}) — aborting.", flush=True)
        return 1
    ret_panel, m5_panel, m20_panel = build_panels(raws)
    print(f"Panels: {ret_panel.shape[0]} dates x {ret_panel.shape[1]} tickers", flush=True)

    results = {}
    for w in ("W6", "W3"):
        results[w] = evaluate_window(w, raws, ret_panel, m5_panel, m20_panel)

    verdict, vinfo = decide(results)
    write_outputs(results, verdict, vinfo)
    print(f"\nVERDICT: {verdict} — {vinfo}", flush=True)
    print(f"Findings: {OUT / 'exp219_findings.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
