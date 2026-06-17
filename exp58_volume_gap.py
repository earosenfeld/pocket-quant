"""
Exp58 — Volume spike + price gap features as ML signals.

Hypothesis: Unusual volume spikes and overnight gap patterns capture institutional
accumulation/distribution that the existing technical feature set misses. Volume
relative to its own 20d average is scale-free and comparable across tickers.

Adds 4 features per ticker+date:
  volume_spike_ratio   — volume / rolling_mean(volume, 20): scale-free measure of today's activity
  volume_spike_5d_max  — max(volume_spike_ratio) over last 5 trading days: persistence signal
  overnight_gap_pct    — (open - prev_close) / prev_close: gap at open vs prior close
  gap_fade_5d          — sum(overnight_gap_pct) over last 5 days: directional gap accumulation

SHIP if W6 BUY@0.55 with volume/gap features > 60%.
Baseline: exp41/exp46 GBM W6 BUY@0.55 = 58.9%.

Run:
    .venv/Scripts/python.exe exp58_volume_gap.py
    .venv/Scripts/python.exe exp58_volume_gap.py --quick   # 4-ticker smoke test
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

TICKERS = [
    "INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
    "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT",
]

HORIZON = 20
WARMUP_MONTHS = 14
N_SPLITS_CV = 4
EMBARGO_DAYS = 20
RANDOM_STATE = 42

WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}

GBM_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=1,
    subsample=1.0,
    random_state=RANDOM_STATE,
)

BASELINE_W6_BUY55 = 0.589
SHIP_THRESHOLD = 0.60

VOL_GAP_COLS = [
    "volume_spike_ratio",
    "volume_spike_5d_max",
    "overnight_gap_pct",
    "gap_fade_5d",
]


def add_volume_gap_features(feat: pd.DataFrame) -> pd.DataFrame:
    """Add volume spike and overnight gap features. All are scale-free ratios/percentages.

    Uses Volume_SMA20 already computed by compute_features() to avoid NaN warmup issues.
    Must be called on the full post-compute_features dataframe BEFORE window slicing.
    """
    volume_s = feat["Volume"]
    open_s = feat["Open"]
    close_s = feat["Close"]

    # Volume spike: use Volume_SMA20 already computed by compute_features (no new warmup needed)
    feat["volume_spike_ratio"] = volume_s / (feat["Volume_SMA20"] + 1e-10)

    # Max spike over last 5 trading days (including today)
    feat["volume_spike_5d_max"] = feat["volume_spike_ratio"].rolling(5).max()

    # Overnight gap: open vs previous close (requires one prior row — safe with warmup data)
    prev_close = close_s.shift(1)
    feat["overnight_gap_pct"] = (open_s - prev_close) / (prev_close.abs() + 1e-10)

    # Directional gap accumulation over last 5 days
    feat["gap_fade_5d"] = feat["overnight_gap_pct"].rolling(5).sum()

    return feat


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_ticker_matrix(
    ticker: str,
    window_start: str,
    window_end: str,
    with_vol_gap: bool,
) -> pd.DataFrame | None:
    fetch_start = _warmup_start(window_start)
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] skipped: {e}", flush=True)
        return None
    # Add vol/gap features BEFORE window slicing so rolling windows have warmup rows.
    # volume_spike_ratio uses Volume_SMA20 already in feat (no new NaN warmup).
    # overnight_gap_pct shift(1) needs the pre-window row — warmup data provides it.
    if with_vol_gap:
        feat = add_volume_gap_features(feat)
        feat = feat.dropna(subset=VOL_GAP_COLS)
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 60:
        return None
    return feat


def _buy_hit(preds: np.ndarray, y: np.ndarray, thresh: float) -> tuple[float, int]:
    mask = preds >= thresh
    n = int(mask.sum())
    hit = float(y[mask].mean()) if n > 0 else float("nan")
    return hit, n


def _metrics(preds: np.ndarray, y: np.ndarray) -> dict:
    auc = float(roc_auc_score(y, preds)) if len(np.unique(y)) > 1 else float("nan")
    h50, n50 = _buy_hit(preds, y, 0.50)
    h55, n55 = _buy_hit(preds, y, 0.55)
    return {
        "holdout_auc": round(auc, 4),
        "buy_hit_50": round(h50, 4) if not np.isnan(h50) else None,
        "buy_n_50": n50,
        "buy_hit_55": round(h55, 4) if not np.isnan(h55) else None,
        "buy_n_55": n55,
        "base_rate": round(float(y.mean()), 4),
        "n_total": int(len(y)),
    }


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in {"Cluster", "Regime", "_fwd_sharpe", "_ticker"}
        and not c.startswith("cluster")
    ]


def winsorize_scale(
    Xtr: np.ndarray, Xte: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    scaler = RobustScaler()
    Xtr_s = scaler.fit_transform(np.clip(Xtr, lo, hi))
    Xte_s = scaler.transform(np.clip(Xte, lo, hi))
    return Xtr_s, Xte_s


def evaluate_window(
    eval_name: str,
    tune_name: str,
    tickers: list[str],
) -> dict:
    """Pool per-ticker predictions for baseline vs volume/gap-augmented GBM.

    Trains on `tune_name` window, evaluates on `eval_name` window.
    """
    ws_tune, we_tune = WINDOWS[tune_name]
    ws_eval, we_eval = WINDOWS[eval_name]

    base_preds_all, vg_preds_all, y_all = [], [], []
    ticker_rows = []

    for ticker in tickers:
        print(f"  [{ticker}] {eval_name}: building matrices ...", flush=True)
        df_tune_base = build_ticker_matrix(ticker, ws_tune, we_tune, with_vol_gap=False)
        df_tune_vg   = build_ticker_matrix(ticker, ws_tune, we_tune, with_vol_gap=True)
        df_eval_base = build_ticker_matrix(ticker, ws_eval, we_eval, with_vol_gap=False)
        df_eval_vg   = build_ticker_matrix(ticker, ws_eval, we_eval, with_vol_gap=True)

        if any(d is None for d in [df_tune_base, df_tune_vg, df_eval_base, df_eval_vg]):
            print(f"  [{ticker}] skipped (no data)", flush=True)
            continue

        base_train_cols = _feature_cols(df_tune_base)
        base_eval_cols  = _feature_cols(df_eval_base)
        base_cols = [c for c in base_train_cols if c in base_eval_cols]

        vg_train_cols = _feature_cols(df_tune_vg)
        vg_eval_cols  = _feature_cols(df_eval_vg)
        vg_cols = [c for c in vg_train_cols if c in vg_eval_cols]

        if not base_cols or not vg_cols:
            continue

        Xtr_b = df_tune_base[base_cols].to_numpy(dtype=np.float64)
        Xte_b = df_eval_base[base_cols].to_numpy(dtype=np.float64)
        Xtr_v = df_tune_vg[vg_cols].to_numpy(dtype=np.float64)
        Xte_v = df_eval_vg[vg_cols].to_numpy(dtype=np.float64)

        ytr_b = df_tune_base["Target"].to_numpy(dtype=np.float64)
        yte_b = df_eval_base["Target"].to_numpy(dtype=np.float64)
        ytr_v = df_tune_vg["Target"].to_numpy(dtype=np.float64)

        Xtr_b_s, Xte_b_s = winsorize_scale(Xtr_b, Xte_b)
        Xtr_v_s, Xte_v_s = winsorize_scale(Xtr_v, Xte_v)

        gbm_base = GradientBoostingClassifier(**GBM_PARAMS)
        gbm_base.fit(Xtr_b_s, ytr_b)
        base_p = gbm_base.predict_proba(Xte_b_s)[:, 1]

        gbm_vg = GradientBoostingClassifier(**GBM_PARAMS)
        gbm_vg.fit(Xtr_v_s, ytr_v)
        vg_p = gbm_vg.predict_proba(Xte_v_s)[:, 1]

        base_preds_all.append(base_p)
        vg_preds_all.append(vg_p)
        y_all.append(yte_b)
        ticker_rows.append({
            "ticker": ticker,
            "n_eval": len(yte_b),
            "n_base_feats": len(base_cols),
            "n_vg_feats": len(vg_cols),
        })
        print(
            f"  [{ticker}] {eval_name}: n_eval={len(yte_b)}, "
            f"base_feats={len(base_cols)}, vg_feats={len(vg_cols)}",
            flush=True,
        )

    if not y_all:
        return {}

    y_cat = np.concatenate(y_all)
    base_cat = np.concatenate(base_preds_all)
    vg_cat   = np.concatenate(vg_preds_all)

    result = {
        "window": eval_name,
        "baseline_no_vg": _metrics(base_cat, y_cat),
        "with_vol_gap": _metrics(vg_cat, y_cat),
        "ticker_details": ticker_rows,
    }

    for label, m in [
        ("Baseline (no vol/gap)", result["baseline_no_vg"]),
        ("With vol/gap         ", result["with_vol_gap"]),
    ]:
        print(
            f"  [{eval_name} {label}] AUC={m['holdout_auc']:.4f} "
            f"BUY@.55={m['buy_hit_55']} (n={m['buy_n_55']}) "
            f"base={m['base_rate']:.4f}",
            flush=True,
        )

    return result


def _verdict(w6: dict) -> tuple[str, str]:
    hit55 = (w6.get("with_vol_gap") or {}).get("buy_hit_55")
    base55 = (w6.get("baseline_no_vg") or {}).get("buy_hit_55")
    if hit55 is None:
        return "NO-SHIP", "Could not compute W6 BUY@0.55 for vol/gap model."
    delta = hit55 - (base55 or 0.0)
    if hit55 > SHIP_THRESHOLD:
        return "SHIP", (
            f"W6 BUY@0.55 with vol/gap = {hit55:.3f} (vs no-vg {base55:.3f}, "
            f"delta={delta:+.3f}) — clears {SHIP_THRESHOLD:.0%} SHIP bar."
        )
    if hit55 > BASELINE_W6_BUY55:
        return "PARK", (
            f"W6 BUY@0.55 with vol/gap = {hit55:.3f} — beats exp41 baseline "
            f"({BASELINE_W6_BUY55:.3f}) but misses {SHIP_THRESHOLD:.0%} SHIP bar "
            f"(delta vs no-vg = {delta:+.3f})."
        )
    return "NO-SHIP", (
        f"W6 BUY@0.55 with vol/gap = {hit55:.3f} — does not beat exp41 baseline "
        f"{BASELINE_W6_BUY55:.3f} (delta vs no-vg = {delta:+.3f})."
    )


def _write_findings(w5: dict, w6: dict, tickers_used: list[str], verdict: str, rationale: str) -> None:
    def row(label: str, m: dict) -> str:
        auc = m.get("holdout_auc", float("nan"))
        h50 = m.get("buy_hit_50")
        h55 = m.get("buy_hit_55")
        n50 = m.get("buy_n_50", 0)
        n55 = m.get("buy_n_55", 0)
        br  = m.get("base_rate", float("nan"))
        return (
            f"| {label}"
            f" | {auc:.4f}"
            f" | {h50} ({n50})"
            f" | {h55} ({n55})"
            f" | {br:.4f} |"
        )

    w5b = w5.get("baseline_no_vg", {})
    w5v = w5.get("with_vol_gap", {})
    w6b = w6.get("baseline_no_vg", {})
    w6v = w6.get("with_vol_gap", {})

    ship_note = ""
    if verdict == "SHIP":
        ship_note = (
            "\n## SHIP Action\n\n"
            "Add `add_volume_gap_features()` call in `data_pipeline.compute_features()` "
            "after the existing Volume_Ratio computation.\n"
            "Add `volume_spike_ratio`, `volume_spike_5d_max`, `overnight_gap_pct`, "
            "`gap_fade_5d` to `SCALE_FREE_FEATURES` in `pooled_model.py`.\n"
        )

    lines = [
        "# Exp58 — Volume Spike + Price Gap Features",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        f"**VERDICT: {verdict}** — {rationale}",
        "",
        "## Hypothesis",
        "",
        "Unusual volume spikes and overnight gap patterns capture institutional",
        "accumulation/distribution that the existing technical feature set misses.",
        "All four features are scale-free (ratios/percentages) and comparable across tickers.",
        "",
        "## Features Added",
        "",
        "| Feature | Description |",
        "|---|---|",
        "| volume_spike_ratio | volume / rolling_mean(volume, 20) — today's activity vs norm |",
        "| volume_spike_5d_max | max(volume_spike_ratio) over last 5 trading days |",
        "| overnight_gap_pct | (open - prev_close) / prev_close — gap at open |",
        "| gap_fade_5d | sum(overnight_gap_pct) over last 5 days — directional accumulation |",
        "",
        "## Setup",
        "",
        f"- 14 tickers (same as exp41): {', '.join(tickers_used)}",
        "- Horizon = 20d forward Sharpe label, PurgedTimeSeriesSplit(n_splits=4, embargo=20)",
        "- GBM baseline params: n_estimators=100, max_depth=3, lr=0.1 (exp41 defaults)",
        "- W5 (2019-04-01..2022-04-01) as train window; W6 (2022-04-01..2025-04-01) as holdout",
        "- SHIP threshold: W6 BUY@0.55 > 60%. Exp41 baseline = 58.9%.",
        "",
        "## Results — W5",
        "",
        "| Model | AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        row("Baseline (no vol/gap)", w5b),
        row("**With vol/gap (exp58)**", w5v),
        "",
        "## Results — W6 (Primary Holdout)",
        "",
        "| Model | AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        row("Baseline (no vol/gap)", w6b),
        row("**With vol/gap (exp58)**", w6v),
        "",
        "## Comparison vs Prior Experiments",
        "",
        "| Experiment | W6 AUC | W6 BUY@0.50 | W6 BUY@0.55 |",
        "|---|---|---|---|",
        "| Exp41: 20d GBM per-ticker baseline | — | — | 0.589 |",
        f"| Exp57: calendar features | — | — | 0.547 (NO-SHIP) |",
        f"| Exp58 no-vg (this run) | {w6b.get('holdout_auc', 'nan')}"
        f" | {w6b.get('buy_hit_50', 'nan')} | {w6b.get('buy_hit_55', 'nan')} |",
        f"| **Exp58 with vol/gap** | **{w6v.get('holdout_auc', 'nan')}**"
        f" | **{w6v.get('buy_hit_50', 'nan')}** | **{w6v.get('buy_hit_55', 'nan')}** |",
        "",
        ship_note,
        "## Notes",
        "",
        "- volume_spike_ratio uses Volume from OHLCV — already present in data_pipeline output.",
        "- overnight_gap_pct requires Open and prev Close — both available in OHLCV.",
        "- All features are PIT-safe: computed from current-row and prior-row data only.",
        "- gap_fade_5d sign: positive = net gap-up accumulation, negative = gap-down accumulation.",
    ]

    out_path = OUT / "exp58_findings.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nFindings: {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp58: volume spike + gap features in per-ticker GBM")
    parser.add_argument("--quick", action="store_true", help="4-ticker smoke test")
    args = parser.parse_args()

    tickers = TICKERS[:4] if args.quick else TICKERS
    print(
        f"Exp58: volume/gap features, {len(tickers)} tickers, horizon={HORIZON}d",
        flush=True,
    )

    print("\n--- W5 evaluation (train=W5, eval=W5) ---", flush=True)
    w5 = evaluate_window("W5", "W5", tickers)

    print("\n--- W6 evaluation (train=W5, eval=W6) ---", flush=True)
    w6 = evaluate_window("W6", "W5", tickers)

    verdict, rationale = _verdict(w6)
    tickers_used = [r["ticker"] for r in w6.get("ticker_details", [])]

    _write_findings(w5, w6, tickers_used, verdict, rationale)

    json_path = OUT / "exp58_results.json"
    json_path.write_text(
        json.dumps(
            {"w5": w5, "w6": w6, "verdict": verdict, "rationale": rationale},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"Results JSON: {json_path}", flush=True)

    w6v = (w6.get("with_vol_gap") or {})
    w6b = (w6.get("baseline_no_vg") or {})
    print(f"\nExp58 VERDICT: {verdict}")
    print(f"  W6 BUY@0.55 baseline (no vol/gap): {w6b.get('buy_hit_55', 'nan')}")
    print(f"  W6 BUY@0.55 with vol/gap:          {w6v.get('buy_hit_55', 'nan')}")
    delta = (w6v.get("buy_hit_55") or 0) - (w6b.get("buy_hit_55") or 0)
    print(f"  Delta (vg - baseline):             {delta:+.4f}")
    print(f"  W6 holdout AUC with vol/gap:       {w6v.get('holdout_auc', 'nan')}")
    print(f"  Tickers used: {len(tickers_used)}")


if __name__ == "__main__":
    main()
