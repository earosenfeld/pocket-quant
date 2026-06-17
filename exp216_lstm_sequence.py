"""
exp216 — LSTM/GRU Sequence Model vs GBM ceiling (58.9% W6 BUY@0.55)

Hypothesis: every prior ML experiment used tree models (GBM/RF/LightGBM) that
treat each day's feature vector independently. A recurrent net ingests a
SEQUENCE (last WINDOW days of features) and can learn temporal dependencies
trees cannot represent — momentum buildup, vol clustering, regime transitions.
If sequence structure matters, an LSTM could break the 58.9% ceiling.

Protocol mirrors exp72 / exp142 exactly so numbers are comparable:
  - Same forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - Same W6 holdout 2022-04-01..2025-04-01, 12yr train lookback
  - Same BUY@0.55 hit-rate + AUC metric (w6_metrics)
  - Train/test matrices built separately (build_matrix filters index>=window_start
    after a 14-month warmup fetch), so no 60-day sequence ever crosses the
    train/test boundary — embargo is structural.

Two variants tested:
  1. Per-ticker LSTM (one model per ticker, like the production GBM)
  2. Pooled LSTM (one model on all tickers' sequences — deep nets like more data)

An in-experiment per-ticker GBM is also trained on the SAME aligned samples so
the LSTM-vs-GBM comparison is apples-to-apples (not just vs the documented 58.9%).

OOS: the better variant is re-validated on W3 (2019-04-01..2022-04-01).

DECISION: SHIP if LSTM beats GBM on W6 AND holds on W3; else NO-SHIP.

Run: .venv/Scripts/python.exe exp216_lstm_sequence.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # force CPU
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

import keras
from keras import layers

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────

# Liquid large-caps with long history (so both train + W6 have enough rows
# after the 60-day sequence warmup is consumed).
TICKERS = ["AAPL", "MSFT", "JPM", "KO", "JNJ", "AMZN", "GOOGL", "NVDA", "XOM", "WMT"]

WINDOW = 60          # sequence length (trading days)
HORIZON = 20         # forward target horizon (matches production)
WARMUP_MONTHS = 14   # extra history fetched before window_start for SMA-200 warmup
LOOKBACK_YEARS = 12  # production train lookback (exp72 winner region)
RANDOM_STATE = 42

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)

keras.utils.set_random_seed(RANDOM_STATE)


# ── Data helpers (mirror exp72) ─────────────────────────────────────────────────

def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] build failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]  # last HORIZON rows: forward return not observable
    if len(feat) < WINDOW + 50:
        print(f"  [{ticker}] insufficient rows ({len(feat)}), skipping", flush=True)
        return None
    return feat


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]


def make_sequences(df: pd.DataFrame, cols: list[str]):
    """Build (N, WINDOW, F) sequences. X[i] = features[i-WINDOW+1 : i+1], y[i]=Target[i]."""
    arr = df[cols].to_numpy(dtype=np.float64)
    y = df["Target"].to_numpy(dtype=np.float64)
    n = len(df)
    if n <= WINDOW:
        return None, None
    X3 = np.stack([arr[i - WINDOW + 1: i + 1] for i in range(WINDOW - 1, n)])
    yv = y[WINDOW - 1:]
    return X3, yv


def fit_scaler(X3_train: np.ndarray):
    """Winsorize+RobustScaler fit on flattened train timesteps; return params."""
    flat = X3_train.reshape(-1, X3_train.shape[-1])
    lo = np.percentile(flat, 1, axis=0)
    hi = np.percentile(flat, 99, axis=0)
    scaler = RobustScaler().fit(np.clip(flat, lo, hi))
    return lo, hi, scaler


def apply_scaler(X3, lo, hi, scaler):
    s = X3.shape
    flat = np.clip(X3.reshape(-1, s[-1]), lo, hi)
    return scaler.transform(flat).reshape(s).astype(np.float32)


def build_lstm(n_features: int, cell: str = "lstm") -> keras.Model:
    inp = layers.Input(shape=(WINDOW, n_features))
    rnn = layers.LSTM if cell == "lstm" else layers.GRU
    x = rnn(48, return_sequences=True, dropout=0.2, recurrent_dropout=0.0)(inp)
    x = rnn(24, dropout=0.2)(x)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model


def train_rnn(X_tr, y_tr, n_features, cell="lstm"):
    """Train with a purged tail validation split (last 15% with a HORIZON-day gap)."""
    n = len(X_tr)
    val_n = max(int(n * 0.15), 50)
    gap = HORIZON  # embargo between train and val to avoid overlapping labels
    tr_end = n - val_n - gap
    if tr_end < 100:
        tr_end = n - val_n
    Xt, yt = X_tr[:tr_end], y_tr[:tr_end]
    Xv, yv = X_tr[n - val_n:], y_tr[n - val_n:]
    model = build_lstm(n_features, cell=cell)
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    # class weighting since base rate ~0.5 but can drift
    pos = float(yt.mean()) or 0.5
    cw = {0: 1.0, 1: float((1 - pos) / max(pos, 1e-3))}
    model.fit(
        Xt, yt, validation_data=(Xv, yv),
        epochs=60, batch_size=64, verbose=0, callbacks=[es],
        class_weight=cw,
    )
    return model


def metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auc = float("nan")
    try:
        brier = float(brier_score_loss(y_true, probs))
    except Exception:
        brier = float("nan")
    m55 = probs >= 0.55
    n55 = int(m55.sum())
    hit55 = float(y_true[m55].mean()) if n55 > 0 else float("nan")
    m50 = probs >= 0.50
    n50 = int(m50.sum())
    hit50 = float(y_true[m50].mean()) if n50 > 0 else float("nan")
    return {
        "auc": round(auc, 4) if not np.isnan(auc) else None,
        "brier": round(brier, 4) if not np.isnan(brier) else None,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "buy_hit_50": round(hit50, 4) if not np.isnan(hit50) else None,
        "buy_n_50": n50,
        "base_rate": round(float(y_true.mean()), 4),
        "n_total": int(len(y_true)),
    }


def agg_hit55(per_ticker: dict, key: str) -> tuple[float | None, int]:
    """N-weighted BUY@0.55 across tickers for metric dict under `key`."""
    tc, tn = 0.0, 0
    for t, d in per_ticker.items():
        m = d.get(key)
        if not m:
            continue
        h, n = m.get("buy_hit_55"), m.get("buy_n_55", 0)
        if h is not None and n > 0:
            tc += h * n
            tn += n
    return (tc / tn if tn else None), tn


# ── Window runner ───────────────────────────────────────────────────────────────

def run_window(win_start: str, win_end: str, label: str, do_gbm: bool = True) -> dict:
    train_start = (pd.Timestamp(win_start) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    print(f"\n{'='*64}\n[{label}] holdout {win_start}..{win_end}  train from {train_start}\n{'='*64}", flush=True)

    per_ticker: dict[str, dict] = {}
    pooled_tr_X, pooled_tr_y = [], []
    pooled_test = {}  # ticker -> (X_test, y_test) scaled later with pooled scaler? no: see below
    raw_train = {}    # ticker -> (X3_tr_raw, y_tr) for pooled scaling
    raw_test = {}     # ticker -> (X3_te_raw, y_te)
    common_cols = None

    for tk in TICKERS:
        df_tr = build_matrix(tk, train_start, win_start)
        df_te = build_matrix(tk, win_start, win_end)
        if df_tr is None or df_te is None:
            print(f"  [{tk}] skipped (missing matrix)", flush=True)
            continue
        cols_tr, cols_te = feature_cols(df_tr), feature_cols(df_te)
        cols = [c for c in cols_tr if c in cols_te]
        if common_cols is None:
            common_cols = cols
        else:
            common_cols = [c for c in common_cols if c in cols]

    if not common_cols:
        return {"label": label, "error": "no common feature columns"}

    n_feat = len(common_cols)
    print(f"[{label}] {n_feat} common features", flush=True)

    for tk in TICKERS:
        df_tr = build_matrix(tk, train_start, win_start)
        df_te = build_matrix(tk, win_start, win_end)
        if df_tr is None or df_te is None:
            continue
        X3_tr, y_tr = make_sequences(df_tr, common_cols)
        X3_te, y_te = make_sequences(df_te, common_cols)
        if X3_tr is None or X3_te is None or len(y_te) < 20:
            print(f"  [{tk}] too few sequences, skipping", flush=True)
            continue

        # ── Per-ticker LSTM ──
        lo, hi, sc = fit_scaler(X3_tr)
        Xtr_s = apply_scaler(X3_tr, lo, hi, sc)
        Xte_s = apply_scaler(X3_te, lo, hi, sc)
        model = train_rnn(Xtr_s, y_tr, n_feat, cell="lstm")
        p_lstm = model.predict(Xte_s, verbose=0).ravel()
        m_lstm = metrics(y_te, p_lstm)
        keras.backend.clear_session()

        rec = {"lstm_per_ticker": m_lstm}

        # ── In-experiment GBM on identical samples (flatten last-day features) ──
        if do_gbm:
            # GBM gets the SAME sequences flattened? No — GBM is point-in-time.
            # Use the last timestep of each window (the decision day) so the
            # sample set is identical to the LSTM's (same N, same labels).
            Xtr_flat = X3_tr[:, -1, :]
            Xte_flat = X3_te[:, -1, :]
            lo2 = np.percentile(Xtr_flat, 1, axis=0)
            hi2 = np.percentile(Xtr_flat, 99, axis=0)
            sc2 = RobustScaler().fit(np.clip(Xtr_flat, lo2, hi2))
            gbm = GradientBoostingClassifier(**GBM_PARAMS)
            gbm.fit(sc2.transform(np.clip(Xtr_flat, lo2, hi2)), y_tr)
            p_gbm = gbm.predict_proba(sc2.transform(np.clip(Xte_flat, lo2, hi2)))[:, 1]
            rec["gbm_per_ticker"] = metrics(y_te, p_gbm)

        per_ticker[tk] = rec
        raw_train[tk] = (X3_tr, y_tr)
        raw_test[tk] = (X3_te, y_te)
        lh = m_lstm["buy_hit_55"]
        gh = rec.get("gbm_per_ticker", {}).get("buy_hit_55") if do_gbm else None
        print(f"  [{tk}] LSTM W{label} BUY@.55={lh}(n={m_lstm['buy_n_55']}) AUC={m_lstm['auc']}"
              + (f" | GBM={gh}" if gh is not None else ""), flush=True)

    # ── Pooled LSTM: one model across all tickers ──
    pooled = None
    if raw_train:
        Xall = np.concatenate([raw_train[t][0] for t in raw_train], axis=0)
        yall = np.concatenate([raw_train[t][1] for t in raw_train], axis=0)
        lo, hi, sc = fit_scaler(Xall)
        Xall_s = apply_scaler(Xall, lo, hi, sc)
        # shuffle pooled train rows (different tickers, no temporal meaning across tickers)
        rng = np.random.default_rng(RANDOM_STATE)
        perm = rng.permutation(len(Xall_s))
        pooled_model = train_rnn(Xall_s[perm], yall[perm], n_feat, cell="lstm")
        pooled_pt = {}
        for tk in raw_test:
            X3_te, y_te = raw_test[tk]
            p = pooled_model.predict(apply_scaler(X3_te, lo, hi, sc), verbose=0).ravel()
            pooled_pt[tk] = metrics(y_te, p)
        keras.backend.clear_session()
        h, n = agg_hit55({t: {"m": pooled_pt[t]} for t in pooled_pt}, "m")
        pooled = {"per_ticker": pooled_pt, "agg_buy_hit_55": round(h, 4) if h else None, "agg_n": n}
        print(f"[{label}] POOLED LSTM agg BUY@.55={pooled['agg_buy_hit_55']} (n={n})", flush=True)

    lstm_agg, lstm_n = agg_hit55(per_ticker, "lstm_per_ticker")
    gbm_agg, gbm_n = agg_hit55(per_ticker, "gbm_per_ticker") if do_gbm else (None, 0)
    print(f"[{label}] per-ticker LSTM agg BUY@.55={round(lstm_agg,4) if lstm_agg else None} (n={lstm_n})"
          + (f" | GBM agg={round(gbm_agg,4) if gbm_agg else None} (n={gbm_n})" if do_gbm else ""), flush=True)

    return {
        "label": label,
        "window": [win_start, win_end],
        "train_start": train_start,
        "n_features": n_feat,
        "per_ticker": per_ticker,
        "lstm_per_ticker_agg": round(lstm_agg, 4) if lstm_agg else None,
        "lstm_per_ticker_n": lstm_n,
        "gbm_per_ticker_agg": round(gbm_agg, 4) if gbm_agg else None,
        "gbm_per_ticker_n": gbm_n,
        "pooled": pooled,
    }


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    results = {"experiment": "exp216_lstm_sequence", "window_len": WINDOW, "horizon": HORIZON,
               "gbm_documented_baseline_w6_buy55": 0.589, "tickers": TICKERS}

    w6 = run_window(W6_START, W6_END, "W6", do_gbm=True)
    results["W6"] = w6

    # Pick the better W6 variant (per-ticker vs pooled LSTM) for OOS on W3.
    pt = w6.get("lstm_per_ticker_agg") or 0
    pl = (w6.get("pooled") or {}).get("agg_buy_hit_55") or 0
    better = "pooled" if pl > pt else "per_ticker"
    results["better_w6_variant"] = better
    results["better_w6_value"] = max(pt, pl)
    print(f"\n[DECISION] better W6 LSTM variant = {better} ({max(pt,pl):.4f})", flush=True)

    w3 = run_window(W3_START, W3_END, "W3", do_gbm=True)
    results["W3"] = w3

    # Decision logic
    gbm_w6 = w6.get("gbm_per_ticker_agg") or 0.589
    lstm_w6 = results["better_w6_value"]
    lstm_w3 = (w3.get("pooled") or {}).get("agg_buy_hit_55") if better == "pooled" else w3.get("lstm_per_ticker_agg")
    gbm_w3 = w3.get("gbm_per_ticker_agg") or 0
    lstm_w3 = lstm_w3 or 0

    beats_w6 = lstm_w6 > gbm_w6 and lstm_w6 > 0.589
    holds_w3 = lstm_w3 >= gbm_w3 and lstm_w3 >= 0.52
    decision = "SHIP" if (beats_w6 and holds_w3) else "NO-SHIP"

    results["decision"] = {
        "verdict": decision,
        "gbm_w6": round(gbm_w6, 4), "lstm_w6": round(lstm_w6, 4),
        "gbm_w3": round(gbm_w3, 4), "lstm_w3": round(lstm_w3, 4),
        "beats_w6": beats_w6, "holds_w3": holds_w3,
    }
    print(f"\n{'='*64}\n[VERDICT] {decision}  LSTM W6={lstm_w6:.4f} (GBM {gbm_w6:.4f}) | "
          f"LSTM W3={lstm_w3:.4f} (GBM {gbm_w3:.4f})\n{'='*64}", flush=True)

    (OUT / "exp216_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT/'exp216_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
