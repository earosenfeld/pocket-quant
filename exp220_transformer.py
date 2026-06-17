"""
exp220 — Transformer / temporal-fusion encoder vs GBM ceiling (58.9% W6 BUY@0.55)

Hypothesis: every prior architecture failed to beat the GBM ceiling — RF, LightGBM,
pooled cross-sectional (exp61), stacking (exp53/exp212 = LEAK), regime-MoE (exp218),
frac-diff (exp215), graph features (exp219), and an LSTM (exp216 = NO-SHIP). The last
major model class untried is the Transformer. Self-attention over a feature-time
sequence can in principle weight arbitrary past days non-recurrently (no vanishing
gradient, no fixed decay) — momentum buildup, vol clustering, regime transitions.
If attention captures structure trees + LSTMs missed, it could break 58.9%.

This is a deliberately rigorous one-shot test before concluding free-OHLCV is
exhausted. Protocol mirrors exp72 / exp142 / exp216 EXACTLY so numbers compare:
  - Same forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - Same W6 holdout 2022-04-01..2025-04-01, 12yr train lookback
  - Same 60-day sequence windows, structural embargo (no window crosses the
    train/test boundary), BUY@0.55 hit-rate + AUC metric
  - In-experiment GBM trained on identical samples (last timestep of each window)
    so Transformer-vs-GBM is apples-to-apples on the same N/labels.

Two variants: (1) per-ticker Transformer, (2) pooled Transformer (attention likes
more data). OOS: the better W6 variant is re-validated on W3 (2019-04..2022-04).

DECISION: SHIP if Transformer beats GBM on W6 AND holds on W3; else NO-SHIP
(attention doesn't help => strong evidence the ceiling is data-bound, not
model-bound — the binding constraint is free OHLCV, not the model family).

Backend: Keras 3.14 native MultiHeadAttention (TensorFlow, CPU). torch is not in
the venv; Keras MHA is a genuine self-attention encoder so no torch install needed.

Run: .venv/Scripts/python.exe exp220_transformer.py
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
from keras import layers, ops

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────

# Same 10 liquid long-history large-caps as exp216, for direct comparability.
TICKERS = ["AAPL", "MSFT", "JPM", "KO", "JNJ", "AMZN", "GOOGL", "NVDA", "XOM", "WMT"]

WINDOW = 60          # sequence length (trading days)
HORIZON = 20         # forward target horizon (matches production)
WARMUP_MONTHS = 14   # extra history fetched before window_start for SMA-200 warmup
LOOKBACK_YEARS = 12  # production train lookback (exp72 winner region)
RANDOM_STATE = 42

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

# Small transformer — tiny data overfits big models.
D_MODEL = 32
NUM_HEADS = 2
FF_DIM = 64
NUM_BLOCKS = 1
DROPOUT = 0.2

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)

keras.utils.set_random_seed(RANDOM_STATE)

# Memoize matrices — build_matrix is called twice per (ticker,window); avoid the
# redundant fetch+feature recompute.
_MATRIX_CACHE: dict = {}


# ── Data helpers (mirror exp216 / exp72) ────────────────────────────────────────

def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    key = (ticker, window_start, window_end)
    if key in _MATRIX_CACHE:
        return _MATRIX_CACHE[key]
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] build failed: {e}", flush=True)
        _MATRIX_CACHE[key] = None
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]  # last HORIZON rows: forward return not observable
    if len(feat) < WINDOW + 50:
        print(f"  [{ticker}] insufficient rows ({len(feat)}), skipping", flush=True)
        _MATRIX_CACHE[key] = None
        return None
    _MATRIX_CACHE[key] = feat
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


# ── Transformer encoder ─────────────────────────────────────────────────────────

def _encoder_block(x, d_model, num_heads, ff_dim, dropout):
    """Pre-norm transformer encoder block with residual connections."""
    # Self-attention sublayer
    attn = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=max(d_model // num_heads, 1), dropout=dropout
    )(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attn)
    # Position-wise feed-forward sublayer
    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dropout(dropout)(ff)
    ff = layers.Dense(d_model)(ff)
    x = layers.LayerNormalization(epsilon=1e-6)(x + ff)
    return x


def build_transformer(n_features: int) -> keras.Model:
    inp = layers.Input(shape=(WINDOW, n_features))
    # Project raw features into the model dimension.
    x = layers.Dense(D_MODEL)(inp)
    # Learned positional encoding added to projected features.
    positions = ops.arange(start=0, stop=WINDOW, step=1)
    pos_emb = layers.Embedding(input_dim=WINDOW, output_dim=D_MODEL)(positions)  # (WINDOW, D_MODEL)
    x = x + pos_emb  # broadcast over batch
    x = layers.Dropout(DROPOUT)(x)
    for _ in range(NUM_BLOCKS):
        x = _encoder_block(x, D_MODEL, NUM_HEADS, FF_DIM, DROPOUT)
    # Pool the attended sequence into a fixed vector.
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dropout(DROPOUT)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model


def train_transformer(X_tr, y_tr, n_features):
    """Train with a purged tail validation split (last 15% with a HORIZON-day gap)."""
    n = len(X_tr)
    val_n = max(int(n * 0.15), 50)
    gap = HORIZON  # embargo between train and val to avoid overlapping labels
    tr_end = n - val_n - gap
    if tr_end < 100:
        tr_end = n - val_n
    Xt, yt = X_tr[:tr_end], y_tr[:tr_end]
    Xv, yv = X_tr[n - val_n:], y_tr[n - val_n:]
    model = build_transformer(n_features)
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    pos = float(yt.mean()) or 0.5
    cw = {0: 1.0, 1: float((1 - pos) / max(pos, 1e-3))}
    model.fit(
        Xt, yt, validation_data=(Xv, yv),
        epochs=80, batch_size=64, verbose=0, callbacks=[es],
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

    # First pass: determine common feature columns across tickers.
    common_cols = None
    for tk in TICKERS:
        df_tr = build_matrix(tk, train_start, win_start)
        df_te = build_matrix(tk, win_start, win_end)
        if df_tr is None or df_te is None:
            continue
        cols = [c for c in feature_cols(df_tr) if c in feature_cols(df_te)]
        common_cols = cols if common_cols is None else [c for c in common_cols if c in cols]

    if not common_cols:
        return {"label": label, "error": "no common feature columns"}

    n_feat = len(common_cols)
    print(f"[{label}] {n_feat} common features", flush=True)

    per_ticker: dict[str, dict] = {}
    raw_train: dict = {}
    raw_test: dict = {}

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

        # ── Per-ticker Transformer ──
        lo, hi, sc = fit_scaler(X3_tr)
        Xtr_s = apply_scaler(X3_tr, lo, hi, sc)
        Xte_s = apply_scaler(X3_te, lo, hi, sc)
        model = train_transformer(Xtr_s, y_tr, n_feat)
        p_tf = model.predict(Xte_s, verbose=0).ravel()
        m_tf = metrics(y_te, p_tf)
        keras.backend.clear_session()

        rec = {"tf_per_ticker": m_tf}

        # ── In-experiment GBM on identical samples (last timestep of each window) ──
        if do_gbm:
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
        th = m_tf["buy_hit_55"]
        gh = rec.get("gbm_per_ticker", {}).get("buy_hit_55") if do_gbm else None
        print(f"  [{tk}] TF W{label} BUY@.55={th}(n={m_tf['buy_n_55']}) AUC={m_tf['auc']}"
              + (f" | GBM={gh}" if gh is not None else ""), flush=True)

    # ── Pooled Transformer: one model across all tickers ──
    pooled = None
    if raw_train:
        Xall = np.concatenate([raw_train[t][0] for t in raw_train], axis=0)
        yall = np.concatenate([raw_train[t][1] for t in raw_train], axis=0)
        lo, hi, sc = fit_scaler(Xall)
        Xall_s = apply_scaler(Xall, lo, hi, sc)
        rng = np.random.default_rng(RANDOM_STATE)
        perm = rng.permutation(len(Xall_s))
        pooled_model = train_transformer(Xall_s[perm], yall[perm], n_feat)
        pooled_pt = {}
        for tk in raw_test:
            X3_te, y_te = raw_test[tk]
            p = pooled_model.predict(apply_scaler(X3_te, lo, hi, sc), verbose=0).ravel()
            pooled_pt[tk] = metrics(y_te, p)
        keras.backend.clear_session()
        h, n = agg_hit55({t: {"m": pooled_pt[t]} for t in pooled_pt}, "m")
        pooled = {"per_ticker": pooled_pt, "agg_buy_hit_55": round(h, 4) if h else None, "agg_n": n}
        print(f"[{label}] POOLED TF agg BUY@.55={pooled['agg_buy_hit_55']} (n={n})", flush=True)

    tf_agg, tf_n = agg_hit55(per_ticker, "tf_per_ticker")
    gbm_agg, gbm_n = agg_hit55(per_ticker, "gbm_per_ticker") if do_gbm else (None, 0)
    print(f"[{label}] per-ticker TF agg BUY@.55={round(tf_agg,4) if tf_agg else None} (n={tf_n})"
          + (f" | GBM agg={round(gbm_agg,4) if gbm_agg else None} (n={gbm_n})" if do_gbm else ""), flush=True)

    return {
        "label": label,
        "window": [win_start, win_end],
        "train_start": train_start,
        "n_features": n_feat,
        "per_ticker": per_ticker,
        "tf_per_ticker_agg": round(tf_agg, 4) if tf_agg else None,
        "tf_per_ticker_n": tf_n,
        "gbm_per_ticker_agg": round(gbm_agg, 4) if gbm_agg else None,
        "gbm_per_ticker_n": gbm_n,
        "pooled": pooled,
    }


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    results = {
        "experiment": "exp220_transformer",
        "window_len": WINDOW, "horizon": HORIZON,
        "arch": {"d_model": D_MODEL, "num_heads": NUM_HEADS, "ff_dim": FF_DIM,
                 "num_blocks": NUM_BLOCKS, "dropout": DROPOUT},
        "gbm_documented_baseline_w6_buy55": 0.589,
        "tickers": TICKERS,
    }

    w6 = run_window(W6_START, W6_END, "W6", do_gbm=True)
    results["W6"] = w6

    # Pick the better W6 variant (per-ticker vs pooled Transformer) for OOS on W3.
    pt = w6.get("tf_per_ticker_agg") or 0
    pl = (w6.get("pooled") or {}).get("agg_buy_hit_55") or 0
    better = "pooled" if pl > pt else "per_ticker"
    results["better_w6_variant"] = better
    results["better_w6_value"] = max(pt, pl)
    print(f"\n[DECISION] better W6 TF variant = {better} ({max(pt,pl):.4f})", flush=True)

    w3 = run_window(W3_START, W3_END, "W3", do_gbm=True)
    results["W3"] = w3

    # Decision logic
    gbm_w6 = w6.get("gbm_per_ticker_agg") or 0.589
    tf_w6 = results["better_w6_value"]
    tf_w3 = (w3.get("pooled") or {}).get("agg_buy_hit_55") if better == "pooled" else w3.get("tf_per_ticker_agg")
    gbm_w3 = w3.get("gbm_per_ticker_agg") or 0
    tf_w3 = tf_w3 or 0

    beats_w6 = tf_w6 > gbm_w6 and tf_w6 > 0.589
    holds_w3 = tf_w3 >= gbm_w3 and tf_w3 >= 0.52
    decision = "SHIP" if (beats_w6 and holds_w3) else "NO-SHIP"

    results["decision"] = {
        "verdict": decision,
        "gbm_w6": round(gbm_w6, 4), "tf_w6": round(tf_w6, 4),
        "gbm_w3": round(gbm_w3, 4), "tf_w3": round(tf_w3, 4),
        "beats_w6": beats_w6, "holds_w3": holds_w3,
    }
    print(f"\n{'='*64}\n[VERDICT] {decision}  TF W6={tf_w6:.4f} (GBM {gbm_w6:.4f}) | "
          f"TF W3={tf_w3:.4f} (GBM {gbm_w3:.4f})\n{'='*64}", flush=True)

    (OUT / "exp220_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT/'exp220_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
