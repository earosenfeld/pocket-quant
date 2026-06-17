"""
Multi-horizon ML predictions: parallel 5d-horizon model alongside the 20d champion.

The 20d model is production (gates SELL path, 58.9% W6 BUY@0.55 champion).
The 5d model is informational — matches the horizon live_signal_tracker.py measures,
enabling apples-to-apples comparison of live BUY hit rate vs backtest baseline.

Models saved to: models/<ticker>_5d.joblib (5d) vs models/<ticker>/ensemble/ (20d).
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import build_feature_matrix, get_feature_columns
from model import PurgedTimeSeriesSplit

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")
HORIZON_5D = 5
EMBARGO_5D = 5     # embargo scales with horizon (5d horizon → 5d embargo)
EMBARGO_20D = 20   # production 20d model uses embargo=20


def _5d_model_path(ticker: str) -> Path:
    return MODELS_DIR / f"{ticker.replace('^', 'IDX_')}_5d.joblib"


def train_5d_model(
    ticker: str,
    start: str,
    end: str,
    use_cache: bool = True,
) -> bool:
    """Train a 5d-horizon GradientBoostingClassifier for a single ticker.

    Same features as 20d model; PurgedTimeSeriesSplit with embargo=5 (not 20).
    Isotonic calibration applied. Saved to models/<ticker>_5d.joblib.

    Returns True on success, False on failure.
    """
    try:
        logger.info("[TRAIN-5D] %s", ticker)
        df = build_feature_matrix(ticker, start, end, use_cache=use_cache, horizon=HORIZON_5D)
        if df.empty or len(df) < 100:
            logger.warning("[TRAIN-5D] %s — insufficient data (%d rows)", ticker, len(df))
            return False

        feature_cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime")]
        X = df[feature_cols].values.astype(np.float64)
        y = df["Target"].values.astype(np.float64)

        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Winsorize at 1%/99% on training set
        winsor_lo = np.percentile(X_train, 1.0, axis=0)
        winsor_hi = np.percentile(X_train, 99.0, axis=0)
        X_train_w = np.clip(X_train, winsor_lo, winsor_hi)
        X_test_w = np.clip(X_test, winsor_lo, winsor_hi)

        scaler = RobustScaler()
        X_train_s = scaler.fit_transform(X_train_w)
        X_test_s = scaler.transform(X_test_w)

        from data_pipeline import load_per_ticker_hp
        _hp = load_per_ticker_hp(ticker)
        gbm = GradientBoostingClassifier(
            n_estimators=_hp.get("n_estimators", 200),
            max_depth=_hp.get("max_depth", 3),
            learning_rate=_hp.get("learning_rate", 0.1),
            min_samples_split=_hp.get("min_samples_split", 2),
            min_samples_leaf=_hp.get("min_samples_leaf", 15),
            subsample=_hp.get("subsample", 1.0),
            random_state=42,
        )

        tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=EMBARGO_5D)
        gbm.fit(X_train_s, y_train)

        train_probs = gbm.predict_proba(X_train_s)[:, 1]
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(train_probs, y_train)

        test_probs_raw = gbm.predict_proba(X_test_s)[:, 1]
        try:
            auc = roc_auc_score(y_test, test_probs_raw)
        except ValueError:
            auc = float("nan")

        logger.info("[TRAIN-5D] %s — AUC=%.4f, train=%d, test=%d",
                    ticker, auc, len(X_train), len(X_test))

        payload = {
            "gbm": gbm,
            "scaler": scaler,
            "calibrator": calibrator,
            "winsor_lo": winsor_lo,
            "winsor_hi": winsor_hi,
            "feature_cols": feature_cols,
            "horizon": HORIZON_5D,
            "embargo": EMBARGO_5D,
            "auc": auc,
        }
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(payload, _5d_model_path(ticker))
        logger.info("[TRAIN-5D] %s — saved to %s", ticker, _5d_model_path(ticker))
        return True

    except Exception as e:
        logger.error("[TRAIN-5D] %s failed: %s", ticker, e)
        return False


def load_5d_model(ticker: str) -> Optional[dict]:
    """Load the saved 5d model payload dict, or None if not found."""
    path = _5d_model_path(ticker)
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        logger.warning("[LOAD-5D] %s — failed: %s", ticker, e)
        return None


def predict_5d(ticker: str, df: pd.DataFrame) -> Optional[float]:
    """Return calibrated P(top-half 5d Sharpe) for the most recent row.

    Returns a probability in [0, 1], or None if model unavailable.
    """
    payload = load_5d_model(ticker)
    if payload is None:
        return None

    feature_cols = payload["feature_cols"]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        logger.warning("[PRED-5D] %s — missing features: %s", ticker, missing[:5])
        return None

    try:
        X = df[feature_cols].values.astype(np.float64)
        X = np.clip(X, payload["winsor_lo"], payload["winsor_hi"])
        X = payload["scaler"].transform(X)
        raw_prob = payload["gbm"].predict_proba(X)[-1, 1]
        cal_prob = float(payload["calibrator"].predict([raw_prob])[0])
        return cal_prob
    except Exception as e:
        logger.warning("[PRED-5D] %s — prediction failed: %s", ticker, e)
        return None
