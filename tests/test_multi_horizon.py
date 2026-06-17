"""Tests for multi-horizon ML predictions (5d alongside 20d champion)."""

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 600) -> pd.DataFrame:
    """Synthetic OHLCV with enough rows for all rolling windows (SMA200 needs 200+)."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = np.cumprod(1 + rng.normal(0.0002, 0.01, n)) * 100
    df = pd.DataFrame(
        {
            "Open": close * (1 + rng.uniform(-0.005, 0.005, n)),
            "High": close * (1 + rng.uniform(0.005, 0.015, n)),
            "Low":  close * (1 - rng.uniform(0.005, 0.015, n)),
            "Close": close,
            "Volume": rng.integers(1_000_000, 10_000_000, n).astype(float),
        },
        index=dates,
    )
    return df


# ── Test: 5d model uses embargo=5, not embargo=20 ────────────────────────────

def test_5d_model_uses_embargo_5():
    """PurgedTimeSeriesSplit for 5d model must use embargo=5."""
    from multi_horizon import EMBARGO_5D, HORIZON_5D
    assert HORIZON_5D == 5
    assert EMBARGO_5D == 5


def test_20d_ensemble_uses_embargo_20():
    """Ensemble CV in ensemble.py uses embargo=20 (20d production model)."""
    from multi_horizon import EMBARGO_20D
    assert EMBARGO_20D == 20


# ── Test: train_5d_model on synthetic data ────────────────────────────────────

def test_train_5d_model(tmp_path):
    """5d model trains and saves a joblib artifact with expected keys."""
    import multi_horizon as mh

    ohlcv = _make_ohlcv(600)

    with (
        patch.object(mh, "MODELS_DIR", tmp_path),
        patch("multi_horizon.build_feature_matrix") as mock_bfm,
    ):
        from data_pipeline import compute_features
        feat = compute_features(ohlcv, horizon=5)
        mock_bfm.return_value = feat

        ok = mh.train_5d_model("FAKE", "2020-01-01", "2022-06-01")

    assert ok, "train_5d_model should return True on success"
    model_file = tmp_path / "FAKE_5d.joblib"
    assert model_file.exists(), "5d model joblib should exist"

    import joblib
    payload = joblib.load(model_file)
    for key in ("gbm", "scaler", "calibrator", "winsor_lo", "winsor_hi", "feature_cols", "horizon", "embargo"):
        assert key in payload, f"payload missing key: {key}"
    assert payload["horizon"] == 5
    assert payload["embargo"] == 5


# ── Test: train_5d_model respects embargo parameter ──────────────────────────

def test_5d_model_embargo_in_payload(tmp_path):
    """Saved payload records embargo=5 (not 20)."""
    import multi_horizon as mh

    ohlcv = _make_ohlcv(600)

    with (
        patch.object(mh, "MODELS_DIR", tmp_path),
        patch("multi_horizon.build_feature_matrix") as mock_bfm,
    ):
        from data_pipeline import compute_features
        feat = compute_features(ohlcv, horizon=5)
        mock_bfm.return_value = feat
        mh.train_5d_model("FAKE", "2020-01-01", "2022-06-01")

    import joblib
    payload = joblib.load(tmp_path / "FAKE_5d.joblib")
    assert payload["embargo"] == 5, f"Expected embargo=5, got {payload['embargo']}"
    assert payload["embargo"] != 20, "5d model must NOT use 20d embargo"


# ── Test: predict_5d returns float in [0, 1] ─────────────────────────────────

def test_predict_5d_returns_probability(tmp_path):
    """predict_5d returns a calibrated probability in [0, 1]."""
    import multi_horizon as mh

    ohlcv = _make_ohlcv(600)

    with (
        patch.object(mh, "MODELS_DIR", tmp_path),
        patch("multi_horizon.build_feature_matrix") as mock_bfm,
    ):
        from data_pipeline import compute_features
        feat = compute_features(ohlcv, horizon=5)
        mock_bfm.return_value = feat
        mh.train_5d_model("FAKE", "2020-01-01", "2022-06-01")

    # predict on same feature df (horizon doesn't affect feature columns)
    from data_pipeline import compute_features
    feat20 = compute_features(ohlcv, horizon=20)  # 20d features — same columns
    with patch.object(mh, "MODELS_DIR", tmp_path):
        prob = mh.predict_5d("FAKE", feat20)

    assert prob is not None, "predict_5d should return a float, not None"
    assert 0.0 <= prob <= 1.0, f"Probability must be in [0,1], got {prob}"


# ── Test: predict_5d returns None when model absent ──────────────────────────

def test_predict_5d_returns_none_when_no_model(tmp_path):
    """predict_5d returns None gracefully when model file doesn't exist."""
    import multi_horizon as mh
    from data_pipeline import compute_features

    ohlcv = _make_ohlcv(300)
    feat = compute_features(ohlcv, horizon=20)

    with patch.object(mh, "MODELS_DIR", tmp_path):
        prob = mh.predict_5d("NOTRAINED", feat)

    assert prob is None


# ── Test: TickerSignal dataclass has 5d fields ───────────────────────────────

def test_ticker_signal_has_5d_fields():
    """TickerSignal should have optional ml_prob_5d and ml_confidence_5d_pct fields."""
    from runner import TickerSignal
    import dataclasses

    fields = {f.name: f for f in dataclasses.fields(TickerSignal)}
    assert "ml_prob_5d" in fields, "TickerSignal missing ml_prob_5d"
    assert "ml_confidence_5d_pct" in fields, "TickerSignal missing ml_confidence_5d_pct"
    # Both should default to None (optional)
    assert fields["ml_prob_5d"].default is None
    assert fields["ml_confidence_5d_pct"].default is None


# ── Test: signal payload serializes both fields ───────────────────────────────

def test_signal_payload_contains_both_horizons():
    """When ml_prob_5d is set, asdict(signal) includes both confidence fields."""
    from runner import TickerSignal
    from dataclasses import asdict

    sig = TickerSignal(
        ticker="AAPL",
        account="brokerage",
        account_label="Brokerage",
        signal="BUY",
        confidence_pct=62.5,       # 20d (production)
        current_price=180.0,
        stop_loss=170.0,
        take_profit=195.0,
        rationale="test",
        top_features=[],
        dollar_amount=1000.0,
        shares=5,
        position_pct=8.0,
        ml_prob_5d=0.58,
        ml_confidence_5d_pct=58.0,
    )

    d = asdict(sig)
    assert d["confidence_pct"] == 62.5, "20d confidence_pct should be present"
    assert d["ml_prob_5d"] == 0.58, "ml_prob_5d should be in serialized dict"
    assert d["ml_confidence_5d_pct"] == 58.0, "ml_confidence_5d_pct should be in serialized dict"


# ── Test: signal with no 5d model still serializes correctly ─────────────────

def test_signal_payload_without_5d():
    """TickerSignal with no 5d model (None defaults) serializes cleanly."""
    from runner import TickerSignal
    from dataclasses import asdict

    sig = TickerSignal(
        ticker="AAPL",
        account="brokerage",
        account_label="Brokerage",
        signal="HOLD",
        confidence_pct=51.0,
        current_price=180.0,
        stop_loss=170.0,
        take_profit=195.0,
        rationale="test",
        top_features=[],
        dollar_amount=0.0,
        shares=0,
        position_pct=0.0,
    )

    d = asdict(sig)
    assert d["ml_prob_5d"] is None
    assert d["ml_confidence_5d_pct"] is None
