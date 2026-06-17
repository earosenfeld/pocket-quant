# -*- coding: utf-8 -*-
"""Tests for performance_attribution.py"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import performance_attribution as pa


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_buy_signal(
    date="2026-05-01",
    ticker="SPY",
    return_5d=0.02,
    inst_score=0.05,
    composite_score=60.0,
    confidence_pct=65.0,
    trailing_stop_status="SAFE",
    attribution=None,
):
    sig = {
        "date": date,
        "ticker": ticker,
        "signal": "BUY",
        "return_5d": return_5d,
        "return_20d": None,
        "inst_score": inst_score,
        "composite_score": composite_score,
        "confidence_pct": confidence_pct,
        "trailing_stop_status": trailing_stop_status,
    }
    if attribution is not None:
        sig["attribution"] = attribution
    return sig


def _make_spy_history():
    dates = pd.date_range("2024-01-01", periods=300, freq="B")
    spy_returns = pd.Series([0.001] * 300, index=dates)
    vix = pd.Series([15.0] * 300, index=dates)
    yc = pd.Series([0.5] * 300, index=dates)
    return {"spy_returns": spy_returns, "vix_history": vix, "yc_history": yc}


# ── regime_attribution ────────────────────────────────────────────────────────

class TestRegimeAttribution:
    def test_bull_calm_hit_rate_one(self):
        """10 BULL_CALM hits → hit_rate = 1.0"""
        signals = [_make_buy_signal(return_5d=0.01) for _ in range(10)]
        spy = _make_spy_history()
        with patch.object(pa, "_classify_regime_for_date", return_value="BULL_CALM"):
            result = pa.regime_attribution(signals, spy)
        assert "BULL_CALM" in result
        assert result["BULL_CALM"]["n"] == 10
        assert result["BULL_CALM"]["hit_rate"] == 1.0

    def test_bear_crisis_hit_rate_zero(self):
        """5 BEAR_CRISIS misses → hit_rate = 0.0"""
        signals = [_make_buy_signal(return_5d=-0.03) for _ in range(5)]
        spy = _make_spy_history()
        with patch.object(pa, "_classify_regime_for_date", return_value="BEAR_CRISIS"):
            result = pa.regime_attribution(signals, spy)
        assert "BEAR_CRISIS" in result
        assert result["BEAR_CRISIS"]["n"] == 5
        assert result["BEAR_CRISIS"]["hit_rate"] == 0.0

    def test_mixed_regimes_separated(self):
        """BULL_CALM and BEAR_CRISIS signals end up in separate buckets."""
        regimes_seq = ["BULL_CALM"] * 10 + ["BEAR_CRISIS"] * 5
        signals_bull = [_make_buy_signal(return_5d=0.02) for _ in range(10)]
        signals_bear = [_make_buy_signal(return_5d=-0.03) for _ in range(5)]
        all_signals = signals_bull + signals_bear

        call_count = [0]
        def fake_regime(date_str, spy_h, lookback_days=63):
            idx = call_count[0]
            call_count[0] += 1
            return regimes_seq[idx] if idx < len(regimes_seq) else "NEUTRAL"

        spy = _make_spy_history()
        with patch.object(pa, "_classify_regime_for_date", side_effect=fake_regime):
            result = pa.regime_attribution(all_signals, spy)

        assert result["BULL_CALM"]["n"] == 10
        assert result["BULL_CALM"]["hit_rate"] == 1.0
        assert result["BEAR_CRISIS"]["n"] == 5
        assert result["BEAR_CRISIS"]["hit_rate"] == 0.0

    def test_signals_without_returns_skipped(self):
        """Signals with return_5d=None are excluded."""
        signals = [_make_buy_signal(return_5d=None) for _ in range(5)]
        spy = _make_spy_history()
        with patch.object(pa, "_classify_regime_for_date", return_value="BULL_CALM"):
            result = pa.regime_attribution(signals, spy)
        assert result == {}

    def test_sell_signals_excluded(self):
        """Only BUY signals counted in regime attribution."""
        signals = [
            {"date": "2026-05-01", "ticker": "SPY", "signal": "SELL",
             "return_5d": -0.02, "return_20d": None},
        ]
        spy = _make_spy_history()
        result = pa.regime_attribution(signals, spy)
        assert result == {}

    def test_pnl_contribution_sums(self):
        """P&L contributions are meaningful (positive regime contributes positive pct)."""
        signals = [_make_buy_signal(return_5d=0.03) for _ in range(5)]
        spy = _make_spy_history()
        with patch.object(pa, "_classify_regime_for_date", return_value="BULL_CALM"):
            result = pa.regime_attribution(signals, spy)
        assert result["BULL_CALM"]["total_pnl_contribution_pct"] == 100.0

    def test_empty_signals_returns_empty_dict(self):
        """Empty input → empty dict (no crash)."""
        result = pa.regime_attribution([], _make_spy_history())
        assert result == {}


# ── layer_attribution ─────────────────────────────────────────────────────────

class TestLayerAttribution:
    def test_groups_by_primary_driver(self):
        """Signals with inst_score attribution end up in inst_score bucket."""
        attr = {"primary_driver": "inst_score", "inst_score_passed": True,
                "ml_supported": False, "composite_above_50": True}
        signals = [_make_buy_signal(return_5d=0.02, attribution=attr) for _ in range(6)]
        result = pa.layer_attribution(signals)
        assert "inst_score" in result
        assert result["inst_score"]["n"] == 6

    def test_derives_driver_when_no_attribution(self):
        """When attribution field is absent, re-derives from inst_score."""
        # inst_score=0.05 > 0.03 → primary_driver = inst_score
        signals = [_make_buy_signal(return_5d=0.02, inst_score=0.05) for _ in range(4)]
        result = pa.layer_attribution(signals)
        assert "inst_score" in result
        assert result["inst_score"]["n"] == 4

    def test_hit_rate_correct(self):
        """3 wins + 1 loss → hit_rate = 0.75"""
        attr = {"primary_driver": "ml_supported"}
        wins = [_make_buy_signal(return_5d=0.01, attribution=attr) for _ in range(3)]
        loss = [_make_buy_signal(return_5d=-0.01, attribution=attr)]
        result = pa.layer_attribution(wins + loss)
        assert result["ml_supported"]["hit_rate"] == pytest.approx(0.75)

    def test_multiple_layers_separated(self):
        """inst_score and ml_supported buckets are independent."""
        a1 = {"primary_driver": "inst_score"}
        a2 = {"primary_driver": "ml_supported"}
        sigs = (
            [_make_buy_signal(return_5d=0.01, attribution=a1) for _ in range(3)]
            + [_make_buy_signal(return_5d=-0.01, attribution=a2) for _ in range(2)]
        )
        result = pa.layer_attribution(sigs)
        assert result["inst_score"]["n"] == 3
        assert result["ml_supported"]["n"] == 2
        assert result["inst_score"]["hit_rate"] == 1.0
        assert result["ml_supported"]["hit_rate"] == 0.0

    def test_empty_signals_returns_empty_dict(self):
        assert pa.layer_attribution([]) == {}

    def test_signals_without_returns_excluded(self):
        attr = {"primary_driver": "inst_score"}
        signals = [_make_buy_signal(return_5d=None, attribution=attr) for _ in range(3)]
        assert pa.layer_attribution(signals) == {}


# ── regime_x_layer_matrix ─────────────────────────────────────────────────────

class TestRegimeXLayerMatrix:
    def test_returns_dataframe_with_regimes_as_rows(self):
        """Regimes appear as the index of the returned DataFrame."""
        signals = [_make_buy_signal(return_5d=0.02) for _ in range(5)]
        spy = _make_spy_history()
        with patch.object(pa, "_classify_regime_for_date", return_value="BULL_CALM"):
            df = pa.regime_x_layer_matrix(signals, spy)
        assert isinstance(df, pd.DataFrame)
        assert "BULL_CALM" in df.index

    def test_hit_rate_values_correct(self):
        """All wins → cell = 100.0"""
        attr = {"primary_driver": "inst_score"}
        signals = [_make_buy_signal(return_5d=0.02, attribution=attr) for _ in range(4)]
        spy = _make_spy_history()
        with patch.object(pa, "_classify_regime_for_date", return_value="BULL_CALM"):
            df = pa.regime_x_layer_matrix(signals, spy)
        assert df.loc["BULL_CALM", "inst_score"] == pytest.approx(100.0)

    def test_multiple_regime_rows(self):
        """Two distinct regimes produce two rows."""
        regimes_seq = ["BULL_CALM"] * 3 + ["BEAR_GRINDING"] * 3
        counter = [0]
        def fake_regime(d, s, lookback_days=63):
            i = counter[0]; counter[0] += 1
            return regimes_seq[i]

        signals = [_make_buy_signal(return_5d=0.02) for _ in range(6)]
        spy = _make_spy_history()
        with patch.object(pa, "_classify_regime_for_date", side_effect=fake_regime):
            df = pa.regime_x_layer_matrix(signals, spy)
        assert set(df.index) == {"BULL_CALM", "BEAR_GRINDING"}

    def test_empty_signals_returns_empty_df(self):
        df = pa.regime_x_layer_matrix([], spy_history=None)
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_no_spy_history_uses_empty_dict(self):
        """spy_history=None should not raise; falls back to empty dict."""
        signals = [_make_buy_signal(return_5d=0.01)]
        with patch.object(pa, "_classify_regime_for_date", return_value="NEUTRAL"):
            df = pa.regime_x_layer_matrix(signals, spy_history=None)
        assert isinstance(df, pd.DataFrame)


# ── compute_attribution_summary ───────────────────────────────────────────────

class TestComputeAttributionSummary:
    def test_writes_valid_json(self, tmp_path):
        """compute_attribution_summary writes valid output/performance_attribution.json."""
        out_file = tmp_path / "performance_attribution.json"

        with (
            patch.object(pa, "_load_full_signals_with_returns", return_value=[]),
            patch.object(pa, "_fetch_spy_history", return_value={}),
        ):
            result = pa.compute_attribution_summary(output_path=str(out_file))

        assert out_file.exists()
        loaded = json.loads(out_file.read_text())
        assert "regime_breakdown" in loaded
        assert "layer_breakdown" in loaded
        assert "regime_x_layer" in loaded
        assert "generated_at" in loaded

    def test_includes_alpha_decay_flag(self, tmp_path):
        """compute_attribution_summary result always includes alpha_decay_flag key."""
        out_file = tmp_path / "pa.json"
        with (
            patch.object(pa, "_load_full_signals_with_returns", return_value=[]),
            patch.object(pa, "_fetch_spy_history", return_value={}),
        ):
            result = pa.compute_attribution_summary(output_path=str(out_file))

        assert "alpha_decay_flag" in result
        assert "regime_drift_flag" in result
        # Defaults to False when strategy_health.json is absent or missing keys
        assert isinstance(result["alpha_decay_flag"], bool)
        assert isinstance(result["regime_drift_flag"], bool)

    def test_calibration_status_uncalibrated_when_few_signals(self, tmp_path):
        """calibration_status = UNCALIBRATED when fewer than 100 signals."""
        out_file = tmp_path / "pa.json"
        signals = [_make_buy_signal(return_5d=0.01) for _ in range(5)]

        with (
            patch.object(pa, "_load_full_signals_with_returns", return_value=signals),
            patch.object(pa, "_fetch_spy_history", return_value={}),
            patch.object(pa, "_classify_regime_for_date", return_value="BULL_CALM"),
        ):
            result = pa.compute_attribution_summary(output_path=str(out_file))

        assert "UNCALIBRATED" in result["calibration_status"]

    def test_empty_signals_gracefully_returns_empty_breakdowns(self, tmp_path):
        """Empty signals → breakdowns are empty dicts, no exception."""
        out_file = tmp_path / "pa.json"
        with (
            patch.object(pa, "_load_full_signals_with_returns", return_value=[]),
            patch.object(pa, "_fetch_spy_history", return_value={}),
        ):
            result = pa.compute_attribution_summary(output_path=str(out_file))

        assert result["regime_breakdown"] == {}
        assert result["layer_breakdown"] == {}
        assert result["regime_x_layer"] == {}


# ── internal helpers ──────────────────────────────────────────────────────────

class TestPickReturn:
    def test_prefers_5d(self):
        sig = {"return_5d": 0.05, "return_20d": 0.10}
        assert pa._pick_return(sig) == pytest.approx(0.05)

    def test_falls_back_to_20d(self):
        sig = {"return_5d": None, "return_20d": 0.10}
        assert pa._pick_return(sig) == pytest.approx(0.10)

    def test_none_when_both_absent(self):
        sig = {}
        assert pa._pick_return(sig) is None
