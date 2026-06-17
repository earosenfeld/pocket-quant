"""Tests for live_calibration.py"""

import json
import pathlib
import tempfile

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_perf_json(raw_signals: list[dict]) -> str:
    return json.dumps({"raw_signals": raw_signals})


def _make_temp_perf(tmp_path: pathlib.Path, raw_signals: list[dict]) -> pathlib.Path:
    p = tmp_path / "live_signal_performance.json"
    p.write_text(_make_perf_json(raw_signals), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Test: handles n=0 gracefully (no-op, no crash)
# ---------------------------------------------------------------------------

class TestN0Graceful:
    def test_empty_perf_file(self, tmp_path):
        """No raw_signals → writes calibration JSON with n_samples=0, no crash."""
        from live_calibration import fit_live_calibration

        perf = _make_temp_perf(tmp_path, [])
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        assert result["n_samples"] == 0
        assert result["brier_score"] is None
        assert result["reliability_table"] == []
        assert result["isotonic_curve_points"] == []
        assert "fit_timestamp" in result
        assert calib.exists()
        assert not pkl.exists()  # should NOT be created for n=0

    def test_missing_perf_file(self, tmp_path):
        """Missing file → returns n_samples=0, no crash."""
        from live_calibration import fit_live_calibration

        perf = tmp_path / "nonexistent.json"
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        assert result["n_samples"] == 0
        assert not pkl.exists()

    def test_signals_with_no_5d_return(self, tmp_path):
        """Signals without return_5d (future-dated) → effectively n=0."""
        from live_calibration import fit_live_calibration

        raw = [
            {"confidence_pct": 65.0, "return_5d": None},
            {"confidence_pct": 70.0, "return_5d": None},
        ]
        perf = _make_temp_perf(tmp_path, raw)
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        assert result["n_samples"] == 0


# ---------------------------------------------------------------------------
# Test: monotonic isotonic curve on well-calibrated synthetic data
# ---------------------------------------------------------------------------

class TestMonotonicCurve:
    def _make_calibrated_signals(self, n_per_bucket: int = 20) -> list[dict]:
        """
        Synthetic well-calibrated data: at confidence_pct=60 → ~60% hit, etc.
        Uses a simple binomial draw via deterministic alternating sequence.
        """
        import random
        random.seed(42)
        records = []
        for conf in [55, 60, 65, 70, 75]:
            for _ in range(n_per_bucket):
                hit = 1 if random.random() < conf / 100 else 0
                records.append({
                    "confidence_pct": float(conf),
                    "return_5d": 0.01 if hit else -0.01,
                })
        return records

    def test_curve_is_monotone_non_decreasing(self, tmp_path):
        """Isotonic regression must produce a non-decreasing curve."""
        from live_calibration import fit_live_calibration

        raw = self._make_calibrated_signals(n_per_bucket=30)
        perf = _make_temp_perf(tmp_path, raw)
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        pts = result["isotonic_curve_points"]
        assert len(pts) > 1
        for i in range(1, len(pts)):
            assert pts[i]["predicted_prob"] >= pts[i - 1]["predicted_prob"] - 1e-9, (
                f"Curve not monotone at index {i}: "
                f"{pts[i-1]['predicted_prob']} → {pts[i]['predicted_prob']}"
            )

    def test_brier_score_reasonable(self, tmp_path):
        """Brier score on well-calibrated data should be < 0.30."""
        from live_calibration import fit_live_calibration

        raw = self._make_calibrated_signals(n_per_bucket=50)
        perf = _make_temp_perf(tmp_path, raw)
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        assert result["brier_score"] is not None
        assert result["brier_score"] < 0.30


# ---------------------------------------------------------------------------
# Test: output file has required keys
# ---------------------------------------------------------------------------

class TestOutputSchema:
    REQUIRED_KEYS = {
        "n_samples",
        "brier_score",
        "reliability_table",
        "isotonic_curve_points",
        "fit_timestamp",
    }

    def test_json_has_required_keys_nonempty(self, tmp_path):
        """With valid signals, output JSON has all required top-level keys."""
        from live_calibration import fit_live_calibration

        raw = [
            {"confidence_pct": 62.0, "return_5d": 0.01},
            {"confidence_pct": 68.0, "return_5d": -0.02},
            {"confidence_pct": 71.0, "return_5d": 0.03},
            {"confidence_pct": 74.0, "return_5d": 0.01},
            {"confidence_pct": 65.0, "return_5d": -0.01},
        ]
        perf = _make_temp_perf(tmp_path, raw)
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        assert self.REQUIRED_KEYS.issubset(result.keys())

        # Verify written JSON also has the keys
        on_disk = json.loads(calib.read_text(encoding="utf-8"))
        assert self.REQUIRED_KEYS.issubset(on_disk.keys())

    def test_json_has_required_keys_empty(self, tmp_path):
        """Even with n=0, output JSON has all required keys."""
        from live_calibration import fit_live_calibration

        perf = _make_temp_perf(tmp_path, [])
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_reliability_table_structure(self, tmp_path):
        """reliability_table entries have the right shape."""
        from live_calibration import fit_live_calibration

        raw = [
            {"confidence_pct": 63.0, "return_5d": 0.01},
            {"confidence_pct": 67.0, "return_5d": -0.01},
        ]
        perf = _make_temp_perf(tmp_path, raw)
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        table = result["reliability_table"]
        assert isinstance(table, list)
        for row in table:
            for key in ("decile", "conf_lo", "conf_hi", "n", "actual_hit_rate"):
                assert key in row, f"Missing key '{key}' in row: {row}"

    def test_isotonic_curve_points_structure(self, tmp_path):
        """isotonic_curve_points entries have confidence_pct + predicted_prob."""
        from live_calibration import fit_live_calibration

        raw = [{"confidence_pct": float(c), "return_5d": 0.01 if i % 2 == 0 else -0.01}
               for i, c in enumerate(range(60, 80))]
        perf = _make_temp_perf(tmp_path, raw)
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        result = fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        for pt in result["isotonic_curve_points"]:
            assert "confidence_pct" in pt
            assert "predicted_prob" in pt
            assert 0.0 <= pt["predicted_prob"] <= 1.0


# ---------------------------------------------------------------------------
# Test: pickle saved when n_samples >= 100
# ---------------------------------------------------------------------------

class TestPickle:
    def test_pickle_saved_at_100(self, tmp_path):
        """Pickle written when exactly 100 samples present."""
        from live_calibration import fit_live_calibration, load_live_calibrator

        raw = [{"confidence_pct": 60.0 + (i % 20), "return_5d": 0.01 if i % 2 == 0 else -0.01}
               for i in range(100)]
        perf = _make_temp_perf(tmp_path, raw)
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        assert pkl.exists()
        calibrator = load_live_calibrator(pkl)
        assert calibrator is not None
        # Should be usable for prediction
        preds = calibrator.predict([60.0, 70.0, 80.0])
        assert len(preds) == 3

    def test_no_pickle_below_100(self, tmp_path):
        """Pickle NOT written when fewer than 100 samples."""
        from live_calibration import fit_live_calibration

        raw = [{"confidence_pct": 65.0, "return_5d": 0.01 if i % 2 == 0 else -0.01}
               for i in range(99)]
        perf = _make_temp_perf(tmp_path, raw)
        calib = tmp_path / "live_calibration.json"
        pkl = tmp_path / "live_calibrator.pkl"

        fit_live_calibration(perf_path=perf, calib_path=calib, calibrator_pkl=pkl)

        assert not pkl.exists()
