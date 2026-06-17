"""
Tests for strategy_health alpha decay + regime drift extensions.
"""
import numpy as np
import pytest

from strategy_health import compute_alpha_decay, detect_regime_drift


# ---------------------------------------------------------------------------
# compute_alpha_decay
# ---------------------------------------------------------------------------

def _make_returns(n: int, daily_mean: float = 0.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(daily_mean, 0.01, n)


def _monotone_declining_alpha_series(lookback_weeks: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Portfolio returns that underperform SPY by an increasing margin each week."""
    n = lookback_weeks * 5
    spy = _make_returns(n, daily_mean=0.0005, seed=1)
    # Portfolio declines ~1pp/week vs SPY (0.2pp/day per week step, well below -0.5 threshold)
    port = spy.copy()
    for week in range(lookback_weeks):
        start = week * 5
        end = start + 5
        port[start:end] -= (week + 1) * 0.002
    return port, spy


def _flat_alpha_series(lookback_weeks: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Portfolio returns that track SPY closely (flat alpha)."""
    n = lookback_weeks * 5
    spy = _make_returns(n, daily_mean=0.0005, seed=2)
    # Portfolio matches SPY exactly
    port = spy.copy()
    return port, spy


class TestAlphaDecay:
    def test_decay_flag_true_on_monotone_decline(self):
        port, spy = _monotone_declining_alpha_series(lookback_weeks=8)
        result = compute_alpha_decay(port, spy, lookback_weeks=8)
        assert result["decay_flag"] is True, (
            f"Expected decay_flag=True, got slope={result['slope_per_week']}, "
            f"t_stat={result['t_stat']}"
        )

    def test_decay_flag_false_on_flat_alpha(self):
        port, spy = _flat_alpha_series(lookback_weeks=8)
        result = compute_alpha_decay(port, spy, lookback_weeks=8)
        assert result["decay_flag"] is False, (
            f"Expected decay_flag=False, got slope={result['slope_per_week']}, "
            f"t_stat={result['t_stat']}"
        )

    def test_insufficient_data_returns_flag_not_crash(self):
        # Only 5 days — not enough for 8 weeks
        port = np.array([0.001, -0.002, 0.003, -0.001, 0.002])
        spy = np.array([0.001, -0.001, 0.002, -0.001, 0.001])
        result = compute_alpha_decay(port, spy, lookback_weeks=8)
        assert result["insufficient_data"] is True
        assert result["decay_flag"] is False
        assert result["slope_per_week"] is None
        assert result["t_stat"] is None

    def test_exact_minimum_data_3_weeks(self):
        # 3 weeks = 15 trading days, minimum to fit (3 data points, dof=1)
        n = 15
        spy = _make_returns(n, daily_mean=0.0003, seed=5)
        port = spy - 0.002  # constant underperformance, no trend
        result = compute_alpha_decay(port, spy, lookback_weeks=3)
        assert result["insufficient_data"] is False
        assert isinstance(result["slope_per_week"], float)
        assert isinstance(result["t_stat"], float)

    def test_returns_correct_lookback_weeks_field(self):
        port, spy = _flat_alpha_series(lookback_weeks=6)
        result = compute_alpha_decay(port, spy, lookback_weeks=6)
        assert result["lookback_weeks"] == 6

    def test_mismatched_length_handles_gracefully(self):
        port = _make_returns(30, seed=10)
        spy = _make_returns(50, seed=11)  # longer spy array
        result = compute_alpha_decay(port, spy, lookback_weeks=4)
        assert isinstance(result, dict)
        assert "decay_flag" in result

    def test_slope_is_negative_for_declining_alpha(self):
        port, spy = _monotone_declining_alpha_series(lookback_weeks=8)
        result = compute_alpha_decay(port, spy, lookback_weeks=8)
        assert result["slope_per_week"] is not None
        # Synthetic series declines ~1pp/week; threshold is -0.5pp/week
        assert result["slope_per_week"] < -0.5, (
            f"Expected slope < -0.5pp/wk, got {result['slope_per_week']}"
        )


# ---------------------------------------------------------------------------
# detect_regime_drift
# ---------------------------------------------------------------------------

_TRAIN_MIN = {"vix": 9.1, "t10y3m": -1.67, "epu": 42.0, "hy": 2.47}
_TRAIN_MAX = {"vix": 85.47, "t10y3m": 4.04, "epu": 600.0, "hy": 12.0}


class TestRegimeDrift:
    def test_drift_flag_true_when_vix_exceeds_max(self):
        current = {"vix": 90.0, "t10y3m": 1.0, "epu": 100.0, "hy": 5.0}
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert result["drift_flag"] is True
        assert "vix" in result["out_of_range"]

    def test_drift_flag_false_when_all_within_range(self):
        current = {"vix": 20.0, "t10y3m": 1.5, "epu": 150.0, "hy": 4.5}
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert result["drift_flag"] is False
        assert result["out_of_range"] == []

    def test_vix_below_minimum_triggers_drift(self):
        current = {"vix": 5.0, "t10y3m": 1.0, "epu": 100.0, "hy": 5.0}
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert result["drift_flag"] is True
        assert "vix" in result["out_of_range"]

    def test_multiple_out_of_range_indicators(self):
        current = {"vix": 90.0, "t10y3m": 5.0, "epu": 100.0, "hy": 4.0}
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert result["drift_flag"] is True
        assert "vix" in result["out_of_range"]
        assert "t10y3m" in result["out_of_range"]

    def test_none_values_skipped_gracefully(self):
        current = {"vix": None, "t10y3m": 1.0, "epu": None, "hy": 5.0}
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert isinstance(result, dict)
        assert "drift_flag" in result
        assert result["drift_flag"] is False  # None values are not out-of-range

    def test_current_values_reflected_in_output(self):
        current = {"vix": 20.0, "t10y3m": 1.5, "epu": 150.0, "hy": 4.5}
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert result["current_values"]["vix"] == 20.0
        assert result["current_values"]["t10y3m"] == 1.5

    def test_training_ranges_in_output(self):
        current = {"vix": 20.0, "t10y3m": 1.5, "epu": 150.0, "hy": 4.5}
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert result["training_ranges"]["vix"]["min"] == 9.1
        assert result["training_ranges"]["vix"]["max"] == 85.47

    def test_boundary_values_not_out_of_range(self):
        # Exactly on the boundary should NOT trigger drift
        current = {
            "vix": _TRAIN_MAX["vix"],
            "t10y3m": _TRAIN_MIN["t10y3m"],
            "epu": _TRAIN_MAX["epu"],
            "hy": _TRAIN_MIN["hy"],
        }
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert result["drift_flag"] is False

    def test_hy_above_max_triggers_drift(self):
        current = {"vix": 20.0, "t10y3m": 1.0, "epu": 100.0, "hy": 15.0}
        result = detect_regime_drift(current, _TRAIN_MIN, _TRAIN_MAX)
        assert result["drift_flag"] is True
        assert "hy" in result["out_of_range"]
