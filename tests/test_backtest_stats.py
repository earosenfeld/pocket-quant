"""Unit tests for backtest_stats — DSR and CSCV/PBO."""
import math

import numpy as np
import pytest

from backtest_stats import deflated_sharpe, combinatorially_symmetric_cv

TRADING_DAYS = 252
RNG = np.random.default_rng(0)


# ── deflated_sharpe ────────────────────────────────────────────────────────


def test_dsr_normal_returns_single_trial():
    """n_trials=1 collapses to standard SR test: SR*=0, z ~ SR*sqrt(T/252)."""
    sharpe, T = 1.5, 756  # 3 years
    res = deflated_sharpe(sharpe=sharpe, T=T, n_trials=1, skew=0.0, kurt=0.0)
    assert res["sr_star_ann"] == 0.0
    # z-stat ~ SR_daily * sqrt(T-1) for normal returns (skew=0, kurt_raw=3)
    sr_daily = sharpe / math.sqrt(TRADING_DAYS)
    expected_z = sr_daily * math.sqrt(T - 1)
    assert abs(res["dsr_z"] - expected_z) < 0.01


def test_dsr_no_edge_zero_sharpe():
    """SR=0 should give p_value~0.5 (no evidence for or against)."""
    res = deflated_sharpe(sharpe=0.0, T=504, n_trials=16, skew=0.0, kurt=0.0)
    # SR* > 0 when n_trials > 1, so z is negative and p_value > 0.5
    assert res["p_value"] > 0.5


def test_dsr_large_sharpe_significant():
    """Very high Sharpe over many periods should be significant even with n_trials=100."""
    res = deflated_sharpe(sharpe=3.0, T=1260, n_trials=100, skew=0.0, kurt=0.0)
    assert res["p_value"] < 0.05


def test_dsr_penalty_increases_with_n_trials():
    """More trials => higher SR* => higher p_value (harder to pass)."""
    base = dict(sharpe=1.5, T=756, skew=0.0, kurt=0.0)
    p_low = deflated_sharpe(n_trials=4, **base)["p_value"]
    p_high = deflated_sharpe(n_trials=64, **base)["p_value"]
    assert p_low < p_high


def test_dsr_negative_skew_raises_p():
    """Negative skew inflates denominator -> reduces z -> raises p when edge is positive.

    Use a clear positive-z scenario (SR=2.0, n_trials=4 so SR* << SR).
    """
    base = dict(sharpe=2.0, T=756, n_trials=4, kurt=0.0)
    p_neut = deflated_sharpe(skew=0.0, **base)["p_value"]
    p_neg = deflated_sharpe(skew=-1.0, **base)["p_value"]
    # Negative skew -> larger denominator -> smaller z -> harder to reject null
    assert p_neg > p_neut


def test_dsr_echoes_inputs():
    """Return dict echoes back all input parameters."""
    res = deflated_sharpe(sharpe=1.2, T=500, n_trials=16, skew=0.3, kurt=1.5)
    assert res["n_trials"] == 16
    assert res["T"] == 500
    assert abs(res["skew"] - 0.3) < 1e-6
    assert abs(res["kurt"] - 1.5) < 1e-6


def test_dsr_invalid_inputs():
    with pytest.raises(ValueError):
        deflated_sharpe(sharpe=1.0, T=1, n_trials=16, skew=0.0, kurt=0.0)  # T < 2
    with pytest.raises(ValueError):
        deflated_sharpe(sharpe=1.0, T=500, n_trials=0, skew=0.0, kurt=0.0)  # n_trials < 1


# ── combinatorially_symmetric_cv ──────────────────────────────────────────


def _make_returns(T: int, M: int, seed: int = 1) -> np.ndarray:
    """Random return matrix with one clearly dominant strategy."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 0.01, (T, M))
    # Strategy 0 gets a persistent edge
    base[:, 0] += 0.0008
    return base


def test_cscv_dominant_strategy_low_pbo():
    """One strategy with a very large persistent edge should yield PBO < 0.5."""
    rng_gen = np.random.default_rng(42)
    T, M = 2000, 20
    mat = rng_gen.normal(0.0, 0.01, (T, M))
    mat[:, 0] += 0.003  # strong persistent daily edge for strategy 0
    res = combinatorially_symmetric_cv(mat, num_partitions=10, rng=np.random.default_rng(0))
    assert 0.0 <= res["pbo"] <= 1.0
    assert res["pbo"] < 0.5, f"Expected PBO < 0.5 for dominant strategy, got {res['pbo']}"


def test_cscv_random_strategies_high_pbo():
    """Noise-only strategies (no edge) should yield PBO near 0.5."""
    rng = np.random.default_rng(99)
    mat = rng.normal(0.0, 0.01, (500, 10))
    res = combinatorially_symmetric_cv(mat, num_partitions=10, rng=np.random.default_rng(0))
    # No edge — PBO should be near 0.5 (± tolerance for finite sample)
    assert 0.2 <= res["pbo"] <= 0.8, f"Expected PBO near 0.5, got {res['pbo']}"


def test_cscv_output_keys():
    mat = _make_returns(T=400, M=6)
    res = combinatorially_symmetric_cv(mat, num_partitions=10)
    for key in ("pbo", "n_splits", "logit_mean", "logit_std", "m_strategies", "s_blocks"):
        assert key in res, f"Missing key: {key}"


def test_cscv_invalid_inputs():
    with pytest.raises(ValueError):
        combinatorially_symmetric_cv(np.random.default_rng(0).normal(size=(200, 1)))  # M < 2
    with pytest.raises(ValueError):
        combinatorially_symmetric_cv(np.random.default_rng(0).normal(size=(5, 5)), num_partitions=10)  # T < S
    with pytest.raises(ValueError):
        combinatorially_symmetric_cv(np.ones(200))  # 1D input fails ndim check
