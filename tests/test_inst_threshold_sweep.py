"""Smoke tests for inst_supports_buy_threshold knob plumbing.

Direct-unit tests of `_replay_buy_decision` — verifies the threshold:
1. is consumed end-to-end (different decisions for different thresholds);
2. lower threshold lets weaker inst_score values BUY;
3. higher threshold rejects more weak inst_score values;
4. the recovery override (`effective_inst_threshold`) bypasses the config knob.

These avoid running a full strategy_backtest (slow + needs SEC EDGAR network).
The end-to-end sweep `exp_inst_threshold_sweep.py` covers the full pipeline.
"""
from __future__ import annotations

import pytest

from strategy_backtest import BacktestConfig, _replay_buy_decision


def _cfg(inst_threshold: float, **overrides) -> BacktestConfig:
    base = dict(
        start_date="2022-01-01",
        end_date="2022-02-01",
        universe=["AAPL"],
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        enable_crash_filter=True,
        enable_earnings_filter=False,
        enable_etf_routing=False,
        enable_pead_gate=False,
        enable_13f=True,
        inst_supports_buy_threshold=inst_threshold,
        crash_filter_threshold=65.0,
    )
    base.update(overrides)
    return BacktestConfig(**base)


def _decide(cfg: BacktestConfig, inst_score: float, **overrides):
    kwargs = dict(
        ticker="AAPL",
        price_features={},
        composite_score=50.0,
        inst_score=inst_score,
        crash_score=30.0,
        days_to_earnings=None,
        ml_prob=0.50,
        config=cfg,
    )
    kwargs.update(overrides)
    return _replay_buy_decision(**kwargs)


# 1. Plumbing — threshold knob actually affects the decision.
def test_threshold_knob_plumbed_end_to_end():
    # inst_score = 0.025 — between 0.02 and 0.03 thresholds
    sig_lo, _ = _decide(_cfg(0.020), inst_score=0.025)
    sig_hi, _ = _decide(_cfg(0.030), inst_score=0.025)
    assert sig_lo == "BUY", "thr=0.020 should BUY on inst_score=0.025"
    assert sig_hi == "HOLD", "thr=0.030 should HOLD on inst_score=0.025"


# 2. Lower threshold ⇒ more permissive (weaker inst_score still BUYs).
@pytest.mark.parametrize("inst_score", [0.021, 0.025, 0.029])
def test_lower_threshold_admits_weak_inst_score(inst_score):
    sig, _ = _decide(_cfg(0.020), inst_score=inst_score)
    assert sig == "BUY"


# 3. Higher threshold ⇒ rejects weak inst_score.
@pytest.mark.parametrize("inst_score", [0.031, 0.035, 0.045])
def test_higher_threshold_rejects_weak_inst_score(inst_score):
    sig, _ = _decide(_cfg(0.050), inst_score=inst_score)
    assert sig == "HOLD"


# 4. At-threshold is strict > (not >=), per code (inst_score > inst_threshold).
def test_threshold_is_strict_greater_than():
    # inst_score exactly equal to threshold should NOT BUY
    sig, _ = _decide(_cfg(0.030), inst_score=0.030)
    assert sig == "HOLD"
    # Tiny epsilon above does BUY
    sig, _ = _decide(_cfg(0.030), inst_score=0.0301)
    assert sig == "BUY"


# 5. Recovery override path (`effective_inst_threshold`) bypasses config knob.
def test_recovery_override_lowers_bar():
    cfg = _cfg(0.030)
    # inst_score=0.025 — would HOLD with cfg.threshold=0.030
    sig_normal, _ = _decide(cfg, inst_score=0.025)
    assert sig_normal == "HOLD"
    # ... but BUYs when recovery override drops bar to 0.020
    sig_recovery, reason = _decide(cfg, inst_score=0.025, effective_inst_threshold=0.020)
    assert sig_recovery == "BUY"
    assert reason.endswith("_recovery"), f"recovery-tag missing in: {reason}"


# 6. Production default is exactly 0.03 (regression-guards exp8/exp11 winner).
def test_production_default_threshold_is_0p03():
    cfg = BacktestConfig(
        start_date="2022-01-01",
        end_date="2022-02-01",
        universe=["AAPL"],
    )
    assert cfg.inst_supports_buy_threshold == 0.03


# 7. Monotonicity at the decision-engine level: as threshold rises across
# 0.020..0.050, the count of inst_score values that BUY is non-increasing.
def test_buy_admission_count_monotone_nonincreasing_in_threshold():
    test_scores = [0.018, 0.022, 0.028, 0.032, 0.038, 0.045, 0.055]
    thresholds = [0.020, 0.025, 0.030, 0.035, 0.040, 0.050]
    counts = []
    for thr in thresholds:
        cfg = _cfg(thr)
        c = sum(1 for s in test_scores if _decide(cfg, inst_score=s)[0] == "BUY")
        counts.append(c)
    for a, b in zip(counts, counts[1:]):
        assert a >= b, f"BUY count not monotone non-increasing across thresholds: {counts}"
    assert counts[0] > counts[-1], (
        f"BUY count should drop strictly between extreme thresholds, got {counts}"
    )
