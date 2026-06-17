"""Tests for portfolio_optimizer.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import portfolio_optimizer as po


def _make_returns(seed: int = 0, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    # Three uncorrelated daily-return streams with distinct mu/sigma.
    a = rng.normal(0.0008, 0.010, n)
    b = rng.normal(0.0003, 0.006, n)
    c = rng.normal(0.0002, 0.012, n)
    return pd.DataFrame(
        {"production": a, "form4_sleeve": b, "spy_buyhold": c}, index=dates
    )


def _equity_from_returns(rets: pd.Series, start: float = 100_000.0) -> pd.DataFrame:
    return (1.0 + rets).cumprod().mul(start).to_frame("equity")


def _build_inputs(tmp_path: Path, seed: int = 0, n: int = 400) -> po.OptimizerInputs:
    rets = _make_returns(seed=seed, n=n)
    prod_path = tmp_path / "prod.parquet"
    sleeve_path = tmp_path / "sleeve.parquet"
    spy_path = tmp_path / "spy.parquet"
    _equity_from_returns(rets["production"]).to_parquet(prod_path)
    _equity_from_returns(rets["form4_sleeve"]).to_parquet(sleeve_path)
    spy = (1.0 + rets["spy_buyhold"]).cumprod().mul(400.0)
    spy.to_frame("SPY").to_parquet(spy_path)
    return po.OptimizerInputs(
        production_path=prod_path, sleeve_path=sleeve_path, spy_path=spy_path,
    )


def test_load_returns_shapes_and_columns(tmp_path):
    inp = _build_inputs(tmp_path)
    rets = po.load_returns(inp)
    assert list(rets.columns) == list(po.STRATEGY_LABELS)
    assert rets.notna().all().all()
    # one pct_change is dropped + one warm-up zero row may be dropped
    assert len(rets) >= 390


def test_compute_moments_annualized(tmp_path):
    inp = _build_inputs(tmp_path)
    rets = po.load_returns(inp)
    mean_d, cov_d = po.compute_moments(rets, annualize=False)
    mean_a, cov_a = po.compute_moments(rets, annualize=True)
    assert np.allclose(mean_a.values, mean_d.values * po.TRADING_DAYS)
    assert np.allclose(cov_a.values, cov_d.values * po.TRADING_DAYS)


def test_compute_moments_rejects_empty():
    empty = pd.DataFrame(columns=list(po.STRATEGY_LABELS))
    with pytest.raises(ValueError):
        po.compute_moments(empty)


def test_max_sharpe_weights_simplex(tmp_path):
    inp = _build_inputs(tmp_path)
    rets = po.load_returns(inp)
    mean, cov = po.compute_moments(rets)
    res = po.optimize_max_sharpe(mean, cov)
    w = res["weights"].to_numpy()
    assert res["success"]
    assert pytest.approx(w.sum(), abs=1e-6) == 1.0
    assert (w >= -1e-8).all()
    assert (w <= 1.0 + 1e-8).all()
    assert res["sharpe"] > 0


def test_max_sharpe_respects_weight_cap(tmp_path):
    inp = _build_inputs(tmp_path)
    rets = po.load_returns(inp)
    mean, cov = po.compute_moments(rets)
    res = po.optimize_max_sharpe(mean, cov, weight_cap=0.5)
    w = res["weights"].to_numpy()
    assert (w <= 0.5 + 1e-6).all()
    assert pytest.approx(w.sum(), abs=1e-6) == 1.0


def test_target_vol_binds_or_undershoots(tmp_path):
    inp = _build_inputs(tmp_path)
    rets = po.load_returns(inp)
    mean, cov = po.compute_moments(rets)
    target = 0.08
    res = po.optimize_target_vol(mean, cov, target)
    # vol must not exceed target (up to numerical slack)
    assert res["expected_vol"] <= target + 1e-4
    assert pytest.approx(res["weights"].sum(), abs=1e-6) == 1.0


def test_target_vol_rejects_nonpositive(tmp_path):
    inp = _build_inputs(tmp_path)
    rets = po.load_returns(inp)
    mean, cov = po.compute_moments(rets)
    with pytest.raises(ValueError):
        po.optimize_target_vol(mean, cov, 0.0)


def test_efficient_frontier_monotone_return(tmp_path):
    inp = _build_inputs(tmp_path)
    rets = po.load_returns(inp)
    mean, cov = po.compute_moments(rets)
    frontier = po.efficient_frontier(mean, cov, [0.05, 0.08, 0.12, 0.20])
    rets_seq = [r["expected_return"] for r in frontier]
    # As the vol budget grows, achievable return should not decrease.
    for prev, nxt in zip(rets_seq, rets_seq[1:]):
        assert nxt >= prev - 1e-6


def test_sensitivity_returns_weight_frame(tmp_path):
    inp = _build_inputs(tmp_path)
    rets = po.load_returns(inp)
    df = po.sensitivity_analysis(rets, vol_target=0.10, n_iter=5, block_size=21)
    assert list(df.columns) == list(po.STRATEGY_LABELS)
    assert len(df) >= 1
    row_sums = df.sum(axis=1).to_numpy()
    assert np.allclose(row_sums, 1.0, atol=1e-4)


def test_run_writes_ascii_report(tmp_path):
    inp = _build_inputs(tmp_path)
    report_path = tmp_path / "report.md"
    result = po.run(
        inputs=inp,
        vol_targets=(0.08, 0.12),
        report_path=report_path,
        sensitivity_iters=3,
    )
    assert report_path.exists()
    text = report_path.read_text(encoding="ascii")
    assert "Multi-Strategy Portfolio Optimizer" in text
    assert "Tangency (max-Sharpe) portfolio" in text
    assert "Efficient frontier" in text
    # ASCII-clean
    text.encode("ascii")
    assert result["max_sharpe"]["sharpe"] >= 0
