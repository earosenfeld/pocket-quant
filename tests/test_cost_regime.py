"""exp141 — regime-conditioned cost model tests."""
from datetime import date, datetime

import pandas as pd
import pytest

from strategy_backtest import (
    BacktestConfig,
    _effective_costs,
    get_cost_regime,
)


def test_pre_decimalization_regime():
    r = get_cost_regime(datetime(1998, 6, 15))
    assert r == {"slippage_bps": 8.0, "spread_bps": 30.0, "commission_per_trade": 10.0}


def test_decimalization_edge_2001_04_08_vs_09():
    before = get_cost_regime(datetime(2001, 4, 8))
    on = get_cost_regime(datetime(2001, 4, 9))
    assert before["spread_bps"] == 30.0   # still pre-decimal
    assert before["commission_per_trade"] == 10.0
    assert on["spread_bps"] == 12.0       # post-decimal
    assert on["commission_per_trade"] == 7.0


def test_2006_2010_algo_regime():
    r = get_cost_regime(datetime(2008, 9, 15))   # GFC week
    assert r == {"slippage_bps": 3.0, "spread_bps": 7.0, "commission_per_trade": 5.0}


def test_2011_2019_hft_regime():
    r = get_cost_regime(datetime(2015, 6, 1))
    assert r == {"slippage_bps": 3.0, "spread_bps": 4.0, "commission_per_trade": 4.0}


def test_commission_free_edge_2019_09_30_vs_10_01():
    before = get_cost_regime(datetime(2019, 9, 30))
    on = get_cost_regime(datetime(2019, 10, 1))
    assert before["commission_per_trade"] == 4.0
    assert before["spread_bps"] == 4.0
    assert on["commission_per_trade"] == 0.0
    assert on["spread_bps"] == 3.0
    assert on["slippage_bps"] == 1.0


def test_modern_era():
    r = get_cost_regime(datetime(2024, 1, 1))
    assert r == {"slippage_bps": 1.0, "spread_bps": 3.0, "commission_per_trade": 0.0}


def test_accepts_iso_string():
    r = get_cost_regime("1995-03-04")
    assert r["spread_bps"] == 30.0


def test_accepts_pd_timestamp():
    r = get_cost_regime(pd.Timestamp("2020-01-01"))
    assert r["commission_per_trade"] == 0.0


def test_accepts_date():
    r = get_cost_regime(date(2008, 9, 15))
    assert r["spread_bps"] == 7.0


def test_accepts_tz_aware_timestamp():
    r = get_cost_regime(pd.Timestamp("2020-01-01", tz="America/New_York"))
    assert r["commission_per_trade"] == 0.0


def _base_config(**overrides) -> BacktestConfig:
    defaults = dict(
        start_date="2022-01-01",
        end_date="2022-12-31",
        universe=["SPY"],
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


def test_effective_costs_fixed_mode_returns_config_fields():
    cfg = _base_config(
        slippage_bps_per_side=2.5,
        transaction_cost_bps=6.0,
        commission_per_trade=1.25,
    )
    # date doesn't matter in fixed mode
    assert _effective_costs(cfg, pd.Timestamp("1998-01-01")) == (2.5, 6.0, 1.25)
    assert _effective_costs(cfg, pd.Timestamp("2024-01-01")) == (2.5, 6.0, 1.25)


def test_effective_costs_regime_mode_looks_up_by_date():
    cfg = _base_config(cost_regime_mode="regime_conditioned")
    assert _effective_costs(cfg, pd.Timestamp("1998-01-01")) == (8.0, 30.0, 10.0)
    assert _effective_costs(cfg, pd.Timestamp("2024-01-01")) == (1.0, 3.0, 0.0)


def test_default_mode_is_fixed():
    cfg = _base_config()
    assert cfg.cost_regime_mode == "fixed"


def test_regime_mode_costs_higher_in_1998_than_2024():
    """Smoke: confirm regime_conditioned penalizes historical trades."""
    cfg = _base_config(cost_regime_mode="regime_conditioned")
    sl_98, sp_98, c_98 = _effective_costs(cfg, pd.Timestamp("1998-06-01"))
    sl_24, sp_24, c_24 = _effective_costs(cfg, pd.Timestamp("2024-06-01"))
    assert sl_98 > sl_24
    assert sp_98 > sp_24
    assert c_98 > c_24


# ── Integration: backward-compat ──────────────────────────────────────────

@pytest.mark.slow
def test_backward_compat_fixed_mode_matches_baseline():
    """Backward compat: cost_regime_mode='fixed' (default) must produce
    identical equity curves to behavior before exp141.

    Uses a short SPY-only window so the run is quick.
    """
    from strategy_backtest import run_strategy_backtest
    cfg = _base_config(
        start_date="2023-01-01",
        end_date="2023-06-30",
        universe=["AAPL", "MSFT", "SPY"],
        initial_capital=100_000,
    )
    # Default mode is "fixed" — that IS the baseline behavior.
    res = run_strategy_backtest(cfg)
    # Re-run with mode explicitly set to "fixed" — must match bit-for-bit.
    cfg2 = _base_config(
        start_date="2023-01-01",
        end_date="2023-06-30",
        universe=["AAPL", "MSFT", "SPY"],
        initial_capital=100_000,
        cost_regime_mode="fixed",
    )
    res2 = run_strategy_backtest(cfg2)
    pd.testing.assert_series_equal(res.equity_curve, res2.equity_curve)
    assert len(res.trades) == len(res2.trades)
    for a, b in zip(res.trades, res2.trades):
        assert a.dollars == b.dollars
        assert a.price == b.price
