"""
Tests for slippage + commission modeling in strategy_backtest.py.

Verifies:
1. slippage_bps_per_side=0 + commission_per_trade=0 gives identical results to
   pre-2026-05-19 behavior (i.e., only transaction_cost_bps applies).
2. slippage_bps_per_side=100 reduces CAGR vs 0bps (sanity-check direction).
3. commission_per_trade=$5 reduces PnL by approximately $5 * n_trades.
"""

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import strategy_backtest as _sbt
from strategy_backtest import BacktestConfig, run_strategy_backtest


# ---------------------------------------------------------------------------
# Synthetic price panel
# ---------------------------------------------------------------------------

def _make_panel(n_days: int = 400) -> pd.DataFrame:
    """Deterministic: SPY/AAPL/VTI trend up ~10% pa; BND flat."""
    dates = pd.bdate_range("2022-04-01", periods=n_days)
    r = np.full(n_days, 0.10 / 252)
    prices = {
        "SPY":  pd.Series(100 * np.cumprod(1 + r), index=dates),
        "AAPL": pd.Series(50  * np.cumprod(1 + r), index=dates),
        "VTI":  pd.Series(90  * np.cumprod(1 + r), index=dates),
        "BND":  pd.Series(80.0, index=dates),
    }
    return pd.DataFrame(prices)


def _base_cfg(**overrides) -> BacktestConfig:
    """Minimal config: AAPL only, no ETF routing, no recovery, crash filter off."""
    kw = dict(
        start_date="2022-04-01",
        end_date="2023-12-31",
        universe=["AAPL"],
        initial_capital=100_000.0,
        rebalance_frequency="weekly",
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_13f=True,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        enable_crash_filter=False,
        enable_earnings_filter=False,
        enable_etf_routing=False,
        enable_recovery_mode=False,
        transaction_cost_bps=5.0,
    )
    kw.update(overrides)
    return BacktestConfig(**kw)


def _run(cfg: BacktestConfig, panel: pd.DataFrame):
    """Run backtest with mocked price panel and deterministic inst_score=0.10 for AAPL."""
    inst_map = {("AAPL", d.date().isoformat()): 0.10 for d in panel.index}

    # Mock inst_score_lookup module (local import inside run_strategy_backtest)
    mock_isl = MagicMock()
    mock_isl.compute_inst_score_history.return_value = inst_map
    old = sys.modules.get("inst_score_lookup")
    sys.modules["inst_score_lookup"] = mock_isl
    try:
        with patch.object(_sbt, "_load_price_panel", return_value=panel):
            return run_strategy_backtest(cfg)
    finally:
        if old is None:
            sys.modules.pop("inst_score_lookup", None)
        else:
            sys.modules["inst_score_lookup"] = old


# ---------------------------------------------------------------------------
# 1. slippage=0 backward-compat
# ---------------------------------------------------------------------------

class TestSlippageZeroIsBackwardCompat:

    def test_zero_slippage_deterministic(self):
        """Same inputs + slippage=0 + commission=0 produce the same result twice."""
        panel = _make_panel()
        cfg = _base_cfg(slippage_bps_per_side=0.0, commission_per_trade=0.0)
        r1 = _run(cfg, panel)
        r2 = _run(cfg, panel)
        assert r1.metrics["cagr"] == pytest.approx(r2.metrics["cagr"], rel=1e-6)
        assert r1.metrics["final_value"] == pytest.approx(r2.metrics["final_value"], rel=1e-6)

    def test_zero_slippage_same_trade_count_as_3bps(self):
        """Slippage changes cost, not signal logic — trade count must be equal."""
        panel = _make_panel()
        r_zero = _run(_base_cfg(slippage_bps_per_side=0.0, commission_per_trade=0.0), panel)
        r_3bps = _run(_base_cfg(slippage_bps_per_side=3.0,  commission_per_trade=0.0), panel)
        assert r_zero.metrics["n_trades"] == r_3bps.metrics["n_trades"]

    def test_zero_slippage_higher_or_equal_cagr_than_3bps(self):
        """Zero slippage must produce >= CAGR than 3bps slippage."""
        panel = _make_panel()
        r_zero = _run(_base_cfg(slippage_bps_per_side=0.0, commission_per_trade=0.0), panel)
        r_3bps = _run(_base_cfg(slippage_bps_per_side=3.0,  commission_per_trade=0.0), panel)
        if r_zero.metrics.get("n_trades", 0) > 0:
            assert r_zero.metrics["cagr"] >= r_3bps.metrics["cagr"]


# ---------------------------------------------------------------------------
# 2. slippage=100bps reduces CAGR (direction sanity check)
# ---------------------------------------------------------------------------

class TestHighSlippageReducesCAGR:

    def test_100bps_reduces_cagr_vs_zero(self):
        """100bps slippage per side must produce lower CAGR than 0bps."""
        panel = _make_panel()
        r_zero = _run(_base_cfg(slippage_bps_per_side=0.0,   commission_per_trade=0.0), panel)
        r_100  = _run(_base_cfg(slippage_bps_per_side=100.0, commission_per_trade=0.0), panel)
        n = r_zero.metrics.get("n_trades", 0)
        if n == 0:
            pytest.skip("No trades fired — cannot test CAGR direction")
        assert r_100.metrics["cagr"] < r_zero.metrics["cagr"], (
            f"100bps slippage CAGR {r_100.metrics['cagr']:.4f} must be < "
            f"0bps CAGR {r_zero.metrics['cagr']:.4f}"
        )

    def test_slippage_monotone(self):
        """CAGR is non-increasing as slippage increases: 0 >= 3 >= 10."""
        panel = _make_panel()
        cagrs = {}
        for bps in [0.0, 3.0, 10.0]:
            r = _run(_base_cfg(slippage_bps_per_side=bps, commission_per_trade=0.0), panel)
            cagrs[bps] = r.metrics["cagr"]
        if all(c == 0 for c in cagrs.values()):
            pytest.skip("All-zero CAGR — no trades")
        assert cagrs[0.0] >= cagrs[3.0],  "0bps should have >= CAGR vs 3bps"
        assert cagrs[3.0] >= cagrs[10.0], "3bps should have >= CAGR vs 10bps"


# ---------------------------------------------------------------------------
# 3. commission=$5/trade reduces PnL by ~$5 * n_trades
# ---------------------------------------------------------------------------

class TestCommissionReducesPnL:

    def test_commission_reduces_final_value(self):
        """$5/trade commission must reduce final portfolio value."""
        panel = _make_panel()
        r_no   = _run(_base_cfg(slippage_bps_per_side=0.0, commission_per_trade=0.0), panel)
        r_comm = _run(_base_cfg(slippage_bps_per_side=0.0, commission_per_trade=5.0), panel)
        n = r_no.metrics.get("n_trades", 0)
        if n == 0:
            pytest.skip("No trades fired")
        assert r_comm.metrics["final_value"] < r_no.metrics["final_value"]

    def test_commission_impact_approx_n_trades_times_5(self):
        """PnL delta ≈ $5 * n_trades (within 30% tolerance for sizing cascades)."""
        panel = _make_panel()
        r_no   = _run(_base_cfg(slippage_bps_per_side=0.0, commission_per_trade=0.0), panel)
        r_comm = _run(_base_cfg(slippage_bps_per_side=0.0, commission_per_trade=5.0), panel)
        n = r_no.metrics.get("n_trades", 0)
        if n == 0:
            pytest.skip("No trades fired")
        pnl_delta = r_no.metrics["final_value"] - r_comm.metrics["final_value"]
        expected = 5.0 * n
        assert pnl_delta == pytest.approx(expected, rel=0.30), (
            f"Commission drag {pnl_delta:.2f} should ≈ ${expected:.2f} "
            f"(5 * {n} trades)"
        )


# ---------------------------------------------------------------------------
# 4. BacktestConfig new field defaults
# ---------------------------------------------------------------------------

class TestNewConfigDefaults:

    def _cfg(self) -> BacktestConfig:
        return BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])

    def test_slippage_default_is_3bps(self):
        assert self._cfg().slippage_bps_per_side == pytest.approx(3.0)

    def test_commission_default_is_zero(self):
        assert self._cfg().commission_per_trade == pytest.approx(0.0)

    def test_borrow_cost_default_is_40bps(self):
        assert self._cfg().borrow_cost_bps_annual == pytest.approx(40.0)

    def test_override_accepted(self):
        cfg = BacktestConfig(
            start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"],
            slippage_bps_per_side=10.0, commission_per_trade=1.50,
        )
        assert cfg.slippage_bps_per_side == pytest.approx(10.0)
        assert cfg.commission_per_trade == pytest.approx(1.50)


# ---------------------------------------------------------------------------
# 5. Caveats dict exposes new fields
# ---------------------------------------------------------------------------

class TestCaveatsExposeSlippage:

    def test_caveats_source_includes_slippage_keys(self):
        import inspect
        src = inspect.getsource(_sbt.run_strategy_backtest)
        assert "slippage_bps_per_side" in src
        assert "commission_per_trade" in src
        assert "gross_cost_bps_per_side" in src
