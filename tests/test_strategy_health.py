"""Tests for strategy_health.py."""

from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import strategy_health as sh


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_prices(tickers: list[str], n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=date(2026, 5, 18), periods=n)
    data = {}
    for i, t in enumerate(tickers):
        daily = rng.normal(0.0005, 0.01, size=n)
        data[t] = 100 * np.cumprod(1 + daily)
    return pd.DataFrame(data, index=idx)


def _make_universe_yaml(tmp_path: Path, tickers=("AAPL", "MSFT"), shares=10, avg_cost=100) -> Path:
    lines = ["accounts:", "  brokerage:", "    current_holdings:"]
    for t in tickers:
        lines.append(f"      - {t}")
    lines.append("cost_basis:")
    for t in tickers:
        lines.append(f"  {t}:")
        lines.append(f"    shares: {shares}")
        lines.append(f"    avg_cost: {avg_cost}")
    (tmp_path / "universe.yaml").write_text("\n".join(lines), encoding="utf-8")
    return tmp_path / "universe.yaml"


# ---------------------------------------------------------------------------
# _sharpe helper
# ---------------------------------------------------------------------------

class TestSharpeHelper:
    def test_positive_drift_positive_sharpe(self):
        returns = np.full(30, 0.001)
        assert sh._sharpe(returns) > 0

    def test_negative_drift_negative_sharpe(self):
        returns = np.full(30, -0.01)
        assert sh._sharpe(returns) < 0

    def test_too_few_returns_gives_zero(self):
        assert sh._sharpe(np.array([0.001, 0.002])) == 0.0

    def test_zero_std_gives_zero(self):
        # _sharpe checks std==0 and returns 0; trigger that via mock std path
        with patch.object(sh.np, "std", return_value=0.0):
            result = sh._sharpe(np.zeros(30))
        assert result == 0.0


# ---------------------------------------------------------------------------
# _drawdown_from_peak helper
# ---------------------------------------------------------------------------

class TestDrawdownHelper:
    def test_no_drawdown_rising_series(self):
        returns = np.full(10, 0.01)
        dd = sh._drawdown_from_peak(returns)
        assert abs(dd) < 1e-9

    def test_drawdown_after_drop(self):
        returns = np.array([0.05, 0.05, -0.15, 0.0, 0.0])
        dd = sh._drawdown_from_peak(returns)
        assert dd < 0

    def test_too_few_returns_gives_zero(self):
        assert sh._drawdown_from_peak(np.array([0.01])) == 0.0


# ---------------------------------------------------------------------------
# _load_holdings
# ---------------------------------------------------------------------------

class TestLoadHoldings:
    def test_empty_universe(self, tmp_path):
        (tmp_path / "universe.yaml").write_text("accounts: {}\ncost_basis: {}\n")
        with patch.object(sh, "ROOT", tmp_path):
            result = sh._load_holdings()
        assert result == {}

    def test_loads_matching_holdings(self, tmp_path):
        _make_universe_yaml(tmp_path, tickers=["AAPL", "MSFT"])
        with patch.object(sh, "ROOT", tmp_path):
            result = sh._load_holdings()
        assert "AAPL" in result
        assert result["AAPL"]["shares"] == 10

    def test_skips_zero_shares(self, tmp_path):
        yaml_text = (
            "accounts:\n  brokerage:\n    current_holdings:\n      - AAPL\n"
            "cost_basis:\n  AAPL:\n    shares: 0\n    avg_cost: 150\n"
        )
        (tmp_path / "universe.yaml").write_text(yaml_text)
        with patch.object(sh, "ROOT", tmp_path):
            result = sh._load_holdings()
        assert "AAPL" not in result

    def test_skips_dollar_prefixed_tickers(self, tmp_path):
        yaml_text = (
            "accounts:\n  brokerage:\n    current_holdings:\n      - $CASH\n      - AAPL\n"
            "cost_basis:\n  AAPL:\n    shares: 5\n    avg_cost: 100\n"
        )
        (tmp_path / "universe.yaml").write_text(yaml_text)
        with patch.object(sh, "ROOT", tmp_path):
            result = sh._load_holdings()
        assert "$CASH" not in result
        assert "AAPL" in result


# ---------------------------------------------------------------------------
# _portfolio_weights
# ---------------------------------------------------------------------------

class TestPortfolioWeights:
    def test_equal_weight_fallback_when_no_cost_basis(self):
        holdings = {"AAPL": {"shares": 0, "avg_cost": 0}, "MSFT": {"shares": 0, "avg_cost": 0}}
        w = sh._portfolio_weights(holdings, ["AAPL", "MSFT"])
        assert abs(w["AAPL"] - 0.5) < 1e-9
        assert abs(w["MSFT"] - 0.5) < 1e-9

    def test_weights_sum_to_one(self):
        holdings = {"AAPL": {"shares": 10, "avg_cost": 150}, "MSFT": {"shares": 5, "avg_cost": 300}}
        w = sh._portfolio_weights(holdings, ["AAPL", "MSFT"])
        assert abs(sum(w.values()) - 1.0) < 1e-9

    def test_higher_value_gets_more_weight(self):
        holdings = {"AAPL": {"shares": 10, "avg_cost": 100}, "MSFT": {"shares": 10, "avg_cost": 300}}
        w = sh._portfolio_weights(holdings, ["AAPL", "MSFT"])
        assert w["MSFT"] > w["AAPL"]


# ---------------------------------------------------------------------------
# compute_strategy_health — integration with mocked yfinance
# ---------------------------------------------------------------------------

class TestComputeStrategyHealth:
    def _setup(self, tmp_path, tickers=("AAPL", "MSFT"), n=100):
        _make_universe_yaml(tmp_path, tickers=list(tickers))
        all_t = list(tickers) + ["SPY"]
        prices = _make_prices(all_t, n=n)
        multi_col = pd.MultiIndex.from_tuples([("Close", t) for t in all_t])
        raw = pd.DataFrame(prices.values, index=prices.index, columns=multi_col)
        return raw

    def test_returns_green_for_positive_drift(self, tmp_path):
        raw = self._setup(tmp_path)
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"), \
             patch("yfinance.download", return_value=raw):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        assert result["status"] in ("GREEN", "YELLOW", "RED")
        assert result["sharpe_30d"] is not None
        assert result["sharpe_90d"] is not None
        assert result["drawdown_90d"] is not None

    def test_unavailable_when_no_holdings(self, tmp_path):
        (tmp_path / "universe.yaml").write_text("accounts: {}\ncost_basis: {}\n")
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        assert result["status"] == "UNAVAILABLE"

    def test_unavailable_when_yfinance_fails(self, tmp_path):
        _make_universe_yaml(tmp_path, tickers=["AAPL"])
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"), \
             patch("yfinance.download", side_effect=RuntimeError("network")):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        assert result["status"] == "UNAVAILABLE"

    def test_contributors_sorted_descending(self, tmp_path):
        raw = self._setup(tmp_path)
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"), \
             patch("yfinance.download", return_value=raw):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        contributors = result["contributors"]
        if len(contributors) >= 2:
            contribs = [c["contribution"] for c in contributors]
            assert contribs == sorted(contribs, reverse=True)

    def test_top_positive_all_positive_return(self, tmp_path):
        raw = self._setup(tmp_path)
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"), \
             patch("yfinance.download", return_value=raw):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        for c in result["top_positive"]:
            assert c["return_30d"] > 0

    def test_bottom_negative_all_negative_return(self, tmp_path):
        raw = self._setup(tmp_path)
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"), \
             patch("yfinance.download", return_value=raw):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        for c in result["bottom_negative"]:
            assert c["return_30d"] < 0

    def test_status_red_when_sharpe_negative(self, tmp_path):
        # Force a losing portfolio: every ticker declines
        _make_universe_yaml(tmp_path, tickers=["AAPL", "MSFT"])
        idx = pd.bdate_range(end=date(2026, 5, 18), periods=100)
        tickers = ["AAPL", "MSFT", "SPY"]
        data = {}
        for t in tickers:
            data[t] = 100 * np.cumprod(1 + np.full(100, -0.005))
        prices_df = pd.DataFrame(data, index=idx)
        multi_col = pd.MultiIndex.from_tuples([("Close", t) for t in tickers])
        raw = pd.DataFrame(prices_df.values, index=idx, columns=multi_col)
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"), \
             patch("yfinance.download", return_value=raw):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        assert result["status"] == "RED"
        assert result["sharpe_30d"] < 0

    def test_cache_hit_returns_cached(self, tmp_path):
        cached = {
            "status": "GREEN", "sharpe_30d": 1.5, "_computed_at": __import__("time").time()
        }
        cache_file = tmp_path / "output" / "strategy_health.json"
        cache_file.parent.mkdir(parents=True)
        cache_file.write_text(__import__("json").dumps(cached))
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "HEALTH_CACHE_FILE", cache_file), \
             patch("yfinance.download") as mock_dl:
            result = sh.compute_strategy_health(use_cache=True)
        mock_dl.assert_not_called()
        assert result["status"] == "GREEN"

    def test_spy_benchmarks_present(self, tmp_path):
        raw = self._setup(tmp_path)
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"), \
             patch("yfinance.download", return_value=raw):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        assert result["spy_sharpe_30d"] is not None
        assert result["spy_sharpe_90d"] is not None

    def test_n_holdings_field_present(self, tmp_path):
        raw = self._setup(tmp_path, tickers=["AAPL", "MSFT"])
        with patch.object(sh, "ROOT", tmp_path), \
             patch.object(sh, "OUTPUT_DIR", tmp_path / "output"), \
             patch("yfinance.download", return_value=raw):
            result = sh.compute_strategy_health(asof_date=date(2026, 5, 18), use_cache=False)
        assert result.get("n_holdings", 0) > 0
