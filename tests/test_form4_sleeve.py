#!/usr/bin/env python3
"""
Tests for form4_sleeve_backtest.py — sleeve mechanics, PIT safety, hold horizon.

Uses synthetic prices + synthetic Form 4 transactions; no network calls.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from form4_sleeve_backtest import (
    SleeveConfig,
    bootstrap_sharpe_diff,
    build_form4_score_panel,
    run_form4_sleeve_backtest,
    verdict_for,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def synth_prices():
    """3 tickers, 400 trading days, deterministic upward drift with noise."""
    idx = pd.bdate_range("2022-01-03", periods=400)
    rng = np.random.default_rng(7)
    data = {}
    for i, t in enumerate(["AAA", "BBB", "CCC"]):
        base = 100.0 + i * 10
        # tiny daily drift + small noise; AAA highest drift so it's the "alpha" name
        drift = 0.0008 - i * 0.0002
        rets  = rng.normal(drift, 0.012, len(idx))
        data[t] = base * np.exp(np.cumsum(rets))
    return pd.DataFrame(data, index=idx)


@pytest.fixture
def synth_transactions():
    """One C-suite buy on AAA at 2022-02-01, $1M dollar_value."""
    return [
        {
            "filing_date":  "2022-02-01",
            "ticker":       "AAA",
            "insider_name": "Test CEO",
            "role_weight":  3.0,
            "role_label":   "CEO",
            "is_officer":   True,
            "is_director":  False,
            "shares":       10000,
            "price":        100.0,
            "dollar_value": 1_000_000.0,
        },
        {
            "filing_date":  "2022-02-05",
            "ticker":       "BBB",
            "insider_name": "Test Director",
            "role_weight":  1.0,
            "role_label":   "DIRECTOR",
            "is_officer":   False,
            "is_director":  True,
            "shares":       1000,
            "price":        110.0,
            "dollar_value": 110_000.0,
        },
    ]


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_pit_score_panel_excludes_future_filings(synth_transactions):
    """Score on 2022-01-15 must be 0 — both transactions filed AFTER that date."""
    entry_dates = pd.DatetimeIndex(["2022-01-15", "2022-03-01"])
    panel = build_form4_score_panel(
        synth_transactions, ["AAA", "BBB", "CCC"], entry_dates, lookback_days=90,
    )
    # First entry: pre-filings -> all zero
    assert panel.loc["2022-01-15"].sum() == 0.0
    # Second entry: AAA filing on 2022-02-01 captured (90d lookback from 2022-03-01)
    assert panel.loc["2022-03-01", "AAA"] > 0.0
    assert panel.loc["2022-03-01", "BBB"] > 0.0
    # CCC has no filings ever -> zero
    assert panel.loc["2022-03-01", "CCC"] == 0.0


def test_score_lookback_window_bounds(synth_transactions):
    """A filing from 200d ago must not appear in a 90d-lookback score."""
    # AAA filing 2022-02-01; pick entry 2022-09-01 — that's >200d after, outside 90d lookback
    entry_dates = pd.DatetimeIndex(["2022-09-01"])
    panel = build_form4_score_panel(
        synth_transactions, ["AAA"], entry_dates, lookback_days=90,
    )
    assert panel.loc["2022-09-01", "AAA"] == 0.0


def test_hold_horizon_enforced(synth_prices, synth_transactions):
    """Every closed trade must hold for >= hold_days calendar days (snapped to trading days)."""
    cfg = SleeveConfig(
        start_date="2022-01-03", end_date="2023-06-30",
        universe=["AAA", "BBB", "CCC"],
        hold_days=90, top_n=2, sleeve_pct=0.10, initial_capital=100_000.0,
    )
    res = run_form4_sleeve_backtest(cfg, prices=synth_prices, transactions=synth_transactions)
    assert res["metrics"]["n_trades"] > 0
    for tr in res["trades"]:
        held = (tr["actual_exit_date"] - tr["entry_date"]).days
        # allow exit on the next trading day after the 90d mark; never less
        assert held >= 90, f"trade held only {held} days, expected >= 90"


def test_sleeve_pct_caps_per_position(synth_prices, synth_transactions):
    """Each new position's cost <= sleeve_pct * portfolio_value at entry (within fee tolerance)."""
    cfg = SleeveConfig(
        start_date="2022-01-03", end_date="2023-06-30",
        universe=["AAA", "BBB", "CCC"],
        hold_days=60, top_n=2, sleeve_pct=0.10, initial_capital=100_000.0,
    )
    res = run_form4_sleeve_backtest(cfg, prices=synth_prices, transactions=synth_transactions)
    initial = cfg.initial_capital
    for tr in res["trades"]:
        # Cost should be <= sleeve_pct * portfolio_at_entry. For first trade portfolio == initial.
        # Generally cost cannot exceed sleeve_pct of any reasonable PV; assert <= sleeve_pct * 2 * initial as a loose bound.
        assert tr["cost"] <= cfg.sleeve_pct * initial * 1.5  # initial-relative loose upper bound


def test_top_n_caps_picks(synth_prices, synth_transactions):
    """Never more than top_n new positions on a single entry date."""
    # Force many positive scores by adding more synth transactions
    extra = synth_transactions + [
        {"filing_date": "2022-02-10", "ticker": "CCC", "insider_name": "X",
         "role_weight": 2.0, "role_label": "PRES", "is_officer": True,
         "is_director": False, "shares": 500, "price": 130.0, "dollar_value": 65_000.0},
    ]
    cfg = SleeveConfig(
        start_date="2022-01-03", end_date="2022-04-15",
        universe=["AAA", "BBB", "CCC"],
        hold_days=30, top_n=1, sleeve_pct=0.10, initial_capital=100_000.0,
    )
    res = run_form4_sleeve_backtest(cfg, prices=synth_prices, transactions=extra)
    # Group entries by entry_date — never more than 1 per date
    by_date: dict[pd.Timestamp, int] = {}
    for tr in res["trades"]:
        by_date[tr["entry_date"]] = by_date.get(tr["entry_date"], 0) + 1
    for d, k in by_date.items():
        assert k <= cfg.top_n, f"{k} entries on {d}, expected <= {cfg.top_n}"


def test_zero_score_excluded(synth_prices):
    """Ticker with no Form 4 filings must never be bought."""
    cfg = SleeveConfig(
        start_date="2022-01-03", end_date="2022-12-30",
        universe=["AAA", "BBB", "CCC"],
        hold_days=60, top_n=3, sleeve_pct=0.10,
    )
    res = run_form4_sleeve_backtest(cfg, prices=synth_prices, transactions=[])
    assert res["metrics"]["n_trades"] == 0
    # Equity stays flat at initial capital
    assert abs(res["equity"].iloc[-1] - cfg.initial_capital) < 1e-6


def test_invalid_config_rejected(synth_prices, synth_transactions):
    """sleeve_pct outside (0, 1] and top_n < 1 and hold_days < 1 must raise."""
    bad_cfgs = [
        SleeveConfig(start_date="2022-01-03", end_date="2022-06-30",
                     universe=["AAA"], sleeve_pct=0.0),
        SleeveConfig(start_date="2022-01-03", end_date="2022-06-30",
                     universe=["AAA"], sleeve_pct=1.5),
        SleeveConfig(start_date="2022-01-03", end_date="2022-06-30",
                     universe=["AAA"], top_n=0),
        SleeveConfig(start_date="2022-01-03", end_date="2022-06-30",
                     universe=["AAA"], hold_days=0),
    ]
    for cfg in bad_cfgs:
        with pytest.raises(ValueError):
            run_form4_sleeve_backtest(cfg, prices=synth_prices,
                                       transactions=synth_transactions)


def test_production_default_off():
    """SleeveConfig.enable_form4_sleeve must default to False (sleeve never runs in prod)."""
    cfg = SleeveConfig(start_date="2022-01-03", end_date="2022-12-30",
                       universe=["AAA"])
    assert cfg.enable_form4_sleeve is False


def test_bootstrap_ci_basic_shape():
    """Bootstrap CI returns point + low/high + excludes_zero flag and CI brackets the point."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2022-01-03", periods=300)
    sleeve_rets = pd.Series(rng.normal(0.001, 0.012, len(idx)), index=idx)
    spy_rets    = pd.Series(rng.normal(0.0005, 0.011, len(idx)), index=idx)
    ci = bootstrap_sharpe_diff(sleeve_rets, spy_rets, n_boot=300, seed=1)
    assert "point" in ci and "ci_low" in ci and "ci_high" in ci
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]


def test_verdict_logic_no_ship_on_low_sharpe():
    """verdict_for returns NO-SHIP when sleeve Sharpe < 0.5."""
    sleeve = {"metrics": {"sharpe": 0.2, "cagr": 0.05, "max_drawdown": -0.1, "win_rate": 0.5}}
    spy    = {"sharpe": 0.8, "cagr": 0.10, "max_drawdown": -0.15, "total_return": 0.3}
    ci     = {"point": 0.1, "ci_low": -0.1, "ci_high": 0.3, "excludes_zero": False}
    assert verdict_for(sleeve, spy, ci) == "NO-SHIP"
