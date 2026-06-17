"""exp172 — Form 4 forward-collection infrastructure tests."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def isolated_forward_path(tmp_path, monkeypatch):
    """Redirect FORWARD_SIGNALS_PATH to a tmp file so tests don't touch prod state."""
    import form4_insider_signal as mod
    p = tmp_path / "form4_forward_signals.json"
    monkeypatch.setattr(mod, "FORWARD_SIGNALS_PATH", p)
    return p


def _make_tx(ticker, days_ago, name, role, dollars):
    when = datetime.now() - timedelta(days=days_ago)
    shares = 100.0
    price = dollars / shares
    return {
        "filing_date": when.strftime("%Y-%m-%d"),
        "ticker": ticker,
        "insider_name": name,
        "role_label": role,
        "role_weight": 1.0,
        "shares": shares,
        "price": price,
        "dollar_value": dollars,
        "_date": when,
    }


def test_collect_forward_signals_appends_and_dedupes(isolated_forward_path, monkeypatch):
    import form4_insider_signal as mod

    # Two insiders, same ticker, 2 days ago → cluster
    txs = [
        _make_tx("AAPL", days_ago=2, name="Cook", role="CEO", dollars=60_000),
        _make_tx("AAPL", days_ago=1, name="Maestri", role="CFO", dollars=80_000),
    ]
    monkeypatch.setattr(mod, "load_all_transactions", lambda: txs)

    added = mod.collect_forward_signals(tickers=[], refresh=False, lookback_days=5)
    assert added == 1

    sigs = json.loads(isolated_forward_path.read_text())
    assert len(sigs) == 1
    s = sigs[0]
    assert s["ticker"] == "AAPL"
    assert s["cluster_size"] == 2
    assert s["outcome_5d"] is None
    assert s["outcome_20d"] is None
    assert set(s["insider_roles"]) == {"CEO", "CFO"}

    # Second call should not duplicate
    added2 = mod.collect_forward_signals(tickers=[], refresh=False, lookback_days=5)
    assert added2 == 0
    assert len(json.loads(isolated_forward_path.read_text())) == 1


def test_collect_skips_old_clusters(isolated_forward_path, monkeypatch):
    import form4_insider_signal as mod
    txs = [
        _make_tx("AAPL", days_ago=60, name="Cook", role="CEO", dollars=60_000),
        _make_tx("AAPL", days_ago=58, name="Maestri", role="CFO", dollars=80_000),
    ]
    monkeypatch.setattr(mod, "load_all_transactions", lambda: txs)
    added = mod.collect_forward_signals(tickers=[], refresh=False, lookback_days=3)
    assert added == 0


def test_record_signal_outcomes_backfills(isolated_forward_path, monkeypatch):
    import form4_insider_signal as mod

    sig_date_old = (datetime.now() - timedelta(days=40)).strftime("%Y-%m-%d")
    sig_date_recent = (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d")
    sigs = [
        {"signal_date": sig_date_old, "ticker": "AAPL", "cluster_size": 2,
         "dollar_volume": 100_000, "insider_roles": ["CEO", "CFO"],
         "outcome_5d": None, "outcome_20d": None},
        {"signal_date": sig_date_recent, "ticker": "MSFT", "cluster_size": 2,
         "dollar_volume": 100_000, "insider_roles": ["CEO", "Director"],
         "outcome_5d": None, "outcome_20d": None},
    ]
    isolated_forward_path.write_text(json.dumps(sigs))

    def fake_yf(ticker, start=None, end=None, **_kw):
        idx = pd.bdate_range(start=start, end=end)
        # Make AAPL go up +5%, never called for MSFT (too recent)
        close = [100.0 + i * 0.5 for i in range(len(idx))]
        return pd.DataFrame({"Close": close}, index=idx)

    result = mod.record_signal_outcomes(_yf_download=fake_yf)
    assert result["checked"] == 2
    assert result["filled_5d"] == 1   # only AAPL is old enough
    assert result["filled_20d"] == 1

    updated = json.loads(isolated_forward_path.read_text())
    aapl = next(s for s in updated if s["ticker"] == "AAPL")
    msft = next(s for s in updated if s["ticker"] == "MSFT")
    assert aapl["outcome_5d"] is not None
    assert aapl["outcome_20d"] is not None
    assert aapl["outcome_5d"] > 0
    # MSFT too recent — still None
    assert msft["outcome_5d"] is None
    assert msft["outcome_20d"] is None


def test_record_outcomes_idempotent(isolated_forward_path, monkeypatch):
    import form4_insider_signal as mod
    sig_date = (datetime.now() - timedelta(days=40)).strftime("%Y-%m-%d")
    isolated_forward_path.write_text(json.dumps([
        {"signal_date": sig_date, "ticker": "AAPL", "cluster_size": 2,
         "dollar_volume": 100_000, "insider_roles": ["CEO", "CFO"],
         "outcome_5d": 0.05, "outcome_20d": 0.10},
    ]))

    def boom(*a, **k):
        raise AssertionError("yfinance must not be called when outcomes already filled")
    result = mod.record_signal_outcomes(_yf_download=boom)
    assert result["filled_5d"] == 0
    assert result["filled_20d"] == 0


def test_forward_collection_status(isolated_forward_path):
    import form4_insider_signal as mod
    isolated_forward_path.write_text(json.dumps([
        {"signal_date": "2026-01-01", "ticker": "AAPL", "cluster_size": 2,
         "dollar_volume": 100_000, "insider_roles": ["CEO"],
         "outcome_5d": 0.05, "outcome_20d": 0.10},
        {"signal_date": "2026-01-02", "ticker": "MSFT", "cluster_size": 2,
         "dollar_volume": 100_000, "insider_roles": ["CFO"],
         "outcome_5d": -0.02, "outcome_20d": None},
    ]))
    s = mod.forward_collection_status()
    assert s["n_signals"] == 2
    assert s["n_with_5d"] == 2
    assert s["n_with_20d"] == 1
    assert s["hit_rate_5d_pct"] == 50.0
    assert s["hit_rate_20d_pct"] == 100.0
    assert s["target_n"] == 100


def test_forward_status_empty(isolated_forward_path):
    import form4_insider_signal as mod
    s = mod.forward_collection_status()
    assert s["n_signals"] == 0
    assert s["n_with_5d"] == 0
    assert s["hit_rate_5d_pct"] is None
