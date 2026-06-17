"""exp246 — Options-flow forward-collection infrastructure tests."""

import json
from datetime import datetime, timedelta

import pandas as pd
import pytest


@pytest.fixture
def isolated_features_path(tmp_path, monkeypatch):
    """Redirect FEATURES_PATH to a tmp file so tests don't touch prod state."""
    import options_signal as mod
    p = tmp_path / "options_features.json"
    monkeypatch.setattr(mod, "FEATURES_PATH", p)
    return p


def _feat(ticker, date, atm_iv=0.25, **over):
    base = {
        "date": date, "ticker": ticker, "spot": 100.0,
        "near_expiry": date, "near_dte": 28,
        "put_call_oi_ratio": 0.8, "put_call_vol_ratio": 0.9,
        "atm_iv": atm_iv, "iv_skew_25d": 0.04, "term_slope": 0.02,
        "iv_rank": None, "iv_percentile": None,
        "outcome_5d": None, "outcome_20d": None,
        "logged_at": "2026-05-28T00:00:00Z",
    }
    base.update(over)
    return base


def test_collect_appends_and_dedupes(isolated_features_path, monkeypatch):
    import options_signal as mod
    asof = datetime(2026, 5, 28)
    monkeypatch.setattr(mod, "extract_ticker_features",
                        lambda t, asof=None: _feat(t, "2026-05-28"))
    added = mod.collect_options_features(asof=asof, tickers=["AAPL", "MSFT"])
    assert added == 2
    rows = json.loads(isolated_features_path.read_text())
    assert {r["ticker"] for r in rows} == {"AAPL", "MSFT"}

    # Re-run same day → no duplicates
    added2 = mod.collect_options_features(asof=asof, tickers=["AAPL", "MSFT"])
    assert added2 == 0
    assert len(json.loads(isolated_features_path.read_text())) == 2


def test_collect_skips_none_extractions(isolated_features_path, monkeypatch):
    import options_signal as mod
    asof = datetime(2026, 5, 28)
    monkeypatch.setattr(mod, "extract_ticker_features", lambda t, asof=None: None)
    added = mod.collect_options_features(asof=asof, tickers=["AAPL"])
    assert added == 0


def test_iv_rank_requires_history(isolated_features_path, monkeypatch):
    import options_signal as mod
    # Seed history with >= IV_RANK_MIN_HISTORY prior ATM-IV obs for AAPL
    history = [_feat("AAPL", f"2026-0{1+(i//28)}-{1+(i%28):02d}", atm_iv=0.20 + i * 0.001)
               for i in range(mod.IV_RANK_MIN_HISTORY)]
    isolated_features_path.write_text(json.dumps(history))

    asof = datetime(2026, 5, 28)
    # New snapshot with a high ATM IV → should rank high
    monkeypatch.setattr(mod, "extract_ticker_features",
                        lambda t, asof=None: _feat(t, "2026-05-28", atm_iv=0.50))
    mod.collect_options_features(asof=asof, tickers=["AAPL"])
    rows = json.loads(isolated_features_path.read_text())
    today = next(r for r in rows if r["date"] == "2026-05-28")
    assert today["iv_rank"] is not None
    assert today["iv_percentile"] == 100.0  # higher than all prior obs


def test_iv_rank_null_when_insufficient_history(isolated_features_path, monkeypatch):
    import options_signal as mod
    history = [_feat("AAPL", f"2026-04-{1+i:02d}", atm_iv=0.2) for i in range(5)]
    isolated_features_path.write_text(json.dumps(history))
    asof = datetime(2026, 5, 28)
    monkeypatch.setattr(mod, "extract_ticker_features",
                        lambda t, asof=None: _feat(t, "2026-05-28", atm_iv=0.30))
    mod.collect_options_features(asof=asof, tickers=["AAPL"])
    rows = json.loads(isolated_features_path.read_text())
    today = next(r for r in rows if r["date"] == "2026-05-28")
    assert today["iv_rank"] is None


def test_record_outcomes_backfills(isolated_features_path):
    import options_signal as mod
    old = (datetime.now() - timedelta(days=40)).strftime("%Y-%m-%d")
    recent = (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d")
    isolated_features_path.write_text(json.dumps([
        _feat("AAPL", old), _feat("MSFT", recent),
    ]))

    def fake_yf(ticker, start=None, end=None, **_kw):
        idx = pd.bdate_range(start=start, end=end)
        close = [100.0 + i * 0.5 for i in range(len(idx))]
        return pd.DataFrame({"Close": close}, index=idx)

    res = mod.record_options_outcomes(_yf_download=fake_yf)
    assert res["checked"] == 2
    assert res["filled_5d"] == 1   # only AAPL old enough
    assert res["filled_20d"] == 1
    rows = json.loads(isolated_features_path.read_text())
    aapl = next(r for r in rows if r["ticker"] == "AAPL")
    msft = next(r for r in rows if r["ticker"] == "MSFT")
    assert aapl["outcome_5d"] is not None and aapl["outcome_5d"] > 0
    assert msft["outcome_5d"] is None


def test_record_outcomes_idempotent(isolated_features_path):
    import options_signal as mod
    old = (datetime.now() - timedelta(days=40)).strftime("%Y-%m-%d")
    isolated_features_path.write_text(json.dumps([
        _feat("AAPL", old, outcome_5d=0.05, outcome_20d=0.1),
    ]))

    def boom(*a, **k):
        raise AssertionError("yfinance must not be called when outcomes filled")
    res = mod.record_options_outcomes(_yf_download=boom)
    assert res["filled_5d"] == 0 and res["filled_20d"] == 0


def test_status_and_backtest(isolated_features_path):
    import options_signal as mod
    isolated_features_path.write_text(json.dumps([
        _feat("AAPL", "2026-01-01", outcome_5d=0.05, outcome_20d=0.10, iv_rank=80.0),
        _feat("MSFT", "2026-01-02", outcome_5d=-0.02, outcome_20d=None),
    ]))
    s = mod.forward_collection_status()
    assert s["n_snapshots"] == 2
    assert s["n_with_5d"] == 2
    assert s["n_with_20d"] == 1
    assert s["hit_rate_5d_pct"] == 50.0
    assert s["hit_rate_20d_pct"] == 100.0
    assert s["n_with_iv_rank"] == 1

    bt = mod.backtest_options_features("20d")
    assert bt["n_outcomes"] == 1
    assert "UNDERPOWERED" in bt["status"] or "NO_DATA" in bt["status"]


def test_status_empty(isolated_features_path):
    import options_signal as mod
    s = mod.forward_collection_status()
    assert s["n_snapshots"] == 0
    assert s["hit_rate_5d_pct"] is None
    bt = mod.backtest_options_features("5d")
    assert bt["n_outcomes"] == 0
    assert "NO_DATA" in bt["status"]
