"""Tests for v4_paper_tracker (exp201) — V4 paper-trade forward-tracker.

All tests redirect module paths to a tmp dir so they never touch real
output/ and never hit the network (yfinance is injected as a stub).
"""
import json
import importlib
from datetime import datetime, timedelta

import pytest

import v4_paper_tracker as vt


@pytest.fixture
def tmp_paths(tmp_path, monkeypatch):
    out = tmp_path / "output"
    out.mkdir()
    monkeypatch.setattr(vt, "OUTPUT_DIR", out)
    monkeypatch.setattr(vt, "PAPER_TRADES_PATH", out / "v4_paper_trades.json")
    monkeypatch.setattr(vt, "SUMMARY_PATH", out / "v4_paper_track_record.json")
    return out


def _write_signals(out, date_str, vix, signals):
    payload = {
        "date": date_str,
        "market_health": {"vix": vix},
        "signals": signals,
    }
    (out / f"signals_{date_str}.json").write_text(json.dumps(payload))


def _buy(ticker, price=100.0, conf=60.0):
    return {"ticker": ticker, "signal": "BUY", "current_price": price,
            "confidence_pct": conf, "inst_score": 0.05, "position_pct": 8.0,
            "account_label": "Brokerage"}


def _sell(ticker):
    return {"ticker": ticker, "signal": "SELL"}


# ── cash-buffer band ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("vix,exp_pct,exp_band", [
    (10.0, 0.0, "<14"),
    (13.99, 0.0, "<14"),
    (14.0, 0.25, "14-18"),
    (17.5, 0.25, "14-18"),
    (18.0, 0.50, "18-22"),
    (21.9, 0.50, "18-22"),
    (22.0, 0.75, "22-30"),
    (29.9, 0.75, "22-30"),
    (30.0, 1.00, ">=30"),
    (45.0, 1.00, ">=30"),
    (None, 0.0, "unknown"),
])
def test_cash_buffer_band(vix, exp_pct, exp_band):
    pct, band = vt.v4_cash_buffer_band(vix)
    assert pct == exp_pct
    assert band == exp_band


# ── recording ─────────────────────────────────────────────────────────────────

def test_record_v4_state_no_file(tmp_paths):
    res = vt.record_v4_state("2026-05-01")
    assert res["status"] == "no_signal_file"


def test_record_v4_state_basic(tmp_paths):
    _write_signals(tmp_paths, "2026-05-01", 16.5,
                   [_buy("AAPL"), _buy("MSFT"), _sell("OLD")])
    res = vt.record_v4_state("2026-05-01")
    assert res["status"] == "recorded"
    assert res["n_buys"] == 2
    assert res["n_sells"] == 1
    assert res["cash_buffer_band"] == "14-18"
    assert res["equity_exposure"] == 0.75
    assert "OLD" in res["positions_held"]

    snaps = vt._load_paper_trades()
    assert len(snaps) == 1
    assert snaps[0]["date"] == "2026-05-01"


def test_record_v4_state_idempotent(tmp_paths):
    _write_signals(tmp_paths, "2026-05-01", 16.5, [_buy("AAPL")])
    vt.record_v4_state("2026-05-01")
    vt.record_v4_state("2026-05-01")
    snaps = vt._load_paper_trades()
    assert len(snaps) == 1  # no duplicate


def test_record_preserves_resolved_outcomes(tmp_paths):
    _write_signals(tmp_paths, "2026-05-01", 16.5, [_buy("AAPL")])
    vt.record_v4_state("2026-05-01")
    # manually mark an outcome as resolved
    snaps = vt._load_paper_trades()
    snaps[0]["buys"][0]["return_5d"] = 0.042
    snaps[0]["paper_return_5d"] = 0.031
    vt._save_paper_trades(snaps)
    # re-record same date — resolved value must survive
    vt.record_v4_state("2026-05-01")
    snaps = vt._load_paper_trades()
    assert snaps[0]["buys"][0]["return_5d"] == 0.042
    assert snaps[0]["paper_return_5d"] == 0.031


# ── backfill ──────────────────────────────────────────────────────────────────

def test_backfill_from_signals(tmp_paths):
    _write_signals(tmp_paths, "2026-05-01", 16.0, [_buy("AAPL")])
    _write_signals(tmp_paths, "2026-05-02", 19.0, [_buy("MSFT"), _buy("NVDA")])
    _write_signals(tmp_paths, "2026-05-03", 13.0, [])  # zero-buy day still recorded
    n = vt.backfill_from_signals()
    assert n == 3
    snaps = vt._load_paper_trades()
    by_date = {s["date"]: s for s in snaps}
    assert by_date["2026-05-02"]["cash_buffer_band"] == "18-22"
    assert by_date["2026-05-03"]["n_buys"] == 0


def test_backfill_idempotent(tmp_paths):
    _write_signals(tmp_paths, "2026-05-01", 16.0, [_buy("AAPL")])
    vt.backfill_from_signals()
    vt.backfill_from_signals()
    assert len(vt._load_paper_trades()) == 1


# ── outcome resolution (stub yfinance) ────────────────────────────────────────

def _stub_download_factory(price_map):
    """price_map: ticker -> (entry, exit). Returns a yf.download-like callable."""
    import pandas as pd

    def _dl(ticker, start=None, end=None, **kwargs):
        if ticker not in price_map:
            return pd.DataFrame()
        entry, exit_p = price_map[ticker]
        idx = pd.to_datetime([start, (datetime.fromisoformat(start) +
                                      timedelta(days=6)).date().isoformat()])
        return pd.DataFrame({"Close": [entry, exit_p]}, index=idx)
    return _dl


def test_resolve_v4_outcomes(tmp_paths, monkeypatch):
    monkeypatch.setattr(vt, "is_tradeable_symbol", lambda t: True, raising=False)
    old = (datetime.now() - timedelta(days=10)).date().isoformat()
    _write_signals(tmp_paths, old, 16.0, [_buy("AAPL", price=100.0)])
    vt.record_v4_state(old)

    stub = _stub_download_factory({"AAPL": (100.0, 110.0), "SPY": (400.0, 404.0)})
    res = vt.resolve_v4_outcomes(_yf_download=stub)
    assert res["filled_5d"] == 1

    snaps = vt._load_paper_trades()
    snap = snaps[0]
    assert snap["buys"][0]["return_5d"] == pytest.approx(0.10, abs=1e-6)
    # equity exposure 0.75 (14-18 band) * 0.10 = 0.075
    assert snap["paper_return_5d"] == pytest.approx(0.075, abs=1e-6)
    assert snap["spy_return_5d"] == pytest.approx(0.01, abs=1e-6)


def test_resolve_skips_recent_snapshots(tmp_paths):
    recent = (datetime.now() - timedelta(days=2)).date().isoformat()
    _write_signals(tmp_paths, recent, 16.0, [_buy("AAPL")])
    vt.record_v4_state(recent)
    # stub that would explode if called proves we never fetch
    def _boom(*a, **k):
        raise AssertionError("should not fetch for recent snapshot")
    res = vt.resolve_v4_outcomes(_yf_download=_boom)
    assert res["filled_5d"] == 0


# ── track-record rollup ───────────────────────────────────────────────────────

def test_compute_track_record():
    snaps = [
        {"date": "2026-05-01", "vix": 16.0, "cash_buffer_band": "14-18",
         "cash_buffer_pct": 0.25, "equity_exposure": 0.75, "n_buys": 2, "n_sells": 0,
         "buys": [{"ticker": "A", "return_5d": 0.05, "return_20d": 0.10},
                  {"ticker": "B", "return_5d": -0.02, "return_20d": 0.03}],
         "paper_return_5d": 0.011, "paper_return_20d": 0.049,
         "spy_return_5d": 0.005, "spy_return_20d": 0.02},
        {"date": "2026-05-02", "vix": 19.0, "cash_buffer_band": "18-22",
         "cash_buffer_pct": 0.50, "equity_exposure": 0.50, "n_buys": 1, "n_sells": 0,
         "buys": [{"ticker": "C", "return_5d": 0.08, "return_20d": None}],
         "paper_return_5d": 0.04, "paper_return_20d": None,
         "spy_return_5d": 0.01, "spy_return_20d": None},
    ]
    rec = vt.compute_track_record(snaps)
    assert rec["days_tracked"] == 2
    assert rec["total_buy_paper_trades"] == 3
    assert rec["buy_trades_resolved_5d"] == 3
    assert rec["buy_trades_resolved_20d"] == 2
    # 5d hits: 0.05>0, -0.02<0, 0.08>0 => 2/3 = 66.7%
    assert rec["hit_rate_5d_pct"] == 66.7
    assert rec["hit_rate_20d_pct"] == 100.0
    # paper sharpe needs >=2 points (5d has 2) -> not None
    assert rec["paper_sharpe_5d"] is not None
    # vs SPY 5d: mean(0.011,0.04) - mean(0.005,0.01)
    assert rec["vs_spy_5d_pct"] is not None
    assert rec["buy_trades_remaining_for_significance"] == 97


def test_compute_track_record_empty():
    rec = vt.compute_track_record([])
    assert rec["days_tracked"] == 0
    assert rec["hit_rate_5d_pct"] is None
    assert rec["paper_sharpe_5d"] is None


def test_paper_track_status_caps_history(tmp_paths):
    for i in range(1, 41):
        _write_signals(tmp_paths, f"2026-05-{i:02d}", 16.0, [_buy("AAPL")])
    vt.backfill_from_signals()
    status = vt.paper_track_status()
    assert len(status["cash_buffer_band_history"]) <= 30
    assert status["days_tracked"] == 40
