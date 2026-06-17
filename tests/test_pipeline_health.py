"""Tests for pipeline_health.py smoke test module."""

import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

import pipeline_health as ph


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_output(tmp_path):
    """Patch OUTPUT_DIR and MODELS_DIR to tmp dirs."""
    out = tmp_path / "output"
    out.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    with patch.object(ph, "OUTPUT_DIR", out), patch.object(ph, "MODELS_DIR", models):
        yield out, models


def _write_signals(out: Path, d: date, signals: list):
    path = out / f"signals_{d.isoformat()}.json"
    path.write_text(json.dumps({"date": d.isoformat(), "signals": signals}))
    return path


def _write_earnings(out: Path, n_tickers: int, age_hours: float = 1.0):
    path = out / "earnings_calendar.json"
    data = {f"T{i}": "2026-06-01" for i in range(n_tickers)}
    path.write_text(json.dumps(data))
    mtime = time.time() - age_hours * 3600
    import os
    os.utime(path, (mtime, mtime))
    return path


def _write_fred_cache(out: Path, series_id: str, age_days: float = 1.0):
    path = out / f"fred_cache_{series_id}.parquet"
    path.write_bytes(b"dummy parquet content")
    mtime = time.time() - age_days * 86400
    import os
    os.utime(path, (mtime, mtime))
    return path


def _write_all_fred(out: Path, age_days: float = 1.0):
    for s in ph._FRED_SERIES:
        _write_fred_cache(out, s, age_days)


def _write_models(models: Path, n_tickers: int = 40, age_days: float = 1.0):
    import os
    for i in range(n_tickers):
        ticker_dir = models / f"T{i:03d}" / "ensemble"
        ticker_dir.mkdir(parents=True, exist_ok=True)
        pkl = ticker_dir / "random_forest.pkl"
        pkl.write_bytes(b"dummy model")
        mtime = time.time() - age_days * 86400
        os.utime(pkl, (mtime, mtime))


def _write_train_log(out: Path, has_error: bool = False, succeeded: int = 40):
    log = out / "train_log_2026-05-14.txt"
    lines = ["INFO runner Starting training"]
    if has_error:
        lines.append("ERROR runner Something broke")
    if succeeded > 0:
        lines.append(f"INFO runner Training complete - {succeeded} succeeded, 0 failed")
    else:
        lines.append("INFO runner Training complete - 0 succeeded, 5 failed")
    log.write_text("\n".join(lines))
    return log


# ---------------------------------------------------------------------------
# Tests: all-green baseline
# ---------------------------------------------------------------------------

def test_all_green(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_signals(out, today, [{"ticker": "AAPL", "signal": "BUY"}])
    _write_earnings(out, 35)
    _write_all_fred(out)
    _write_models(models, n_tickers=40)
    _write_train_log(out)

    result = ph.check_pipeline_health(today)
    assert result["status"] == "GREEN"
    assert all(c["status"] == "GREEN" for c in result["checks"])


# ---------------------------------------------------------------------------
# Tests: signals check
# ---------------------------------------------------------------------------

def test_signals_missing_is_red(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_earnings(out, 35)
    _write_all_fred(out)
    _write_models(models)
    _write_train_log(out)

    result = ph.check_pipeline_health(today)
    signals_check = next(c for c in result["checks"] if c["name"] == "signals_json")
    assert signals_check["status"] == "RED"
    assert result["status"] == "RED"


def test_signals_empty_block_is_red(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_signals(out, today, [])  # empty signals block
    _write_earnings(out, 35)
    _write_all_fred(out)
    _write_models(models)
    _write_train_log(out)

    result = ph.check_pipeline_health(today)
    signals_check = next(c for c in result["checks"] if c["name"] == "signals_json")
    assert signals_check["status"] == "RED"


# ---------------------------------------------------------------------------
# Tests: earnings calendar
# ---------------------------------------------------------------------------

def test_earnings_stale_is_yellow(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_signals(out, today, [{"ticker": "AAPL", "signal": "BUY"}])
    _write_earnings(out, 35, age_hours=25.0)  # stale
    _write_all_fred(out)
    _write_models(models)
    _write_train_log(out)

    result = ph.check_pipeline_health(today)
    earnings_check = next(c for c in result["checks"] if c["name"] == "earnings_calendar")
    assert earnings_check["status"] == "YELLOW"
    # RED from signals-missing is not present; worst is YELLOW
    assert result["status"] == "YELLOW"


def test_earnings_too_few_tickers_is_yellow(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_signals(out, today, [{"ticker": "AAPL", "signal": "BUY"}])
    _write_earnings(out, 10)  # only 10 tickers
    _write_all_fred(out)
    _write_models(models)
    _write_train_log(out)

    result = ph.check_pipeline_health(today)
    earnings_check = next(c for c in result["checks"] if c["name"] == "earnings_calendar")
    assert earnings_check["status"] == "YELLOW"


# ---------------------------------------------------------------------------
# Tests: ML models
# ---------------------------------------------------------------------------

def test_ml_models_stale_is_red(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_signals(out, today, [{"ticker": "AAPL", "signal": "BUY"}])
    _write_earnings(out, 35)
    _write_all_fred(out)
    _write_models(models, age_days=8.0)  # stale
    _write_train_log(out)

    result = ph.check_pipeline_health(today)
    ml_check = next(c for c in result["checks"] if c["name"] == "ml_models")
    assert ml_check["status"] == "RED"
    assert result["status"] == "RED"


def test_ml_models_missing_dir_is_red(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_signals(out, today, [{"ticker": "AAPL", "signal": "BUY"}])
    _write_earnings(out, 35)
    _write_all_fred(out)
    # Don't write models — models dir exists but is empty
    _write_train_log(out)

    result = ph.check_pipeline_health(today)
    ml_check = next(c for c in result["checks"] if c["name"] == "ml_models")
    assert ml_check["status"] == "RED"


# ---------------------------------------------------------------------------
# Tests: train log
# ---------------------------------------------------------------------------

def test_train_log_error_is_yellow(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_signals(out, today, [{"ticker": "AAPL", "signal": "BUY"}])
    _write_earnings(out, 35)
    _write_all_fred(out)
    _write_models(models)
    _write_train_log(out, has_error=True)

    result = ph.check_pipeline_health(today)
    log_check = next(c for c in result["checks"] if c["name"] == "train_log")
    assert log_check["status"] == "YELLOW"


def test_train_log_zero_succeeded_is_yellow(tmp_output):
    out, models = tmp_output
    today = date.today()
    _write_signals(out, today, [{"ticker": "AAPL", "signal": "BUY"}])
    _write_earnings(out, 35)
    _write_all_fred(out)
    _write_models(models)
    _write_train_log(out, succeeded=0)

    result = ph.check_pipeline_health(today)
    log_check = next(c for c in result["checks"] if c["name"] == "train_log")
    assert log_check["status"] == "YELLOW"


# ---------------------------------------------------------------------------
# Tests: composite worst-case
# ---------------------------------------------------------------------------

def test_composite_worst_case_wins(tmp_output):
    """RED should win over YELLOW when both are present."""
    out, models = tmp_output
    today = date.today()
    # signals missing -> RED; earnings stale -> YELLOW
    _write_earnings(out, 35, age_hours=25.0)
    _write_all_fred(out)
    _write_models(models)
    _write_train_log(out)

    result = ph.check_pipeline_health(today)
    assert result["status"] == "RED"
