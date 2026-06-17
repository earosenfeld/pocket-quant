"""Tests for refresh_nightly.py -- nightly automation entrypoint."""

import json
import sys
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import refresh_nightly as rn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signals_file(tmp_path: Path, signals: list | None = None) -> Path:
    out = tmp_path / "output"
    out.mkdir(exist_ok=True)
    today = date.today().isoformat()
    payload = {
        "date": today,
        "market_health": {"crash_risk_score": 45.0, "crash_risk_label": "LOW",
                          "spy_regime": "NORMAL", "vix": 17.0},
        "signals": signals or [
            {"ticker": "PLTR", "signal": "BUY", "confidence_pct": 70},
            {"ticker": "TDOC", "signal": "SELL", "confidence_pct": 30},
        ],
    }
    path = out / f"signals_{today}.json"
    path.write_text(json.dumps(payload))
    return path


def _health_green():
    return {"status": "GREEN", "checks": [], "summary": "All checks GREEN"}


def _health_red():
    return {"status": "RED", "checks": [], "summary": "signals_json=RED: Missing"}


# ---------------------------------------------------------------------------
# Test: step sequencing
# ---------------------------------------------------------------------------

def test_step_sequencing(tmp_path):
    """All 7 steps execute and are present in results with expected names."""
    _make_signals_file(tmp_path)
    call_order = []

    def fake_health(*a, **kw):
        call_order.append("health")
        return _health_green()

    def fake_subprocess(cmd, *a, **kw):
        call_order.append("subprocess:" + str(cmd[-1]))
        m = MagicMock()
        m.returncode = 0
        m.stdout = "ok"
        m.stderr = ""
        return m

    fake_rec = MagicMock(return_value={
        "headline": "Test", "posture": "NORMAL", "actions": ["action1"],
        "rationale": ["reason1"],
        "context": {"crash_score": 45, "crash_band": "LOW", "regime": "NORMAL",
                    "triage_count": 1, "dca_high_count": 1,
                    "earnings_imminent_held": 0, "discovery_count": 0},
    })

    with patch.object(rn, "OUTPUT_DIR", tmp_path / "output"), \
         patch.object(rn, "REPO_ROOT", tmp_path), \
         patch("pipeline_health.check_pipeline_health", fake_health), \
         patch("subprocess.run", fake_subprocess), \
         patch("today_recommendation.generate_recommendation", fake_rec), \
         patch("notifier.send_alert", MagicMock()):

        # Create a fake universe.yaml
        (tmp_path / "universe.yaml").write_text("accounts: {}\n")
        # No drift_detector.py -> skipped gracefully

        overall, results = rn.run_refresh(dry_run=False, skip_train=True, skip_notifier=True)

    step_names = [r["name"] for r in results]
    assert "health_pre" in step_names
    assert "signal_pipeline" in step_names
    assert "ml_retrain" in step_names
    assert "tomorrow_plan" in step_names
    assert "drift_detector" in step_names
    assert "health_post" in step_names
    assert "notifier" in step_names
    assert len(results) == 7


# ---------------------------------------------------------------------------
# Test: Friday triggers train
# ---------------------------------------------------------------------------

def test_friday_triggers_train():
    """_should_train returns True on Friday regardless of model age."""
    friday = date(2026, 5, 15)  # May 15 2026 is a Friday
    with patch("refresh_nightly.date") as mock_date, \
         patch.object(rn, "_models_older_than_days", return_value=False):
        mock_date.today.return_value = friday
        mock_date.side_effect = lambda *a, **kw: date(*a, **kw)
        should, reason = rn._should_train(skip_train=False)
    assert should is True
    assert "Friday" in reason


# ---------------------------------------------------------------------------
# Test: non-Friday skips train when models fresh
# ---------------------------------------------------------------------------

def test_non_friday_fresh_models_skips_train():
    """_should_train returns False on Tuesday with fresh models."""
    tuesday = date(2026, 5, 12)  # May 12 2026 is a Tuesday
    with patch("refresh_nightly.date") as mock_date, \
         patch.object(rn, "_models_older_than_days", return_value=False):
        mock_date.today.return_value = tuesday
        mock_date.side_effect = lambda *a, **kw: date(*a, **kw)
        should, reason = rn._should_train(skip_train=False)
    assert should is False


# ---------------------------------------------------------------------------
# Test: stale models triggers train on non-Friday
# ---------------------------------------------------------------------------

def test_stale_models_triggers_train_not_friday():
    """_should_train returns True when models > 7 days old even on non-Friday."""
    tuesday = date(2026, 5, 12)
    with patch("refresh_nightly.date") as mock_date, \
         patch.object(rn, "_models_older_than_days", return_value=True):
        mock_date.today.return_value = tuesday
        mock_date.side_effect = lambda *a, **kw: date(*a, **kw)
        should, reason = rn._should_train(skip_train=False)
    assert should is True
    assert "stale" in reason.lower() or "7 days" in reason.lower()


# ---------------------------------------------------------------------------
# Test: pipeline health RED early-exits
# ---------------------------------------------------------------------------

def test_pipeline_health_red_aborts(tmp_path):
    """When pre-check is RED, pipeline aborts and only 1 step runs."""
    (tmp_path / "output").mkdir(exist_ok=True)

    with patch.object(rn, "OUTPUT_DIR", tmp_path / "output"), \
         patch.object(rn, "REPO_ROOT", tmp_path), \
         patch("pipeline_health.check_pipeline_health", return_value=_health_red()):

        overall, results = rn.run_refresh(dry_run=False, skip_train=True, skip_notifier=True)

    assert overall == rn.STATUS_FAILED
    # health_pre is the only real step; rest are skipped
    health_pre = next(r for r in results if r["name"] == "health_pre")
    assert health_pre["status"] == "RED"
    assert health_pre["abort"] is True
    # All subsequent steps should be marked as skipped (detail contains 'abort')
    for r in results:
        if r["name"] != "health_pre":
            assert "abort" in r["detail"] or "skipped" in r["detail"]


# ---------------------------------------------------------------------------
# Test: drift RED surfaces in summary
# ---------------------------------------------------------------------------

def test_drift_red_sets_alert_flag(tmp_path):
    """When drift_detector returns RED, alert flag is set and notifier is called with warning."""
    _make_signals_file(tmp_path)

    fake_drift_module = MagicMock()
    fake_drift_module.check_drift.return_value = {"status": "RED", "summary": "Sharpe dropped 30%"}

    def fake_subprocess(cmd, *a, **kw):
        m = MagicMock()
        m.returncode = 0
        m.stdout = "ok"
        m.stderr = ""
        return m

    fake_send_alert = MagicMock()

    with patch.object(rn, "OUTPUT_DIR", tmp_path / "output"), \
         patch.object(rn, "REPO_ROOT", tmp_path), \
         patch("pipeline_health.check_pipeline_health", return_value=_health_green()), \
         patch("subprocess.run", fake_subprocess), \
         patch("importlib.util.spec_from_file_location", MagicMock()), \
         patch("importlib.util.module_from_spec", return_value=fake_drift_module), \
         patch.object(fake_drift_module.__class__, "__module__", create=True), \
         patch("notifier.send_alert", fake_send_alert), \
         patch("today_recommendation.generate_recommendation", MagicMock(return_value={
             "headline": "h", "posture": "NORMAL", "actions": [],
             "rationale": [], "context": {
                 "crash_score": 45, "crash_band": "LOW", "regime": "NORMAL",
                 "triage_count": 0, "dca_high_count": 1,
                 "earnings_imminent_held": 0, "discovery_count": 0}})):

        (tmp_path / "universe.yaml").write_text("accounts: {}\n")
        # Create fake drift_detector.py so the existence check passes
        drift_file = tmp_path / "drift_detector.py"
        drift_file.write_text("def check_drift(): return {'status': 'RED', 'summary': 'test'}\n")

        overall, results = rn.run_refresh(dry_run=False, skip_train=True, skip_notifier=False)

    drift_result = next(r for r in results if r["name"] == "drift_detector")
    assert drift_result.get("alert") is True

    # Notifier was called
    assert fake_send_alert.called
    # Payload passed to notifier should have drift warning injected
    call_payload = fake_send_alert.call_args[0][0]
    drift_warning_found = any(
        "DRIFT" in w for w in call_payload.get("warnings", [])
    )
    assert drift_warning_found, "Expected DRIFT warning in notifier payload"


# ---------------------------------------------------------------------------
# Test: --dry-run prints plan without executing
# ---------------------------------------------------------------------------

def test_dry_run_no_subprocess(tmp_path):
    """--dry-run mode never calls subprocess.run."""
    (tmp_path / "output").mkdir(exist_ok=True)
    mock_run = MagicMock()

    with patch.object(rn, "OUTPUT_DIR", tmp_path / "output"), \
         patch.object(rn, "REPO_ROOT", tmp_path), \
         patch("pipeline_health.check_pipeline_health", return_value=_health_green()), \
         patch("subprocess.run", mock_run):

        overall, results = rn.run_refresh(dry_run=True, skip_train=False, skip_notifier=False)

    mock_run.assert_not_called()
    # All steps should pass in dry-run
    assert all(r["passed"] for r in results)
    # Overall should be PASS or PASS_WITH_WARNINGS
    assert overall in (rn.STATUS_PASS, rn.STATUS_PASS_WARNINGS)


# ---------------------------------------------------------------------------
# Test: skip_train flag respected
# ---------------------------------------------------------------------------

def test_skip_train_flag_respected():
    """_should_train always returns False when skip_train=True."""
    should, reason = rn._should_train(skip_train=True)
    assert should is False
    assert "--skip-train" in reason
