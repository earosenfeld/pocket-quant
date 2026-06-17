"""Tests for delta-based materiality gate in notifier.py."""
import json
import types
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import notifier
from notifier import (
    _check_materiality,
    _crash_band,
    _regime_signature,
    _snapshot_current_state,
    _load_notifier_state,
    _save_notifier_state,
    NOTIFIER_STATE_PATH,
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _make_sig(ticker, signal="BUY", confidence_pct=70, current_price=100.0):
    s = MagicMock()
    s.ticker = ticker
    s.signal = signal
    s.confidence_pct = confidence_pct
    s.current_price = current_price
    s.account_label = "Roth IRA"
    s.rationale = "test"
    return s


def _make_payload(crash_score=47.0, vix=17.0, yc=1.06, epu=350.0, signals=None):
    p = MagicMock()
    p.date = "2026-05-19"
    p.market_health = {
        "crash_risk_score": crash_score,
        "vix": vix,
        "yield_curve_t10y3m": yc,
        "geopolitical_risk": epu,
        "score": 89.0,
        "action": "BUY_NORMAL",
        "summary": "test summary",
    }
    p.signals = signals or []
    return p


def _make_buckets(high_buys=None, triage=None, dca_med=None):
    """Build a buckets dict shaped like _split_signals output."""
    bucket_triage = []
    for ticker in (triage or []):
        entry = {
            "sig": _make_sig(ticker, signal="SELL"),
            "reasons": ["test reason"],
            "sent": -0.2,
            "action": {"verb": "SELL", "urgency": "TODAY", "qty": 5, "dollars": 500,
                       "account": "Roth IRA", "override": "", "summary": f"Sell {ticker}"},
        }
        bucket_triage.append(entry)

    bucket_high = []
    for ticker in (high_buys or []):
        entry = {
            "sig": _make_sig(ticker),
            "sent": 0.05,
            "buyers": ["Scion"],
            "is_held": False,
            "action": {"verb": "NEW", "qty": 5, "dollars": 500, "account": "Roth IRA"},
        }
        bucket_high.append(entry)

    return {"triage": bucket_triage, "dca_high": bucket_high, "dca_med": dca_med or []}


def _state_with(
    crash_band="MODERATE",
    buys=None,
    triages=None,
    triggered=None,
    regime="CALM|NORM|ELEVATED",
    hours_ago=1.0,
    cash_buffer_band=None,
    cash_buffer_pct=None,
):
    state = {
        "last_sent_at": (datetime.utcnow() - timedelta(hours=hours_ago)).isoformat(),
        "last_crash_band": crash_band,
        "last_high_conviction_buys": list(buys or []),
        "last_sell_triages": list(triages or []),
        "last_triggered_stops": list(triggered or []),
        "last_regime_signature": regime,
        "has_major_drawdown": False,
    }
    if cash_buffer_band is not None:
        state["last_cash_buffer_band"] = cash_buffer_band
        state["last_cash_buffer_pct"] = cash_buffer_pct
    return state


# ─── _check_materiality unit tests ───────────────────────────────────────────

class TestCheckMateriality:

    def _call(self, payload, buckets, last_state, trailing=None, drawdowns=None):
        with patch.object(notifier, "_load_json", side_effect=lambda path, default: (
            (trailing or []) if "trailing_stops" in str(path) else default
        )), patch.object(notifier, "_load_drawdown_alerts", return_value=drawdowns or []):
            return _check_materiality(payload, buckets, last_state)

    def test_no_prior_state_always_sends(self):
        payload = _make_payload()
        buckets = _make_buckets()
        should_send, reasons = self._call(payload, buckets, last_state=None)
        assert should_send is True
        assert any("First alert" in r for r in reasons)

    def test_identical_payload_suppresses(self):
        payload = _make_payload(crash_score=47.0, vix=17.0, yc=1.06, epu=350.0)
        buckets = _make_buckets(high_buys=[], triage=[])
        last_state = _state_with(
            crash_band=_crash_band(47.0),
            regime=_regime_signature(payload.market_health),
            hours_ago=1.0,
        )
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is False
        assert reasons == []

    def test_new_high_conviction_buy_forces_send(self):
        payload = _make_payload()
        buckets = _make_buckets(high_buys=["NVDA"])
        last_state = _state_with(buys=[], regime=_regime_signature(payload.market_health),
                                  crash_band=_crash_band(47.0))
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is True
        assert any("NVDA" in r for r in reasons)

    def test_existing_buy_unchanged_suppresses(self):
        payload = _make_payload()
        buckets = _make_buckets(high_buys=["NVDA"])
        last_state = _state_with(buys=["NVDA"], regime=_regime_signature(payload.market_health),
                                  crash_band=_crash_band(47.0))
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is False

    def test_crash_band_change_forces_send(self):
        payload = _make_payload(crash_score=72.0)  # HIGH band
        buckets = _make_buckets()
        last_state = _state_with(
            crash_band="MODERATE",
            regime=_regime_signature(payload.market_health),
        )
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is True
        assert any("Crash risk" in r for r in reasons)

    def test_same_crash_band_no_trigger(self):
        payload = _make_payload(crash_score=47.0)  # stays MODERATE
        buckets = _make_buckets()
        last_state = _state_with(crash_band="MODERATE",
                                  regime=_regime_signature(payload.market_health))
        should_send, _ = self._call(payload, buckets, last_state)
        assert should_send is False

    def test_new_sell_triage_forces_send(self):
        payload = _make_payload()
        buckets = _make_buckets(triage=["TDOC"])
        last_state = _state_with(triages=[], regime=_regime_signature(payload.market_health),
                                  crash_band=_crash_band(47.0))
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is True
        assert any("TDOC" in r for r in reasons)

    def test_new_triggered_stop_forces_send(self):
        payload = _make_payload()
        buckets = _make_buckets()
        trailing = [
            {"ticker": "SHOP", "status": "TRIGGERED", "distance_to_stop_pct": -12.0},
        ]
        last_state = _state_with(triggered=[], regime=_regime_signature(payload.market_health),
                                  crash_band=_crash_band(47.0))
        should_send, reasons = self._call(payload, buckets, last_state, trailing=trailing)
        assert should_send is True
        assert any("SHOP" in r for r in reasons)

    def test_triggered_stop_watch_only_does_not_trigger(self):
        """WATCH stops (not triggered) should not force a send."""
        payload = _make_payload()
        buckets = _make_buckets()
        # distance_to_stop_pct positive = above stop (WATCH), not TRIGGERED
        trailing = [
            {"ticker": "SHOP", "status": "WATCH", "distance_to_stop_pct": 3.0},
        ]
        last_state = _state_with(triggered=[], regime=_regime_signature(payload.market_health),
                                  crash_band=_crash_band(47.0))
        should_send, _ = self._call(payload, buckets, last_state, trailing=trailing)
        assert should_send is False

    def test_regime_signature_change_forces_send(self):
        payload = _make_payload(vix=32.0)  # EXTREME band now
        buckets = _make_buckets()
        last_state = _state_with(
            regime="CALM|NORM|ELEVATED",  # was calm
            crash_band=_crash_band(47.0),
        )
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is True
        assert any("Regime changed" in r for r in reasons)

    def test_major_drawdown_forces_send(self):
        payload = _make_payload()
        buckets = _make_buckets()
        drawdowns = [{"ticker": "DG", "severity": "MAJOR", "summary": "-25% from peak"}]
        last_state = _state_with(regime=_regime_signature(payload.market_health),
                                  crash_band=_crash_band(47.0))
        should_send, reasons = self._call(payload, buckets, last_state, drawdowns=drawdowns)
        assert should_send is True
        assert any("MAJOR drawdown" in r for r in reasons)

    def test_heartbeat_fires_after_24h_with_actionable(self):
        payload = _make_payload()
        buckets = _make_buckets(high_buys=["NVDA"])  # actionable content
        last_state = _state_with(
            buys=["NVDA"],  # same buy — no delta
            hours_ago=25.0,
            regime=_regime_signature(payload.market_health),
            crash_band=_crash_band(47.0),
        )
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is True
        assert any("Heartbeat" in r for r in reasons)

    def test_heartbeat_no_fire_before_24h(self):
        payload = _make_payload()
        buckets = _make_buckets(high_buys=["NVDA"])
        last_state = _state_with(
            buys=["NVDA"],
            hours_ago=12.0,
            regime=_regime_signature(payload.market_health),
            crash_band=_crash_band(47.0),
        )
        should_send, _ = self._call(payload, buckets, last_state)
        assert should_send is False

    def test_heartbeat_no_fire_if_no_actionable(self):
        """Heartbeat should not fire when nothing is actionable, even after 24h."""
        payload = _make_payload()
        buckets = _make_buckets(high_buys=[], triage=[])
        last_state = _state_with(
            hours_ago=30.0,
            regime=_regime_signature(payload.market_health),
            crash_band=_crash_band(47.0),
        )
        should_send, _ = self._call(payload, buckets, last_state)
        assert should_send is False


# ─── send_alert integration tests (SMTP mocked) ──────────────────────────────

class TestSendAlertMateriality:
    """Integration-level tests that call send_alert() with all I/O mocked."""

    def _make_patches(self, trailing=None, drawdowns=None, drift_status=None,
                      inst_sentiment=None):
        patches = {
            "_smtp_send": patch.object(notifier, "_smtp_send", return_value=True),
            "_split_signals": patch.object(notifier, "_split_signals"),
            "_compute_changes": patch.object(notifier, "_compute_changes", return_value=[]),
            "_load_previous_payload": patch.object(notifier, "_load_previous_payload",
                                                   return_value=None),
            "_collect_holdings": patch.object(notifier, "_collect_holdings", return_value=set()),
            "_load_json": patch.object(notifier, "_load_json", side_effect=lambda p, d: (
                trailing if "trailing_stops" in str(p) else d
            )),
            "_load_drawdown_alerts": patch.object(notifier, "_load_drawdown_alerts",
                                                  return_value=drawdowns or []),
            "_load_notifier_state": patch.object(notifier, "_load_notifier_state"),
            "_save_notifier_state": patch.object(notifier, "_save_notifier_state"),
            "_load_inst_sentiment": patch.object(notifier, "_load_inst_sentiment",
                                                 return_value=inst_sentiment or {}),
        }
        return patches

    def _base_patches(self, buckets, last_state, trailing=None, drawdowns=None):
        """Return a list of context managers that mock all I/O in send_alert."""
        return [
            patch.object(notifier, "_smtp_send", return_value=True),
            patch.object(notifier, "_split_signals", return_value=buckets),
            patch.object(notifier, "_compute_changes", return_value=[]),
            patch.object(notifier, "_load_previous_payload", return_value=None),
            patch.object(notifier, "_collect_holdings", return_value=set()),
            patch.object(notifier, "_load_json", side_effect=lambda p, d: (
                (trailing or []) if "trailing_stops" in str(p) else d
            )),
            patch.object(notifier, "_load_drawdown_alerts", return_value=drawdowns or []),
            patch.object(notifier, "_load_notifier_state", return_value=last_state),
            patch.object(notifier, "_save_notifier_state"),
            patch.object(notifier, "format_digest", return_value="plain text"),
            patch.object(notifier, "_build_email_html", return_value="<html/>"),
            patch.object(notifier, "_build_sms", return_value="sms"),
        ]

    def test_first_call_sends(self):
        payload = _make_payload()
        buckets = _make_buckets()

        patches = self._base_patches(buckets, last_state=None)
        with patches[0] as mock_smtp, patches[1], patches[2], patches[3], \
             patches[4], patches[5], patches[6], patches[7], \
             patches[8] as mock_save, patches[9], patches[10], patches[11]:
            result = notifier.send_alert(payload, config={})

        assert result["sent"] is True
        assert result["suppressed_reason"] is None
        mock_save.assert_called_once()

    def test_identical_second_call_suppresses(self):
        payload = _make_payload(crash_score=47.0, vix=17.0, yc=1.06, epu=350.0)
        buckets = _make_buckets()  # no high_buys, no triage
        last_state = _state_with(
            crash_band=_crash_band(47.0),
            regime=_regime_signature(payload.market_health),
        )

        patches = self._base_patches(buckets, last_state=last_state)
        with patches[0] as mock_smtp, patches[1], patches[2], patches[3], \
             patches[4], patches[5], patches[6], patches[7], \
             patches[8] as mock_save, patches[9], patches[10], patches[11]:
            result = notifier.send_alert(payload, config={})

        assert result["sent"] is False
        assert result["suppressed_reason"] == "no material change"
        mock_smtp.assert_not_called()
        mock_save.assert_not_called()

    def test_new_high_conviction_buy_overrides_suppression(self):
        payload = _make_payload(crash_score=47.0, vix=17.0, yc=1.06, epu=350.0)
        buckets = _make_buckets(high_buys=["NVDA"])
        last_state = _state_with(
            buys=[],  # NVDA is new
            crash_band=_crash_band(47.0),
            regime=_regime_signature(payload.market_health),
        )

        patches = self._base_patches(buckets, last_state=last_state)
        with patches[0] as mock_smtp, patches[1], patches[2], patches[3], \
             patches[4], patches[5], patches[6], patches[7], \
             patches[8] as mock_save, patches[9], patches[10], patches[11]:
            result = notifier.send_alert(payload, config={})

        assert result["sent"] is True
        assert any("NVDA" in r for r in result["delta_reasons"])
        mock_smtp.assert_called()
        mock_save.assert_called_once()

    def test_crash_band_change_forces_send(self):
        payload = _make_payload(crash_score=72.0)  # HIGH band
        buckets = _make_buckets()
        last_state = _state_with(
            crash_band="MODERATE",
            regime=_regime_signature(payload.market_health),
        )

        patches = self._base_patches(buckets, last_state=last_state)
        with patches[0] as mock_smtp, patches[1], patches[2], patches[3], \
             patches[4], patches[5], patches[6], patches[7], \
             patches[8], patches[9], patches[10], patches[11]:
            result = notifier.send_alert(payload, config={})

        assert result["sent"] is True
        assert any("Crash risk" in r for r in result["delta_reasons"])
        mock_smtp.assert_called()


# ─── V4 cash-buffer band-change trigger (exp205) ─────────────────────────────

class TestCashBufferBand:
    """The cash-buffer band-change alert is V4's operator-in-loop lynchpin."""

    def _call(self, payload, buckets, last_state):
        with patch.object(notifier, "_load_json", side_effect=lambda path, default: default), \
             patch.object(notifier, "_load_drawdown_alerts", return_value=[]):
            return _check_materiality(payload, buckets, last_state)

    def test_band_helper_boundaries(self):
        assert notifier._cash_buffer_band(10.0) == ("[<14]", 0)
        assert notifier._cash_buffer_band(14.0) == ("[14-18]", 25)
        assert notifier._cash_buffer_band(18.0) == ("[18-22]", 50)
        assert notifier._cash_buffer_band(22.0) == ("[22-30]", 75)
        assert notifier._cash_buffer_band(30.0) == ("[>=30]", 100)

    def test_band_crossing_up_forces_send(self):
        # VIX 16 (25% band) -> 19 (50% band); regime stays NORMAL so only the
        # cash-buffer trigger fires.
        payload = _make_payload(vix=19.0)
        buckets = _make_buckets()
        last_state = _state_with(
            regime=_regime_signature(payload.market_health),
            crash_band=_crash_band(47.0),
            cash_buffer_band="[14-18]",
            cash_buffer_pct=25,
        )
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is True
        cb = [r for r in reasons if "CASH-BUFFER" in r]
        assert cb and "50% cash sleeve (was 25%)" in cb[0]

    def test_band_crossing_down_forces_send(self):
        # VIX falling back: 19 (50%) -> 16 (25%). Releasing cash.
        payload = _make_payload(vix=16.0)
        buckets = _make_buckets()
        last_state = _state_with(
            regime=_regime_signature(payload.market_health),
            crash_band=_crash_band(47.0),
            cash_buffer_band="[18-22]",
            cash_buffer_pct=50,
        )
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is True
        cb = [r for r in reasons if "CASH-BUFFER" in r]
        assert cb and "release down to 25% cash sleeve (was 50%)" in cb[0]

    def test_stable_band_suppresses(self):
        # VIX 16 -> 16.5, both in [14-18] band. No cash-buffer alert.
        payload = _make_payload(vix=16.5)
        buckets = _make_buckets()
        last_state = _state_with(
            regime=_regime_signature(payload.market_health),
            crash_band=_crash_band(47.0),
            cash_buffer_band="[14-18]",
            cash_buffer_pct=25,
        )
        should_send, reasons = self._call(payload, buckets, last_state)
        assert should_send is False
        assert not any("CASH-BUFFER" in r for r in reasons)

    def test_missing_prior_band_does_not_false_fire(self):
        # Old state files predate the cash-buffer key — must not spuriously alert.
        payload = _make_payload(vix=19.0)
        buckets = _make_buckets()
        last_state = _state_with(
            regime=_regime_signature(payload.market_health),
            crash_band=_crash_band(47.0),
        )  # no cash_buffer_band key
        should_send, reasons = self._call(payload, buckets, last_state)
        assert not any("CASH-BUFFER" in r for r in reasons)

    def test_snapshot_persists_cash_band(self):
        payload = _make_payload(vix=19.0)
        buckets = _make_buckets()
        with patch.object(notifier, "_load_json", side_effect=lambda p, d: d), \
             patch.object(notifier, "_load_drawdown_alerts", return_value=[]):
            snap = _snapshot_current_state(payload, buckets)
        assert snap["last_cash_buffer_band"] == "[18-22]"
        assert snap["last_cash_buffer_pct"] == 50
