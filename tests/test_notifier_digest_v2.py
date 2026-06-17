"""Tests for notifier.py digest v2 format."""
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─── Minimal stubs ────────────────────────────────────────────────────────────

@dataclass
class _Signal:
    ticker: str
    signal: str
    confidence_pct: float
    current_price: float
    rationale: str
    account: str = "test"
    account_label: str = "Test"
    stop_loss: float = 0.0
    take_profit: float = 0.0
    top_features: list = None
    dollar_amount: float = 0.0
    shares: int = 0
    position_pct: float = 0.0

    def __post_init__(self):
        if self.top_features is None:
            self.top_features = []


@dataclass
class _Payload:
    date: str
    market_health: dict
    signals: list
    institutional_summary: str = ""
    political_summary: str = ""
    dca_reminder: Optional[str] = None
    bubble_warning: Optional[str] = None
    crash_warning: Optional[str] = None


def _base_mh(**kwargs):
    mh = {
        "score": 65.0,
        "action": "HOLD",
        "crash_risk_score": 45.0,
        "crash_risk_label": "MODERATE",
        "vix": 18.5,
        "yield_curve_t10y3m": 0.40,
        "spy_regime": "Bull Trend",
        "summary": "VIX 18.5 CALM | Buffett EXTREME",
        "bubble_risk": "LOW",
    }
    mh.update(kwargs)
    return mh


def _make_payload(signals=None, **mh_kwargs):
    return _Payload(
        date="2026-05-14",
        market_health=_base_mh(**mh_kwargs),
        signals=signals or [],
    )


# ─── Helpers for mocking output files ─────────────────────────────────────────

EMPTY_TRAILING = []
EMPTY_DRAWDOWN = []
EMPTY_FORM4 = {"candidates": []}
EMPTY_TRIG = {}

TRIGGERED_STOP = [
    {
        "ticker": "SHOP",
        "status": "TRIGGERED",
        "current_price": 95.40,
        "suggested_stop": 126.34,
        "distance_to_stop_pct": -24.49,
        "peak_price": 168.45,
        "daily_vol_pct": 4.52,
        "vix_regime": "NORMAL",
    }
]

WATCH_STOP = [
    {
        "ticker": "BAC",
        "status": "WATCH",
        "current_price": 49.84,
        "suggested_stop": 49.53,
        "distance_to_stop_pct": 0.63,
    }
]

MAJOR_DRAWDOWN = [
    {
        "ticker": "SHOP",
        "severity": "MAJOR",
        "summary": "-4.4% today · -11.4% in 7d · -39.6% from 90d high",
        "pct_1d": -4.45,
    }
]

FORM4_CANDIDATES = {
    "candidates": [
        {"ticker": "SAIC", "composite_score": 100.0, "current_price": 92.11,
         "sector": "Technology", "num_csuite": 4},
        {"ticker": "RLI", "composite_score": 91.5, "current_price": 50.03,
         "sector": "Financial Services", "num_csuite": 2},
        {"ticker": "DKL", "composite_score": 84.83, "current_price": 51.53,
         "sector": "Energy", "num_csuite": 7},
        {"ticker": "TSLA", "composite_score": 60.0, "current_price": 445.66,
         "sector": "Consumer Cyclical", "num_csuite": 0},
    ]
}


def _patch_loaders(
    trailing=EMPTY_TRAILING,
    drawdown=EMPTY_DRAWDOWN,
    form4=EMPTY_FORM4,
    trig=EMPTY_TRIG,
    inst=None,
):
    """Return a context-manager stack of patches for notifier output loaders."""
    if inst is None:
        inst = {}
    return mock.patch.multiple(
        "notifier",
        _load_json=mock.Mock(side_effect=lambda path, default: {
            "trailing_stops.json": trailing,
            "discovery_form4_candidates.json": form4,
            "trigger_state.json": trig,
        }.get(path.name, default)),
        _load_drawdown_alerts=mock.Mock(return_value=drawdown),
        _load_inst_sentiment=mock.Mock(return_value=inst),
        CONVICTION_HOLDS={},
    )


# ─── Tests ────────────────────────────────────────────────────────────────────

class TestFormatDigestV2:

    def test_triggered_sell_appears_first(self):
        payload = _make_payload(signals=[
            _Signal("AAPL", "BUY", 70, 180.0, "oversold"),
        ])
        with _patch_loaders(trailing=TRIGGERED_STOP):
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        lines = out.splitlines()
        action_idx = next(i for i, l in enumerate(lines) if "TODAY'S ACTIONS" in l)
        triggered_idx = next(i for i, l in enumerate(lines) if "TRIGGERED" in l)
        buy_idx = next((i for i, l in enumerate(lines) if l.strip().startswith("BUY:")), None)
        # TRIGGERED must come before BUY in the LEAD section
        assert triggered_idx > action_idx
        assert buy_idx is None or triggered_idx < buy_idx

    def test_lead_shows_max_3_buys(self):
        signals = [_Signal(f"T{i}", "BUY", 60 + i, 10.0 * i, f"reason {i}") for i in range(6)]
        payload = _make_payload(signals=signals)
        with _patch_loaders():
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        buy_lines = [l for l in out.splitlines() if l.strip().startswith("BUY:")]
        assert len(buy_lines) == 3

    def test_mid_shows_drawdown_alerts(self):
        payload = _make_payload()
        with _patch_loaders(drawdown=MAJOR_DRAWDOWN):
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        assert "DRAWDOWN" in out
        assert "SHOP" in out

    def test_mid_shows_watch_stop_within_2pct(self):
        payload = _make_payload()
        with _patch_loaders(trailing=WATCH_STOP):
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        assert "WATCH" in out
        assert "BAC" in out

    def test_footer_shows_form4_top3_only(self):
        payload = _make_payload()
        with _patch_loaders(form4=FORM4_CANDIDATES):
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        assert "DISCOVERY" in out
        assert "SAIC" in out
        assert "RLI" in out
        assert "DKL" in out
        # 4th candidate should NOT appear
        assert "TSLA" not in out.split("DISCOVERY")[1]

    def test_footer_omitted_when_no_form4_file(self):
        payload = _make_payload()
        with _patch_loaders(form4={"candidates": []}):
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        assert "DISCOVERY" not in out

    def test_no_actions_message_when_empty(self):
        payload = _make_payload()
        with _patch_loaders():
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        assert "No actions today" in out

    def test_v_recovery_flag_in_macro(self):
        payload = _make_payload()
        trig = {"spy_drawdown_pct": -6.5}
        with _patch_loaders(trig=trig):
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        assert "V-RECOVERY MODE" in out

    def test_no_v_recovery_flag_when_small_drawdown(self):
        payload = _make_payload()
        trig = {"spy_drawdown_pct": -2.0}
        with _patch_loaders(trig=trig):
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        assert "V-RECOVERY" not in out

    def test_ascii_only_output(self):
        """Digest must be 7-bit ASCII for SMS gateway compatibility."""
        payload = _make_payload(signals=[
            _Signal("PLTR", "BUY", 70, 25.0, "oversold RSI"),
        ])
        with _patch_loaders(form4=FORM4_CANDIDATES, drawdown=MAJOR_DRAWDOWN):
            from notifier import format_digest_v2
            out = format_digest_v2(payload)
        out.encode("ascii")  # raises UnicodeEncodeError if non-ASCII chars present

    def test_format_digest_routes_to_v2_by_default(self):
        import notifier
        payload = _make_payload()
        with _patch_loaders():
            with mock.patch.object(notifier, "USE_DIGEST_V2", True):
                with mock.patch("notifier.format_digest_v2", wraps=notifier.format_digest_v2) as spy:
                    notifier.format_digest(payload)
                    spy.assert_called_once()

    def test_format_digest_routes_to_v1_when_disabled(self):
        import notifier
        payload = _make_payload()
        with mock.patch.object(notifier, "USE_DIGEST_V2", False):
            with mock.patch("notifier.format_digest_v1", wraps=notifier.format_digest_v1) as spy:
                notifier.format_digest(payload)
                spy.assert_called_once()
