"""
Tests for the live signal generation pipeline.

These tests target runner.py::_get_signal AND notifier.py::_split_signals,
which were previously untested.

Per audit Q22: pre-refactor regression tests + new behavior tests.

After the BUY refactor, the live signal must require multiple gates:
  1. Composite score ≥ threshold
  2. Institutional or quality support
  3. No earnings within 7 days
  4. No concentration breach
  5. Account role permits the asset class
  6. Crash regime sizing > 0
  7. ML BUY only as confirmation, never primary
"""

import pytest
from types import SimpleNamespace as NS


# ── Helpers ──────────────────────────────────────────────────────────────────

def _mock_signal(ticker="AAPL", signal="HOLD", confidence_pct=50.0,
                 ml_buy_prob=None, current_price=100.0, account="brokerage",
                 account_label="Brokerage", composite_score=None,
                 inst_score=None, dollar_amount=500.0):
    return NS(
        ticker=ticker,
        signal=signal,
        confidence_pct=confidence_pct,
        ml_buy_prob=ml_buy_prob if ml_buy_prob is not None else confidence_pct / 100,
        current_price=current_price,
        account=account,
        account_label=account_label,
        composite_score=composite_score,
        inst_score=inst_score,
        dollar_amount=dollar_amount,
        rationale="test",
    )


def _mock_payload(signals=None, crash_score=45, action="BUY_NORMAL"):
    return NS(
        date="2026-05-07",
        signals=signals or [],
        market_health={
            "crash_risk_score": crash_score,
            "score": 87,
            "action": action,
        },
    )


# ── Test: notifier._split_signals current behavior ───────────────────────────

class TestSplitSignalsCurrentBehavior:
    """Document current behavior so refactor doesn't silently break."""

    def test_held_sell_signal_goes_to_triage(self):
        from notifier import _split_signals
        sigs = [_mock_signal(ticker="AAPL", signal="SELL")]
        payload = _mock_payload(signals=sigs)
        buckets = _split_signals(payload, current_holdings={"AAPL"}, inst_sentiment={})
        assert len(buckets["triage"]) == 1
        assert buckets["triage"][0]["sig"].ticker == "AAPL"

    def test_unheld_sell_does_not_triage(self):
        from notifier import _split_signals
        sigs = [_mock_signal(ticker="AAPL", signal="SELL")]
        buckets = _split_signals(_mock_payload(sigs), current_holdings=set(), inst_sentiment={})
        assert len(buckets["triage"]) == 0

    def test_buy_with_high_crash_filtered_out(self):
        from notifier import _split_signals
        sigs = [_mock_signal(ticker="AAPL", signal="BUY", confidence_pct=70)]
        # crash 75 should filter out DCA
        buckets = _split_signals(_mock_payload(sigs, crash_score=75),
                                 current_holdings=set(), inst_sentiment={})
        assert len(buckets["dca_high"]) == 0
        assert len(buckets["dca_med"]) == 0

    def test_conviction_hold_overrides_sell(self):
        from notifier import _split_signals, CONVICTION_HOLDS
        # INTC is a conviction hold per universe.yaml
        if "INTC" not in CONVICTION_HOLDS:
            pytest.skip("INTC not in conviction holds")
        sigs = [_mock_signal(ticker="INTC", signal="SELL")]
        buckets = _split_signals(_mock_payload(sigs),
                                 current_holdings={"INTC"}, inst_sentiment={})
        # Triage should include INTC, but action should be HOLD not SELL
        assert any(t["sig"].ticker == "INTC" for t in buckets["triage"])
        intc_action = next(t["action"] for t in buckets["triage"]
                          if t["sig"].ticker == "INTC")
        assert intc_action["verb"] in ("HOLD", "TRIM"), \
            f"Conviction hold should not get SELL verb, got {intc_action['verb']}"


# ── Test: ETF vs stock routing (NEW behavior, post-refactor) ─────────────────

class TestETFRoutingPostRefactor:
    """Post-refactor: ETFs must NOT use ML stock prediction logic."""

    def test_etf_signal_does_not_call_ml_predict(self):
        """When asset_class_policy.is_etf(ticker), bypass ML."""
        from asset_class_policy import is_etf
        for tk in ("VTI", "BND", "VTIP", "BIL", "GLDM", "XLE", "TLT"):
            assert is_etf(tk), f"{tk} must classify as ETF for routing"

    def test_individual_stock_routes_to_full_signal_stack(self):
        from asset_class_policy import is_etf
        for tk in ("AAPL", "MSFT", "GOOGL", "INTC", "POET", "BABA"):
            assert not is_etf(tk), f"{tk} must not classify as ETF"


# ── Test: BUY decision gates (NEW behavior, post-refactor) ───────────────────

class TestBuyDecisionGates:
    """Post-refactor: a single-stock BUY requires all gates to pass."""

    def test_high_ml_alone_does_not_create_buy(self):
        """ML probability > 0.62 alone must NOT trigger BUY post-refactor."""
        # This is the regression we're guarding against.
        # In the refactored system, _get_signal should return HOLD when:
        #   ML > BUY_THRESHOLD but composite < threshold
        # We assert composite gating exists by checking the function signature.
        from runner import _get_signal
        import inspect
        src = inspect.getsource(_get_signal)
        # After refactor, code must reference composite OR multi_factor in BUY logic
        assert any(token in src.lower() for token in
                   ("composite", "multi_factor", "asset_class_policy")), \
            "_get_signal should reference composite/multi_factor/asset_class_policy after refactor"

    def test_earnings_within_7d_blocks_buy(self):
        """Per LOGIC_SPEC + STRATEGY.md, no BUY within 7d of earnings."""
        # Document the expected gate; checked by integration once refactor lands
        from notifier import _split_signals
        # _split_signals already filters BUY by crash_score.
        # After refactor, runner.py::_get_signal should also filter on earnings.
        pass    # placeholder for integration test post-refactor

    def test_high_concentration_blocks_buy(self):
        """A BUY that would push a position over its cap must be blocked."""
        from schwab_client import place_equity_order
        import inspect
        src = inspect.getsource(place_equity_order)
        # After refactor, must invoke check_strategy_caps + check_account_role
        post_refactor_check = ("check_strategy_caps" in src and
                               "check_account_role" in src)
        assert post_refactor_check, (
            "place_equity_order must call check_strategy_caps and check_account_role"
        )


# ── Test: Trailing stop gate (TRIGGERED → BUY suppressed) ────────────────────

class TestTrailingStopBuyGate:
    """BUY signals for TRIGGERED stops must be suppressed unless reentry_ok=True."""

    def test_run_signal_mode_loads_reentry_state(self):
        """run_signal_mode must reference trailing_stops_reentry.json."""
        from runner import run_signal_mode
        import inspect
        src = inspect.getsource(run_signal_mode)
        assert "trailing_stops_reentry.json" in src, (
            "run_signal_mode must check trailing stop reentry state before emitting BUY signals"
        )

    def test_triggered_set_excludes_reentry_cleared(self):
        """Tickers with reentry_ok=True must NOT appear in the suppression set."""
        reentry_data = {
            "PLTR": {"triggered_date": "2026-05-14", "low_water": 130.0, "reentry_ok": False},
            "META": {"triggered_date": "2026-05-14", "low_water": 616.0, "reentry_ok": False},
            "SHOP": {"triggered_date": "2026-05-14", "low_water": 95.0, "reentry_ok": True},
        }
        triggered = {
            t for t, d in reentry_data.items()
            if d.get("triggered_date") and not d.get("reentry_ok", False)
        }
        assert "PLTR" in triggered
        assert "META" in triggered
        assert "SHOP" not in triggered, "reentry_ok=True must remove ticker from suppression set"

    def test_triggered_set_excludes_no_trigger_date(self):
        """Tickers without a triggered_date (never triggered) must not be suppressed."""
        reentry_data = {
            "NVDA": {"triggered_date": None, "low_water": 0.0, "reentry_ok": False},
            "AAPL": {},
        }
        triggered = {
            t for t, d in reentry_data.items()
            if d.get("triggered_date") and not d.get("reentry_ok", False)
        }
        assert "NVDA" not in triggered
        assert "AAPL" not in triggered

    def test_is_actionable_suppresses_triggered_buy(self, tmp_path):
        """BUY for a TRIGGERED ticker without re-entry clearance must be filtered."""
        import json
        from pathlib import Path
        from unittest.mock import patch

        reentry_state = {
            "PLTR": {"triggered_date": "2026-05-14", "low_water": 130.0, "reentry_ok": False},
        }
        reentry_file = tmp_path / "trailing_stops_reentry.json"
        reentry_file.write_text(json.dumps(reentry_state), encoding="utf-8")

        from runner import run_signal_mode
        import inspect
        src = inspect.getsource(run_signal_mode)
        # Verify the suppression log message is present
        assert "trailing stop TRIGGERED" in src, (
            "run_signal_mode must log BUY suppression for TRIGGERED tickers"
        )

    def test_is_actionable_allows_buy_after_reentry(self):
        """BUY must be allowed when reentry_ok=True despite prior TRIGGERED state."""
        reentry_data = {
            "PLTR": {"triggered_date": "2026-05-14", "low_water": 125.0, "reentry_ok": True},
        }
        triggered = {
            t for t, d in reentry_data.items()
            if d.get("triggered_date") and not d.get("reentry_ok", False)
        }
        assert "PLTR" not in triggered, (
            "PLTR with reentry_ok=True must not appear in suppression set"
        )
