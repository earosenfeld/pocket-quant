"""Tests for Problem A fixes: content-based 13F cache staleness and the
market-health data_valid flag (runner.py)."""

import json
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runner import (_json_cache_is_fresh, _cache_is_fresh, DailyPayload, _payload_to_dict,
                     _blend_crash_risk)


def _days_ago(n: int) -> str:
    return (datetime.now() - timedelta(days=n)).strftime("%Y-%m-%d")


def _write_cache(fetched: str) -> Path:
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
    json.dump({"summary": "", "crash_score": 50.0, "breakdown": [],
               "ticker_sentiment": {}, "fetched": fetched}, tmp)
    tmp.close()
    return Path(tmp.name)


class TestJsonCacheIsFresh:
    def test_fresh_content_is_fresh(self):
        path = _write_cache(_days_ago(5))
        try:
            assert _json_cache_is_fresh(path, days=30) is True
        finally:
            path.unlink()

    def test_stale_content_is_stale_even_with_recent_mtime(self):
        """The core Problem A bug: a file whose *content* says 64 days old must
        be detected as stale even though touching it just now resets mtime to
        'fresh'. This is exactly what happened to institutional_cache.json —
        a 2026-06-17 commit reset mtime while fetched stayed 2026-05-04."""
        path = _write_cache(_days_ago(64))
        try:
            # mtime is "now" (just wrote the file) — the old mtime-based check
            # would incorrectly report this as fresh.
            assert _cache_is_fresh(path, days=30) is True
            # content-based check correctly reports stale.
            assert _json_cache_is_fresh(path, days=30) is False
        finally:
            path.unlink()

    def test_missing_file_is_not_fresh(self):
        assert _json_cache_is_fresh(Path("/tmp/does_not_exist_xyz.json"), days=30) is False

    def test_missing_fetched_field_falls_back_to_mtime(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
        json.dump({"summary": "", "crash_score": 50.0}, tmp)
        tmp.close()
        path = Path(tmp.name)
        try:
            # No 'fetched' key -> falls back to (fresh) mtime check.
            assert _json_cache_is_fresh(path, days=30) is True
        finally:
            path.unlink()

    def test_corrupt_json_falls_back_to_mtime_not_crash(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
        tmp.write("{not valid json")
        tmp.close()
        path = Path(tmp.name)
        try:
            assert _json_cache_is_fresh(path, days=30) is True
        finally:
            path.unlink()


class TestMarketHealthDataValid:
    """Exercises the data_valid computation inline (mirrors runner.py's logic)
    since it's computed inline in run_signal_mode rather than a standalone
    function — these tests pin the threshold behavior."""

    @staticmethod
    def _data_valid(crash_risk_breakdown: dict) -> bool:
        _crb = crash_risk_breakdown or {}
        unknown_ct = sum(1 for v in _crb.values() if str(v.get("signal", "")).startswith("UNKNOWN"))
        return not (_crb and unknown_ct >= max(1, int(len(_crb) * 0.8)))

    def test_all_unknown_is_invalid(self):
        breakdown = {f"ind{i}": {"score": 50.0, "signal": "UNKNOWN"} for i in range(16)}
        assert self._data_valid(breakdown) is False

    def test_normal_mixed_signals_is_valid(self):
        breakdown = {
            "buffett_indicator": {"score": 60.0, "signal": "OVERVALUED"},
            "margin_debt": {"score": 40.0, "signal": "NORMAL"},
            "yield_curve": {"score": 30.0, "signal": "NORMAL"},
        }
        assert self._data_valid(breakdown) is True

    def test_empty_breakdown_is_valid_by_default(self):
        # No data to judge (e.g. health module unavailable) — don't false-flag.
        assert self._data_valid({}) is True

    def test_mostly_unknown_with_one_real_signal_is_invalid(self):
        breakdown = {f"ind{i}": {"score": 50.0, "signal": "UNKNOWN"} for i in range(15)}
        breakdown["vix"] = {"score": 60.0, "signal": "ELEVATED"}
        assert self._data_valid(breakdown) is False


class TestPayloadStaleFlagsSerialize:
    """inst_stale_data and data_valid must round-trip into signals_<date>.json
    so downstream readers (paper-tracks, dashboard) can see them."""

    def test_defaults_are_valid_and_not_stale(self):
        payload = DailyPayload(
            date="2026-07-07", market_health={}, institutional_summary="",
            political_summary="", signals=[], dca_reminder=None,
            bubble_warning=None, crash_warning=None,
        )
        assert payload.data_valid is True
        assert payload.inst_stale_data is False
        d = _payload_to_dict(payload)
        assert d["data_valid"] is True
        assert d["inst_stale_data"] is False

    def test_flags_serialize_when_set(self):
        payload = DailyPayload(
            date="2026-07-07", market_health={}, institutional_summary="",
            political_summary="", signals=[], dca_reminder=None,
            bubble_warning=None, crash_warning=None,
            inst_stale_data=True, data_valid=False,
        )
        d = _payload_to_dict(payload)
        assert d["data_valid"] is False
        assert d["inst_stale_data"] is True

    def test_congressional_stale_defaults_false_and_serializes(self):
        payload = DailyPayload(
            date="2026-07-07", market_health={}, institutional_summary="",
            political_summary="", signals=[], dca_reminder=None,
            bubble_warning=None, crash_warning=None,
        )
        assert payload.congressional_stale is False
        assert _payload_to_dict(payload)["congressional_stale"] is False

        stale_payload = DailyPayload(
            date="2026-07-07", market_health={}, institutional_summary="",
            political_summary="", signals=[], dca_reminder=None,
            bubble_warning=None, crash_warning=None,
            congressional_stale=True,
        )
        assert _payload_to_dict(stale_payload)["congressional_stale"] is True


class TestCrashBlendCongressionalStaleness:
    """Dead congressional data source (QuiverQuant 401 since 2026-06-25) must
    not silently blend a frozen political_score into crash risk as if fresh —
    the blend renormalizes to market/institutional only when stale."""

    def test_fresh_data_uses_original_075_020_005_weights(self):
        # base=80, inst=40, political=20 -> 0.75*80 + 0.20*40 + 0.05*20 = 69.0
        result = _blend_crash_risk(base_crash=80.0, inst_score=40.0,
                                    political_score=20.0, congressional_stale=False)
        assert result == pytest.approx(69.0)

    def test_stale_data_renormalizes_to_market_and_inst_only(self):
        # base=80, inst=40 -> (0.75/0.95)*80 + (0.20/0.95)*40 = 71.58 (rounded)
        result = _blend_crash_risk(base_crash=80.0, inst_score=40.0,
                                    political_score=20.0, congressional_stale=True)
        expected = round((0.75 / 0.95) * 80.0 + (0.20 / 0.95) * 40.0, 1)
        assert result == pytest.approx(expected)
        # sanity: differs from the naive (unrenormalized) blend
        naive = round(0.75 * 80.0 + 0.20 * 40.0, 1)
        assert result != naive

    def test_stale_flag_never_lets_political_score_influence_result(self):
        """The staleness flag must never fabricate a score — when stale, the
        blend is bit-identical regardless of what political_score holds,
        including wildly different (fabricated-looking) values."""
        base = _blend_crash_risk(80.0, 40.0, political_score=20.0, congressional_stale=True)
        varied = _blend_crash_risk(80.0, 40.0, political_score=99.0, congressional_stale=True)
        zero = _blend_crash_risk(80.0, 40.0, political_score=0.0, congressional_stale=True)
        assert base == varied == zero


class TestPoliticalDataStaleness:
    """Content-date (not fetch-time) staleness for congressional data, mirroring
    the 13F institutional_cache.json fix (_json_cache_is_fresh)."""

    def test_fresh_data_date_is_not_stale(self):
        from political_tracker import is_political_data_stale, political_data_age_days
        data = {"data_date": _days_ago(5)}
        assert political_data_age_days(data) == 5
        assert is_political_data_stale(data) is False

    def test_old_data_date_is_stale(self):
        from political_tracker import is_political_data_stale, political_data_age_days
        data = {"data_date": _days_ago(21)}
        assert political_data_age_days(data) == 21
        assert is_political_data_stale(data) is True

    def test_boundary_at_14_days_is_not_yet_stale(self):
        from political_tracker import is_political_data_stale
        assert is_political_data_stale({"data_date": _days_ago(14)}) is False
        assert is_political_data_stale({"data_date": _days_ago(15)}) is True

    def test_missing_data_date_is_stale_fail_safe(self):
        from political_tracker import is_political_data_stale, political_data_age_days
        assert political_data_age_days({}) is None
        assert is_political_data_stale({}) is True

    def test_get_political_trades_data_date_is_content_based(self):
        """data_date must reflect the latest disclosed trade date within the
        fetched window, not datetime.now() — otherwise a frozen cache served
        by a dead upstream looks perpetually fresh."""
        # Exercise the real function against a synthetic raw_trades list by
        # monkeypatching the fetch helper's return value.
        import political_tracker as pt
        synthetic_rows = [
            {"Representative": "Test Member", "BioGuideID": "T000001",
             "ReportDate": "2026-05-01", "TransactionDate": "2026-04-20",
             "Ticker": "AAPL", "Transaction": "Sale", "Range": "$1,001 - $15,000",
             "House": "Representatives", "Amount": "1001.0", "Party": "D",
             "last_modified": "2026-05-01"},
        ]
        orig_fetch = pt._fetch_political_trades
        try:
            pt._fetch_political_trades = lambda url, cache_path, max_age_hours=24: (
                synthetic_rows if url == pt.QUIVER_URL else []
            )
            result = pt.get_political_trades(lookback_days=365)
        finally:
            pt._fetch_political_trades = orig_fetch
        assert result["data_date"] == "2026-04-20"


class TestZombieConfidenceGateRemoved:
    """The elevated-crash-risk confidence sub-gates existed only in the live
    runner (_is_actionable), never in strategy_backtest.py — every validated
    V2-V5 promotion ran without them. After ML was retired from BUY (exp70),
    confidence_pct stopped correlating with the BUY driver and the gates
    suppressed nearly all validated BUYs (problem_a_findings.md §3). These
    tests pin their removal so they aren't quietly reintroduced."""

    @staticmethod
    def _actionable_source() -> str:
        import inspect, re
        import runner
        src = inspect.getsource(runner.run_signal_mode)
        m = re.search(r"def _is_actionable\(.*?\n(    def |\n    actionable)", src, re.S)
        assert m, "_is_actionable closure not found in run_signal_mode"
        return m.group(0)

    def test_no_confidence_gating_in_is_actionable(self):
        src = self._actionable_source()
        assert "confidence_pct <" not in src, (
            "confidence-threshold BUY suppression reappeared in _is_actionable — "
            "this diverges live behavior from the validated backtest engine"
        )

    def test_backtest_engine_never_had_confidence_gate(self):
        import pathlib
        bt = pathlib.Path(__file__).resolve().parent.parent / "strategy_backtest.py"
        assert "confidence_pct" not in bt.read_text(encoding="utf-8"), (
            "strategy_backtest.py grew a confidence gate — revalidate before shipping"
        )

    def test_no_rr_coinflip_gate_in_is_actionable(self):
        """The 1.5:1 R:R gate was tautological (stop=price-2ATR, target=price+3ATR
        makes R:R exactly 1.5 by construction) and reduced to a float-rounding
        coin flip that randomly suppressed ~half of BUYs. Pin its removal."""
        # Strip comment lines so explanatory notes about the removal don't trip
        # the assertion — only executable code counts.
        code = "\n".join(
            l for l in self._actionable_source().splitlines()
            if not l.lstrip().startswith("#")
        )
        assert "upside" not in code and "< 1.5" not in code, (
            "R:R gate reappeared in _is_actionable — with 2/3-ATR stop/target "
            "construction this is a rounding coin flip, not a filter"
        )


class TestPositionSizingMatchesValidatedConfig:
    """Live sizing must be the validated flat 8% (BacktestConfig.position_size_pct),
    not the retired Kelly-on-ML-probability formula where abs(prob-0.5) turned a
    strongly-bearish model output into a maximum-size BUY (40% of account)."""

    def test_flat_8pct_regardless_of_prob(self):
        from runner import _position_size
        for prob in (0.1, 0.187, 0.5, 0.9):
            dollars, shares, pct = _position_size(prob, price=100.0,
                                                  account_capital=10_000,
                                                  risk_profile="aggressive")
            assert pct == 8.0, f"prob={prob} produced {pct}% (expected flat 8%)"
            assert dollars == 800.0
            assert shares == 8

    def test_matches_backtest_config_value(self):
        import dataclasses
        from runner import VALIDATED_POSITION_SIZE_PCT
        from strategy_backtest import BacktestConfig
        defaults = {f.name: f.default for f in dataclasses.fields(BacktestConfig)}
        assert VALIDATED_POSITION_SIZE_PCT == defaults["position_size_pct"], (
            "live sizing constant drifted from the validated backtest config"
        )


class TestReentryBlocklistExpiry:
    """The BUY-suppression blocklist must honor the re-entry window expiry
    (~45 calendar days for 30 trading days). Reading trailing_stops_reentry.json
    raw left 14 tickers permanently blocked 54+ days after their triggers."""

    @staticmethod
    def _active(d: dict, today: str = "2026-07-07") -> bool:
        from datetime import datetime
        if not d.get("triggered_date") or d.get("reentry_ok", False):
            return False
        try:
            age = (datetime.strptime(today, "%Y-%m-%d") - datetime.strptime(
                str(d["triggered_date"])[:10], "%Y-%m-%d")).days
        except (ValueError, TypeError):
            return True
        return age <= 45

    def test_recent_trigger_still_blocks(self):
        assert self._active({"triggered_date": "2026-06-25", "reentry_ok": False}) is True

    def test_expired_trigger_no_longer_blocks(self):
        assert self._active({"triggered_date": "2026-05-14", "reentry_ok": False}) is False

    def test_reentry_ok_never_blocks(self):
        assert self._active({"triggered_date": "2026-06-25", "reentry_ok": True}) is False

    def test_unparseable_date_keeps_block(self):
        assert self._active({"triggered_date": "garbage", "reentry_ok": False}) is True

    def test_runner_source_wired(self):
        import inspect, runner
        src = inspect.getsource(runner.run_signal_mode)
        assert "_reentry_block_active" in src and "_reentry_expiry_days" in src, (
            "re-entry expiry filter removed from blocklist construction"
        )


class TestMlSellSignalGatedByDefault:
    """ML was fully retired from BUY and SELL gates 2026-05-20 (exp70: zero SELL
    edge). ml_sell_signal in strategy_backtest.py previously always evaluated
    regardless of enable_ml_confirm, so a future experiment feeding a real
    (non-neutral) ml_prob would silently re-activate a retired signal. Pin that
    the default config never emits an ML-driven SELL_REVIEW."""

    def _cfg(self, **overrides):
        from strategy_backtest import BacktestConfig
        defaults = dict(
            start_date="2024-01-01", end_date="2024-12-31",
            universe=["AAPL"], initial_capital=100_000,
        )
        defaults.update(overrides)
        return BacktestConfig(**defaults)

    def test_default_config_ignores_bearish_ml_prob(self):
        from strategy_backtest import _replay_buy_decision
        cfg = self._cfg()
        assert cfg.enable_ml_sell_signal is False
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=50, inst_score=0.0, crash_score=45,
            days_to_earnings=None, ml_prob=0.05,  # strongly bearish, real (non-neutral) prob
            config=cfg,
        )
        assert sig == "HOLD"
        assert "ml_sell" not in reason

    def test_opt_in_flag_restores_sell_review(self):
        from strategy_backtest import _replay_buy_decision
        cfg = self._cfg(enable_ml_sell_signal=True)
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=50, inst_score=0.0, crash_score=45,
            days_to_earnings=None, ml_prob=0.05,
            config=cfg,
        )
        assert sig == "SELL_REVIEW"
        assert "ml_sell" in reason

    def test_neutral_ml_prob_bit_identical_regardless_of_flag(self):
        """Default behavior with neutral ml_prob (0.5) must be unaffected by the flag."""
        from strategy_backtest import _replay_buy_decision
        kwargs = dict(
            ticker="AAPL", price_features={},
            composite_score=50, inst_score=0.0, crash_score=45,
            days_to_earnings=None, ml_prob=0.5,
        )
        sig_off, reason_off = _replay_buy_decision(config=self._cfg(enable_ml_sell_signal=False), **kwargs)
        sig_on, reason_on = _replay_buy_decision(config=self._cfg(enable_ml_sell_signal=True), **kwargs)
        assert sig_off == sig_on == "HOLD"
        assert reason_off == reason_on


class TestMlProb5dRetirement:
    """Regression pins for f19ab46b (drop ml_prob_5d from live payloads,
    2026-07-12 parity re-check). multi_horizon.predict_5d() is no longer
    called from runner.py; ml_prob_5d/ml_confidence_5d_pct must always be
    None on a live TickerSignal, and no consumer may crash on that None or
    use it to flip a gate."""

    def test_tickersignal_defaults_ml_prob_5d_to_none(self):
        from runner import TickerSignal
        sig = TickerSignal(
            ticker="AAPL", account="acct", account_label="Acct", signal="HOLD",
            confidence_pct=None, current_price=100.0, stop_loss=0.0, take_profit=0.0,
            rationale="", top_features=[], dollar_amount=0.0, shares=0, position_pct=0.0,
        )
        assert sig.ml_prob_5d is None
        assert sig.ml_confidence_5d_pct is None

    def test_get_signal_never_calls_multi_horizon_predict_5d(self):
        """runner.py must not import/call multi_horizon.predict_5d() from the
        live signal path — the model output is retired, not just hidden."""
        import inspect
        import runner
        src = inspect.getsource(runner._get_signal)
        code_lines = [ln for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        code = "\n".join(code_lines)
        assert ".predict_5d(" not in code
        assert "import multi_horizon" not in code

    def test_no_live_consumer_reads_ml_prob_5d_or_conf_5d_pct(self):
        """Static grep-style guard: no live decision/display module may read
        ml_prob_5d/ml_confidence_5d_pct (they are permanently None — any
        consumer doing float() or a threshold compare on them would crash or
        silently no-op a gate). demo_data.py is a UI fixture, not live."""
        root = Path(__file__).resolve().parent.parent
        live_modules = [
            "notifier.py", "deployment_plan.py", "signal_dashboard.py",
            "today_recommendation.py", "evidence_display.py", "trade_actions.py",
            "signal_attribution.py",
        ]
        for name in live_modules:
            text = (root / name).read_text(encoding="utf-8")
            assert "ml_prob_5d" not in text, f"{name} references retired ml_prob_5d"
            assert "conf_5d_pct" not in text, f"{name} references retired conf_5d_pct"
            assert "ml_confidence_5d_pct" not in text, f"{name} references retired ml_confidence_5d_pct"
