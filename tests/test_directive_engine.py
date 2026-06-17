"""Tests for the unified daily-directive engine (exp252).

build_daily_directive() is the single source of truth feeding the email, SMS,
and dashboard. These tests pin the priority ordering, concreteness, and the
ultra-short SMS / subject rendering.
"""
import pytest

from today_recommendation import (
    build_daily_directive,
    directive_to_sms,
    directive_to_plain,
    _cash_buffer_band,
)


def _payload(crash_score=40.0, vix=16.0, regime="BULL_CALM", signals=None, date="2026-05-28"):
    return {
        "date": date,
        "market_health": {
            "crash_risk_score": crash_score,
            "vix": vix,
            "spy_regime": regime,
        },
        "signals": signals or [],
    }


def _universe(holdings=None):
    return {"accounts": {"BROK": {"current_holdings": holdings or [],
                                  "tickers": holdings or []}}}


def _buy_sig(ticker, price=100.0, conf=70.0, account="Roth IRA"):
    return {"ticker": ticker, "signal": "BUY", "confidence_pct": conf,
            "current_price": price, "account_label": account, "account": "ROTH",
            "shares": 0, "dollar_amount": 0, "rationale": "inst accumulation"}


def _sell_sig(ticker, price=10.0, shares=20, account="Brokerage"):
    return {"ticker": ticker, "signal": "SELL", "confidence_pct": 40.0,
            "current_price": price, "account_label": account, "account": "BROK",
            "shares": shares, "dollar_amount": shares * price, "rationale": "stop"}


# ─── cash-buffer band helper ─────────────────────────────────────────────────

def test_cash_buffer_band_boundaries():
    assert _cash_buffer_band(10.0) == ("<14", 0)
    assert _cash_buffer_band(14.0) == ("14-18", 25)
    assert _cash_buffer_band(18.0) == ("18-22", 50)
    assert _cash_buffer_band(22.0) == ("22-30", 75)
    assert _cash_buffer_band(30.0) == (">=30", 100)


# ─── Priority 1: cash-buffer band change leads everything ────────────────────

def test_cash_buffer_move_leads_when_vix_crosses_up():
    # VIX 19 → [18-22] 50%. Last alert was at [14-18] 25%. Also a BUY present.
    pl = _payload(vix=19.0, signals=[_buy_sig("NVDA")])
    last = {"last_cash_buffer_band": "14-18", "last_cash_buffer_pct": 25}
    d = build_daily_directive(pl, _universe(), inst_sentiment={"NVDA": {"score": 0.18}},
                              last_state=last, trailing_stops=[])
    top = d["items"][0]
    assert top["category"] == "CASH_BUFFER"
    assert top["priority"] == 1
    assert "50%" in top["headline"]
    assert "MOVE to 50% cash (VIX 19.0)" == top["sms"]
    # Subject leads with the cash move.
    assert d["subject"].startswith("ACTION: 50% sleeve cash")


def test_cash_buffer_release_when_vix_falls():
    pl = _payload(vix=16.0)
    last = {"last_cash_buffer_band": "18-22", "last_cash_buffer_pct": 50}
    d = build_daily_directive(pl, _universe(), last_state=last, trailing_stops=[])
    top = d["items"][0]
    assert top["category"] == "CASH_BUFFER"
    assert "RELEASE" in top["headline"]
    assert "RELEASE to 25% cash" in top["sms"]


def test_no_cash_buffer_item_when_band_stable():
    pl = _payload(vix=16.5)
    last = {"last_cash_buffer_band": "14-18", "last_cash_buffer_pct": 25}
    d = build_daily_directive(pl, _universe(), last_state=last, trailing_stops=[])
    assert not any(i["category"] == "CASH_BUFFER" for i in d["items"])


def test_missing_prior_band_no_false_move():
    pl = _payload(vix=19.0)
    d = build_daily_directive(pl, _universe(), last_state={}, trailing_stops=[])
    assert not any(i["category"] == "CASH_BUFFER" for i in d["items"])


# ─── Priority 2 > 3: SELL outranks BUY ───────────────────────────────────────

def test_sell_outranks_buy():
    pl = _payload(signals=[_buy_sig("NVDA"), _sell_sig("NIO")])
    d = build_daily_directive(
        pl, _universe(holdings=["NIO"]),
        inst_sentiment={"NVDA": {"score": 0.18}, "NIO": {"score": 0.0}},
        last_state={}, trailing_stops=[])
    cats = [i["category"] for i in d["items"] if i["priority"] <= 3]
    assert cats[0] == "SELL"
    assert "BUY" in cats


def test_buy_item_is_concrete():
    pl = _payload(signals=[_buy_sig("NVDA", price=100.0)])
    d = build_daily_directive(pl, _universe(),
                              inst_sentiment={"NVDA": {"score": 0.18, "buying": ["Renaissance"]}},
                              last_state={}, trailing_stops=[])
    buy = next(i for i in d["items"] if i["category"] == "BUY")
    assert buy["ticker"] == "NVDA"
    assert buy["account"]            # exact account
    assert "sh" in (buy["size"] or "")  # exact share size
    assert "STAGE BUY" in buy["headline"]   # respects dry-run rail
    assert "DRY-RUN" in buy["why"]


# ─── Triggered trailing stops surface as EXIT ────────────────────────────────

def test_triggered_stop_becomes_exit_item():
    pl = _payload()
    ts = [{"ticker": "SHOP", "status": "TRIGGERED", "current_price": 95.4,
           "suggested_stop": 126.3, "distance_to_stop_pct": -24.5}]
    d = build_daily_directive(pl, _universe(), last_state={}, trailing_stops=ts)
    exit_items = [i for i in d["items"] if i["verb"] == "EXIT"]
    assert exit_items and exit_items[0]["ticker"] == "SHOP"
    assert exit_items[0]["category"] == "SELL"


# ─── Priority 6: quiet day → hold, SMS suppressible content ──────────────────

def test_quiet_day_says_hold():
    pl = _payload(vix=12.0, crash_score=30.0)  # below 14 band, low crash
    d = build_daily_directive(pl, _universe(), last_state={}, trailing_stops=[],
                              asset_location_actions={})
    assert d["has_actions"] is False
    assert any(i["category"] == "HOLD" for i in d["items"])
    assert "hold" in d["subject"].lower()
    sms = directive_to_sms(d)
    assert "No action" in sms


def test_quiet_day_sms_is_short():
    pl = _payload(vix=12.0, crash_score=30.0)
    d = build_daily_directive(pl, _universe(), last_state={}, trailing_stops=[],
                              asset_location_actions={})
    sms = directive_to_sms(d)
    assert len(sms.splitlines()) <= 2


# ─── SMS is ultra-short on a busy day ────────────────────────────────────────

def test_sms_leads_with_cash_then_one_more():
    pl = _payload(vix=19.0, signals=[_buy_sig("NVDA", price=100.0)])
    last = {"last_cash_buffer_band": "14-18", "last_cash_buffer_pct": 25}
    d = build_daily_directive(pl, _universe(),
                              inst_sentiment={"NVDA": {"score": 0.18}},
                              last_state=last, trailing_stops=[])
    sms = directive_to_sms(d)
    assert sms.startswith("pocket-quant: MOVE to 50% cash")
    assert "Details in email." in sms
    assert len(sms.splitlines()) == 2


# ─── plain + ASCII safety for SMS gateway ────────────────────────────────────

def test_sms_is_ascii():
    pl = _payload(vix=19.0, signals=[_buy_sig("NVDA")])
    last = {"last_cash_buffer_band": "14-18", "last_cash_buffer_pct": 25}
    d = build_daily_directive(pl, _universe(),
                              inst_sentiment={"NVDA": {"score": 0.18}},
                              last_state=last, trailing_stops=[])
    directive_to_sms(d).encode("ascii")  # raises if non-ASCII


def test_plain_has_footer_and_headline():
    pl = _payload(signals=[_buy_sig("NVDA")])
    d = build_daily_directive(pl, _universe(),
                              inst_sentiment={"NVDA": {"score": 0.18}},
                              last_state={}, trailing_stops=[])
    plain = directive_to_plain(d)
    assert "TODAY'S DIRECTIVE" in plain
    assert "Posture:" in plain
    assert "Cash sleeve" in plain


# ─── posture follows crash band / cash sleeve ────────────────────────────────

def test_posture_defensive_when_high_cash_sleeve():
    pl = _payload(vix=25.0)  # 75% sleeve
    last = {"last_cash_buffer_band": "18-22", "last_cash_buffer_pct": 50}
    d = build_daily_directive(pl, _universe(), last_state=last, trailing_stops=[])
    assert d["posture"] == "DEFENSIVE"


# ─── dict-payload + object-payload parity (notifier vs dashboard) ────────────

class _ObjSig:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_object_shaped_signals_work():
    sig = _ObjSig(ticker="NVDA", signal="BUY", confidence_pct=70.0,
                  current_price=100.0, account_label="Roth IRA", account="ROTH",
                  shares=0, dollar_amount=0, rationale="x")
    pl = {"date": "2026-05-28",
          "market_health": {"crash_risk_score": 40.0, "vix": 16.0, "spy_regime": "BULL"},
          "signals": [sig]}
    d = build_daily_directive(pl, _universe(),
                              inst_sentiment={"NVDA": {"score": 0.18}},
                              last_state={}, trailing_stops=[])
    assert any(i["category"] == "BUY" and i["ticker"] == "NVDA" for i in d["items"])
