"""
Free notification layer — Gmail SMTP + carrier email-to-SMS gateway.

Sends only material events: held-position triage, HIGH-conviction DCA candidates,
crash-risk threshold crossings, and big-fish moves on names you hold.
Compares to yesterday's payload to compute deltas.

Setup: enable 2-Step Verification, generate Gmail App Password, add to .env:
  GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
  ALERT_TO_PHONE=+18055550100
  SMS_CARRIER=googlefi   (or att / verizon / tmobile / ...)
"""

import json
import logging
import os
import smtplib
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import yaml
from dotenv import load_dotenv

import alert_history as _alert_history
from evidence_display import evidence_line_short

load_dotenv()
logger = logging.getLogger(__name__)

CARRIER_GATEWAYS = {
    "googlefi": "{number}@msg.fi.google.com",
    "fi": "{number}@msg.fi.google.com",
    "att": "{number}@txt.att.net",
    "verizon": "{number}@vtext.com",
    "tmobile": "{number}@tmomail.net",
    "sprint": "{number}@messaging.sprintpcs.com",
    "boost": "{number}@sms.myboostmobile.com",
    "cricket": "{number}@sms.cricketwireless.net",
    "metro": "{number}@mymetropcs.com",
    "uscellular": "{number}@email.uscc.net",
}

GMAIL_ADDRESS = os.getenv("GMAIL_ADDRESS", "user@example.com")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "")
ALERT_TO_EMAIL = os.getenv("ALERT_TO_EMAIL", "user@example.com")
ALERT_TO_PHONE = os.getenv("ALERT_TO_PHONE", "")
SMS_CARRIER = os.getenv("SMS_CARRIER", "").lower()

OUTPUT_DIR = Path("output")


# ─── Materiality filtering ────────────────────────────────────────────────────

def _crash_band(score: float) -> str:
    if score >= 85: return "CRITICAL"
    if score >= 70: return "HIGH"
    if score >= 50: return "ELEVATED"
    if score >= 25: return "MODERATE"
    return "LOW"


def _load_previous_payload(today: str) -> dict | None:
    """Load most recent signal JSON that's NOT today's, for delta comparison."""
    files = sorted(OUTPUT_DIR.glob("signals_*.json"), reverse=True)
    for f in files:
        if today not in f.name:
            try:
                return json.load(open(f))
            except Exception:
                continue
    return None


def _load_drawdown_alerts() -> list[dict]:
    """Load cached drawdown alerts (computed by drawdown_alerts.py)."""
    p = OUTPUT_DIR / "drawdown_cache.json"
    if not p.exists():
        return []
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return []


def _compute_changes(payload, prev: dict | None) -> list[str]:
    """Return list of human-readable change events worth surfacing in the alert."""
    changes = []

    # Locked-plan trigger alerts (SPY/WTI/VIX/HY/earnings/conviction/orders/staleness)
    # Severity-tagged: CRITICAL → SMS+email; IMPORTANT → email; INFO → dashboard-only
    try:
        from trigger_alerts import check_all_triggers, filter_by_severity, format_alert
        from pathlib import Path as _P
        _uni = _P(__file__).parent / "universe.yaml"
        holdings = _collect_holdings(yaml.safe_load(open(_uni))) if _uni.exists() else set()
        trig_alerts = check_all_triggers(holdings=holdings)
        # Only push IMPORTANT+ into the email/SMS change list. INFO renders in dashboard.
        for a in filter_by_severity(trig_alerts, "IMPORTANT"):
            changes.append(format_alert(a))
        # Persist full set (including INFO) for dashboard rendering
        try:
            (_P(__file__).parent / "output" / "trigger_alerts_latest.json").write_text(
                json.dumps(trig_alerts, indent=2, default=str)
            )
        except Exception:
            pass
    except Exception as _te:
        logger.warning("trigger_alerts failed: %s", _te)

    # Drawdown alerts on held positions — always surface MAJOR/MODERATE
    drawdowns = _load_drawdown_alerts()
    # Cross-reference trailing stops for actionable stop-loss context
    _ts_raw = []
    try:
        _ts_raw = json.load(open(OUTPUT_DIR / "trailing_stops.json"))
    except Exception:
        pass
    _stop_map = {t.get("ticker"): t for t in _ts_raw if t.get("ticker")}
    major = [a for a in drawdowns if a.get("severity") == "MAJOR"]
    moderate = [a for a in drawdowns if a.get("severity") == "MODERATE"]
    for a in major:
        price = a.get("current_price", 0)
        ts = _stop_map.get(a["ticker"], {})
        stop_price = ts.get("suggested_stop") or ts.get("stop_price")
        price_str = f" @ ${price:.2f}" if price else ""
        stop_str = f", stop ${stop_price:.2f}" if stop_price else ""
        changes.append(
            f"MAJOR drawdown: {a['ticker']} — {a['summary']}{price_str}{stop_str}"
            " — consider trimming or placing a limit sell"
        )
    for a in moderate[:3]:    # cap moderate at 3 to avoid spam
        changes.append(f"{a['ticker']} drawdown: {a['summary']}")

    if not prev:
        return changes

    changes = []
    mh_now = payload.market_health
    mh_prev = prev.get("market_health", {})

    # Crash risk band crossing
    cr_now = mh_now.get("crash_risk_score", 50)
    cr_prev = mh_prev.get("crash_risk_score", 50)
    band_now = _crash_band(cr_now)
    band_prev = _crash_band(cr_prev)
    if band_now != band_prev:
        direction = "↑" if cr_now > cr_prev else "↓"
        changes.append(f"Crash risk {direction} {band_prev} → {band_now} ({cr_prev:.0f} → {cr_now:.0f})")

    # VIX spike
    vix_now = mh_now.get("vix", 20)
    vix_prev = mh_prev.get("vix", 20)
    if abs(vix_now - vix_prev) >= 5:
        direction = "↑" if vix_now > vix_prev else "↓"
        changes.append(f"VIX {direction} {vix_prev:.1f} → {vix_now:.1f}")

    # EPU spike — only surface if crash band ALSO crossed (downgrade per AI feedback)
    epu_now = mh_now.get("geopolitical_risk", 0)
    epu_prev = mh_prev.get("geopolitical_risk", 0)
    if abs(epu_now - epu_prev) >= 25 and band_now != band_prev:
        direction = "↑" if epu_now > epu_prev else "↓"
        changes.append(f"Policy uncertainty {direction} {epu_prev:.0f} → {epu_now:.0f} (with crash band shift)")

    # Yield curve flip — once per inversion event (slow-moving, low-frequency alert)
    yc_now = mh_now.get("yield_curve_t10y3m", 1.0)
    yc_prev = mh_prev.get("yield_curve_t10y3m", 1.0)
    if (yc_now <= 0) != (yc_prev <= 0):
        verdict = "INVERTED" if yc_now <= 0 else "RE-NORMALIZED"
        changes.append(f"Yield curve {verdict} ({yc_prev:+.2f}pp → {yc_now:+.2f}pp)")

    # HY credit spread widened
    hy_now = mh_now.get("hy_credit_spread", 3.0)
    hy_prev = mh_prev.get("hy_credit_spread", 3.0)
    if hy_now - hy_prev >= 0.5:
        changes.append(f"HY credit spreads widened {hy_prev:.2f}% → {hy_now:.2f}%")

    return changes


def _load_conviction_holds_from_yaml() -> dict:
    """Single source of truth lives in universe.yaml. Code reads from there."""
    try:
        uni = yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
        holds = uni.get("conviction_holds") or {}
        caps = uni.get("position_caps") or {}
        tier_to_cap = {
            "approved": caps.get("approved_conviction", 0.10),
            "speculative": caps.get("speculative_conviction", 0.05),
            "moonshot": caps.get("moonshot", 0.03),
        }
        out = {}
        for tk, info in holds.items():
            tier = info.get("tier", "approved")
            cost = info.get("cost_basis", 0)
            thesis = info.get("thesis", "")
            out[tk] = {
                "reason": f"Conviction hold ({tier}, cost ${cost}) — {thesis}",
                "cap_pct": tier_to_cap.get(tier, 0.10),
                "tier": tier,
                "invalidation": info.get("invalidation", ""),
            }
        return out
    except Exception as e:
        logger.warning("Failed to load conviction_holds from universe.yaml: %s", e)
        # Fallback (shouldn't happen unless yaml is broken)
        return {
            "INTC": {"reason": "Conviction hold (fallback)", "cap_pct": 0.10, "tier": "approved", "invalidation": ""},
            "POET": {"reason": "Conviction hold (fallback)", "cap_pct": 0.05, "tier": "speculative", "invalidation": ""},
        }


CONVICTION_HOLDS = _load_conviction_holds_from_yaml()


def _load_live_positions() -> dict:
    """
    Returns {ticker: {qty, market_value, account_label, account_hash}} for first
    held account per ticker. Best-effort — silently degrades if Schwab unavailable.
    """
    try:
        import yaml as _yaml
        from schwab_client import get_schwab_holdings
        uni = _yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
        hash_to_label = {h: name for name, h in (uni.get("schwab_account_map") or {}).items()}
        out = {}
        total = 0.0
        for h, info in get_schwab_holdings().items():
            label = hash_to_label.get(h, "Schwab")
            total += float(info.get("total_value", 0) or 0)
            for tk, cb in (info.get("cost_basis") or {}).items():
                if tk not in out:
                    out[tk] = {
                        "qty": float(cb.get("shares", 0) or 0),
                        "market_value": float(cb.get("market_value", 0) or 0),
                        "account_label": label.replace("_", " ").title(),
                        "account_hash": h,
                    }
        out["__portfolio_total__"] = total
        return out
    except Exception as e:
        logger.warning("Live positions fetch failed: %s", e)
        return {}


def _action_for_triage(ticker: str, live: dict, sig=None) -> dict:
    """Build concrete sell action: qty, $, account, urgency, override flags.

    Quantities come from live Schwab positions when available; if Schwab is
    unavailable (qty==0) we fall back to the runner's computed share count /
    dollar value on the signal so the SELL still renders a concrete size.
    """
    pos = live.get(ticker, {})
    qty = pos.get("qty", 0)
    mv = pos.get("market_value", 0)
    acct = pos.get("account_label", "?")
    total = live.get("__portfolio_total__", 0) or 1

    # Fallback to payload-computed sizing when live positions are unavailable.
    # CAVEAT: for SELLs the runner's shares field is a position-SIZING output
    # (flat 8% of account), NOT the actual held quantity — so a fallback SELL
    # size is approximate and the rendered action must say so.
    qty_is_estimate = False
    if (not qty) and sig is not None:
        qty = getattr(sig, "shares", 0) or 0
        price = getattr(sig, "current_price", 0) or 0
        if not mv:
            mv = (getattr(sig, "dollar_amount", 0) or 0) or (qty * price)
        qty_is_estimate = bool(qty)

    if ticker in CONVICTION_HOLDS:
        ch = CONVICTION_HOLDS[ticker]
        cap_dollars = ch["cap_pct"] * total
        if mv > cap_dollars:
            excess_qty = max(1, int((mv - cap_dollars) / (mv / qty)) if qty else 0)
            return {
                "verb": "TRIM",
                "summary": f"Trim {excess_qty} of {qty:.0f} sh in {acct} (over {ch['cap_pct']:.0%} cap)",
                "qty": excess_qty,
                "dollars": mv - cap_dollars,
                "account": acct,
                "override": ch["reason"],
                "urgency": "REVIEW",
            }
        return {
            "verb": "HOLD",
            "summary": f"HOLD — {ch['reason']}; ignore ML exit",
            "qty": 0, "dollars": 0, "account": acct,
            "override": ch["reason"], "urgency": "NONE",
        }
    if qty == 0:
        # A SELL signal whose size we couldn't resolve (not held in Schwab and
        # no payload sizing) should still surface as an actionable EXIT — never
        # silently vanish. Only a non-SELL with no position is a true no-op.
        if sig is not None and getattr(sig, "signal", "") == "SELL":
            return {
                "verb": "SELL",
                "summary": f"exit position — confirm share count in {acct}",
                "qty": 0, "dollars": mv, "account": acct, "override": "",
                "urgency": "TODAY",
            }
        return {"verb": "—", "summary": "Not currently held — no action",
                "qty": 0, "dollars": 0, "account": acct, "override": "", "urgency": "NONE"}
    if qty_is_estimate:
        return {
            "verb": "SELL",
            "summary": (f"Sell position (~${mv:,.0f} est) in {acct} — "
                        "confirm exact share count (live positions unavailable)"),
            "qty": qty, "dollars": mv, "account": acct, "override": "",
            "urgency": "TODAY",
        }
    return {
        "verb": "SELL",
        "summary": f"Sell all {qty:.0f} sh (~${mv:,.0f}) in {acct}",
        "qty": qty, "dollars": mv, "account": acct, "override": "",
        "urgency": "TODAY",
    }


def _action_for_dca(ticker: str, sig, live: dict, target_dollars: float = 500) -> dict:
    """Build buy action: suggested qty, account, $ amount.

    Prefers the runner's already-computed Kelly sizing (sig.shares /
    sig.dollar_amount) so the email matches the actual recommended position.
    Falls back to a flat target_dollars only if the runner didn't size it.
    """
    price = sig.current_price or 1
    sized_shares = getattr(sig, "shares", 0) or 0
    sized_dollars = getattr(sig, "dollar_amount", 0) or 0
    if sized_shares > 0:
        suggested_qty = int(sized_shares)
        suggested_dollars = sized_dollars or suggested_qty * price
    else:
        suggested_qty = max(1, int(target_dollars / price))
        suggested_dollars = suggested_qty * price
    held = live.get(ticker, {})
    if held.get("qty", 0) > 0:
        acct = held.get("account_label", "Rollover IRA")
        verb = "ADD"
    else:
        # Default new positions to Roth IRA (tax-free growth) unless ETF (Rollover)
        is_etf = ticker.upper() in {"VTI", "BND", "VTIP", "GLDM", "BIL", "XLE", "SCHD", "QQQ", "EDV", "TLT"}
        acct = "Rollover IRA" if is_etf else "Roth IRA"
        verb = "NEW"
    return {
        "verb": verb,
        "summary": f"Buy {suggested_qty} sh @ ~${price:.2f} (~${suggested_dollars:,.0f}) in {acct}",
        "qty": suggested_qty, "dollars": suggested_dollars, "account": acct,
    }


def _split_signals(payload, current_holdings: set[str], inst_sentiment: dict) -> dict:
    """
    Categorize signals into materially actionable buckets.
    Returns: {triage, dca_high, dca_med}
    """
    triage = []
    dca_high = []
    dca_med = []
    crash_score = payload.market_health.get("crash_risk_score", 50)
    live = _load_live_positions()

    for s in payload.signals:
        ticker = s.ticker
        sig_type = s.signal
        sent = inst_sentiment.get(ticker, {})
        # Fall back to the signal's own inst_score (same underlying value,
        # serialized by runner.py) when the sentiment dict lacks the ticker.
        sent_score = sent.get("score", getattr(s, "inst_score", 0.0) or 0.0)
        is_held = ticker in current_holdings

        if is_held and (sig_type == "SELL" or sent_score <= -0.10):
            reasons = []
            if sig_type == "SELL":
                reasons.append("ML model exit (47.7% historical accuracy — confirm)")
            if sent_score <= -0.10:
                reasons.append(f"institutions exiting ({', '.join(sent.get('selling', [])[:2])})")
            action = _action_for_triage(ticker, live, sig=s)
            triage.append({"sig": s, "reasons": reasons, "sent": sent_score, "action": action})
            continue

        if sig_type == "BUY" and crash_score < 70 and sent_score >= 0:
            # NOTE (2026-07-07): used to blend in `confidence_pct` (retired ML
            # output, no longer correlated with the inst_score BUY driver since
            # exp70). Tiering is now driven by inst_score alone, scaled onto
            # the ~50-100 range the old thresholds were tuned for. Mirrors the
            # same fix in today_recommendation._build_buckets_internal — this
            # function's docstring elsewhere states the two must match.
            blended_conv = 50 + sent_score * 300
            action = _action_for_dca(ticker, s, live)
            entry = {"sig": s, "sent": sent_score,
                     "buyers": sent.get("buying", [])[:2],
                     "is_held": is_held, "action": action}
            if blended_conv >= 65 and sent_score > 0:
                dca_high.append(entry)
            else:
                # A BUY here already passed the production gate (inst_score >
                # threshold, possibly the relaxed trend-override 0.005) —
                # presentation tiering must never silently drop it. Mirrors
                # today_recommendation._build_buckets_internal.
                dca_med.append(entry)

    # Sort triage: TODAY-urgency sells first, then trims, then holds
    urg_rank = {"TODAY": 0, "REVIEW": 1, "NONE": 2}
    triage.sort(key=lambda t: urg_rank.get(t["action"]["urgency"], 3))
    dca_high.sort(key=lambda x: -x["sent"])
    dca_med.sort(key=lambda x: -x["sent"])
    return {"triage": triage, "dca_high": dca_high, "dca_med": dca_med}


def _collect_holdings(config: dict) -> set[str]:
    """Pull current_holdings across all accounts."""
    h = set()
    for acct in config.get("accounts", {}).values():
        for t in acct.get("current_holdings", []):
            h.add(t)
    return h


# ─── Digest v2: ACTIONS-first plain-text format ──────────────────────────────

USE_DIGEST_V2 = True  # set False to fall back to v1

_ASCII_SUB = str.maketrans({
    "·": "-", "•": "-", "’": "'", "‘": "'",
    "“": '"', "”": '"', "–": "-", "—": "--",
    "↑": "^", "↓": "v", "→": "->",
})


def _ascii(text: str) -> str:
    """Sanitize string to 7-bit ASCII for SMS gateway compatibility."""
    return text.translate(_ASCII_SUB).encode("ascii", errors="replace").decode("ascii")


def _load_json(path: Path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def _load_inst_sentiment() -> dict:
    p = OUTPUT_DIR / "institutional_cache.json"
    return _load_json(p, {}).get("ticker_sentiment", {})


def format_digest_v1(payload) -> str:
    """Minimal legacy plain-text digest (pre-v2 fallback)."""
    mh = payload.market_health
    cr = mh.get("crash_risk_score", 50)
    lines = [
        f"pocket-quant {payload.date}",
        f"Market {mh.get('score', 0):.0f}/100 {mh.get('action', '?')} "
        f"Crash {cr:.0f}/100 ({_crash_band(cr)})",
        mh.get("summary", "")[:100],
        "",
        "See dashboard for full detail.",
    ]
    return "\n".join(lines)


def format_digest_v2(signal_payload) -> str:
    """ACTIONS-first daily digest. ASCII-only for SMS compatibility."""
    mh = signal_payload.market_health
    today = signal_payload.date
    cr = mh.get("crash_risk_score", 50)

    trailing = _load_json(OUTPUT_DIR / "trailing_stops.json", [])
    drawdowns = _load_drawdown_alerts()
    inst_sent = _load_inst_sentiment()
    form4 = _load_json(OUTPUT_DIR / "discovery_form4_candidates.json", {})
    trig_state = _load_json(OUTPUT_DIR / "trigger_state.json", {})

    lines = [f"=== TODAY'S ACTIONS ({today}) ==="]
    action_count = 0

    # Triggered trailing stops -- most urgent
    triggered = [t for t in trailing if t.get("status") == "TRIGGERED"]
    for t in triggered[:5]:
        dist = t.get("distance_to_stop_pct", 0)
        stop = t.get("suggested_stop", 0)
        tag = " -- CONVICTION HOLD, do not sell (re-validate thesis)" if t["ticker"] in CONVICTION_HOLDS else ""
        lines.append(
            f"  TRIGGERED: {t['ticker']} @ ${t.get('current_price', 0):.2f}"
            f" -- stop ${stop:.2f} ({dist:+.1f}%){tag}"
        )
        action_count += 1

    # Top 3 BUY candidates ranked by inst_score (deduplicated by ticker).
    # NOTE (2026-07-07): used to blend in confidence_pct (retired ML output,
    # no longer correlated with the inst_score BUY driver since exp70) at a
    # scale (0-100) that dwarfed inst_score*10 (~0.3-1.5) and dominated the
    # ranking. Ranked by inst_score alone now.
    _seen: set = set()
    buys = []
    for s in signal_payload.signals:
        if s.signal == "BUY" and s.ticker not in _seen:
            buys.append(s)
            _seen.add(s.ticker)
    buys.sort(
        key=lambda s: inst_sent.get(s.ticker, {}).get("score", 0),
        reverse=True,
    )
    for s in buys[:3]:
        buyers = inst_sent.get(s.ticker, {}).get("buying", [])
        evidence = _ascii(evidence_line_short(buyers, s.evidence_age_days))
        lines.append(f"  BUY: {s.ticker} (${s.current_price:.2f}) -- {evidence}")
        action_count += 1

    # Conviction-hold invalidation risk
    for tk, info in CONVICTION_HOLDS.items():
        inv = (info.get("invalidation") or "").strip()
        has_sell = any(
            s.ticker == tk and s.signal == "SELL" for s in signal_payload.signals
        )
        if inv and has_sell:
            lines.append(f"  REVIEW: {tk} conviction-hold invalidation -- {inv[:55]}")
            action_count += 1

    if action_count == 0:
        lines.append("  No actions today.")
    lines.append("")

    # ─── MID: PORTFOLIO STATUS ───────────────────────────────────────────────
    lines.append("=== PORTFOLIO STATUS ===")
    mid_count = 0

    for a in [x for x in drawdowns if x.get("severity") in ("MAJOR", "MODERATE")][:4]:
        lines.append(f"  DRAWDOWN: {a['ticker']} {_ascii(a['summary'])}")
        mid_count += 1

    watch_close = [
        t for t in trailing
        if t.get("status") == "WATCH" and t.get("distance_to_stop_pct", 999) <= 2.0
    ]
    for t in watch_close[:3]:
        dist = t.get("distance_to_stop_pct", 0)
        lines.append(
            f"  WATCH: {t['ticker']} @ ${t.get('current_price', 0):.2f}"
            f" -- {dist:+.1f}% from stop"
        )
        mid_count += 1

    if mid_count == 0:
        lines.append("  Portfolio stable.")
    lines.append("")

    # ─── BOTTOM: MACRO ───────────────────────────────────────────────────────
    spy_dd = float(trig_state.get("spy_drawdown_pct") or 0)
    recovery_flag = " [V-RECOVERY MODE]" if spy_dd <= -5.0 else ""
    regime = mh.get("spy_regime", "Unknown")
    vix = mh.get("vix", 0)
    yc = mh.get("yield_curve_t10y3m", 0)

    # V7 leverage sleeve status line
    try:
        import yaml as _yaml
        _uni = Path(__file__).parent / "universe.yaml"
        _lev_cfg = _yaml.safe_load(open(_uni)).get("leveraged_etf", {}) if _uni.exists() else {}
        _lev_enabled = _lev_cfg.get("enabled", True)
        _lev_vix_max = float(_lev_cfg.get("vix_max", 18.0))
        _lev_ticker = _lev_cfg.get("ticker", "TQQQ")
        _lev_pct = float(_lev_cfg.get("sleeve_pct", 0.55))
        _lev_active = _lev_enabled and (vix < _lev_vix_max)
        _lev_status = (f"ON ({_lev_pct:.0%} -> {_lev_ticker})"
                       if _lev_active else f"OFF (VIX {vix:.1f} >= {_lev_vix_max})")
        v7_line = f"  V7 leverage: {_lev_status}"
    except Exception:
        v7_line = ""

    lines += [
        "=== MACRO ===",
        f"  Crash risk: {cr:.0f}/100 ({_crash_band(cr)}){recovery_flag}",
        f"  Regime: {regime} | VIX: {vix:.1f} | Yield curve: {yc:+.2f}pp",
        f"  {_ascii(mh.get('summary', '')[:80])}",
    ]
    if v7_line:
        lines.append(v7_line)
    lines.append("")

    # ─── FOOTER: FORM 4 DISCOVERY ────────────────────────────────────────────
    candidates = form4.get("candidates", [])
    if candidates:
        lines.append("=== DISCOVERY (Form 4 insider buys) ===")
        for c in candidates[:3]:
            cs = c.get("num_csuite", 0)
            lines.append(
                f"  {c['ticker']} (score {c.get('composite_score', 0):.0f})"
                f" -- ${c.get('current_price', 0):.2f},"
                f" {c.get('sector', '?')}, {cs} C-suite"
            )
        lines.append("")

    # ─── MOMENTUM SLEEVE UPDATE ──────────────────────────────────────────────
    # Show when the broad-universe momentum sleeve changed vs the prior notifier state.
    try:
        prev_state = _load_notifier_state()
        curr_sleeve_tickers = _load_broad_sleeve_from_shadow()
        prev_sleeve_tickers = list((prev_state or {}).get("last_momentum_sleeve") or [])
        if curr_sleeve_tickers and curr_sleeve_tickers != prev_sleeve_tickers:
            from frozen_candidates import get_momentum_sleeve_changes
            sd = get_momentum_sleeve_changes(prev_sleeve_tickers, curr_sleeve_tickers)
            if sd["added"] or sd["dropped"]:
                lines.append("=== MOMENTUM SLEEVE UPDATE (monthly rebalance) ===")
                if sd["added"]:
                    lines.append(f"  BUY:  {', '.join(sd['added'])}")
                if sd["dropped"]:
                    lines.append(f"  SELL: {', '.join(sd['dropped'])}")
                lines.append(f"  HOLD: {len(sd['held'])} unchanged tickers")
                lines.append(
                    f"  Target: 25% portfolio in {len(curr_sleeve_tickers)}-name equal-weight sleeve"
                )
                lines.append("")
    except Exception:
        pass

    lines.append("-- pocket-quant | verify in dashboard before trading --")
    return "\n".join(lines)


def format_digest(payload) -> str:
    """Route to v2 (default) or v1 based on USE_DIGEST_V2."""
    return format_digest_v2(payload) if USE_DIGEST_V2 else format_digest_v1(payload)


# ─── Email & SMS rendering ────────────────────────────────────────────────────

def _smtp_send(to_addresses: list[str], subject: str, body_html: str, body_plain: str) -> bool:
    if not GMAIL_APP_PASSWORD:
        logger.error("GMAIL_APP_PASSWORD not set in .env — cannot send email")
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = GMAIL_ADDRESS
    msg["To"] = ", ".join(to_addresses)
    msg.attach(MIMEText(body_plain, "plain"))
    msg.attach(MIMEText(body_html, "html"))

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
            smtp.sendmail(GMAIL_ADDRESS, to_addresses, msg.as_string())
        logger.info("Alert sent to %s", ", ".join(to_addresses))
        return True
    except Exception as e:
        logger.error("SMTP send failed: %s", e)
        return False


def _build_email_html(payload, buckets: dict, changes: list[str]) -> str:
    mh = payload.market_health
    today = payload.date
    cr = mh.get("crash_risk_score", 50)
    cr_color = "#e74c3c" if cr >= 70 else "#f39c12" if cr >= 50 else "#2ecc71"

    # Changes block (top)
    changes_html = ""
    if changes:
        items = "".join(f"<li style='margin:4px 0'>{c}</li>" for c in changes)
        changes_html = f"""
        <div style="background:#1a1a2e;color:#fff;padding:14px;border-radius:6px;margin-bottom:16px">
          <div style="font-size:12px;text-transform:uppercase;opacity:0.7;letter-spacing:1px;margin-bottom:6px">What changed since yesterday</div>
          <ul style="margin:0;padding-left:18px;font-size:14px">{items}</ul>
        </div>"""

    # Triage block
    triage_html = ""
    if buckets["triage"]:
        rows = ""
        verb_colors = {"SELL": "#c0392b", "TRIM": "#d97706", "HOLD": "#6b7280", "—": "#9ca3af"}
        for t in buckets["triage"]:
            s = t["sig"]
            a = t.get("action", {})
            verb = a.get("verb", "?")
            verb_col = verb_colors.get(verb, "#666")
            reasons = " · ".join(t["reasons"])
            override_html = (f"<div style='font-size:11px;color:#0369a1;margin-top:4px;font-style:italic'>"
                             f"Override: {a['override']}</div>" if a.get("override") else "")
            rows += f"""
            <tr class="pq-row">
              <td style="padding:12px;border-bottom:1px solid #f0e0e0;background:#fff5f5;vertical-align:top;width:32%">
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                  <strong style="color:#1a1a1a;font-size:16px">{s.ticker}</strong>
                  <span style="background:{verb_col};color:#fff;font-size:10px;padding:2px 8px;border-radius:3px;font-weight:600;letter-spacing:0.04em">{verb}</span>
                </div>
                <div class="pq-meta" style="color:#666;font-size:11px;margin-top:4px">{a.get('account', s.account_label)}</div>
              </td>
              <td style="padding:12px;border-bottom:1px solid #f0e0e0;background:#fff5f5;vertical-align:top">
                <div style="font-size:14px;color:#1a1a1a;font-weight:500;line-height:1.4">{a.get('summary', '—')}</div>
                <div style="color:#777;font-size:12px;margin-top:4px;line-height:1.4">Why: {reasons}</div>
                {override_html}
                <div style="color:#999;font-size:11px;margin-top:2px">Last ${s.current_price:.2f}</div>
              </td>
            </tr>"""
        triage_html = f"""
        <h2 style="font-size:15px;color:#c0392b;margin:24px 0 8px;border-bottom:2px solid #c0392b;padding-bottom:6px">
          Triage — held positions needing action ({len(buckets['triage'])})
        </h2>
        <table style="width:100%;border-collapse:collapse;font-size:13px">{rows}</table>"""

    # DCA HIGH conviction
    dca_html = ""
    if buckets["dca_high"]:
        rows = ""
        for d in buckets["dca_high"]:
            s = d["sig"]
            a = d.get("action", {})
            buyers = ", ".join(d["buyers"]) if d["buyers"] else "model + no exits"
            tag = a.get("verb", "ADD" if d["is_held"] else "NEW")
            rows += f"""
            <tr class="pq-row">
              <td style="padding:12px;border-bottom:1px solid #e0f0e0;background:#f5fff5;vertical-align:top;width:32%">
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                  <strong style="color:#1a1a1a;font-size:16px">{s.ticker}</strong>
                  <span style="background:#1e7e34;color:#fff;font-size:10px;padding:2px 8px;border-radius:3px;font-weight:600;letter-spacing:0.04em">{tag}</span>
                </div>
                <div class="pq-meta" style="color:#666;font-size:11px;margin-top:4px">{a.get('account', s.account_label)}</div>
              </td>
              <td style="padding:12px;border-bottom:1px solid #e0f0e0;background:#f5fff5;vertical-align:top">
                <div style="font-size:14px;color:#1a1a1a;font-weight:500;line-height:1.4">{a.get('summary', '—')}</div>
                <div style="color:#777;font-size:12px;margin-top:4px;line-height:1.4">Why: backed by {buyers}</div>
              </td>
            </tr>"""
        dca_html = f"""
        <h2 style="font-size:15px;color:#1e7e34;margin:24px 0 8px;border-bottom:2px solid #1e7e34;padding-bottom:6px">
          Buy ideas -- high conviction ({len(buckets['dca_high'])})
        </h2>
        <table style="width:100%;border-collapse:collapse;font-size:13px">{rows}</table>"""

    no_action_block = ""
    if not buckets["triage"] and not buckets["dca_high"] and not changes:
        no_action_block = """
        <div style="background:#f8f9fa;border-radius:6px;padding:20px;text-align:center;color:#666;margin:16px 0">
          No actions today. Hold steady.
        </div>"""

    return f"""<!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1.0">
      <meta name="color-scheme" content="light only">
      <style>
        @media only screen and (max-width: 600px) {{
          .pq-wrapper {{ padding: 8px !important; }}
          .pq-card {{ padding: 14px !important; border-radius: 6px !important; }}
          .pq-header {{ flex-direction: column !important; align-items: flex-start !important; gap: 6px !important; }}
          .pq-header-right {{ text-align: left !important; }}
          .pq-h1 {{ font-size: 17px !important; }}
          .pq-crash-num {{ font-size: 22px !important; }}
          .pq-section-h2 {{ font-size: 13px !important; }}
          .pq-row td {{ padding: 10px 8px !important; font-size: 12.5px !important; }}
          .pq-row td:first-child {{ width: auto !important; }}
          /* Stack ticker/account vertically on phones */
          .pq-row .pq-meta {{ display: block !important; margin-top: 4px !important; }}
        }}
      </style>
    </head>
    <body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:0;color:#333;background:#f5f5f5;-webkit-text-size-adjust:100%">
      <div class="pq-wrapper" style="max-width:760px;margin:0 auto;padding:16px">
        <div class="pq-card" style="background:#fff;border-radius:8px;padding:24px;border:1px solid #eee">
          <div class="pq-header" style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;border-bottom:1px solid #eee;padding-bottom:12px">
            <div>
              <h1 class="pq-h1" style="margin:0;font-size:20px;color:#1a1a2e">pocket-quant — {today}</h1>
              <div style="font-size:12px;color:#888;margin-top:2px">Market {mh['score']:.0f}/100 · {mh['action']}</div>
            </div>
            <div class="pq-header-right" style="text-align:right">
              <div style="font-size:11px;color:#888;text-transform:uppercase">Crash Risk</div>
              <div class="pq-crash-num" style="font-size:24px;font-weight:bold;color:{cr_color}">{cr:.0f}<span style="font-size:13px">/100</span></div>
              <div style="font-size:11px;color:#888">{_crash_band(cr)}</div>
            </div>
          </div>

          {changes_html}
          {triage_html}
          {dca_html}
          {no_action_block}

          <p style="font-size:11px;color:#aaa;margin-top:24px;border-top:1px solid #eee;padding-top:12px;line-height:1.5">
            Materially-filtered alerts only. ML signals are heuristics (model accuracy 45-55%) — verify before trading. See dashboard for full detail.
          </p>
        </div>
      </div>
    </body></html>"""


def _trade_link_button_html(trade_url: str | None, light: bool) -> str:
    """One-tap 'Review & execute' button. Opens the dashboard's trade
    confirmation card pre-filled — it never auto-executes; the dry-run
    preview + type-to-confirm rails in trade_actions.py still gate every
    submission. Empty string when there's no link (cash-move / regime rows,
    or a row we couldn't size concretely)."""
    if not trade_url:
        return ""
    bg = "rgba(255,255,255,0.18)" if light else "#1a1a2e"
    color = "#fff"
    return (
        f"<div style='margin-top:8px'>"
        f"<a href='{trade_url}' style='display:inline-block;background:{bg};color:{color};"
        f"text-decoration:none;font-size:12px;font-weight:600;padding:6px 12px;border-radius:5px'>"
        f"Review &amp; execute &rarr;</a></div>"
    )


def _build_email_html_v3(directive: dict, changes: list[str]) -> str:
    """exp252 directive-driven email. Scannable, prioritized: lead with the #1
    action, list the ranked directive with per-account specifics + one-line
    rationale each, footer = posture + crash risk + cash-buffer band. Renders the
    SAME directive object the dashboard and SMS use (single source of truth)."""
    ctx = directive.get("context", {})
    band = ctx.get("crash_band", "?")
    date = directive.get("date", "")

    cat_color = {
        "CASH_BUFFER": "#0369a1", "SELL": "#c0392b", "BUY": "#1e7e34",
        "CRASH": "#d97706", "TAX": "#6b7280", "HOLD": "#16a34a", "HOLD_CTX": "#6b7280",
    }
    urg_bg = {"NOW": "#fff1f0", "TODAY": "#fff7ed", "REVIEW": "#f8fafc",
              "INFO": "#f8fafc", "NONE": "#f0fdf4"}

    # "HOLD" (priority<=3) covers triggered-stop conviction holds like POET —
    # keep those in the primary ranked list so the email matches the SMS.
    # Only "HOLD_CTX" (soft context holds, priority 7) stays out.
    actionable = [i for i in directive["items"] if i["priority"] <= 3 and i["category"] != "HOLD_CTX"]
    context_items = [i for i in directive["items"] if i["priority"] > 3 and i["category"] not in ("HOLD", "HOLD_CTX")]

    # Lead banner — the single primary action, large and unmissable.
    top = directive["items"][0]
    lead_color = cat_color.get(top["category"], "#1a1a2e")
    lead_why_html = (f"<div style='font-size:13px;line-height:1.5;opacity:0.92;margin-top:8px'>{top['why']}</div>"
                     if top.get("why") else "")
    lead_link_html = _trade_link_button_html(top.get("trade_url"), light=True)
    lead_html = f"""
    <div style="background:{lead_color};color:#fff;padding:18px 16px;border-radius:8px;margin-bottom:18px">
      <div style="font-size:11px;text-transform:uppercase;opacity:0.8;letter-spacing:1px;margin-bottom:4px">
        Main action
      </div>
      <div style="font-size:17px;font-weight:700;line-height:1.35">{top['headline']}</div>
      {lead_why_html}
      {lead_link_html}
    </div>"""

    # Changes-since-last-alert block
    changes_html = ""
    if changes:
        items = "".join(f"<li style='margin:4px 0'>{c}</li>" for c in changes)
        changes_html = f"""
        <div style="background:#1a1a2e;color:#fff;padding:12px 14px;border-radius:6px;margin-bottom:16px">
          <div style="font-size:11px;text-transform:uppercase;opacity:0.7;letter-spacing:1px;margin-bottom:6px">Since your last alert</div>
          <ul style="margin:0;padding-left:18px;font-size:13px">{items}</ul>
        </div>"""

    # Ranked directive rows
    rows = ""
    rank = 0
    if not actionable and top["category"] == "HOLD":
        rows += f"""
        <tr><td style="padding:16px;text-align:center;color:#16a34a;background:#f0fdf4;
          border-radius:6px;font-size:14px;font-weight:600">{top['headline']}</td></tr>"""
    for i in actionable:
        rank += 1
        col = cat_color.get(i["category"], "#666")
        bg = urg_bg.get(i["urgency"], "#f8fafc")
        meta = []
        if i.get("account"):
            meta.append(i["account"])
        if i.get("size"):
            meta.append(i["size"])
        meta_str = " · ".join(meta)
        meta_html = (f"<div style='color:#666;font-size:11px;margin-top:3px'>{meta_str}</div>"
                     if meta_str else "")
        why_html = (f"<div style='color:#777;font-size:12px;margin-top:4px;line-height:1.4'>{i['why']}</div>"
                    if i.get("why") else "")
        link_html = _trade_link_button_html(i.get("trade_url"), light=False)
        rows += f"""
        <tr>
          <td style="padding:12px;border-left:4px solid {col};background:{bg};vertical-align:top;width:40px">
            <div style="font-size:18px;font-weight:700;color:{col}">{rank}</div>
            <div style="font-size:9px;color:{col};font-weight:600;letter-spacing:0.04em">{i['urgency']}</div>
          </td>
          <td style="padding:12px;background:{bg};vertical-align:top">
            <div style="font-size:14px;color:#1a1a1a;font-weight:600;line-height:1.4">{i['headline']}</div>
            {meta_html}
            {why_html}
            {link_html}
          </td>
        </tr>"""

    context_html = ""
    if context_items:
        blocks = []
        for i in context_items:
            why_html = f"<div style='color:#666;font-size:12px;margin-top:4px;line-height:1.45'>{i['why']}</div>" if i.get("why") else ""
            blocks.append(
                f"<div style='padding:10px 12px;border:1px solid #e5e7eb;border-radius:6px;margin-top:8px;background:#fafafa'>"
                f"<div style='font-size:13px;font-weight:600;color:#374151'>{i['headline']}</div>"
                f"{why_html}</div>"
            )
        context_html = (
            "<div style='margin-top:18px'>"
            "<div style='font-size:12px;text-transform:uppercase;letter-spacing:0.06em;color:#6b7280;margin-bottom:8px'>More context</div>"
            + "".join(blocks)
            + "</div>"
        )

    return f"""<!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1.0">
      <meta name="color-scheme" content="light only">
    </head>
    <body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:0;color:#333;background:#f5f5f5">
      <div style="max-width:680px;margin:0 auto;padding:16px">
        <div style="background:#fff;border-radius:8px;padding:22px;border:1px solid #eee">
          <div style="margin-bottom:16px;border-bottom:1px solid #eee;padding-bottom:12px">
            <h1 style="margin:0;font-size:19px;color:#1a1a2e">What To Do Today — {date}</h1>
            <div style="font-size:12px;color:#666;margin-top:4px">Start with the main action below. Check the account and price before placing any order.</div>
          </div>

          {lead_html}
          {changes_html}

          <table style="width:100%;border-collapse:separate;border-spacing:0 6px;font-size:13px">{rows}</table>
          {context_html}

          <div style="margin-top:18px;border-top:1px solid #eee;padding-top:12px;font-size:12px;color:#666;line-height:1.6">
            <strong>Risk level:</strong> {band} &nbsp;·&nbsp;
            <strong>Cash goal:</strong> {ctx.get('cash_buffer_pct',0)}%
          </div>
          <p style="font-size:11px;color:#aaa;margin-top:12px;line-height:1.5">
            This is a draft plan. Check the account and price before placing any order.
          </p>
        </div>
      </div>
    </body></html>"""


def _build_email_plain(payload, buckets: dict, changes: list[str]) -> str:
    mh = payload.market_health
    cr = mh.get("crash_risk_score", 50)
    lines = [
        f"pocket-quant — {payload.date}",
        f"Market {mh['score']:.0f}/100 · {mh['action']} · Crash risk {cr:.0f}/100 ({_crash_band(cr)})",
        "",
    ]

    if changes:
        lines.append("WHAT CHANGED SINCE YESTERDAY")
        lines += [f"  · {c}" for c in changes]
        lines.append("")

    if buckets["triage"]:
        lines.append(f"TRIAGE — held positions needing action ({len(buckets['triage'])})")
        for t in buckets["triage"]:
            s = t["sig"]
            a = t.get("action", {})
            lines.append(f"  [{a.get('verb', '?')}] {s.ticker} — {a.get('summary', '—')}")
            if a.get("override"):
                lines.append(f"    Override: {a['override']}")
            for r in t["reasons"]:
                lines.append(f"    Why: {r}")
            lines.append(f"    Last ${s.current_price:.2f}")
        lines.append("")

    if buckets["dca_high"]:
        lines.append(f"BUY IDEAS -- HIGH CONVICTION ({len(buckets['dca_high'])})")
        for d in buckets["dca_high"]:
            s = d["sig"]
            a = d.get("action", {})
            buyers = ", ".join(d["buyers"]) if d["buyers"] else "model"
            lines.append(f"  [{a.get('verb', 'BUY')}] {s.ticker} — {a.get('summary', '—')}")
            lines.append(f"    Why: backed by {buyers}")
        lines.append("")

    if not buckets["triage"] and not buckets["dca_high"] and not changes:
        lines.append("No actions today. Hold steady.")

    lines += ["", "Heuristics, not predictions. Verify in dashboard."]
    return "\n".join(lines)


_ACCT_SHORT = {
    "Roth Ira": "Roth", "Rollover Ira": "Roll", "Inherited Ira": "Inh",
    "Brokerage": "Brk", "?": "?",
}


def _short_acct(label: str) -> str:
    return _ACCT_SHORT.get(label, label.split()[0][:5] if label else "?")


def _verb_letter(verb: str) -> str:
    return {"SELL": "S", "BUY": "B", "ADD": "B", "NEW": "B", "TRIM": "T",
            "HOLD": "H", "—": "·"}.get(verb, "?")


def _build_sms(payload, buckets: dict, changes: list[str]) -> str:
    """
    Actionable SMS. One line per action with verb, qty, ticker, $amount, account.
    Total length intentionally allows concat-SMS (multi-segment) — most modern
    carriers (incl. Google Fi which Eric uses) reassemble cleanly.

    Format example:
      PQ 5/6 Crash 45
      S 5 ILMN $695 Roll
      S 5 BABA $663 Brk
      H INTC conv
      B 3 PLTR $438 Roth
      → Open dashboard for full
    """
    mh = payload.market_health
    cr = mh.get("crash_risk_score", 50)
    band = _crash_band(cr)
    date_short = payload.date[5:].lstrip("0").replace("-0", "-").replace("-", "/")

    lines = [f"PQ {date_short} Crash {cr:.0f}/{band}"]

    # Surface only most material change (band crossings)
    band_change = next((c for c in changes if "Crash risk" in c or "INVERTED" in c
                        or "spread" in c.lower() or "WTI > $125" in c), None)
    if band_change:
        # Compress: drop emoji, trim
        compact = band_change.strip()
        if len(compact) > 60:
            compact = compact[:57] + "..."
        lines.append(f"! {compact}")

    # Triage: prioritize SELL/TRIM over HOLD; cap at 5 to keep readable
    sell_lines = []
    hold_lines = []
    for t in buckets["triage"][:8]:
        s = t["sig"]
        a = t.get("action") or {}
        verb = a.get("verb", "?")
        qty = a.get("qty", 0)
        dollars = a.get("dollars", 0)
        acct = _short_acct(a.get("account") or s.account_label or "?")
        v = _verb_letter(verb)
        if verb == "HOLD":
            hold_lines.append(f"{v} {s.ticker} conv")
        elif verb == "—":
            continue   # not held; don't surface
        else:
            qty_str = f"{qty:g}" if qty else ""
            dol_str = f" ${dollars:,.0f}" if dollars else ""
            sell_lines.append(f"{v} {qty_str} {s.ticker}{dol_str} {acct}".strip())

    if sell_lines:
        lines.append("--- SELL/TRIM ---")
        lines.extend(sell_lines[:5])
        if len(buckets["triage"]) > 5:
            lines.append(f"+ {len(buckets['triage']) - 5} more in dashboard")
    if hold_lines:
        lines.append("--- HOLDS ---")
        lines.extend(hold_lines[:3])

    # DCA buys
    if buckets["dca_high"]:
        lines.append("--- BUY ---")
        for d in buckets["dca_high"][:3]:
            s = d["sig"]
            a = d.get("action") or {}
            qty = a.get("qty", 0)
            dollars = a.get("dollars", 0)
            acct = _short_acct(a.get("account") or s.account_label or "?")
            qty_str = f"{qty:g}" if qty else ""
            lines.append(f"B {qty_str} {s.ticker} ${dollars:,.0f} {acct}".strip())
        if len(buckets["dca_high"]) > 3:
            lines.append(f"+ {len(buckets['dca_high']) - 3} more")

    if len(lines) == 1:
        lines.append("No actions today")

    lines.append("→ See dashboard for limits/why")
    return "\n".join(lines)


# ─── Persistent alert state ──────────────────────────────────────────────────

NOTIFIER_STATE_PATH = OUTPUT_DIR / "notifier_state.json"  # legacy default; see _notifier_state_path()


def _notifier_state_path() -> Path:
    """Resolve the state path from the *current* OUTPUT_DIR at call time so tests
    that patch `notifier.OUTPUT_DIR` actually redirect I/O (see strategy_health.py
    commit d5b9216a for the bug this pattern fixes)."""
    return OUTPUT_DIR / "notifier_state.json"


def _vix_band(vix: float) -> str:
    if vix >= 30: return "EXTREME"
    if vix >= 22: return "ELEVATED"
    if vix >= 15: return "NORMAL"
    return "CALM"


def _cash_buffer_band(vix: float) -> tuple[str, int]:
    """V4 graduated cash-sleeve band keyed off VIX. Mirrors the production bands
    in strategy_backtest._cash_buffer_weights(mode="graduated"). Returns
    (band_label, cash_sleeve_pct). Operator must manually move to cash when the
    band changes — there is no automated live BIL rebalancer (operator-in-loop)."""
    if vix >= 30: return "[>=30]", 100
    if vix >= 22: return "[22-30]", 75
    if vix >= 18: return "[18-22]", 50
    if vix >= 14: return "[14-18]", 25
    return "[<14]", 0


# Gate-5 paper-tracks (CLAUDE.md "Active paper-tracks") — mirrors
# signal_dashboard.py's _GATE5_PAPER_TRACKS path/nav_key/baseline_key/decision_date
# fields; keep the two lists in sync if a track is added/renamed/promoted.
_PAPER_TRACKS = [
    {
        "key": "momentum_blend",
        "name": "Momentum 25/75 Blend",
        "path": OUTPUT_DIR / "momentum_blend_paper_track.json",
        "nav_key": "blend_nav",
        "baseline_key": "v5_only_nav",
        "decision_date": "2026-08-01",
    },
    {
        "key": "universe_expansion",
        "name": "Universe Expansion +7",
        "path": OUTPUT_DIR / "universe_expansion_paper_track.json",
        "nav_key": "expanded_nav",
        "baseline_key": "baseline_nav",
        "decision_date": "2026-08-07",
    },
    {
        "key": "combo",
        "name": "Combo V5x35 + Momentum 25",
        "path": OUTPUT_DIR / "combo_paper_track.json",
        "nav_key": "combo_nav",
        "baseline_key": "v5_only_nav",
        "decision_date": "2026-08-11",
    },
]


def _parse_iso_date(s: str):
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


def _load_paper_track_records(path: Path) -> list:
    """Defensively load a paper-track NAV log. Never raises — a missing/short/
    corrupt file just yields no records (mirrors signal_dashboard.py's helper
    of the same name)."""
    try:
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        return sorted(
            (r for r in data if isinstance(r, dict) and r.get("date")),
            key=lambda r: r["date"],
        )
    except Exception:
        return []


def _paper_track_posture(track: dict) -> tuple[str | None, str | None, float | None]:
    """Return (latest_date, posture, delta_pct) for one paper-track's latest NAV
    record. posture is 'ahead' / 'behind' / 'flat' (+-0.01% deadband, same threshold
    signal_dashboard.py uses for display) or None if there's no usable record yet."""
    records = _load_paper_track_records(track["path"])
    if not records:
        return None, None, None
    latest = records[-1]
    track_nav = latest.get(track["nav_key"])
    baseline_nav = latest.get(track["baseline_key"])
    if not isinstance(track_nav, (int, float)) or not isinstance(baseline_nav, (int, float)) or not baseline_nav:
        return latest.get("date"), None, None
    delta_pct = (track_nav - baseline_nav) / baseline_nav * 100
    if delta_pct > 0.01:
        posture = "ahead"
    elif delta_pct < -0.01:
        posture = "behind"
    else:
        posture = "flat"
    return latest.get("date"), posture, delta_pct


def _snapshot_papertrack_countdown(last_state: dict | None) -> dict:
    """Persist {track_key: decision_date} once a track's decision-date countdown
    trigger (#20) has fired, so it fires exactly once per decision date."""
    prev = dict((last_state or {}).get("papertrack_countdown_alerted") or {})
    try:
        today_d = datetime.utcnow().date()
        for _pt in _PAPER_TRACKS:
            dd = _parse_iso_date(_pt["decision_date"])
            if dd is None:
                continue
            days_left = (dd - today_d).days
            if 0 <= days_left <= 7:
                prev[_pt["key"]] = _pt["decision_date"]
    except Exception:
        pass
    return prev


def _snapshot_papertrack_posture() -> dict:
    """Persist {track_key: 'ahead'|'behind'|'flat'} for the ahead/behind-flip
    trigger (#21)."""
    result: dict = {}
    try:
        for _pt in _PAPER_TRACKS:
            _, posture, _ = _paper_track_posture(_pt)
            if posture is not None:
                result[_pt["key"]] = posture
    except Exception:
        pass
    return result


def _snapshot_ai_bubble_band(payload) -> str | None:
    """Current ai_bubble_risk band for the materiality snapshot, or None if
    the score isn't present (keeps old state files without the key from
    false-firing trigger #18 on the first run after this field is added)."""
    try:
        ai_bubble = getattr(payload, "ai_bubble_risk", None) or {}
        ai_score = ai_bubble.get("score")
        if ai_score is None:
            return None
        from ai_bubble_risk import ai_bubble_band as _ai_band
        return _ai_band(ai_score)
    except Exception:
        return None


def _snapshot_hysa_tier(payload) -> int | None:
    """Current HYSA crash dry-powder tier (0-3, STRATEGY.md §11) for the materiality
    snapshot, or None if hysa_status isn't present on the payload (keeps old state
    files without the key from false-firing the new trigger on the first run after
    this field is added — same defensive pattern as _snapshot_ai_bubble_band)."""
    try:
        hysa_status = getattr(payload, "hysa_status", None) or {}
        tier = hysa_status.get("tier")
        if tier is None:
            return None
        return int(tier)
    except Exception:
        return None


def _load_broad_sleeve_from_shadow() -> list[str]:
    """Read the broad-universe momentum sleeve tickers from the latest shadow decision.

    Uses the shadow log (output/shadow_decisions.jsonl) written by runner.py so this
    is a fast file read, not a fresh yfinance download. Returns [] on any failure.
    """
    path = OUTPUT_DIR / "shadow_decisions.jsonl"
    if not path.exists():
        return []
    try:
        last_line = ""
        with open(path, encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if not last_line:
            return []
        entry = json.loads(last_line)
        sleeve = (entry.get("blend_candidate_broad") or {}).get("sleeve") or {}
        return list(sleeve.get("tickers") or [])
    except Exception:
        return []


def _epu_band(epu: float) -> str:
    if epu >= 450: return "HIGH"
    if epu >= 300: return "ELEVATED"
    if epu >= 150: return "MODERATE"
    return "LOW"


def _regime_signature(mh: dict) -> str:
    """Hash of VIX_band + yield_curve_inversion + EPU_band."""
    vix = mh.get("vix", 20)
    yc = mh.get("yield_curve_t10y3m", 1.0)
    epu = mh.get("geopolitical_risk", 200)
    inverted = "INV" if yc <= 0 else "NORM"
    return f"{_vix_band(vix)}|{inverted}|{_epu_band(epu)}"


def _load_options_sentiment_state() -> str:
    """Return current options sentiment label from cache, or 'NEUTRAL' on failure."""
    try:
        _p = OUTPUT_DIR / "options_flow_sentiment.json"
        if _p.exists():
            return json.load(open(_p)).get("sentiment", "NEUTRAL")
    except Exception:
        pass
    return "NEUTRAL"


def _load_notifier_state() -> dict | None:
    try:
        return json.load(open(_notifier_state_path()))
    except Exception:
        return None


def _save_notifier_state(state: dict) -> None:
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(_notifier_state_path(), "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        logger.warning("Failed to save notifier state: %s", e)


def _snapshot_implied_move_high() -> list[str]:
    """Return list of HELD tickers currently with options-implied move > 8%.
    Used to track state for the delta-based trigger #12 in _check_materiality."""
    try:
        from implied_move import _load_cache, CACHE_PATH
        _impl_cache = _load_cache(CACHE_PATH)
        if not _impl_cache:
            return []
        _uni_path = Path(__file__).parent / "universe.yaml"
        if not _uni_path.exists():
            return []
        _uni_data = yaml.safe_load(open(_uni_path))
        _held: set[str] = set()
        for _ac_data in _uni_data.get("accounts", {}).values():
            _held.update(_ac_data.get("current_holdings", []))
        high = []
        for _tk in _held:
            _entry = _impl_cache.get(_tk)
            if isinstance(_entry, dict):
                _mv = _entry.get("value", float("nan"))
                if _mv == _mv and _mv > 0.08:
                    high.append(_tk)
        return sorted(high)
    except Exception:
        return []


def _snapshot_8k_accessions() -> list[str]:
    """Return accession numbers of 8-K filings for held tickers in the last 24h."""
    try:
        _uni_path = Path(__file__).parent / "universe.yaml"
        if not _uni_path.exists():
            return []
        _held8k: list[str] = []
        for _ac8k in yaml.safe_load(open(_uni_path)).get("accounts", {}).values():
            _held8k.extend(_ac8k.get("current_holdings", []))
        if not _held8k:
            return []
        from sec_8k_monitor import get_8k_alerts
        return [f["accession_number"] for f in get_8k_alerts(_held8k)]
    except Exception:
        return []


def _snapshot_negative_news_tickers() -> list[str]:
    """Return held tickers with strong negative news sentiment (score < -0.5)."""
    try:
        _uni_path = Path(__file__).parent / "universe.yaml"
        if not _uni_path.exists():
            return []
        import yaml as _yaml_nn
        _held_nn: list[str] = []
        for _ac_nn in _yaml_nn.safe_load(open(_uni_path)).get("accounts", {}).values():
            _held_nn.extend(_ac_nn.get("current_holdings", []))
        if not _held_nn:
            return []
        from news_sentiment import get_news_sentiment as _gns_snap
        _ns_data = _gns_snap(_held_nn)
        return sorted(t for t, v in _ns_data.items() if v.get("score", 0) < -0.5)
    except Exception:
        return []


def _snapshot_current_state(payload, buckets: dict, monthly_checklist_appended: bool = False) -> dict:
    """Build the state dict that will be persisted after a successful send."""
    mh = payload.market_health
    cr = mh.get("crash_risk_score", 50)

    high_conv_buys = sorted(d["sig"].ticker for d in buckets.get("dca_high", []))
    sell_triages = sorted(
        t["sig"].ticker for t in buckets.get("triage", [])
        if t.get("action", {}).get("urgency") in ("TODAY", "REVIEW")
    )

    trailing = _load_json(OUTPUT_DIR / "trailing_stops.json", [])
    triggered_stops = sorted(
        t["ticker"] for t in trailing
        if t.get("status") == "TRIGGERED"
        and t.get("distance_to_stop_pct", 0) <= -8.0
    )

    drawdowns = _load_drawdown_alerts()
    has_major_drawdown = any(a.get("severity") == "MAJOR" for a in drawdowns)

    cb_band, cb_pct = _cash_buffer_band(mh.get("vix", 20))

    # V7 leverage sleeve state
    v7_lev_active: bool | None = None
    try:
        import yaml as _yaml
        _uni = Path(__file__).parent / "universe.yaml"
        _lev_cfg = _yaml.safe_load(open(_uni)).get("leveraged_etf", {}) if _uni.exists() else {}
        lev_enabled = _lev_cfg.get("enabled", True)
        lev_vix_max = float(_lev_cfg.get("vix_max", 18.0))
        curr_vix = mh.get("vix", 20.0)
        v7_lev_active = lev_enabled and (curr_vix < lev_vix_max)
    except Exception:
        pass

    # Concentration flags snapshot — {ticker: "OVERWEIGHT" | "WATCH" | "OK"}
    concentration_flags: dict = {}
    try:
        import yaml as _yaml2
        _uni2 = Path(__file__).parent / "universe.yaml"
        _uni_data2 = _yaml2.safe_load(open(_uni2)) if _uni2.exists() else {}
        from factor_exposure import compute_concentration_report as _ccr
        _conc_rep = _ccr(_uni_data2)
        concentration_flags = {t: v["flag"] for t, v in _conc_rep.items()}
    except Exception:
        pass

    # Carry forward ex-div alerted map from prior state, adding any newly upcoming events
    _exdiv_alerted: dict = {}
    try:
        _prior_state = _load_notifier_state()
        _exdiv_alerted = dict((_prior_state or {}).get("last_exdiv_alerted", {}))
        _uni_xd2 = Path(__file__).parent / "universe.yaml"
        if _uni_xd2.exists():
            _held_xd2: list[str] = []
            for _ac_xd2 in yaml.safe_load(open(_uni_xd2)).get("accounts", {}).values():
                _held_xd2.extend(_ac_xd2.get("current_holdings", []))
            if _held_xd2:
                from earnings import get_upcoming_exdivs as _gxd
                _xd_list2 = _gxd(_held_xd2, days_ahead=2,
                                   cache_path=str(Path(__file__).parent / "output" / "earnings_calendar.json"))
                for _xd2 in _xd_list2:
                    _exdiv_alerted[_xd2["ticker"]] = _xd2["ex_date"]
    except Exception:
        pass

    # Insider large purchase snapshot — {ticker:date} keys for dedup
    insider_purchases: list[str] = []
    try:
        import yaml as _yaml_ins_snap
        _uni_ins_snap = Path(__file__).parent / "universe.yaml"
        if _uni_ins_snap.exists():
            _held_ins_snap: list[str] = []
            for _ac_ins_s in _yaml_ins_snap.safe_load(open(_uni_ins_snap)).get("accounts", {}).values():
                _held_ins_snap.extend(_ac_ins_s.get("current_holdings", []))
            from insider_tracker import get_insider_sentiment as _get_ins_snap
            for _tk_snap in _held_ins_snap:
                _d = _get_ins_snap(_tk_snap)
                if _d.get("large_purchase"):
                    _lt = _d.get("last_transaction") or {}
                    _dt = _lt.get("transaction_date", "")
                    insider_purchases.append(f"{_tk_snap}:{_dt}")
    except Exception:
        pass

    prev_checklist_month = (_load_notifier_state() or {}).get("last_monthly_checklist_month")
    checklist_month = _current_month_str() if monthly_checklist_appended else prev_checklist_month

    return {
        "last_sent_at": datetime.utcnow().isoformat(),
        "last_monthly_checklist_month": checklist_month,
        "last_crash_band": _crash_band(cr),
        "last_high_conviction_buys": high_conv_buys,
        "last_sell_triages": sell_triages,
        "last_triggered_stops": triggered_stops,
        "last_regime_signature": _regime_signature(mh),
        "has_major_drawdown": has_major_drawdown,
        "last_cash_buffer_band": cb_band,
        "last_cash_buffer_pct": cb_pct,
        "last_ai_bubble_band": _snapshot_ai_bubble_band(payload),
        "last_hysa_tier": _snapshot_hysa_tier(payload),
        "last_v7_leverage_active": v7_lev_active,
        "last_momentum_sleeve": _load_broad_sleeve_from_shadow(),
        "last_options_sentiment": _load_options_sentiment_state(),
        "last_concentration_flags": concentration_flags,
        "last_implied_move_high": _snapshot_implied_move_high(),
        "last_exdiv_alerted": _exdiv_alerted,
        "last_8k_accessions": _snapshot_8k_accessions(),
        "last_negative_news_tickers": _snapshot_negative_news_tickers(),
        "last_insider_purchases": insider_purchases,
        "last_econ_alerts": _snapshot_econ_alerts(),
        "papertrack_countdown_alerted": _snapshot_papertrack_countdown(_load_notifier_state()),
        "last_papertrack_posture": _snapshot_papertrack_posture(),
    }


def _snapshot_econ_alerts() -> dict:
    """Build {event_name: date_str} for HIGH events within 2 days — for trigger #17 dedup."""
    try:
        from economic_calendar import get_upcoming_events as _gee
        return {
            e["name"]: e["date"]
            for e in _gee(days_ahead=2)
            if e["impact"] == "HIGH" and e["days_until"] == 1
        }
    except Exception:
        return {}


def _current_month_str() -> str:
    return datetime.utcnow().strftime("%Y-%m")


def _should_append_monthly_checklist(last_state: dict | None) -> bool:
    """True on the first materially-sent alert of a new calendar month."""
    last_month = (last_state or {}).get("last_monthly_checklist_month")
    return last_month != _current_month_str()


def _wash_sale_clear_date(ticker: str, recent_orders: list[dict]) -> str | None:
    """Latest BUY of `ticker` in recent_orders + 30 days, or None if no recent buy."""
    latest_buy = None
    for order in recent_orders:
        if (order.get("action") or "").upper() != "BUY":
            continue
        if (order.get("symbol") or "").upper() != ticker.upper():
            continue
        try:
            ts = datetime.fromisoformat(order.get("timestamp") or "")
        except Exception:
            continue
        if latest_buy is None or ts > latest_buy:
            latest_buy = ts
    if latest_buy is None:
        return None
    return (latest_buy + timedelta(days=30)).date().isoformat()


def _build_tlh_checklist_items(prices: dict[str, float]) -> list[str]:
    """Concrete tax-loss-harvest actions from cost_basis.py candidates. Cache/state
    only — no live fetch beyond the price map the caller already has in hand."""
    try:
        from cost_basis import get_tlh_candidates, load_recent_orders

        uni_path = Path(__file__).parent / "universe.yaml"
        if not uni_path.exists():
            return []
        universe = yaml.safe_load(open(uni_path)) or {}
        cb = universe.get("cost_basis") or {}
        if not cb:
            return []
        tlh_prices = {tk: prices.get(tk, 0) for tk in cb}
        tlh_prices = {tk: p for tk, p in tlh_prices.items() if p > 0}
        if not tlh_prices:
            return []
        recent_orders = load_recent_orders()
        candidates = get_tlh_candidates(cb, tlh_prices, recent_orders=recent_orders)

        items = []
        for c in candidates:
            if c["unrealized_loss_dollars"] >= 0:
                continue
            shares = cb.get(c["ticker"], {}).get("shares", 0)
            tax_saving = abs(c["unrealized_loss_dollars"]) * 0.24
            if c["safe_to_sell"]:
                wash_status = "wash-sale window clear"
            else:
                clear_date = _wash_sale_clear_date(c["ticker"], recent_orders)
                wash_status = (
                    f"wash-sale window blocked until {clear_date}" if clear_date
                    else "wash-sale window blocked (recent buy — wait 30d)"
                )
            items.append(
                f"Harvest {c['ticker']}: sell {shares:g} sh "
                f"(loss ${abs(c['unrealized_loss_dollars']):,.0f}, est. tax saving "
                f"${tax_saving:,.0f} at 24% bracket), replace with {c['replacement_ticker']}, "
                f"{wash_status}"
            )
        return items
    except Exception as e:
        logger.warning("TLH checklist build failed: %s", e)
        return []


def _build_asset_location_checklist_items(asset_location_actions) -> list[str]:
    """Concrete asset-location actions from asset_location.py's cached rebalance actions."""
    try:
        actions = (
            asset_location_actions.get("actions")
            if isinstance(asset_location_actions, dict) else asset_location_actions
        )
        if not actions:
            return []
        items = []
        for a in actions:
            ticker = a.get("ticker")
            target = a.get("target_account")
            drag = a.get("alpha_estimate_per_year_dollars", 0) or 0
            if not ticker or not target or drag <= 0:
                continue
            if a.get("action_type") == "PARTIAL_TRANSFER":
                shares = a.get("shares")
                shares_str = f"{shares:g} sh" if shares else "position"
                items.append(
                    f"Transfer {ticker}: sell {shares_str} from "
                    f"{a.get('source_account', '?')}, move to {target} "
                    f"(currently suboptimal location, est. annual tax drag ${drag:,.0f})"
                )
            else:
                items.append(
                    f"Redirect future buys of {ticker} to {target} "
                    f"(currently suboptimal location, est. annual tax drag ${drag:,.0f})"
                )
        return items
    except Exception as e:
        logger.warning("Asset-location checklist build failed: %s", e)
        return []


def build_monthly_tax_checklist(payload, asset_location_actions) -> list[str]:
    """Combine TLH + asset-location items into the monthly checklist body lines.

    Returns [] when there's nothing actionable — caller renders the
    'nothing actionable' line in that case.
    """
    prices = {s.ticker: getattr(s, "current_price", 0) or 0 for s in payload.signals}
    return _build_tlh_checklist_items(prices) + _build_asset_location_checklist_items(asset_location_actions)


def _check_materiality(payload, buckets: dict, last_state: dict | None) -> tuple[bool, list[str]]:
    """
    Return (should_send, delta_reasons).
    should_send=True when the alert is material enough to fire.
    delta_reasons lists what specifically triggered the send.
    """
    if last_state is None:
        return True, ["First alert — no prior state"]

    reasons: list[str] = []
    mh = payload.market_health
    cr = mh.get("crash_risk_score", 50)
    current_band = _crash_band(cr)

    # 1. Crash band crossed
    prev_band = last_state.get("last_crash_band", "")
    if current_band != prev_band:
        direction = "escalated" if cr > 50 else "improved"
        reasons.append(f"Crash risk {direction}: {prev_band} -> {current_band} ({cr:.0f}/100)")

    # 2. New HIGH-conviction BUY ticker
    prev_buys = set(last_state.get("last_high_conviction_buys", []))
    curr_buys = set(d["sig"].ticker for d in buckets.get("dca_high", []))
    new_buys = curr_buys - prev_buys
    if new_buys:
        # Enrich with inst_score from cache for actionable context
        _inst_cache = _load_json(OUTPUT_DIR / "institutional_cache.json", {}).get("ticker_sentiment", {})
        buy_details = []
        for tk in sorted(new_buys):
            score = _inst_cache.get(tk, {}).get("score", None)
            buy_details.append(f"{tk} (inst {score:.2f})" if score is not None else tk)
        reasons.append(f"New BUY signal: {', '.join(buy_details)} — inst_score cleared threshold, see body for order size")

    # 3. New SELL triage ticker
    prev_triages = set(last_state.get("last_sell_triages", []))
    curr_triages = set(
        t["sig"].ticker for t in buckets.get("triage", [])
        if t.get("action", {}).get("urgency") in ("TODAY", "REVIEW")
    )
    new_triages = curr_triages - prev_triages
    if new_triages:
        reasons.append(f"New SELL signal: {', '.join(sorted(new_triages))} — institutions reducing, see body for action")

    # 4. New TRIGGERED stop with -8%+ severity
    trailing = _load_json(OUTPUT_DIR / "trailing_stops.json", [])
    curr_triggered = set(
        t["ticker"] for t in trailing
        if t.get("status") == "TRIGGERED"
        and t.get("distance_to_stop_pct", 0) <= -8.0
    )
    prev_triggered = set(last_state.get("last_triggered_stops", []))
    new_triggered = curr_triggered - prev_triggered
    new_triggered_conviction = sorted(t for t in new_triggered if t in CONVICTION_HOLDS)
    new_triggered_exit = sorted(t for t in new_triggered if t not in CONVICTION_HOLDS)
    if new_triggered_exit:
        reasons.append(f"Trailing stop TRIGGERED (>-8%): {', '.join(new_triggered_exit)} — exit recommended today")
    if new_triggered_conviction:
        reasons.append(
            f"Trailing stop TRIGGERED (>-8%) on CONVICTION HOLD: {', '.join(new_triggered_conviction)}"
            " — do not sell, re-validate thesis"
        )

    # 5. Regime signature changed
    curr_sig = _regime_signature(mh)
    prev_sig = last_state.get("last_regime_signature", "")
    if curr_sig != prev_sig:
        reasons.append(f"Regime changed: {prev_sig} -> {curr_sig}")

    # 6. MAJOR drawdown present (-10%+/7d or -20%+/90d)
    drawdowns = _load_drawdown_alerts()
    major = [a for a in drawdowns if a.get("severity") == "MAJOR"]
    if major:
        tickers = ", ".join(a["ticker"] for a in major[:3])
        reasons.append(f"MAJOR drawdown alert: {tickers}")

    # 7. V4 cash-buffer band crossed — operator must manually rebalance the cash
    #    sleeve when VIX crosses a band boundary. This is V4's operational lynchpin
    #    (operator-in-loop per exp197); without this alert the crash protection
    #    silently fails to execute.
    vix = mh.get("vix", 20)
    curr_cb_band, curr_cb_pct = _cash_buffer_band(vix)
    prev_cb_band = last_state.get("last_cash_buffer_band")
    if prev_cb_band is not None and curr_cb_band != prev_cb_band:
        prev_cb_pct = last_state.get("last_cash_buffer_pct", 0)
        verb = "entered" if curr_cb_pct > prev_cb_pct else "dropped to"
        action = (
            f"SELL enough risky holdings to raise cash to {curr_cb_pct}%"
            if curr_cb_pct > prev_cb_pct
            else f"BUY back toward normal allocation; keep {curr_cb_pct}% cash"
        )
        reasons.append(
            f"CASH TARGET: VIX {vix:.1f} {verb} {curr_cb_band} band -> "
            f"{action} (was {prev_cb_pct}%)"
        )

    # 8. V7 leverage sleeve state changed — operator must manually rebalance TQQQ
    #    position when VIX crosses leveraged_etf_vix_max. Same operator-in-loop
    #    model as V4 cash-buffer band alert (trigger #7 above).
    try:
        import yaml as _yaml
        _uni = Path(__file__).parent / "universe.yaml"
        _lev_cfg = _yaml.safe_load(open(_uni)).get("leveraged_etf", {}) if _uni.exists() else {}
        lev_enabled = _lev_cfg.get("enabled", True)
        lev_vix_max = float(_lev_cfg.get("vix_max", 18.0))
        lev_ticker = _lev_cfg.get("ticker", "TQQQ")
        lev_sleeve_pct = float(_lev_cfg.get("sleeve_pct", 0.55))
        curr_vix = mh.get("vix", 20.0)
        curr_lev_active = lev_enabled and (curr_vix < lev_vix_max)
        prev_lev_active = last_state.get("last_v7_leverage_active")
        if lev_enabled and prev_lev_active is not None and curr_lev_active != prev_lev_active:
            if curr_lev_active:
                reasons.append(
                    f"V7 LEVERAGE ON: VIX {curr_vix:.1f} dropped below {lev_vix_max} -> "
                    f"route {lev_sleeve_pct:.0%} of equity to {lev_ticker}"
                )
            else:
                reasons.append(
                    f"V7 LEVERAGE OFF: VIX {curr_vix:.1f} crossed above {lev_vix_max} -> "
                    f"exit {lev_ticker} position, revert to V5 signal-driven allocation"
                )
    except Exception:
        pass

    # 10. Momentum sleeve rebalance — fires when the broad-universe momentum sleeve
    #     membership changes AND we're near month-end (within 3 calendar days) OR
    #     it's been >25 days since the last alert (catches any missed month boundary).
    #     Reads from shadow_decisions.jsonl (no fresh yfinance download needed).
    try:
        curr_sleeve = _load_broad_sleeve_from_shadow()
        prev_sleeve = list(last_state.get("last_momentum_sleeve") or [])
        if curr_sleeve:
            from frozen_candidates import get_momentum_sleeve_changes
            sleeve_delta = get_momentum_sleeve_changes(prev_sleeve, curr_sleeve)
            has_sleeve_changes = bool(sleeve_delta["added"] or sleeve_delta["dropped"])
            if has_sleeve_changes:
                import calendar as _cal
                _today = datetime.utcnow().date()
                last_dom = _cal.monthrange(_today.year, _today.month)[1]
                near_month_end = (_today.day >= last_dom - 3)
                last_sent_str = last_state.get("last_sent_at", "")
                days_since = 999.0
                if last_sent_str:
                    try:
                        days_since = (datetime.utcnow() - datetime.fromisoformat(last_sent_str)).total_seconds() / 86400
                    except Exception:
                        pass
                if near_month_end or days_since >= 25:
                    added = sleeve_delta["added"]
                    dropped = sleeve_delta["dropped"]
                    held = sleeve_delta["held"]
                    n_add, n_drop, n_hold = len(added), len(dropped), len(held)
                    reasons.append("MONTHLY BUY/SELL UPDATE:")
                    if added:
                        reasons.append(
                            f"  BUY: {', '.join(added)} (+{n_add} new {'entry' if n_add == 1 else 'entries'})"
                        )
                    if dropped:
                        reasons.append(
                            f"  SELL: {', '.join(dropped)} (-{'exited' if n_drop == 1 else f'{n_drop} exited'})"
                        )
                    reasons.append(
                        f"  HOLD: {n_hold} unchanged {'ticker' if n_hold == 1 else 'tickers'}"
                    )
                    reasons.append(
                        f"  Target: keep this strategy at 25% of portfolio, split evenly across {len(curr_sleeve)} tickers"
                    )
    except Exception:
        pass

    # 11. Options sentiment flip (BEARISH/NEUTRAL/BULLISH) — informational,
    #     requires no position change but flags a shift in market hedging activity.
    try:
        _opts_cache_path = Path(__file__).parent / "output" / "options_flow_sentiment.json"
        if _opts_cache_path.exists():
            import json as _json
            _opts_data = _json.loads(_opts_cache_path.read_text(encoding="utf-8"))
            curr_opts_sentiment = _opts_data.get("sentiment", "NEUTRAL")
            prev_opts_sentiment = last_state.get("last_options_sentiment")
            if prev_opts_sentiment is not None and curr_opts_sentiment != prev_opts_sentiment:
                _agg = _opts_data.get("aggregate", float("nan"))
                _agg_str = f"{_agg:.2f}" if _agg == _agg else "N/A"
                reasons.append(
                    f"OPTIONS SENTIMENT: flipped {prev_opts_sentiment} -> {curr_opts_sentiment} "
                    f"(aggregate P/C ratio: {_agg_str})"
                )
    except Exception:
        pass

    # 12. Implied-move warning: new HELD positions with options pricing +-8%+ weekly move.
    #     Delta-based: only fires when a ticker newly crosses the threshold vs last alert.
    #     Uses the on-disk cache only (no live fetch) so this never blocks or errors.
    try:
        from implied_move import _load_cache, CACHE_PATH
        _impl_cache = _load_cache(CACHE_PATH)
        if _impl_cache:
            _uni_path = Path(__file__).parent / "universe.yaml"
            if _uni_path.exists():
                import yaml as _yaml
                _uni_data = _yaml.safe_load(open(_uni_path))
                _held_tickers_set: set[str] = set()
                for _ac_data in _uni_data.get("accounts", {}).values():
                    _held_tickers_set.update(_ac_data.get("current_holdings", []))
                if "last_implied_move_high" in last_state:
                    _prev_impl_high = set(last_state.get("last_implied_move_high") or [])
                    _curr_impl_high: set[str] = set()
                    for _tk in _held_tickers_set:
                        _entry = _impl_cache.get(_tk)
                        if not isinstance(_entry, dict):
                            continue
                        _mv = _entry.get("value", float("nan"))
                        if _mv == _mv and _mv > 0.08:  # NaN-safe, threshold +-8%
                            _curr_impl_high.add(_tk)
                    _new_impl_high = _curr_impl_high - _prev_impl_high
                    for _tk in sorted(_new_impl_high):
                        _mv_val = _impl_cache[_tk].get("value", 0)
                        reasons.append(
                            f"WARNING: {_tk} options pricing a +-{_mv_val * 100:.1f}% move this week"
                        )
    except Exception:
        pass

    # 13. Portfolio concentration flag changed (WATCH->OVERWEIGHT or OVERWEIGHT->WATCH).
    #     Only fires when prior flags exist in state (first run initializes silently).
    if "last_concentration_flags" in last_state:
        try:
            import yaml as _yaml3
            _uni3 = Path(__file__).parent / "universe.yaml"
            _uni_data3 = _yaml3.safe_load(open(_uni3)) if _uni3.exists() else {}
            from factor_exposure import compute_concentration_report as _ccr2
            _curr_conc = _ccr2(_uni_data3)
            _prev_flags = last_state.get("last_concentration_flags", {})
            for _tk, _info in _curr_conc.items():
                _curr_flag = _info["flag"]
                _prev_flag = _prev_flags.get(_tk, "OK")
                if _curr_flag == _prev_flag:
                    continue
                if "OVERWEIGHT" in (_curr_flag, _prev_flag) or "WATCH" in (_curr_flag, _prev_flag):
                    reasons.append(
                        f"CONCENTRATION: {_tk} {_prev_flag} -> {_curr_flag} "
                        f"({_info['pct']:.1f}% of portfolio, ${_info['dollar_value']:,.0f})"
                    )
        except Exception:
            pass

    # 14. Ex-dividend alert: any held ticker going ex-div within 2 trading days.
    #     Uses get_upcoming_exdivs from earnings.py (24h cache). Fires once per
    #     event — {ticker: ex_date} persisted in last_exdiv_alerted.
    try:
        _uni_path_xd = Path(__file__).parent / "universe.yaml"
        if _uni_path_xd.exists():
            import yaml as _yaml_xd
            _uni_xd = _yaml_xd.safe_load(open(_uni_path_xd))
            _held_xd: list[str] = []
            for _ac_xd in _uni_xd.get("accounts", {}).values():
                _held_xd.extend(_ac_xd.get("current_holdings", []))
            if _held_xd:
                from earnings import get_upcoming_exdivs
                _xd_cache_path = str(Path(__file__).parent / "output" / "earnings_calendar.json")
                _upcoming_xd = get_upcoming_exdivs(_held_xd, days_ahead=2, cache_path=_xd_cache_path)
                _prev_xd_alerted: dict = last_state.get("last_exdiv_alerted", {})
                for _xd in _upcoming_xd:
                    _xd_tk = _xd["ticker"]
                    _xd_date = _xd["ex_date"]
                    if _prev_xd_alerted.get(_xd_tk) == _xd_date:
                        continue  # already alerted for this event
                    _amt = _xd.get("amount", 0.0)
                    _yld = _xd.get("yield_pct", 0.0)
                    _days = _xd.get("days_until", 0)
                    _amt_str = f"${_amt:.2f}/share" if _amt > 0 else "amount unknown"
                    _yld_str = f", {_yld:.1f}% yield" if _yld > 0 else ""
                    _day_str = "today" if _days == 0 else f"in {_days} day{'s' if _days != 1 else ''}"
                    reasons.append(
                        f"{_xd_tk} goes ex-dividend {_day_str} ({_xd_date})"
                        f" — {_amt_str}{_yld_str}. Buy before {_xd_date} to receive dividend."
                    )
    except Exception:
        pass

    # 14. SEC 8-K filings for held tickers — new material event filings
    try:
        _uni_8k = Path(__file__).parent / "universe.yaml"
        if _uni_8k.exists():
            _held_8k: list[str] = []
            for _ac_8k in yaml.safe_load(open(_uni_8k)).get("accounts", {}).values():
                _held_8k.extend(_ac_8k.get("current_holdings", []))
            if _held_8k:
                from sec_8k_monitor import get_8k_alerts
                _8k_filings = get_8k_alerts(_held_8k)
                _prev_8k_accns = set(last_state.get("last_8k_accessions", []))
                for _f8k in _8k_filings:
                    if _f8k["accession_number"] not in _prev_8k_accns:
                        reasons.append(
                            f"{_f8k['ticker']} filed 8-K ({_f8k['filing_date']})"
                            f" — review before trading: {_f8k['url']}"
                        )
    except Exception:
        pass

    # 15. Strong negative news sentiment: newly-negative held tickers (score < -0.5)
    try:
        _uni_neg_news = Path(__file__).parent / "universe.yaml"
        if _uni_neg_news.exists():
            import yaml as _yaml_neg
            _held_neg: list[str] = []
            for _ac_neg in _yaml_neg.safe_load(open(_uni_neg_news)).get("accounts", {}).values():
                _held_neg.extend(_ac_neg.get("current_holdings", []))
            if _held_neg:
                from news_sentiment import get_news_sentiment as _gns_mat
                _ns_mat = _gns_mat(_held_neg)
                _curr_neg_tickers = {t for t, v in _ns_mat.items() if v.get("score", 0) < -0.5}
                _prev_neg_tickers = set(last_state.get("last_negative_news_tickers", []))
                _newly_neg = _curr_neg_tickers - _prev_neg_tickers
                for _neg_t in sorted(_newly_neg):
                    _neg_entry = _ns_mat.get(_neg_t, {})
                    _neg_score = _neg_entry.get("score", 0.0)
                    _neg_hl = _neg_entry.get("top_headline", "")
                    _msg = f"{_neg_t} strong negative news (score {_neg_score:+.2f})"
                    if _neg_hl:
                        _msg += f": {_neg_hl[:80]}"
                    reasons.append(_msg)
    except Exception:
        pass

    # 16. Insider large purchase: any held ticker with CEO/CFO buy > $100k
    try:
        import yaml as _yaml_ins
        _uni_ins = Path(__file__).parent / "universe.yaml"
        if _uni_ins.exists():
            _held_ins: list[str] = []
            for _ac_ins in _yaml_ins.safe_load(open(_uni_ins)).get("accounts", {}).values():
                _held_ins.extend(_ac_ins.get("current_holdings", []))
            if _held_ins:
                from insider_tracker import get_insider_sentiment as _get_ins_mat
                _prev_ins_purchases: set = set(last_state.get("last_insider_purchases", []))
                for _ins_tk in _held_ins:
                    _ins_data = _get_ins_mat(_ins_tk)
                    if not _ins_data.get("large_purchase"):
                        continue
                    _ins_last = _ins_data.get("last_transaction") or {}
                    _ins_date = _ins_last.get("transaction_date", "")
                    _dedup_key = f"{_ins_tk}:{_ins_date}"
                    if _dedup_key in _prev_ins_purchases:
                        continue
                    _ins_role = _ins_last.get("role", "Executive")
                    _ins_shares = int(_ins_last.get("shares", 0))
                    _ins_price = _ins_last.get("price_per_share", 0)
                    _ins_val = _ins_last.get("dollar_value", 0)
                    reasons.append(
                        f"{_ins_tk} insider purchase: {_ins_role} bought "
                        f"{_ins_shares:,} shares @ ${_ins_price:.0f} "
                        f"(${_ins_val:,.0f} on {_ins_date}) — strong conviction signal"
                    )
    except Exception:
        pass

    # 17. HIGH-impact economic event exactly 1 day away — gives operator time to act.
    #     Deduped via last_econ_alerts: {event_name: date_str} in notifier state.
    try:
        from economic_calendar import get_upcoming_events as _get_econ_events
        _ec_events = _get_econ_events(days_ahead=2)
        _prev_econ_alerted: dict = last_state.get("last_econ_alerts", {})
        for _ec in _ec_events:
            if _ec["impact"] != "HIGH" or _ec["days_until"] != 1:
                continue
            _ec_key = _ec["name"]
            _ec_date = _ec["date"]
            if _prev_econ_alerted.get(_ec_key) == _ec_date:
                continue  # already alerted for this exact event
            reasons.append(
                f"TOMORROW: {_ec['name']} ({_ec['date']}) — HIGH-impact macro release. "
                f"Consider reducing size on open positions. {_ec['description']}"
            )
    except Exception:
        pass

    # 18. AI-bubble risk band crossed — informational only (does not affect gates/
    #     sizing), but Eric's crash thesis is specifically AI-led, so a band change
    #     is worth surfacing the same way the V4 cash-buffer band is (trigger #7).
    try:
        ai_bubble = getattr(payload, "ai_bubble_risk", None) or {}
        ai_score = ai_bubble.get("score")
        if ai_score is not None:
            from ai_bubble_risk import ai_bubble_band as _ai_band
            curr_ai_band = _ai_band(ai_score)
            prev_ai_band = last_state.get("last_ai_bubble_band")
            if prev_ai_band is not None and curr_ai_band != prev_ai_band:
                reasons.append(
                    f"AI-BUBBLE RISK: {prev_ai_band} -> {curr_ai_band} band "
                    f"({ai_score:.0f}/100, {ai_bubble.get('label', 'UNKNOWN')}) — informational, "
                    f"see dashboard AI-bubble section for sub-indicator breakdown"
                )
    except Exception:
        pass

    # 19. HYSA crash dry-powder tier crossed (STRATEGY.md §11) — fires both
    #     directions, mirroring the V4 cash-buffer band trigger (#7). hysa_tier_monitor
    #     computes the tier into the daily payload but nothing alerted on it before
    #     this trigger, so Eric had no way to know a SPY drawdown crossed a deploy
    #     threshold without manually running should_deploy_today().
    try:
        hysa_status = getattr(payload, "hysa_status", None) or {}
        curr_hysa_tier = hysa_status.get("tier")
        prev_hysa_tier = last_state.get("last_hysa_tier")
        if curr_hysa_tier is not None and prev_hysa_tier is not None and curr_hysa_tier != prev_hysa_tier:
            spy_dd = hysa_status.get("spy_drawdown_pct", 0.0)
            amount = hysa_status.get("amount_eligible", 0)
            verb = "engaged" if curr_hysa_tier > prev_hysa_tier else "released from"
            if curr_hysa_tier > prev_hysa_tier:
                action = f"deploy ~${amount:,.0f} per STRATEGY.md §11 Tier {curr_hysa_tier} plan"
            else:
                action = "hold at current tier's deployment; no further action required"
            reasons.append(
                f"HYSA TIER: {verb} Tier {curr_hysa_tier} (was Tier {prev_hysa_tier}) — "
                f"SPY {spy_dd:.1%} from 60d peak -> {action}"
            )
    except Exception:
        pass

    # 20. Paper-track decision-date countdown — fires ONCE when a Gate-5 paper-track's
    #     decision date is <=7 days away. These decisions are operator-scheduled
    #     (CLAUDE.md "Active paper-tracks"); if Eric misses one, a month of live NAV
    #     tracking goes to waste with no promote/reject action taken.
    try:
        today_d = datetime.utcnow().date()
        prev_countdown_alerted = dict(last_state.get("papertrack_countdown_alerted") or {})
        for _pt in _PAPER_TRACKS:
            dd = _parse_iso_date(_pt["decision_date"])
            if dd is None:
                continue
            days_left = (dd - today_d).days
            if days_left < 0 or days_left > 7:
                continue
            if prev_countdown_alerted.get(_pt["key"]) == _pt["decision_date"]:
                continue  # already alerted for this decision date
            _, posture, delta_pct = _paper_track_posture(_pt)
            posture_str = (
                f"{posture} of baseline ({delta_pct:+.2f}%)" if posture and delta_pct is not None
                else "no records yet"
            )
            reasons.append(
                f"PAPER-TRACK DECISION IN {days_left}d: {_pt['name']} decides "
                f"{_pt['decision_date']} — currently tracking {posture_str}. "
                f"See CLAUDE.md Promotion protocol + output/{_pt['path'].name}."
            )
    except Exception:
        pass

    # 21. Paper-track ahead/behind posture flip — fires when a track's NAV-vs-baseline
    #     posture crosses from ahead to behind or vice versa since the last alert.
    #     'flat' (+-0.01% deadband) is a stable non-firing state so tiny NAV wobbles
    #     near zero don't spam; only a genuine ahead<->behind reversal fires.
    try:
        prev_postures = dict(last_state.get("last_papertrack_posture") or {})
        for _pt in _PAPER_TRACKS:
            _, posture, delta_pct = _paper_track_posture(_pt)
            if posture not in ("ahead", "behind"):
                continue
            prev_posture = prev_postures.get(_pt["key"])
            if prev_posture not in ("ahead", "behind"):
                continue  # no valid prior posture to compare against — skip silently
            if posture != prev_posture:
                reasons.append(
                    f"PAPER-TRACK: {_pt['name']} flipped {posture.upper()} baseline "
                    f"({delta_pct:+.2f}% vs baseline, was {prev_posture.upper()})"
                )
    except Exception:
        pass

    # 9. Heartbeat: >24h since last alert AND any actionable content (once/day max)
    if not reasons:
        last_sent_str = last_state.get("last_sent_at", "")
        if last_sent_str:
            try:
                last_sent = datetime.fromisoformat(last_sent_str)
                hours_since = (datetime.utcnow() - last_sent).total_seconds() / 3600
                has_actionable = bool(buckets.get("triage") or buckets.get("dca_high") or major)
                if hours_since >= 24 and has_actionable:
                    reasons.append(
                        f"Heartbeat: {hours_since:.0f}h since last alert with actionable items"
                    )
            except Exception:
                pass

    return bool(reasons), reasons


# ─── Public entry ─────────────────────────────────────────────────────────────

def send_alert(payload, config: dict | None = None) -> dict:
    """
    Send a materially-filtered alert. Suppresses when nothing changed since last
    notification. Persists state to output/notifier_state.json.

    Returns {"sent": bool, "suppressed_reason": str | None, "delta_reasons": list[str]}.
    """
    today = payload.date

    # Load config if not provided (for held-position filtering)
    if config is None:
        try:
            import yaml
            with open("universe.yaml") as f:
                config = yaml.safe_load(f)
        except Exception:
            config = {}

    holdings = _collect_holdings(config)

    # Load institutional sentiment for triage and DCA
    inst_sentiment = {}
    inst_cache = OUTPUT_DIR / "institutional_cache.json"
    if inst_cache.exists():
        try:
            inst_sentiment = json.load(open(inst_cache)).get("ticker_sentiment", {})
        except Exception:
            pass

    buckets = _split_signals(payload, holdings, inst_sentiment)

    # Delta-based materiality gate — suppress if nothing changed
    last_state = _load_notifier_state()
    should_send, delta_reasons = _check_materiality(payload, buckets, last_state)
    if not should_send:
        logger.info("suppressed: no material change since last alert")
        return {"sent": False, "suppressed_reason": "no material change", "delta_reasons": []}

    prev = _load_previous_payload(today)
    changes = _compute_changes(payload, prev)

    # Prepend delta reasons as the leading "Changes since last alert" block
    if delta_reasons and delta_reasons != ["First alert — no prior state"]:
        delta_block = [f"[since last alert] {r}" for r in delta_reasons]
        changes = delta_block + [c for c in changes if c not in delta_block]

    # Check for drift RED alert — prepend to digest if triggered
    drift_alert_line = ""
    try:
        from drift_detector import check_drift_status
        drift = check_drift_status(use_cache=True)
        if drift.get("status") == "RED":
            ls = drift.get("live_sharpe")
            bs = drift.get("baseline_sharpe")
            ls_str = f"{ls:.2f}" if ls is not None else "N/A"
            drift_alert_line = (
                f"DRIFT ALERT: live Sharpe {ls_str} below 50% of baseline {bs:.2f}"
            )
            changes.insert(0, drift_alert_line)
    except Exception as _de:
        logger.warning("drift_detector check failed: %s", _de)

    # ── Build the unified daily directive (exp252) — single source of truth for
    #    email + SMS + dashboard. Reuses the SAME buckets the materiality gate saw
    #    (Schwab-sized actions + conviction-hold logic preserved) and the SAME
    #    last_state so the cash-buffer / crash-band change detection is identical.
    try:
        from today_recommendation import (
            build_daily_directive, directive_to_sms, directive_to_plain,
        )
        directive = build_daily_directive(
            payload, config, buckets=buckets, inst_sentiment=inst_sentiment,
            last_state=last_state,
            trailing_stops=_load_json(OUTPUT_DIR / "trailing_stops.json", []),
            asset_location_actions=_load_json(OUTPUT_DIR / "asset_location_actions.json", {}),
        )
    except Exception as _de:
        logger.warning("directive build failed, falling back to legacy digest: %s", _de)
        directive = None

    # Subject leads with the #1 action ("ACTION: 50% cash + 1 BUY"), unless drift.
    if drift_alert_line:
        subject = f"pocket-quant {today} -- DRIFT ALERT"
    elif directive:
        subject = directive["subject"]
    else:
        n_triage = len(buckets["triage"])
        n_dca = len(buckets["dca_high"])
        if n_triage:
            plural = "s" if n_triage != 1 else ""
            subject = f"pocket-quant {today}: {n_triage} item{plural} need your attention"
        elif n_dca:
            plural = "s" if n_dca > 1 else ""
            subject = f"pocket-quant {today}: {n_dca} buy candidate{plural} to review"
        else:
            subject = f"pocket-quant {today}: no actions needed"

    if directive:
        html = _build_email_html_v3(directive, changes)
        plain = directive_to_plain(directive)
        sms = directive_to_sms(directive)
    else:
        html = _build_email_html(payload, buckets, changes)
        plain = format_digest(payload)
        sms = _build_sms(payload, buckets, changes)

    # Data-quality banner (Problem A, 2026-07-07): if today's payload was built
    # from stale 13F data or an invalid market-health read, Eric must see that
    # the recommendations are degraded before acting on them.
    _pget = payload.get if isinstance(payload, dict) else (lambda k, d=None: getattr(payload, k, d))
    _dq_warnings = []
    if _pget("inst_stale_data", False):
        _dq_warnings.append("13F institutional data is STALE (refresh failed) — BUY signals may be based on outdated filings")
    if _pget("data_valid", True) is False:
        _dq_warnings.append("Market-health indicators failed to fetch today — crash-risk reading is unreliable")
    if _dq_warnings:
        _dq_text = " | ".join(_dq_warnings)
        subject = f"[DATA WARNING] {subject}"
        html = (
            "<div style=\"background:#7a1f1f;color:#fff;padding:10px 14px;"
            "border-radius:6px;font-weight:bold;margin-bottom:12px\">"
            f"DATA QUALITY WARNING: {_dq_text}</div>" + html
        )
        plain = f"*** DATA QUALITY WARNING: {_dq_text} ***\n\n" + plain
        sms = f"[DATA WARN] {sms}"

    # Congressional-data provenance note (2026-07-07): QuiverQuant + S3 mirrors
    # have been dead since 2026-06-25 with no fix ETA, so this is a *known*
    # permanent degradation, not a transient failure — deliberately a quiet
    # gray footer note (not the red DATA WARNING banner above, which would
    # otherwise fire on every single alert forever and desensitize Eric to it).
    _mh = _pget("market_health", {}) or {}
    if isinstance(_mh, dict) and _mh.get("congressional_stale", False):
        _age = _mh.get("congressional_data_age_days")
        _prov_text = (
            f"Congressional trade data stale ({_age}d old, source unavailable since 2026-06-25) "
            "— crash score excludes it, renormalized to market+institutional (0.79/0.21)"
        )
        plain = plain + "\n\n" + _prov_text
        html = html.replace(
            "</body></html>",
            "<div style='max-width:680px;margin:8px auto 0;padding:8px 14px;"
            "color:#888;font-size:11px;font-family:-apple-system,BlinkMacSystemFont,"
            "\"Segoe UI\",Roboto,sans-serif'>" + _prov_text + "</div></body></html>",
        )

    # Monthly TLH + asset-location checklist — rides along on this alert (which is
    # already material) rather than triggering a send of its own. Fires once per
    # calendar month; the checklist NEVER factors into the materiality gate above.
    monthly_checklist_appended = _should_append_monthly_checklist(last_state)
    if monthly_checklist_appended:
        asset_location_actions = _load_json(OUTPUT_DIR / "asset_location_actions.json", {})
        checklist_items = build_monthly_tax_checklist(payload, asset_location_actions)
        if checklist_items:
            checklist_lines = ["MONTHLY TAX CHECKLIST:"] + [f"  - {i}" for i in checklist_items]
        else:
            checklist_lines = ["Monthly tax checklist: nothing actionable."]
        checklist_text = "\n".join(checklist_lines)
        plain = plain + "\n\n" + checklist_text
        checklist_html_block = (
            "<div style='max-width:680px;margin:16px auto 0;padding:16px;"
            "background:#fff;border-radius:8px;border:1px solid #eee;"
            "font-family:-apple-system,BlinkMacSystemFont,\"Segoe UI\",Roboto,sans-serif;"
            "font-size:13px;color:#333'>"
            f"<pre style='white-space:pre-wrap;margin:0;font-family:inherit'>{checklist_text}</pre>"
            "</div>"
        )
        html = html.replace("</body></html>", checklist_html_block + "</body></html>")

    # SMS uses different body (carrier strips HTML); send separately for clarity
    email_ok = _smtp_send([ALERT_TO_EMAIL], subject, html, plain)

    if ALERT_TO_PHONE and SMS_CARRIER:
        gateway = CARRIER_GATEWAYS.get(SMS_CARRIER, "")
        if gateway:
            number = ALERT_TO_PHONE.replace("+1", "").replace("-", "").replace(" ", "")
            sms_to = gateway.replace("{number}", number)
            _smtp_send([sms_to], subject, sms, sms)

    # Persist state so next invocation can compare
    if email_ok or not GMAIL_APP_PASSWORD:
        _save_notifier_state(_snapshot_current_state(payload, buckets, monthly_checklist_appended))

    # Log to alert history for dashboard display
    primary_trigger = delta_reasons[0] if delta_reasons else "alert"
    _alert_history.log_alert(subject, primary_trigger)

    return {"sent": True, "suppressed_reason": None, "delta_reasons": delta_reasons}


if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from runner import DailyPayload, TickerSignal
    test_payload = DailyPayload(
        date=datetime.today().strftime("%Y-%m-%d"),
        market_health={
            "score": 72.0, "action": "BUY", "bubble_risk": "MEDIUM",
            "crash_risk_score": 58.0, "crash_risk_label": "ELEVATED — monitor closely",
            "buffett_indicator": 178.0, "buffett_signal": "EXTREME",
            "vix": 18.5, "vix_signal": "CALM",
            "yield_spread": 0.71, "yield_signal": "NORMAL",
            "yield_curve_t10y3m": 0.71,
            "geopolitical_risk": 352.9,
            "hy_credit_spread": 2.83,
            "tech_vs_spy_20d": 0.025, "tech_signal": "LEADING",
            "gold_trend": "FLAT", "arkk_trend": "RISING",
            "summary": "VIX 18.5 CALM | yield curve +0.71% NORMAL | Buffett EXTREME | EPU 352",
        },
        institutional_summary="Test institutional summary",
        political_summary="",
        signals=[
            TickerSignal(ticker="PLTR", account="sofi_invest", account_label="SoFi Invest",
                         signal="BUY", confidence_pct=None, current_price=24.50,
                         stop_loss=23.10, take_profit=27.20, rationale="oversold (RSI 38)",
                         top_features=[], dollar_amount=2700, shares=110, position_pct=20.0),
            TickerSignal(ticker="TDOC", account="sofi_invest", account_label="SoFi Invest",
                         signal="SELL", confidence_pct=None, current_price=8.10,
                         stop_loss=7.70, take_profit=8.90, rationale="weak momentum",
                         top_features=[], dollar_amount=0, shares=12, position_pct=0),
        ],
        crash_warning=None, bubble_warning=None, dca_reminder=None,
    )
    send_alert(test_payload)
    print("Test alert sent.")
