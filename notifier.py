"""
Free notification layer — Gmail SMTP + carrier email-to-SMS gateway.

Sends only material events: held-position triage, HIGH-conviction DCA candidates,
crash-risk threshold crossings, and big-fish moves on names you hold.
Compares to yesterday's payload to compute deltas.

Setup: enable 2-Step Verification, generate Gmail App Password, add to .env:
  GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
  ALERT_TO_PHONE=+15555550100
  SMS_CARRIER=googlefi   (or att / verizon / tmobile / ...)
"""

import json
import logging
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import yaml
from dotenv import load_dotenv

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

GMAIL_ADDRESS = os.getenv("GMAIL_ADDRESS", "you@example.com")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "")
ALERT_TO_EMAIL = os.getenv("ALERT_TO_EMAIL", "you@example.com")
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
    major = [a for a in drawdowns if a.get("severity") == "MAJOR"]
    moderate = [a for a in drawdowns if a.get("severity") == "MODERATE"]
    for a in major:
        changes.append(f"🚨 {a['ticker']} MAJOR drawdown: {a['summary']}")
    for a in moderate[:3]:    # cap moderate at 3 to avoid spam
        changes.append(f"⚠️ {a['ticker']} drawdown: {a['summary']}")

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


def _action_for_triage(ticker: str, live: dict) -> dict:
    """Build concrete sell action: qty, $, account, urgency, override flags."""
    pos = live.get(ticker, {})
    qty = pos.get("qty", 0)
    mv = pos.get("market_value", 0)
    acct = pos.get("account_label", "?")
    total = live.get("__portfolio_total__", 0) or 1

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
        return {"verb": "—", "summary": "Not currently held — no action",
                "qty": 0, "dollars": 0, "account": acct, "override": "", "urgency": "NONE"}
    return {
        "verb": "SELL",
        "summary": f"Sell all {qty:.0f} sh (~${mv:,.0f}) in {acct}",
        "qty": qty, "dollars": mv, "account": acct, "override": "",
        "urgency": "TODAY",
    }


def _action_for_dca(ticker: str, sig, live: dict, target_dollars: float = 500) -> dict:
    """Build buy action: suggested qty, account, $ amount."""
    price = sig.current_price or 1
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
        sent_score = sent.get("score", 0.0)
        is_held = ticker in current_holdings

        if is_held and (sig_type == "SELL" or sent_score <= -0.10):
            reasons = []
            if sig_type == "SELL":
                reasons.append("ML model exit (47.7% historical accuracy — confirm)")
            if sent_score <= -0.10:
                reasons.append(f"institutions exiting ({', '.join(sent.get('selling', [])[:2])})")
            action = _action_for_triage(ticker, live)
            triage.append({"sig": s, "reasons": reasons, "sent": sent_score, "action": action})
            continue

        if sig_type == "BUY" and crash_score < 70 and sent_score >= 0:
            blended_conv = s.confidence_pct + sent_score * 8
            action = _action_for_dca(ticker, s, live)
            entry = {"sig": s, "sent": sent_score,
                     "buyers": sent.get("buying", [])[:2],
                     "is_held": is_held, "action": action}
            if blended_conv >= 65 and sent_score > 0:
                dca_high.append(entry)
            elif blended_conv >= 55:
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
        lines.append(
            f"  TRIGGERED: {t['ticker']} @ ${t.get('current_price', 0):.2f}"
            f" -- stop ${stop:.2f} ({dist:+.1f}%)"
        )
        action_count += 1

    # Top 3 BUY candidates ranked by confidence + inst_score (deduplicated by ticker)
    _seen: set = set()
    buys = []
    for s in signal_payload.signals:
        if s.signal == "BUY" and s.ticker not in _seen:
            buys.append(s)
            _seen.add(s.ticker)
    buys.sort(
        key=lambda s: s.confidence_pct + inst_sent.get(s.ticker, {}).get("score", 0) * 10,
        reverse=True,
    )
    for s in buys[:3]:
        score = inst_sent.get(s.ticker, {}).get("score", 0)
        reason = _ascii((s.rationale or "")[:48])
        lines.append(
            f"  BUY: {s.ticker} (${s.current_price:.2f})"
            f" -- inst {score:.2f}, {reason}"
        )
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
          🔻 Triage — held positions needing action ({len(buckets['triage'])})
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
          💰 DCA Candidates — HIGH conviction ({len(buckets['dca_high'])})
        </h2>
        <table style="width:100%;border-collapse:collapse;font-size:13px">{rows}</table>"""

    no_action_block = ""
    if not buckets["triage"] and not buckets["dca_high"] and not changes:
        no_action_block = """
        <div style="background:#f8f9fa;border-radius:6px;padding:20px;text-align:center;color:#666;margin:16px 0">
          ✓ No actions today. Hold steady.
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
              <h1 class="pq-h1" style="margin:0;font-size:20px;color:#1a1a2e">📊 pocket-quant — {today}</h1>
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


def _build_email_html_v3(directive: dict, changes: list[str]) -> str:
    """exp252 directive-driven email. Scannable, prioritized: lead with the #1
    action, list the ranked directive with per-account specifics + one-line
    rationale each, footer = posture + crash risk + cash-buffer band. Renders the
    SAME directive object the dashboard and SMS use (single source of truth)."""
    ctx = directive.get("context", {})
    cr = ctx.get("crash_score", 50)
    band = ctx.get("crash_band", "?")
    cr_color = "#e74c3c" if cr >= 70 else "#f39c12" if cr >= 50 else "#2ecc71"
    date = directive.get("date", "")

    cat_color = {
        "CASH_BUFFER": "#0369a1", "SELL": "#c0392b", "BUY": "#1e7e34",
        "CRASH": "#d97706", "TAX": "#6b7280", "HOLD": "#16a34a", "HOLD_CTX": "#6b7280",
    }
    urg_bg = {"NOW": "#fff1f0", "TODAY": "#fff7ed", "REVIEW": "#f8fafc",
              "INFO": "#f8fafc", "NONE": "#f0fdf4"}

    # Lead banner — the single #1 action, large and unmissable.
    top = directive["items"][0]
    lead_color = cat_color.get(top["category"], "#1a1a2e")
    lead_html = f"""
    <div style="background:{lead_color};color:#fff;padding:18px 16px;border-radius:8px;margin-bottom:18px">
      <div style="font-size:11px;text-transform:uppercase;opacity:0.8;letter-spacing:1px;margin-bottom:4px">
        Do this first
      </div>
      <div style="font-size:17px;font-weight:700;line-height:1.35">{top['headline']}</div>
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
    for i in directive["items"]:
        if i["category"] in ("HOLD", "HOLD_CTX") and len(directive["items"]) == 1:
            # Pure hold day — render a single calm row.
            rows += f"""
            <tr><td style="padding:16px;text-align:center;color:#16a34a;background:#f0fdf4;
              border-radius:6px;font-size:14px;font-weight:600">✓ {i['headline']}</td></tr>"""
            continue
        if i["category"] in ("HOLD",):
            continue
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
          </td>
        </tr>"""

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
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;border-bottom:1px solid #eee;padding-bottom:12px">
            <div>
              <h1 style="margin:0;font-size:19px;color:#1a1a2e">Today's Directive — {date}</h1>
              <div style="font-size:12px;color:#888;margin-top:2px">Posture: {directive['posture'].replace('_',' ')}</div>
            </div>
            <div style="text-align:right">
              <div style="font-size:11px;color:#888;text-transform:uppercase">Crash Risk</div>
              <div style="font-size:24px;font-weight:bold;color:{cr_color}">{cr:.0f}<span style="font-size:13px">/100</span></div>
              <div style="font-size:11px;color:#888">{band}</div>
            </div>
          </div>

          {lead_html}
          {changes_html}

          <table style="width:100%;border-collapse:separate;border-spacing:0 6px;font-size:13px">{rows}</table>

          <div style="margin-top:18px;border-top:1px solid #eee;padding-top:12px;font-size:12px;color:#666;line-height:1.6">
            <strong>Posture:</strong> {directive['posture'].replace('_',' ')} &nbsp;·&nbsp;
            <strong>Crash:</strong> {band} ({cr:.0f}/100) &nbsp;·&nbsp;
            <strong>VIX:</strong> {ctx.get('vix',0):.1f} &nbsp;·&nbsp;
            <strong>Cash sleeve:</strong> {ctx.get('cash_buffer_pct',0)}% ({ctx.get('cash_buffer_band','?')})
          </div>
          <p style="font-size:11px;color:#aaa;margin-top:12px;line-height:1.5">
            Stage BUYs as DRY-RUN orders and verify the limit price before submitting — nothing here is auto-placed.
            ML signals are informational only; institutional 13F flow drives BUYs. Verify in dashboard.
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
        lines.append(f"DCA HIGH CONVICTION ({len(buckets['dca_high'])})")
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
    carriers (incl. Google Fi) reassemble cleanly.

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
        compact = band_change.replace("🚨", "").replace("⚠️", "").strip()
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

NOTIFIER_STATE_PATH = OUTPUT_DIR / "notifier_state.json"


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


def _load_notifier_state() -> dict | None:
    try:
        return json.load(open(NOTIFIER_STATE_PATH))
    except Exception:
        return None


def _save_notifier_state(state: dict) -> None:
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(NOTIFIER_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        logger.warning("Failed to save notifier state: %s", e)


def _snapshot_current_state(payload, buckets: dict) -> dict:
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

    return {
        "last_sent_at": datetime.utcnow().isoformat(),
        "last_crash_band": _crash_band(cr),
        "last_high_conviction_buys": high_conv_buys,
        "last_sell_triages": sell_triages,
        "last_triggered_stops": triggered_stops,
        "last_regime_signature": _regime_signature(mh),
        "has_major_drawdown": has_major_drawdown,
        "last_cash_buffer_band": cb_band,
        "last_cash_buffer_pct": cb_pct,
        "last_v7_leverage_active": v7_lev_active,
    }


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
        reasons.append(f"New HIGH-conviction BUY: {', '.join(sorted(new_buys))}")

    # 3. New SELL triage ticker
    prev_triages = set(last_state.get("last_sell_triages", []))
    curr_triages = set(
        t["sig"].ticker for t in buckets.get("triage", [])
        if t.get("action", {}).get("urgency") in ("TODAY", "REVIEW")
    )
    new_triages = curr_triages - prev_triages
    if new_triages:
        reasons.append(f"New SELL triage: {', '.join(sorted(new_triages))}")

    # 4. New TRIGGERED stop with -8%+ severity
    trailing = _load_json(OUTPUT_DIR / "trailing_stops.json", [])
    curr_triggered = set(
        t["ticker"] for t in trailing
        if t.get("status") == "TRIGGERED"
        and t.get("distance_to_stop_pct", 0) <= -8.0
    )
    prev_triggered = set(last_state.get("last_triggered_stops", []))
    new_triggered = curr_triggered - prev_triggered
    if new_triggered:
        reasons.append(f"New TRIGGERED stop (>-8%): {', '.join(sorted(new_triggered))}")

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
        action = "move to" if curr_cb_pct > prev_cb_pct else "release down to"
        reasons.append(
            f"CASH-BUFFER: VIX {vix:.1f} {verb} {curr_cb_band} band -> "
            f"{action} {curr_cb_pct}% cash sleeve (was {prev_cb_pct}%)"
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
            subject = f"⚠️ pocket-quant {today} — {n_triage} TRIAGE"
        elif n_dca:
            subject = f"💰 pocket-quant {today} — {n_dca} DCA candidate{'s' if n_dca > 1 else ''}"
        else:
            subject = f"✓ pocket-quant {today} — no actions"

    if directive:
        html = _build_email_html_v3(directive, changes)
        plain = directive_to_plain(directive)
        sms = directive_to_sms(directive)
    else:
        html = _build_email_html(payload, buckets, changes)
        plain = format_digest(payload)
        sms = _build_sms(payload, buckets, changes)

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
        _save_notifier_state(_snapshot_current_state(payload, buckets))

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
                         signal="BUY", confidence_pct=68, current_price=24.50,
                         stop_loss=23.10, take_profit=27.20, rationale="oversold (RSI 38)",
                         top_features=[], dollar_amount=2700, shares=110, position_pct=20.0),
            TickerSignal(ticker="TDOC", account="sofi_invest", account_label="SoFi Invest",
                         signal="SELL", confidence_pct=32, current_price=8.10,
                         stop_loss=7.70, take_profit=8.90, rationale="weak momentum",
                         top_features=[], dollar_amount=0, shares=12, position_pct=0),
        ],
        crash_warning=None, bubble_warning=None, dca_reminder=None,
    )
    send_alert(test_payload)
    print("Test alert sent.")
