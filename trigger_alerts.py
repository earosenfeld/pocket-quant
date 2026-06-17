"""
Trigger-based alerts tied to TOMORROW_PLAN.md + CRASH_BUYLIST.md thresholds.

Three severity levels:
  - CRITICAL: act today (text/push)         e.g. trailing stop, SPY -20%, order rejected
  - IMPORTANT: review today (email/dashboard) e.g. SPY -10%, VIX > 22 close, earnings tomorrow
  - INFO: dashboard only                      e.g. EPU spike alone, watchlist moves

Each alert is a dict:
  {
    "id": "spy_tier1",                   # stable id for dedup
    "severity": "CRITICAL"|"IMPORTANT"|"INFO",
    "title": "SPY down 10% from 90d high",
    "message": "...",
    "action": "Deploy ~$20k starter tranche per CRASH_BUYLIST.md Tier 1",
    "account": "Rollover IRA",
    "value": 0.10,
  }

Hysteresis: once an alert fires, it stays "armed" in state and only re-fires
after the reset condition is met (e.g., VIX must drop below 20 for 3 days
before VIX>22 alert can fire again).

State file: output/trigger_state.json
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
STATE_FILE = OUTPUT_DIR / "trigger_state.json"


def _load_thresholds() -> dict:
    """Read trigger thresholds from universe.yaml (single source of truth)."""
    try:
        import yaml as _yaml
        uni = _yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
        return uni.get("crash_thresholds") or {}
    except Exception:
        return {}


_TH = _load_thresholds()

# Drawdown tiers: (id, threshold, severity, action) — pulled from universe.yaml
SPY_TIERS = [
    ("spy_tier3", _TH.get("spy_drawdown_tier3", -0.30), "CRITICAL",
     "Generational deploy — see CRASH_BUYLIST.md Tier 3"),
    ("spy_tier2", _TH.get("spy_drawdown_tier2", -0.20), "CRITICAL",
     "Deploy from HYSA crash dry powder per STRATEGY.md Section 11"),
    ("spy_tier1", _TH.get("spy_drawdown_tier1", -0.10), "IMPORTANT",
     "Deploy Rollover IRA cash first (NOT HYSA) per STRATEGY.md Section 11"),
    ("spy_watch", -0.05, "INFO",
     "Watch — prepare buy list, no deploy yet"),
]


def _load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_state(state: dict) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def _alert(id_: str, severity: str, title: str, message: str,
           action: str = "", account: str = "", value: float | None = None) -> dict:
    return {
        "id": id_,
        "severity": severity,
        "title": title,
        "message": message,
        "action": action,
        "account": account,
        "value": value,
        "fired_at": datetime.now().isoformat(),
    }


# ── SPY drawdown tiers (daily close) ─────────────────────────────────────────
def _spy_drawdown_alerts(state: dict) -> list[dict]:
    try:
        import yfinance as yf
        spy = yf.Ticker("SPY").history(period="6mo")
        if spy.empty:
            return []
        closes = spy["Close"]
        peak_90 = closes.rolling(window=90).max().iloc[-1]
        # Use daily close, NOT intraday — avoids noise from one bad print
        current = float(closes.iloc[-1])
        dd = (current - peak_90) / peak_90
    except Exception as e:
        logger.warning("SPY drawdown check failed: %s", e)
        return []

    state["spy_drawdown_pct"] = round(dd * 100, 2)

    # Find deepest tier reached
    new_tier = None
    for tier_id, threshold, sev, action in SPY_TIERS:
        if dd <= threshold:
            new_tier = (tier_id, threshold, sev, action)
            break

    prev_tier_id = state.get("spy_tier_id", "none")
    rank = {"none": 0, "spy_watch": 1, "spy_tier1": 2, "spy_tier2": 3, "spy_tier3": 4}

    alerts = []
    if new_tier:
        tier_id, threshold, sev, action = new_tier
        # Hysteresis: only alert when going DEEPER. Reset only after new 90d high.
        if rank[tier_id] > rank.get(prev_tier_id, "none"):
            alerts.append(_alert(
                id_=tier_id,
                severity=sev,
                title=f"SPY down {abs(dd):.1%} from 90d high",
                message=f"SPY close ${current:.2f}, 90d peak ${peak_90:.2f}",
                action=action,
                account="Rollover IRA / HYSA dry powder",
                value=dd,
            ))
        state["spy_tier_id"] = tier_id
    else:
        # Reset only after a new 90d high (current >= peak)
        if current >= peak_90 * 0.999:
            state["spy_tier_id"] = "none"
    return alerts


# ── WTI oil triggers ─────────────────────────────────────────────────────────
def _wti_alerts(state: dict) -> list[dict]:
    try:
        import yfinance as yf
        wti = yf.Ticker("CL=F").history(period="14d")
        if wti.empty:
            return []
        closes = wti["Close"]
        last_7d_avg = float(closes.tail(7).mean())
        current = float(closes.iloc[-1])
    except Exception as e:
        logger.warning("WTI check failed: %s", e)
        return []

    state["wti_current"] = round(current, 2)
    state["wti_7d_avg"] = round(last_7d_avg, 2)
    alerts = []

    wti_max = _TH.get("wti_max_defensive", 125)
    wti_active = _TH.get("wti_thesis_active", 100)
    wti_reset = _TH.get("wti_thesis_reset", 95)

    # WTI > max_defensive — fire once, reset only after 5 closes below (max-10)
    armed_125 = state.get("wti_125_armed", False)
    if current > wti_max and not armed_125:
        alerts.append(_alert(
            id_="wti_125",
            severity="CRITICAL",
            title=f"WTI > ${wti_max} (now ${current:.2f})",
            message="Max defensive posture — geopolitical shock pricing",
            action=f"Crash score → 75+. Stop new equity buys. Hold hedge basket only.",
            value=current,
        ))
        state["wti_125_armed"] = True
    elif state.get("wti_125_armed"):
        below = (closes.tail(5) < (wti_max - 10)).sum()
        if below >= 5:
            state["wti_125_armed"] = False

    # WTI > thesis_active sustained 7d — fire once, reset after 5 closes below thesis_reset
    armed_100 = state.get("wti_100_armed", False)
    if last_7d_avg > wti_active and not armed_100:
        alerts.append(_alert(
            id_="wti_100_7d",
            severity="IMPORTANT",
            title=f"WTI > ${wti_active} sustained 7d (avg ${last_7d_avg:.2f})",
            message="Energy thesis active; review hedge size",
            action="Review XLE allocation. Favor VTIP/BIL over TLT.",
            account="Rollover IRA",
            value=last_7d_avg,
        ))
        state["wti_100_armed"] = True
    elif state.get("wti_100_armed"):
        below_reset = (closes.tail(5) < wti_reset).sum()
        if below_reset >= 5:
            state["wti_100_armed"] = False

    return alerts


# ── VIX with hysteresis ──────────────────────────────────────────────────────
def _vix_alerts(state: dict) -> list[dict]:
    try:
        import yfinance as yf
        vix = yf.Ticker("^VIX").history(period="10d")
        if vix.empty:
            return []
        closes = vix["Close"]
        current = float(closes.iloc[-1])
    except Exception:
        return []

    state["vix_current"] = round(current, 2)
    alerts = []
    armed = state.get("vix_armed", False)
    vix_high = _TH.get("vix_high", 22)
    vix_reset = _TH.get("vix_reset_below", 20)

    if current > vix_high and not armed:
        alerts.append(_alert(
            id_="vix_22",
            severity="IMPORTANT",
            title=f"VIX > {vix_high} (now {current:.1f})",
            message="Volatility regime shifted — elevated stress",
            action="Stop new equity buys. Only hedge buys (GLDM/VTIP/BIL).",
            value=current,
        ))
        state["vix_armed"] = True
    elif armed:
        # Reset only after 3 daily closes below vix_reset
        below = (closes.tail(3) < vix_reset).sum()
        if below >= 3:
            state["vix_armed"] = False
    return alerts


# ── HY credit spread (FRED BAMLH0A0HYM2) ─────────────────────────────────────
def _hy_alerts(state: dict) -> list[dict]:
    try:
        import pandas as pd
        df = pd.read_csv(
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2",
            na_values="."
        )
        col = [c for c in df.columns if c not in ("DATE", "observation_date")][0]
        df = df.dropna(subset=[col]).tail(10)
        current = float(df[col].iloc[-1])
    except Exception:
        return []

    state["hy_spread"] = round(current, 2)
    alerts = []
    armed = state.get("hy_5_armed", False)
    hy_high = _TH.get("hy_spread_high", 5.0)
    hy_reset = _TH.get("hy_spread_reset", 4.5)

    if current > hy_high and not armed:
        alerts.append(_alert(
            id_="hy_5",
            severity="CRITICAL",
            title=f"HY credit spread > {hy_high}% (now {current:.2f}%)",
            message="Credit stress elevated — historical recession precursor",
            action="STOP all new equity buys. Move to capital preservation.",
            value=current,
        ))
        state["hy_5_armed"] = True
    elif armed and current < hy_reset:
        state["hy_5_armed"] = False
    return alerts


# ── Earnings tomorrow on held position (1-day urgency) ───────────────────────
def _earnings_alerts(state: dict, holdings: set[str]) -> list[dict]:
    earnings_file = OUTPUT_DIR / "earnings_calendar.json"
    if not earnings_file.exists() or not holdings:
        return []
    try:
        cal = json.loads(earnings_file.read_text())
    except Exception:
        return []

    alerts = []
    today = datetime.now().date()
    last_alerted = set(state.get("earnings_alerted", []))
    new_alerted = set()

    for tk, info in cal.items():
        if tk not in holdings:
            continue
        ed = info.get("next_earnings_date")
        if not ed:
            continue
        try:
            edt = datetime.fromisoformat(ed).date()
        except Exception:
            continue
        days_out = (edt - today).days
        if days_out < 0 or days_out > 3:
            continue
        key = f"{tk}:{ed}"
        new_alerted.add(key)
        if key in last_alerted:
            continue
        # Severity scales with proximity
        if days_out <= 1:
            sev, urgency = "CRITICAL", "tomorrow"
        elif days_out == 2:
            sev, urgency = "IMPORTANT", "in 2 days"
        else:
            sev, urgency = "INFO", "in 3 days"
        alerts.append(_alert(
            id_=f"earnings_{tk}_{ed}",
            severity=sev,
            title=f"{tk} earnings {urgency}",
            message=f"{tk} reports on {ed}",
            action=f"Review position, decide hold/trim/hedge before close",
            value=days_out,
        ))
    state["earnings_alerted"] = sorted(new_alerted)
    return alerts


# ── Conviction-hold cap breach ───────────────────────────────────────────────
def _conviction_cap_alerts(state: dict, portfolio_total: float, mv_by_ticker: dict) -> list[dict]:
    """Read all conviction holds + tier caps from universe.yaml (single source)."""
    try:
        import yaml as _yaml
        uni = _yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
        holds = uni.get("conviction_holds") or {}
        pos_caps = uni.get("position_caps") or {}
    except Exception:
        return []

    tier_to_cap = {
        "approved": pos_caps.get("approved_conviction", 0.10),
        "speculative": pos_caps.get("speculative_conviction", 0.05),
        "moonshot": pos_caps.get("moonshot", 0.03),
    }
    alerts = []
    breached = set(state.get("conviction_breached", []))
    new_breached = set()

    for tk, info in holds.items():
        tier = info.get("tier", "approved")
        cap = tier_to_cap.get(tier, 0.10)
        label = f"{tier} conviction hold (cap {cap:.0%})"
        mv = mv_by_ticker.get(tk, 0)
        if portfolio_total <= 0 or mv == 0:
            continue
        pct = mv / portfolio_total
        if pct > cap:
            new_breached.add(tk)
            if tk not in breached:
                alerts.append(_alert(
                    id_=f"conviction_{tk}",
                    severity="IMPORTANT",
                    title=f"{tk} now {pct:.1%} of portfolio",
                    message=f"{tk} exceeds {label}",
                    action=f"Trim {tk} back to {cap:.0%} (${cap*portfolio_total:,.0f}) — sell ~${mv-cap*portfolio_total:,.0f}",
                    value=pct,
                ))
    state["conviction_breached"] = sorted(new_breached)
    return alerts


# ── Schwab order fills/rejections ────────────────────────────────────────────
def _order_status_alerts(state: dict) -> list[dict]:
    try:
        from schwab_client import get_order_history
        orders = get_order_history()
    except Exception:
        return []

    alerts = []
    last_seen = set(state.get("orders_seen", []))
    current_ids = set()

    for o in orders[-50:]:
        oid = str(o.get("orderId", o.get("order_id", "")))
        if not oid:
            continue
        current_ids.add(oid)
        status = o.get("status", "").upper()
        if oid not in last_seen and status in ("FILLED", "REJECTED", "CANCELED", "EXPIRED"):
            sym = o.get("symbol", "?")
            qty = o.get("quantity", "?")
            action_word = o.get("action", "?")
            sev = "CRITICAL" if status == "REJECTED" else "IMPORTANT"
            alerts.append(_alert(
                id_=f"order_{oid}",
                severity=sev,
                title=f"Order {status}: {action_word} {qty} {sym}",
                message=f"Schwab order {oid} → {status}",
                action="Review in Schwab → Orders. Re-submit if needed."
                       if status in ("REJECTED", "CANCELED", "EXPIRED")
                       else "Position now updated; refresh dashboard",
            ))
    state["orders_seen"] = sorted(current_ids)
    return alerts


# ── Data staleness — silent failure protection ───────────────────────────────
def _data_stale_alerts(state: dict) -> list[dict]:
    """Alert when data sources haven't refreshed in expected windows."""
    alerts = []
    now = datetime.now()
    checks = [
        ("signals", OUTPUT_DIR.glob("signals_*.json"), 36),  # signal pipeline daily
        ("schwab_holdings", [OUTPUT_DIR / "drawdown_cache.json"], 24),
        ("earnings", [OUTPUT_DIR / "earnings_calendar.json"], 48),
        ("political", [OUTPUT_DIR / "political_quiver.json"], 36),
    ]
    armed_set = set(state.get("stale_armed", []))
    new_armed = set()

    for name, paths, hours_threshold in checks:
        files = [p for p in paths if p.exists()]
        if not files:
            new_armed.add(name)
            if name not in armed_set:
                alerts.append(_alert(
                    id_=f"stale_{name}",
                    severity="IMPORTANT",
                    title=f"Data missing: {name}",
                    message=f"No {name} cache file found",
                    action=f"Click 'Refresh Signals' or 'Sync all global data' in dashboard",
                ))
            continue
        latest = max(files, key=lambda p: p.stat().st_mtime)
        age_h = (now.timestamp() - latest.stat().st_mtime) / 3600
        if age_h > hours_threshold:
            new_armed.add(name)
            if name not in armed_set:
                alerts.append(_alert(
                    id_=f"stale_{name}",
                    severity="IMPORTANT",
                    title=f"Data stale: {name} ({age_h:.0f}h old)",
                    message=f"Threshold: {hours_threshold}h. Latest: {latest.name}",
                    action="Refresh the relevant pipeline before trusting signals",
                ))
    state["stale_armed"] = sorted(new_armed)
    return alerts


# ── Public entry point ───────────────────────────────────────────────────────
def check_all_triggers(holdings: set[str] | None = None,
                       portfolio_total: float = 0,
                       mv_by_ticker: dict | None = None) -> list[dict]:
    """
    Run all trigger checks. Returns list of alert dicts (each has severity).
    State persisted to output/trigger_state.json with hysteresis.
    """
    state = _load_state()
    alerts = []

    alerts += _spy_drawdown_alerts(state)
    alerts += _wti_alerts(state)
    alerts += _vix_alerts(state)
    alerts += _hy_alerts(state)
    alerts += _order_status_alerts(state)
    alerts += _data_stale_alerts(state)

    if holdings:
        alerts += _earnings_alerts(state, holdings)
    if mv_by_ticker and portfolio_total > 0:
        alerts += _conviction_cap_alerts(state, portfolio_total, mv_by_ticker)

    state["last_check"] = datetime.now().isoformat()
    _save_state(state)
    return alerts


def filter_by_severity(alerts: list[dict], min_severity: str = "IMPORTANT") -> list[dict]:
    """Filter alerts by severity. min_severity in {CRITICAL, IMPORTANT, INFO}."""
    rank = {"INFO": 0, "IMPORTANT": 1, "CRITICAL": 2}
    threshold = rank.get(min_severity, 1)
    return [a for a in alerts if rank.get(a.get("severity", "INFO"), 0) >= threshold]


def format_alert(a: dict) -> str:
    """Compact human-readable line for one alert."""
    sev_emoji = {"CRITICAL": "🚨", "IMPORTANT": "⚠️", "INFO": "ℹ️"}.get(a["severity"], "•")
    parts = [f"{sev_emoji} [{a['severity']}] {a['title']}"]
    if a.get("account"):
        parts.append(f"  Account: {a['account']}")
    if a.get("action"):
        parts.append(f"  → {a['action']}")
    return "\n".join(parts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    msgs = check_all_triggers()
    if msgs:
        print(f"{len(msgs)} alerts:")
        for m in msgs:
            print(format_alert(m))
            print()
    else:
        print("No new alerts.")
        st = _load_state()
        print(f"  SPY drawdown: {st.get('spy_drawdown_pct', '?')}%  tier={st.get('spy_tier_id', 'none')}")
        print(f"  WTI: ${st.get('wti_current', '?')} (7d avg ${st.get('wti_7d_avg', '?')})")
        print(f"  VIX: {st.get('vix_current', '?')}")
        print(f"  HY spread: {st.get('hy_spread', '?')}%")
