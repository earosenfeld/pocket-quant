"""
Synthesizes the entire system's state into a single forward recommendation.

The dashboard has 12 indicators, factor exposure, correlation, earnings,
discovery, triage, DCA, etc. Reading all of it takes 5+ minutes. This
generates a one-paragraph "what should I do today" summary that captures
the most material decision points.

Logic: rule-based combination of crash risk band, regime, triage count,
high-conviction DCA candidates, earnings-near positions, and discovery
candidates. NOT financial advice — a synthesis aid.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"


def _crash_band(score: float) -> str:
    if score >= 85: return "CRITICAL"
    if score >= 70: return "HIGH"
    if score >= 50: return "ELEVATED"
    if score >= 25: return "MODERATE"
    return "LOW"


def _load_strategy_health() -> dict:
    """Load output/strategy_health.json, return empty dict on any failure."""
    path = OUTPUT_DIR / "strategy_health.json"
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def _load_live_performance() -> dict:
    """Load output/live_signal_performance.json, return empty dict on any failure."""
    path = OUTPUT_DIR / "live_signal_performance.json"
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def generate_recommendation(payload: dict, universe: dict,
                            triage_count: int, dca_high_count: int,
                            dca_new_count: int) -> dict:
    """
    Build a structured recommendation dict with:
      - headline: one-sentence summary
      - actions: ordered list of concrete actions
      - posture: AGGRESSIVE_BUY / NORMAL / DEFENSIVE / WAIT
      - rationale: 2-3 supporting points
      - posture_modifiers: alpha decay, regime drift, live hit rate
    """
    # --- Load strategy health (alpha decay + regime drift) ---
    health = _load_strategy_health()
    alpha_decay_info = health.get("alpha_decay", {})
    alpha_decay_flag = bool(alpha_decay_info.get("decay_flag", False))
    regime_drift_info = health.get("regime_drift", {})
    regime_drift_flag = bool(regime_drift_info.get("drift_flag", False))

    # --- Load live signal performance ---
    live_perf = _load_live_performance()
    live_hit_rate_5d: Optional[float] = live_perf.get("live_buy_hit_rate_5d")
    live_n_signals: int = live_perf.get("signals_with_5d_return", 0)

    mh = payload.get("market_health", {})
    crash_score = mh.get("crash_risk_score", 50)
    regime = mh.get("spy_regime", "UNKNOWN")
    band = _crash_band(crash_score)

    # Earnings count for held positions
    imminent_earnings_held = 0
    earnings_path = OUTPUT_DIR / "earnings_calendar.json"
    if earnings_path.exists():
        try:
            with open(earnings_path) as f:
                earnings = json.load(f)
            held = set()
            for acct in universe.get("accounts", {}).values():
                for t in acct.get("current_holdings", []):
                    held.add(t)
            today = datetime.today().date()
            for ticker, info in earnings.items():
                if ticker not in held:
                    continue
                try:
                    nd = datetime.strptime(info["next_date"], "%Y-%m-%d").date()
                    if 0 <= (nd - today).days <= 7:
                        imminent_earnings_held += 1
                except Exception:
                    continue
        except Exception:
            pass

    # Discovery candidate count (top quality)
    discovery_count = 0
    discovery_top = []
    disc_path = OUTPUT_DIR / "discovery_candidates.json"
    if disc_path.exists():
        try:
            with open(disc_path) as f:
                disc = json.load(f)
            for c in disc.get("candidates", [])[:5]:
                if c.get("rsi", 100) < 35:
                    discovery_top.append(c["ticker"])
            discovery_count = len(disc.get("candidates", []))
        except Exception:
            pass

    # Determine posture
    actions: list[str] = []
    rationale: list[str] = []

    if band in ("CRITICAL", "HIGH"):
        posture = "DEFENSIVE"
        headline = f"Crash risk {band} ({crash_score:.0f}). Move to defensive posture."
        actions.append("Suspend new BUY positions until crash risk drops below 70.")
        if triage_count > 0:
            actions.append(f"Act on {triage_count} triage signal{'s' if triage_count != 1 else ''} (held positions to reduce/exit).")
        actions.append("Increase HYSA cash buffer; consider gold (GLD) or long bonds (TLT) if rotating.")
        rationale.append(f"Crash risk model is in {band} band — historically precedes 15%+ drawdowns.")
    elif band == "ELEVATED":
        posture = "WAIT"
        headline = f"Crash risk ELEVATED ({crash_score:.0f}). Hold steady; tighten new buys."
        if triage_count > 0:
            actions.append(f"Act on {triage_count} triage signal{'s' if triage_count != 1 else ''} (held positions to reduce/exit).")
        if dca_high_count > 0:
            actions.append(f"Selective DCA: only {dca_high_count} HIGH-conviction candidates pass the filter.")
        else:
            actions.append("No HIGH-conviction DCA candidates today — wait for better entries.")
        rationale.append("Elevated risk + few high-conviction setups = patience pays.")
    elif band == "MODERATE":
        posture = "NORMAL"
        headline = f"Crash risk MODERATE ({crash_score:.0f}). Normal cadence."
        if triage_count > 0:
            actions.append(f"Review {triage_count} triage signal{'s' if triage_count != 1 else ''}.")
        if dca_high_count > 0:
            actions.append(f"Deploy on {dca_high_count} HIGH-conviction DCA candidate{'s' if dca_high_count != 1 else ''}.")
        elif dca_new_count > 0:
            actions.append(f"Consider {dca_new_count} medium-conviction DCA candidate{'s' if dca_new_count != 1 else ''}.")
        else:
            actions.append("No actionable DCA candidates from watchlist today.")
        rationale.append(f"Risk band is moderate; regime is {regime or 'unknown'}.")
    else:  # LOW
        posture = "AGGRESSIVE_BUY"
        headline = f"Crash risk LOW ({crash_score:.0f}). Favorable deployment window."
        if dca_high_count > 0 or dca_new_count > 0:
            actions.append(f"Deploy aggressively: {dca_high_count + dca_new_count} candidates available.")
        actions.append("Consider above-target DCA — risk is favorable for new positions.")
        rationale.append("Low crash risk regimes are historically the best windows for accumulating.")

    # Earnings warning
    if imminent_earnings_held >= 3:
        actions.append(f"⚠️ {imminent_earnings_held} held positions report earnings this week — defer technical-signal trades on those names.")
        rationale.append(f"{imminent_earnings_held} earnings reports clustered in next 7 days = high signal noise.")

    # Trailing stop triggers — rank by urgency (closest-to-stop = most actionable)
    triggered_count = 0
    most_urgent = []        # closest to stop (smallest negative distance) — likely real signal
    deepest_under = []      # furthest below peak — already gave back gains
    ts_path = OUTPUT_DIR / "trailing_stops.json"
    if ts_path.exists():
        try:
            with open(ts_path) as f:
                ts_data = json.load(f)
            triggered = [t for t in ts_data if t.get("status") == "TRIGGERED"]
            triggered_count = len(triggered)
            # Most urgent = smallest |distance| (just-triggered, fresh signal)
            triggered_sorted_by_urgency = sorted(triggered,
                                                  key=lambda t: abs(t.get("distance_to_stop_pct", -100)))
            most_urgent = triggered_sorted_by_urgency[:3]
            # Deepest under = largest fall from peak (already gave back gains)
            triggered_sorted_by_depth = sorted(
                triggered,
                key=lambda t: (t.get("current_price", 0) / t.get("peak_price", 1) - 1)
            )
            deepest_under = triggered_sorted_by_depth[:3]
        except Exception:
            pass

    if most_urgent:
        # Specific, ranked recommendation — not "review 10 positions"
        urgent_list = ", ".join(
            f"{t['ticker']} ({t['distance_to_stop_pct']:+.1f}% from stop)"
            for t in most_urgent
        )
        actions.insert(0,
            f"🎯 EXIT FIRST (just-triggered, freshest signal): {urgent_list}. "
            "These are the most urgent — recently broke their trail."
        )

    if deepest_under and len(deepest_under) > 0:
        # Show the names that have given back the most gains
        deep = deepest_under[0]
        peak_drop = (deep.get("current_price", 0) / deep.get("peak_price", 1) - 1) * 100
        if peak_drop < -25:
            deep_list = ", ".join(
                f"{t['ticker']} ({(t.get('current_price', 0) / t.get('peak_price', 1) - 1) * 100:.0f}% off peak)"
                for t in deepest_under if (t.get('current_price', 0) / t.get('peak_price', 1) - 1) * 100 < -20
            )
            if deep_list:
                actions.insert(1,
                    f"📉 LARGEST GIVE-BACK: {deep_list}. Bigger questions — has the thesis broken?"
                )

    if triggered_count > len(most_urgent):
        actions.append(
            f"+ {triggered_count - len(most_urgent)} other positions below stop — handle after the urgent ones."
        )

    if triggered_count > 0:
        rationale.append(
            f"{triggered_count} held positions broke their trailing stops (vol-adjusted, "
            "so this isn't normal noise)."
        )

    # Allocation drift — surface major mismatches
    try:
        from allocation_framework import compute_allocation
        alloc = compute_allocation(universe, crash_score)
        eq_drift = alloc.actual_equity_pct - alloc.target_equity_pct
        cash_drift = alloc.actual_cash_pct - alloc.target_cash_pct
        if cash_drift > 25:
            actions.append(
                f"💰 Cash {alloc.actual_cash_pct:.0f}% vs target {alloc.target_cash_pct:.0f}% for {band} regime — "
                f"significantly under-deployed. Consider systematic deployment (~$5k/month per universe.yaml)."
            )
        if alloc.actual_bonds_pct < 5 and band in ("ELEVATED", "HIGH", "CRITICAL"):
            actions.append(f"📊 Zero bond allocation in {band} regime — consider 15-25% BND or TLT for hedge.")
    except Exception:
        pass

    # Multi-factor top picks — preferred over RSI-only discovery
    mf_top = []
    mf_path = OUTPUT_DIR / "multi_factor_scores.json"
    if mf_path.exists():
        try:
            with open(mf_path) as f:
                mf = json.load(f)
            mf_top = [s for s in mf.get("scores", []) if s.get("conviction") == "HIGH"][:5]
        except Exception:
            pass
    if mf_top and posture in ("NORMAL", "AGGRESSIVE_BUY"):
        held_set = set()
        for ac in universe.get("accounts", {}).values():
            for t in ac.get("current_holdings", []):
                held_set.add(t)
        # Prefer NEW positions (not held) for diversification
        new_picks = [s for s in mf_top if s["ticker"] not in held_set][:3]
        held_picks = [s for s in mf_top if s["ticker"] in held_set][:2]
        if new_picks:
            tickers_str = ", ".join(f"{s['ticker']} ({s['composite']:.0f})" for s in new_picks)
            actions.append(
                f"⭐ HIGH-CONVICTION new picks (multi-factor scored): {tickers_str}. "
                "Quality + Value + Momentum + Sentiment all aligned."
            )
        if held_picks:
            tickers_str = ", ".join(f"{s['ticker']} ({s['composite']:.0f})" for s in held_picks)
            actions.append(f"➕ Held positions worth ADDING (HIGH multi-factor): {tickers_str}.")
    elif discovery_top and posture in ("NORMAL", "AGGRESSIVE_BUY"):
        # Fallback to RSI-only discovery if multi-factor not available
        actions.append(
            f"Beyond watchlist — oversold candidates: {', '.join(discovery_top[:3])}. "
            "Run multi-factor scoring (`python multi_factor.py`) for higher-quality picks."
        )

    # Always include the meta-action
    if posture != "DEFENSIVE":
        actions.append("Cash position: review HYSA balance — moderate-or-better regimes warrant systematic deployment.")

    # --- Override posture if alpha decay or regime drift detected ---
    decay_warnings: list[str] = []
    if alpha_decay_flag:
        slope = alpha_decay_info.get("slope_per_week", 0.0)
        t_stat = alpha_decay_info.get("t_stat", 0.0)
        decay_warnings.append(
            f"⚠️ Alpha decaying (slope {slope:+.1f}pp/wk, t={t_stat:.1f})"
        )
    if regime_drift_flag:
        out_of_range = regime_drift_info.get("out_of_range", [])
        indicators = "/".join(str(x).upper() for x in out_of_range) if out_of_range else "unknown"
        decay_warnings.append(
            f"⚠️ Regime drift detected: {indicators} out of training range"
        )
    if decay_warnings:
        posture = "DEFENSIVE"
        headline = "⚠️ Hold cash; backtest assumptions may be invalid"
        for w in reversed(decay_warnings):
            actions.insert(0, w)
        rationale.insert(0, "Alpha decay or regime drift detected — backtest edge may not apply today.")

    # --- Per-signal PEAD badge and attribution enrichment ---
    signals = payload.get("signals", [])
    buy_sigs = [s for s in signals if s.get("signal") in ("BUY", "DCA")]
    sell_sigs = [s for s in signals if s.get("signal") in ("SELL", "SELL_REVIEW")]

    try:
        from signal_attribution import attribute_buy, attribute_sell
        for sig in buy_sigs[:5]:
            ticker = sig.get("ticker", "?")
            pead = sig.get("pead_score") or 0.0
            if pead > 0.3:
                pead_badge = " 🟢 PEAD+"
            elif pead < -0.3:
                pead_badge = " 🔴 PEAD-"
            else:
                pead_badge = ""
            attr = attribute_buy(sig)
            driver = attr.get("primary_driver", "none").upper()
            actions.append(f"📈 BUY {ticker}{pead_badge} — Driver: {driver}")

        for sig in sell_sigs[:5]:
            ticker = sig.get("ticker", "?")
            attr = attribute_sell(sig)
            driver = attr.get("primary_driver", "none").upper()
            actions.append(f"📉 SELL/REVIEW {ticker} — Driver: {driver}")
    except Exception:
        pass

    # --- Build posture modifiers section ---
    posture_modifiers: dict = {}
    if live_hit_rate_5d is not None:
        posture_modifiers["live_hit_rate_5d"] = live_hit_rate_5d
    posture_modifiers["calibration_status"] = "UNCALIBRATED" if live_n_signals < 100 else "CALIBRATED"
    posture_modifiers["live_n_signals"] = live_n_signals
    if alpha_decay_info:
        posture_modifiers["alpha_decay_flag"] = alpha_decay_flag
        posture_modifiers["alpha_decay_slope_per_week"] = alpha_decay_info.get("slope_per_week")
        posture_modifiers["alpha_decay_t_stat"] = alpha_decay_info.get("t_stat")
    if regime_drift_info:
        posture_modifiers["regime_drift_flag"] = regime_drift_flag
        posture_modifiers["regime_drift_indicators"] = regime_drift_info.get("out_of_range", [])
        posture_modifiers["regime_current_values"] = regime_drift_info.get("current_values", {})

    return {
        "headline": headline,
        "posture": posture,
        "actions": actions,
        "rationale": rationale,
        "posture_modifiers": posture_modifiers,
        "context": {
            "crash_score": crash_score,
            "crash_band": band,
            "regime": regime,
            "triage_count": triage_count,
            "dca_high_count": dca_high_count,
            "dca_new_count": dca_new_count,
            "earnings_imminent_held": imminent_earnings_held,
            "discovery_count": discovery_count,
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# UNIFIED DAILY DIRECTIVE — single source of truth for email + SMS + dashboard
# ═══════════════════════════════════════════════════════════════════════════════
#
# exp252 (2026-05-28). the operator's #1 ask: "the email and text should tell me what to
# do right now." `build_daily_directive` turns the system's full state into a
# PRIORITIZED, CONCRETE action list. The notifier renders it to email/SMS, and
# the dashboard renders the same list — so there is no drift between what the operator
# reads in his inbox and what he sees on screen.
#
# Priority order (lower number = render first / most urgent):
#   1  CASH_BUFFER band CHANGE   — "move to X% cash NOW, VIX crossed Y" (V4 lynchpin)
#   2  SELL / triggered stops    — broken thesis / stop fired, exit today
#   3  BUY  high-conviction      — stage order, exact ticker + account + $ size
#   4  CRASH band crossing       — posture context (suspend buys / window opening)
#   5  TAX-alpha reminder        — asset-location / TLH (advisory, never auto-run)
#   6  HOLD                      — "nothing to do" (silence is good advice too)

# Mirrors notifier._cash_buffer_band and strategy_backtest graduated bands.
_CASH_BANDS = (
    (30, 100, ">=30"),
    (22, 75, "22-30"),
    (18, 50, "18-22"),
    (14, 25, "14-18"),
    (0, 0, "<14"),
)

_CRASH_RANK = {"LOW": 0, "MODERATE": 1, "ELEVATED": 2, "HIGH": 3, "CRITICAL": 4}

# Cap how many SELL / BUY items are rendered as discrete lines (the rest roll up).
_MAX_SELL_ITEMS = 6
_MAX_BUY_ITEMS = 5

_NEW_BUY_ETFS = {"VTI", "BND", "VTIP", "GLDM", "BIL", "XLE", "SCHD", "QQQ", "EDV", "TLT", "VOO"}

_ACCT_SHORT_DIR = {
    "Roth Ira": "Roth", "Roth IRA": "Roth", "Rollover Ira": "Roll", "Rollover IRA": "Roll",
    "Inherited Ira": "Inh", "Inherited IRA": "Inh", "Brokerage": "Brk", "?": "?",
}


def _cash_buffer_band(vix: float) -> tuple[str, int]:
    """V4 graduated cash-sleeve band keyed off VIX. Returns (band_label, cash_pct)."""
    for floor, pct, label in _CASH_BANDS:
        if vix >= floor:
            return label, pct
    return "<14", 0


def _pl_get(payload, key, default=None):
    """Accessor tolerant of dict-shaped (dashboard) and dataclass (notifier) payloads."""
    if isinstance(payload, dict):
        return payload.get(key, default)
    return getattr(payload, key, default)


def _sig_get(sig, key, default=None):
    if isinstance(sig, dict):
        return sig.get(key, default)
    return getattr(sig, key, default)


def _short_acct(label: str) -> str:
    if not label:
        return "?"
    return _ACCT_SHORT_DIR.get(label, label.split()[0][:5])


def _size_str(qty, dollars) -> str | None:
    parts = []
    if qty:
        parts.append(f"{qty:g} sh")
    if dollars:
        parts.append(f"${dollars:,.0f}")
    return " / ".join(parts) if parts else None


def _directive_item(priority, category, urgency, verb, ticker, account, size,
                    headline, why, sms) -> dict:
    return {
        "priority": priority,
        "category": category,
        "urgency": urgency,
        "verb": verb,
        "ticker": ticker,
        "account": account,
        "size": size,
        "headline": headline,
        "why": why,
        "sms": sms,
    }


def _norm_signals(signals) -> list[dict]:
    """Normalize a heterogeneous signal list into plain dicts."""
    out = []
    for s in signals or []:
        out.append({
            "ticker": _sig_get(s, "ticker", "?"),
            "signal": _sig_get(s, "signal", "HOLD"),
            "confidence_pct": _sig_get(s, "confidence_pct", 50) or 50,
            "current_price": _sig_get(s, "current_price", 0) or 0,
            "rationale": _sig_get(s, "rationale", "") or "",
            "account": _sig_get(s, "account", ""),
            "account_label": _sig_get(s, "account_label", "") or "",
            "shares": _sig_get(s, "shares", 0) or 0,
            "dollar_amount": _sig_get(s, "dollar_amount", 0) or 0,
            "_raw": s,
        })
    return out


def _build_buckets_internal(signals_norm, holdings, inst_sentiment, crash_score,
                            buy_target_dollars=5000) -> dict:
    """Self-contained triage/dca bucketing for callers that don't pass buckets
    (e.g. the dashboard). Mirrors notifier._split_signals thresholds so the
    directive is identical regardless of caller. Builds an `action` dict per
    entry with concrete qty / $ / account so sizing matches the email."""
    triage, dca_high, dca_med = [], [], []
    for s in signals_norm:
        ticker = s["ticker"]
        sig = s["signal"]
        sent = inst_sentiment.get(ticker, {}) if inst_sentiment else {}
        sent_score = sent.get("score", 0.0)
        is_held = ticker in holdings
        price = s["current_price"] or 1
        acct = s["account_label"] or "?"

        if is_held and (sig == "SELL" or sent_score <= -0.10):
            reasons = []
            if sig == "SELL":
                reasons.append("model / trailing-stop exit")
            if sent_score <= -0.10:
                reasons.append("institutions exiting")
            qty = s["shares"]
            dollars = qty * price if qty else 0
            action = {
                "verb": "SELL",
                "summary": (f"Sell {qty:g} sh (~${dollars:,.0f}) in {acct}"
                            if qty else f"Exit position in {acct}"),
                "qty": qty, "dollars": dollars, "account": acct, "urgency": "TODAY",
            }
            triage.append({"sig": s["_raw"], "reasons": reasons, "sent": sent_score,
                           "action": action})
            continue

        if sig in ("BUY", "DCA") and crash_score < 70 and sent_score >= 0:
            blended = s["confidence_pct"] + sent_score * 8
            qty = max(1, int(buy_target_dollars / price))
            dollars = qty * price
            if is_held:
                verb, b_acct = "ADD", (acct if acct != "?" else "Rollover IRA")
            else:
                is_etf = ticker.upper() in _NEW_BUY_ETFS
                verb = "NEW"
                b_acct = acct if acct != "?" else ("Rollover IRA" if is_etf else "Roth IRA")
            action = {
                "verb": verb,
                "summary": f"Buy {qty} sh @ ~${price:.2f} (~${dollars:,.0f}) in {b_acct}",
                "qty": qty, "dollars": dollars, "account": b_acct,
            }
            entry = {"sig": s["_raw"], "sent": sent_score,
                     "buyers": (sent.get("buying", []) or [])[:2],
                     "is_held": is_held, "action": action}
            if blended >= 65 and sent_score > 0:
                dca_high.append(entry)
            elif blended >= 55:
                dca_med.append(entry)

    urg_rank = {"TODAY": 0, "REVIEW": 1, "NONE": 2}
    triage.sort(key=lambda t: urg_rank.get(t["action"].get("urgency", "REVIEW"), 3))
    dca_high.sort(key=lambda x: -x["sent"])
    dca_med.sort(key=lambda x: -x["sent"])
    return {"triage": triage, "dca_high": dca_high, "dca_med": dca_med}


def _load_output_json(name, default):
    path = OUTPUT_DIR / name
    if not path.exists():
        return default
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def build_daily_directive(payload, universe, *, buckets=None, inst_sentiment=None,
                          last_state=None, trailing_stops=None,
                          asset_location_actions=None) -> dict:
    """Build the unified, prioritized 'what to do right now' directive.

    Returns a dict with:
      - items:    prioritized list of directive items (see _directive_item)
      - headline: one-line summary of the #1 action
      - subject:  email subject leading with the top action
      - posture:  AGGRESSIVE_BUY / NORMAL / WAIT / DEFENSIVE
      - context:  crash / vix / cash-buffer band facts for footers
      - has_actions: True if any priority<=3 (genuinely actionable) item exists
    """
    mh = _pl_get(payload, "market_health", {}) or {}
    date = _pl_get(payload, "date", "")
    crash_score = mh.get("crash_risk_score", 50)
    band = _crash_band(crash_score)
    vix = mh.get("vix", 20) or 20
    regime = mh.get("spy_regime") or mh.get("crash_risk_label") or "UNKNOWN"
    cb_band, cb_pct = _cash_buffer_band(vix)

    inst_sentiment = inst_sentiment or {}
    last_state = last_state or {}

    holdings = set()
    for ac in (universe.get("accounts", {}) or {}).values():
        for t in ac.get("current_holdings", []):
            holdings.add(t)

    if buckets is None:
        buckets = _build_buckets_internal(
            _norm_signals(_pl_get(payload, "signals", [])),
            holdings, inst_sentiment, crash_score,
        )

    items: list[dict] = []

    # ── Priority 1: cash-buffer band CHANGE (V4 operator-in-loop lynchpin) ──────
    prev_cb_band = last_state.get("last_cash_buffer_band")
    prev_cb_pct = last_state.get("last_cash_buffer_pct", 0)
    if prev_cb_band is not None and prev_cb_band != cb_band:
        if cb_pct > prev_cb_pct:
            head = (f"MOVE to {cb_pct}% cash sleeve NOW — VIX {vix:.1f} crossed into "
                    f"the {cb_band} band (was {prev_cb_pct}%)")
            why = ("V4 crash protection. Raise cash via BIL across all accounts. "
                   "Operator-in-loop: if you don't act, the downside protection doesn't happen.")
            sms = f"MOVE to {cb_pct}% cash (VIX {vix:.1f})"
            verb = "MOVE"
        else:
            head = (f"RELEASE cash down to {cb_pct}% sleeve — VIX {vix:.1f} fell to the "
                    f"{cb_band} band (was {prev_cb_pct}%)")
            why = "Redeploy from BIL back into equities to hit the new band target per account."
            sms = f"RELEASE to {cb_pct}% cash (VIX {vix:.1f})"
            verb = "RELEASE"
        items.append(_directive_item(1, "CASH_BUFFER", "NOW", verb, None,
                                     "all accounts", f"{cb_pct}% sleeve", head, why, sms))

    # ── Priority 2: SELL / triggered stops (exit today) ─────────────────────────
    triage_tickers = set()
    holds_context = []
    for t in buckets.get("triage", []):
        a = t.get("action", {}) or {}
        verb = a.get("verb", "?")
        ticker = _sig_get(t["sig"], "ticker", "?")
        triage_tickers.add(ticker)
        if verb in ("—",):
            continue
        if verb == "HOLD":
            holds_context.append(f"{ticker}: {a.get('summary', 'hold')}")
            continue
        acct = a.get("account") or _sig_get(t["sig"], "account_label", "?")
        qty = a.get("qty", 0)
        dollars = a.get("dollars", 0)
        reasons = "; ".join(t.get("reasons", [])) or "exit signal"
        head = f"{verb} {ticker} — {a.get('summary', 'exit position')}"
        if qty:
            sms = f"{'T' if verb == 'TRIM' else 'S'} {qty:g} {ticker} ${dollars:,.0f} {_short_acct(acct)}"
        else:
            sms = f"{'T' if verb == 'TRIM' else 'S'} {ticker} {_short_acct(acct)}"
        urg = "TODAY" if verb == "SELL" else "REVIEW"
        items.append(_directive_item(2, "SELL", urg, verb, ticker, acct,
                                     _size_str(qty, dollars), head, f"Why: {reasons}", sms))

    # Triggered trailing stops not already surfaced via triage
    if trailing_stops is None:
        trailing_stops = _load_output_json("trailing_stops.json", [])
    for ts in trailing_stops or []:
        if ts.get("status") != "TRIGGERED":
            continue
        tk = ts.get("ticker")
        if not tk or tk in triage_tickers:
            continue
        triage_tickers.add(tk)
        price = ts.get("current_price", 0)
        stop = ts.get("suggested_stop", ts.get("stop_price", 0))
        dist = ts.get("distance_to_stop_pct", 0)
        head = (f"EXIT {tk} — trailing stop TRIGGERED @ ${price:.2f} "
                f"(stop ${stop:.2f}, {dist:+.1f}%)")
        items.append(_directive_item(2, "SELL", "TODAY", "EXIT", tk, None, None, head,
                                     "Vol-adjusted stop broke — review whether the thesis still holds.",
                                     f"S {tk} stop hit"))

    # ── Priority 3: high-conviction BUYs (stage exact order) ────────────────────
    for d in buckets.get("dca_high", []):
        a = d.get("action", {}) or {}
        ticker = _sig_get(d["sig"], "ticker", "?")
        verb = a.get("verb", "BUY")
        acct = a.get("account") or _sig_get(d["sig"], "account_label", "?")
        qty = a.get("qty", 0)
        dollars = a.get("dollars", 0)
        buyers = ", ".join(d.get("buyers", []) or []) or "institutions + no exits"
        head = f"STAGE BUY {ticker} — {a.get('summary', 'add position')}"
        why = (f"Backed by {buyers}. Stage as a DRY-RUN order, verify the limit price, "
               "then submit — do not place blind.")
        sms = f"B {qty:g} {ticker} ${dollars:,.0f} {_short_acct(acct)}" if qty else f"B {ticker} {_short_acct(acct)}"
        items.append(_directive_item(3, "BUY", "TODAY", verb, ticker, acct,
                                     _size_str(qty, dollars), head, why, sms))

    # ── Priority 4: crash-band crossing (posture context) ───────────────────────
    prev_crash = last_state.get("last_crash_band")
    if prev_crash and prev_crash != band:
        if _CRASH_RANK.get(band, 0) > _CRASH_RANK.get(prev_crash, 0):
            head = (f"Crash risk escalated {prev_crash} -> {band} ({crash_score:.0f}/100) — "
                    "suspend new BUYs and lean defensive")
            urg = "REVIEW"
        else:
            head = (f"Crash risk eased {prev_crash} -> {band} ({crash_score:.0f}/100) — "
                    "deployment window improving")
            urg = "INFO"
        items.append(_directive_item(4, "CRASH", urg, "REVIEW", None, None, None, head,
                                     f"Regime: {regime}",
                                     f"Crash {prev_crash}->{band} {crash_score:.0f}"))

    # ── Priority 5: tax-alpha reminder (advisory only) ──────────────────────────
    if asset_location_actions is None:
        asset_location_actions = _load_output_json("asset_location_actions.json", {})
    tax_acts = (asset_location_actions.get("actions")
                if isinstance(asset_location_actions, dict) else asset_location_actions)
    if tax_acts:
        top = tax_acts[0] if isinstance(tax_acts, list) else tax_acts
        tk = top.get("ticker", "")
        to_acct = top.get("to_account") or top.get("recommended_account") or ""
        atype = top.get("action_type") or top.get("action") or "review"
        head = f"Tax-alpha: {atype} {tk}{(' -> ' + to_acct) if to_acct else ''}".strip()
        why = top.get("rationale") or top.get("reason") or "Asset-location / tax-loss-harvest opportunity (advisory)."
        extra = len(tax_acts) - 1 if isinstance(tax_acts, list) else 0
        if extra > 0:
            head += f" (+{extra} more)"
        items.append(_directive_item(5, "TAX", "INFO", "REVIEW", tk or None, None, None,
                                     head, why, None))

    items.sort(key=lambda i: i["priority"])
    actionable = [i for i in items if i["priority"] <= 3]

    # ── Priority 6: nothing to do (silence is good advice) ──────────────────────
    if not actionable:
        head = (f"No action needed — hold steady. Crash {band} ({crash_score:.0f}/100), "
                f"{cb_pct}% cash sleeve, regime {regime}.")
        why = "Nothing material changed since the last alert. Holding is the correct move."
        items.append(_directive_item(6, "HOLD", "NONE", "HOLD", None, None, None, head, why, None))

    # Posture
    posture = {"LOW": "AGGRESSIVE_BUY", "MODERATE": "NORMAL", "ELEVATED": "WAIT",
               "HIGH": "DEFENSIVE", "CRITICAL": "DEFENSIVE"}.get(band, "NORMAL")
    if cb_pct >= 75:
        posture = "DEFENSIVE"

    headline = items[0]["headline"]
    subject = _build_directive_subject(items, date)
    if holds_context:
        for h in holds_context[:3]:
            items.append(_directive_item(7, "HOLD_CTX", "NONE", "HOLD", None, None, None,
                                         f"HOLD {h}", "Conviction hold — ignore exit signal.", None))

    return {
        "date": date,
        "headline": headline,
        "subject": subject,
        "posture": posture,
        "items": items,
        "has_actions": bool(actionable),
        "context": {
            "crash_score": crash_score,
            "crash_band": band,
            "regime": regime,
            "vix": vix,
            "cash_buffer_band": cb_band,
            "cash_buffer_pct": cb_pct,
        },
    }


def _build_directive_subject(items, date) -> str:
    """Lead the subject line with the single most material action."""
    cb = next((i for i in items if i["category"] == "CASH_BUFFER"), None)
    n_sell = sum(1 for i in items if i["category"] == "SELL")
    n_buy = sum(1 for i in items if i["category"] == "BUY")
    crash = next((i for i in items if i["category"] == "CRASH"), None)

    parts = []
    if cb:
        parts.append(f"{cb['size']} cash")
    if n_sell:
        parts.append(f"{n_sell} SELL")
    if n_buy:
        parts.append(f"{n_buy} BUY")
    if not parts and crash:
        parts.append("crash band change")

    if parts:
        return f"ACTION: {' + '.join(parts)} - pocket-quant {date}"
    return f"pocket-quant {date} - hold, no action"


_SMS_ASCII_SUB = str.maketrans({
    "·": "-", "•": "-", "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "↑": "^", "↓": "v",
})


def _sms_ascii(text: str) -> str:
    """7-bit ASCII for carrier email-to-SMS gateway compatibility."""
    return text.translate(_SMS_ASCII_SUB).encode("ascii", errors="replace").decode("ascii")


def directive_to_sms(directive: dict) -> str:
    """Ultra-short SMS: the single most important action in ~1-2 lines.

    Example: "pocket-quant: MOVE to 25% cash (VIX 18.3). + B 28 NVDA $5,000 Roth.
    Details in email."
    """
    ctx = directive.get("context", {})
    actionable = [i for i in directive["items"] if i["priority"] <= 3 and i.get("sms")]
    if not actionable:
        out = (f"pocket-quant {directive.get('date','')}: No action - hold. "
               f"Crash {ctx.get('crash_band','?')}, {ctx.get('cash_buffer_pct',0)}% cash sleeve.")
        return _sms_ascii(out)
    head = f"pocket-quant: {actionable[0]['sms']}."
    for e in actionable[1:3]:
        head += f" + {e['sms']}."
    n_extra = len(actionable) - 3
    if n_extra > 0:
        head += f" +{n_extra} more."
    return _sms_ascii(f"{head}\nDetails in email.")


def directive_to_plain(directive: dict) -> str:
    """Plain-text rendering of the directive (email plain part / SMS fallback)."""
    ctx = directive.get("context", {})
    lines = [f"pocket-quant {directive.get('date','')} — TODAY'S DIRECTIVE",
             directive["headline"], ""]
    rank = 1
    for i in directive["items"]:
        if i["category"] in ("HOLD", "HOLD_CTX"):
            continue
        tag = f"[{i['urgency']}]"
        lines.append(f"{rank}. {tag} {i['headline']}")
        if i.get("why"):
            lines.append(f"     {i['why']}")
        rank += 1
    if rank == 1:
        # only HOLD items
        lines.append(directive["items"][0]["headline"])
    lines += ["",
              f"Posture: {directive['posture']} | Crash {ctx.get('crash_band','?')} "
              f"({ctx.get('crash_score',0):.0f}/100) | VIX {ctx.get('vix',0):.1f} | "
              f"Cash sleeve {ctx.get('cash_buffer_pct',0)}% ({ctx.get('cash_buffer_band','?')})",
              "Stage BUYs as DRY-RUN orders; verify in dashboard before submitting."]
    return "\n".join(lines)
