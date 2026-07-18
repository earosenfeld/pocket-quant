"""Today's Actions trade-execution panel.

`build_action_list()` is a pure function (payload + universe -> ordered list
of action dicts) so it's fully unit-testable without Streamlit or disk I/O.
`render_trade_actions()` draws the panel and owns all I/O (trailing stops
cache, notifier state, checklist persistence).

Design notes:
  - SELL rows compute dollar/share amounts from the ACTUAL held position
    (universe.yaml `cost_basis` shares x current price) — NOT the signal's
    own `dollar_amount`/`shares` fields, which are the flat-8%-of-monthly-
    budget DCA sizing figure and are meaningless for an exit (see
    runner.py::_position_size — same sizing math runs for BUY and SELL).
  - BUY rows use the signal's own `dollar_amount`/`shares` directly — that
    IS the correct flat-8% DCA sizing for a new/added position.
  - Conviction holds (universe.yaml `conviction_holds`) never render as a
    plain SELL — action downgrades to "REVIEW" per STRATEGY.md Section 7,
    but the row stays in the SELL group (three groups total: SELL/CASH/BUY).
  - Cash-move row is qualitative only (no dollar amount) — mirrors
    notifier.py's existing cash-buffer-band alert, which is operator-in-loop
    with no live BIL rebalancer.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from evidence_display import evidence_line, evidence_line_short

OUTPUT_DIR = Path(__file__).parent / "output"
CHECKLIST_STATE_PATH = OUTPUT_DIR / "trade_checklist_state.json"

# Mirrors notifier._cash_buffer_band() / strategy_backtest._cash_buffer_weights(mode="graduated").
_CASH_BUFFER_BANDS = (
    (30, "[>=30]", 100),
    (22, "[22-30]", 75),
    (18, "[18-22]", 50),
    (14, "[14-18]", 25),
    (0,  "[<14]", 0),
)


def _cash_buffer_band(vix: float) -> tuple[str, int]:
    for floor, label, pct in _CASH_BUFFER_BANDS:
        if vix >= floor:
            return label, pct
    return "[<14]", 0


def _crash_band_label(score: float) -> str:
    if score >= 85:
        return "CRITICAL — defensive only"
    if score >= 70:
        return "HIGH — extra caution"
    if score >= 50:
        return "ELEVATED — reduced sizing"
    if score >= 30:
        return "MODERATE — normal cadence"
    return "LOW — deploy normally"


def _action_id(date: str, group: str, ticker: str | None, account: str | None) -> str:
    raw = f"{date}|{group}|{ticker or ''}|{account or ''}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _sell_reason(sig: dict, distance_to_stop_pct: float | None = None) -> str:
    """Plain-English sell rationale — no jargon, one reason clause per row."""
    attr = sig.get("attribution") or {}
    parts = []
    if attr.get("trailing_stop_triggered"):
        if isinstance(distance_to_stop_pct, (int, float)):
            parts.append(f"price fell {distance_to_stop_pct:+.1f}% past its trailing stop")
        else:
            parts.append("price fell past its trailing stop")
    if attr.get("inst_exit"):
        parts.append("institutions exited this position (13F)")
    if attr.get("composite_below_40"):
        parts.append(f"overall score {sig.get('composite_score', 0):.0f} fell below 40")
    if not parts:
        parts.append(sig.get("rationale") or "sell signal")
    return "; ".join(parts)


def _buy_reason(sig: dict) -> str:
    """Plain-English buy rationale — 13F score in plain terms, never ML/confidence."""
    attr = sig.get("attribution") or {}
    inst = sig.get("inst_score", 0.0) or 0.0
    if attr.get("inst_score_passed"):
        return f"institutions added heavily (13F score {inst:.3f}, threshold 0.03)"
    return sig.get("rationale") or "buy signal"


def _find_holding_account(ticker: str, universe: dict) -> str | None:
    for acct_key, acct in (universe.get("accounts") or {}).items():
        if ticker in (acct.get("current_holdings") or []):
            return acct_key
    return None


def _account_label(account_key: str | None, universe: dict, fallback: str = "") -> str:
    if not account_key:
        return fallback or "—"
    return (universe.get("accounts") or {}).get(account_key, {}).get("label", account_key)


def _held_position(ticker: str, universe: dict) -> tuple[float | None, str | None]:
    """(shares_held, account_key) from universe.yaml cost_basis, or (None, None)."""
    cb = (universe.get("cost_basis") or {}).get(ticker)
    if not cb:
        return None, None
    return cb.get("shares"), cb.get("account")


_DEPLOY_TIER_LABELS = {
    "DEPLOY_TIER_1": "Tier 1",
    "DEPLOY_TIER_2": "Tier 2",
    "DEPLOY_TIER_3": "Tier 3",
}


def build_action_list(
    payload: dict,
    universe: dict | None = None,
    conviction_holds: set | None = None,
    trailing_stops: list | None = None,
    last_cash_buffer_pct: int | None = None,
    inst_sentiment: dict | None = None,
    drawdown_alerts: list | None = None,
) -> list[dict]:
    """Pure function: build the ordered ticket list for today.

    Groups render in priority order: SELL (incl. conviction-hold REVIEW rows
    and stop-triggered triage not already carrying a SELL signal), DRAWDOWN
    (MAJOR held-position drawdowns not already in SELL), CASH (VIX
    cash-buffer band change vs `last_cash_buffer_pct`), DRY POWDER (HYSA
    tier-ladder deploy trigger), BUY.
    """
    universe = universe or {}
    inst_sentiment = inst_sentiment or {}
    drawdown_alerts = drawdown_alerts or []
    if conviction_holds is None:
        conviction_holds = set((universe.get("conviction_holds") or {}).keys())
    trailing_stops = trailing_stops or []
    date = payload.get("date", "")
    signals = payload.get("signals") or []
    mh = payload.get("market_health") or {}

    actions: list[dict] = []
    trailing_by_ticker = {ts.get("ticker"): ts for ts in trailing_stops}

    # ── SELL group (incl. conviction-hold REVIEW downgrade) ────────────────
    sell_seen_tickers = set()
    for sig in signals:
        if sig.get("signal") != "SELL":
            continue
        ticker = sig.get("ticker", "")
        sell_seen_tickers.add(ticker)
        is_conviction = ticker in conviction_holds

        shares_held, cb_account = _held_position(ticker, universe)
        current_price = sig.get("current_price")
        if shares_held and current_price:
            dollar_amount = round(shares_held * current_price, 2)
            shares = shares_held
        else:
            dollar_amount = sig.get("dollar_amount")
            shares = sig.get("shares")
        account_label = _account_label(
            cb_account, universe, fallback=sig.get("account_label", sig.get("account", ""))
        )

        distance = trailing_by_ticker.get(ticker, {}).get("distance_to_stop_pct")
        reason = _sell_reason(sig, distance)
        if is_conviction:
            reason = f"CONVICTION HOLD — do not sell, re-validate thesis ({reason})"

        actions.append({
            "id": _action_id(date, "SELL", ticker, cb_account or sig.get("account")),
            "group": "SELL",
            "action": "REVIEW" if is_conviction else "SELL",
            "ticker": ticker,
            "dollar_amount": dollar_amount,
            "shares": shares,
            "account": account_label,
            "account_key": cb_account or sig.get("account"),
            "current_price": current_price,
            "reason": reason,
            "conviction_hold": is_conviction,
        })

    # Stop-triggered triage not already covered by a SELL signal above.
    for ts in trailing_stops:
        if ts.get("status") != "TRIGGERED":
            continue
        ticker = ts.get("ticker", "")
        if ticker in sell_seen_tickers:
            continue
        is_conviction = ticker in conviction_holds

        shares_held, cb_account = _held_position(ticker, universe)
        current_price = ts.get("current_price")
        if shares_held and current_price:
            dollar_amount = round(shares_held * current_price, 2)
            shares = shares_held
        else:
            dollar_amount = None
            shares = None
        account_key = cb_account or _find_holding_account(ticker, universe)
        account_label = _account_label(account_key, universe, fallback="held position")

        dist = ts.get("distance_to_stop_pct")
        dist_txt = f"{dist:+.1f}%" if isinstance(dist, (int, float)) else ""
        reason = f"stop {dist_txt} TRIGGERED".strip()
        if is_conviction:
            reason = f"CONVICTION HOLD — do not sell, re-validate thesis (stop {dist_txt} TRIGGERED)"

        actions.append({
            "id": _action_id(date, "SELL", ticker, account_key),
            "group": "SELL",
            "action": "REVIEW" if is_conviction else "SELL",
            "ticker": ticker,
            "dollar_amount": dollar_amount,
            "shares": shares,
            "account": account_label,
            "account_key": account_key,
            "current_price": current_price,
            "reason": reason,
            "conviction_hold": is_conviction,
        })

    # ── DRAWDOWN group (MAJOR held-position drawdowns not already in SELL) ─────
    for dd in drawdown_alerts:
        if dd.get("severity") != "MAJOR":
            continue
        ticker = dd.get("ticker", "")
        if ticker in sell_seen_tickers:
            continue
        is_conviction = ticker in conviction_holds
        account_key = _find_holding_account(ticker, universe)
        account_label = _account_label(account_key, universe, fallback="held position")
        reason = f"MAJOR drawdown — {dd.get('summary') or 'held position dropping fast'}"
        if is_conviction:
            reason = f"CONVICTION HOLD — do not sell, re-validate thesis ({reason})"
        actions.append({
            "id": _action_id(date, "DRAWDOWN", ticker, account_key),
            "group": "DRAWDOWN",
            "action": "REVIEW",
            "ticker": ticker,
            "dollar_amount": None,
            "shares": None,
            "account": account_label,
            "account_key": account_key,
            "current_price": dd.get("current_price"),
            "reason": reason,
            "conviction_hold": is_conviction,
        })

    # ── CASH MOVE group ─────────────────────────────────────────────────────
    vix = mh.get("vix")
    if vix is not None and last_cash_buffer_pct is not None:
        curr_band, curr_pct = _cash_buffer_band(float(vix))
        if curr_pct != last_cash_buffer_pct:
            verb = "entered" if curr_pct > last_cash_buffer_pct else "dropped to"
            reason = (
                f"VIX {vix:.1f} {verb} {curr_band} band -> {curr_pct}% cash sleeve "
                f"(was {last_cash_buffer_pct}%)"
            )
            actions.append({
                "id": _action_id(date, "CASH", None, None),
                "group": "CASH",
                "action": "MOVE CASH",
                "ticker": None,
                "dollar_amount": None,
                "shares": None,
                "account": "All accounts (cash sleeve)",
                "account_key": None,
                "current_price": None,
                "reason": reason,
                "conviction_hold": False,
            })

    # ── DRY POWDER group (HYSA tier-ladder deploy trigger) ─────────────────────
    hysa = payload.get("hysa_status") or {}
    recommend = hysa.get("recommend")
    if recommend in _DEPLOY_TIER_LABELS:
        amount = hysa.get("amount_eligible")
        dd_pct = hysa.get("spy_drawdown_pct")
        dd_txt = f"SPY {dd_pct * 100:+.1f}% from peak" if isinstance(dd_pct, (int, float)) else ""
        reason = f"{_DEPLOY_TIER_LABELS[recommend]} dry-powder trigger" + (f" — {dd_txt}" if dd_txt else "")
        if hysa.get("reason"):
            reason += f" ({hysa['reason']})"
        actions.append({
            "id": _action_id(date, "DRYPOWDER", None, None),
            "group": "DRYPOWDER",
            "action": "DEPLOY CASH",
            "ticker": None,
            "dollar_amount": amount,
            "shares": None,
            "account": "HYSA dry-powder ladder",
            "account_key": None,
            "current_price": None,
            "reason": reason,
            "conviction_hold": False,
        })

    # ── BUY group ────────────────────────────────────────────────────────────
    for sig in signals:
        if sig.get("signal") != "BUY":
            continue
        ticker = sig.get("ticker", "")
        account_label = sig.get("account_label", sig.get("account", ""))
        buyers = (inst_sentiment.get(ticker) or {}).get("buying", [])
        age = sig.get("evidence_age_days")
        reason = evidence_line_short(buyers, age) if buyers else _buy_reason(sig)
        evidence_full = evidence_line(
            buyers, age, sig.get("evidence_as_of"),
            sig.get("price_drift_since_visibility_pct"),
        ) if buyers else _buy_reason(sig)
        actions.append({
            "id": _action_id(date, "BUY", ticker, sig.get("account")),
            "group": "BUY",
            "action": "BUY",
            "ticker": ticker,
            "dollar_amount": sig.get("dollar_amount"),
            "shares": sig.get("shares"),
            "account": account_label,
            "account_key": sig.get("account"),
            "current_price": sig.get("current_price"),
            "reason": reason,
            "evidence_line": evidence_full,
            "conviction_hold": False,
        })

    return actions


# ── Checklist persistence (output/trade_checklist_state.json, keyed by date) ──

def _load_checklist_file() -> dict:
    if not CHECKLIST_STATE_PATH.exists():
        return {}
    try:
        with open(CHECKLIST_STATE_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def load_checklist_state(date: str) -> dict:
    """{action_id: bool} for the given date."""
    return _load_checklist_file().get(date, {})


def save_checklist_state(date: str, action_id: str, done: bool) -> None:
    data = _load_checklist_file()
    day = data.setdefault(date, {})
    day[action_id] = done
    CHECKLIST_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKLIST_STATE_PATH, "w") as f:
        json.dump(data, f, indent=2)


# ── One-click execution: placed-marker persistence + pure order logic ─────────
#
# Everything in this section is Streamlit-free and disk-only so it is fully
# unit-testable (tests mock schwab_client entirely — ZERO network). The Schwab
# safety rails live in schwab_client.place_equity_order and are NEVER weakened
# here: this layer only decides *whether* a human is allowed to fire an order
# and builds the exact kwargs; the caps / tolerance / LIMIT-only / dry-run rails
# all run inside place_equity_order regardless of what we pass.

PLACED_STATE_PATH = OUTPUT_DIR / "trade_actions_placed.json"


def _placed_key(signal_date: str, ticker: str | None, account_key: str | None,
                side: str) -> str:
    """Stable key for a placed order: (signal_date, ticker, account, side)."""
    return f"{signal_date}|{(ticker or '').upper()}|{account_key or ''}|{(side or '').upper()}"


def _load_placed_file() -> dict:
    if not PLACED_STATE_PATH.exists():
        return {}
    try:
        with open(PLACED_STATE_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def load_placed_marker(signal_date: str, ticker: str | None, account_key: str | None,
                       side: str) -> dict | None:
    """Return the persisted marker for this (date,ticker,account,side) or None.

    Used both to render a PLACED row (button replaced by 'Placed — order #id')
    and to make live submission idempotent across Streamlit's constant reruns.
    """
    return _load_placed_file().get(_placed_key(signal_date, ticker, account_key, side))


def save_placed_marker(signal_date: str, ticker: str | None, account_key: str | None,
                       side: str, order_id: str, status: str, **extra) -> None:
    data = _load_placed_file()
    rec = {
        "order_id": order_id,
        "status": status,
        "ticker": (ticker or "").upper(),
        "account_key": account_key,
        "side": (side or "").upper(),
    }
    rec.update(extra)
    data[_placed_key(signal_date, ticker, account_key, side)] = rec
    PLACED_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PLACED_STATE_PATH, "w") as f:
        json.dump(data, f, indent=2)


def save_manual_done(signal_date: str, ticker: str | None, account_key: str | None,
                     side: str, done: bool) -> None:
    """Persist the SoFi 'done' checkbox in the same state file (marker with a
    manual_done flag rather than a real Schwab order id)."""
    data = _load_placed_file()
    key = _placed_key(signal_date, ticker, account_key, side)
    rec = data.get(key, {})
    rec.update({
        "ticker": (ticker or "").upper(),
        "account_key": account_key,
        "side": (side or "").upper(),
        "manual_done": bool(done),
    })
    data[key] = rec
    PLACED_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PLACED_STATE_PATH, "w") as f:
        json.dump(data, f, indent=2)


def classify_row(a: dict, universe: dict) -> str:
    """Route an action row to an execution surface.

    Returns one of:
      - "schwab"   : Schwab-routable (account maps to schwab_account_map) → Execute button
      - "sofi"     : SoFi account (no trading API) → Manual copy card
      - "review"   : conviction-hold REVIEW row → advisory only, no button
      - "advisory" : cash-move / other → advisory only, no button
      - "manual"   : actionable but no mapped brokerage → Manual copy card
    """
    action = a.get("action")
    if action == "REVIEW":
        return "review"
    if action in ("MOVE CASH", "DEPLOY CASH"):
        return "advisory"
    account_key = a.get("account_key")
    if account_key and account_key in (universe.get("schwab_account_map") or {}):
        return "schwab"
    acct = (universe.get("accounts") or {}).get(account_key or "", {})
    broker = (acct.get("broker") or "").lower()
    if broker == "sofi" or account_key == "sofi_invest":
        return "sofi"
    return "manual"


def _schwab_account_hash(account_key: str | None, universe: dict) -> str | None:
    return (universe.get("schwab_account_map") or {}).get(account_key or "") or None


def row_fallback_price(a: dict) -> float | None:
    """Fall-back limit price when no live quote is available: the row's own
    current_price, else dollar_amount/shares (which equals current price)."""
    cp = a.get("current_price")
    if isinstance(cp, (int, float)) and cp > 0:
        return round(float(cp), 2)
    d, s = a.get("dollar_amount"), a.get("shares")
    if isinstance(d, (int, float)) and isinstance(s, (int, float)) and s:
        return round(d / s, 2)
    return None


def default_limit_price(a: dict, schwab_client=None) -> float | None:
    """Live quote mid via schwab_client._get_quote, falling back to the row price.
    Never raises — a dead quote endpoint just yields the fallback."""
    if schwab_client is not None:
        try:
            q = schwab_client._get_quote(a.get("ticker", ""))
            if q and q.get("bid") and q.get("ask"):
                mid = (float(q["bid"]) + float(q["ask"])) / 2
                if mid > 0:
                    return round(mid, 2)
        except Exception:
            pass
    return row_fallback_price(a)


def build_order_kwargs(a: dict, limit_price: float, account_hash: str) -> dict:
    """Construct the EXACT kwargs passed to place_equity_order (minus dry_run).

    Pulls qty from the row shares and the side from the row action. LIMIT-only,
    DAY, NORMAL session — matching the rails. Kept separate from submission so a
    test can assert the payload without any network."""
    side = "SELL" if a.get("action") == "SELL" else "BUY"
    return {
        "account_hash": account_hash,
        "symbol": a.get("ticker"),
        "quantity": int(a.get("shares") or 0),
        "action": side,
        "order_type": "LIMIT",
        "limit_price": round(float(limit_price), 2),
        "duration": "DAY",
        "session": "NORMAL",
    }


def can_submit(preview_ok: bool, typed_ticker: str, expected_ticker: str,
               in_flight: bool = False, already_placed: bool = False) -> tuple[bool, str]:
    """Confirm-gate state machine. A live submission is allowed ONLY when the
    dry-run preview succeeded AND the user typed the ticker AND no request is
    in flight AND the row isn't already placed. Any failure returns why."""
    if already_placed:
        return False, "Already placed"
    if in_flight:
        return False, "Order in flight"
    if not preview_ok:
        return False, "Dry-run preview must pass before you can send"
    if (typed_ticker or "").strip().upper() != (expected_ticker or "").strip().upper():
        return False, f"Type {expected_ticker} to confirm"
    return True, "OK"


def auth_ok(status: dict | None) -> bool:
    """True when Schwab tokens are live (get_auth_status().authenticated)."""
    return bool((status or {}).get("authenticated"))


def execute_order(schwab_client, a: dict, limit_price: float, account_hash: str,
                  signal_date: str, account_key: str | None, side: str,
                  preview_ok: bool, typed_ticker: str) -> dict:
    """Single live-submission path (used by the dialog and by tests).

    Re-checks the confirm gate AND the persisted placed-marker, so a double
    click that slips past the UI guard still submits at most once. On success
    persists the placed marker and returns {"submitted": True, "result": ...};
    otherwise {"submitted": False, "reason": ...} and place_equity_order is NOT
    called. Never weakens the rails — place_equity_order(dry_run=False) still
    runs every cap/tolerance check internally."""
    already = load_placed_marker(signal_date, a.get("ticker"), account_key, side)
    ok, reason = can_submit(preview_ok, typed_ticker, a.get("ticker", ""),
                            in_flight=False, already_placed=bool(already))
    if not ok:
        return {"submitted": False, "reason": reason}
    kwargs = build_order_kwargs(a, limit_price, account_hash)
    res = schwab_client.place_equity_order(**kwargs, dry_run=False)
    order_id = res.get("order_id", "") if isinstance(res, dict) else ""
    status = res.get("status", "") if isinstance(res, dict) else ""
    save_placed_marker(signal_date, a.get("ticker"), account_key, side, order_id, status,
                       qty=kwargs["quantity"], limit=kwargs["limit_price"])
    return {"submitted": True, "result": res}


# ── Rendering ───────────────────────────────────────────────────────────────

def _load_trailing_stops() -> list:
    p = OUTPUT_DIR / "trailing_stops.json"
    if not p.exists():
        return []
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return []


def _load_notifier_state() -> dict:
    p = OUTPUT_DIR / "notifier_state.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}


def _load_drawdown_alerts() -> list:
    p = OUTPUT_DIR / "drawdown_cache.json"
    if not p.exists():
        return []
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return []


def _load_inst_sentiment() -> dict:
    p = OUTPUT_DIR / "institutional_cache.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f).get("ticker_sentiment", {})
    except Exception:
        return {}


def _fmt_dollars(v) -> str:
    return f"${v:,.0f}" if isinstance(v, (int, float)) else "—"


def _fmt_shares(v) -> str:
    if not isinstance(v, (int, float)):
        return "—"
    return f"{v:.0f} sh" if float(v).is_integer() else f"{v:.1f} sh"


def _prefill_notice(st, actions: list[dict]) -> None:
    """Handle a notification deep-link (?pq_trade=<token>), verified upstream
    by signal_dashboard.py into st.session_state["_pq_trade_prefill"] / the
    invalid flag. Never auto-executes — only matches the row so the render
    loop can auto-open its confirm card (dry-run + type-to-confirm rails
    inside _confirm_dialog are untouched, the only path to a live order)."""
    prefill = st.session_state.pop("_pq_trade_prefill", None)
    invalid = st.session_state.pop("_pq_trade_invalid", False)
    if prefill:
        match = next(
            (a for a in actions
             if a.get("ticker") == prefill.get("ticker")
             and a.get("account_key") == prefill.get("account_key")
             and (a.get("action") == prefill.get("side")
                  or (prefill.get("side") == "SELL" and a.get("action") == "REVIEW"))),
            None,
        )
        if match:
            st.session_state["_pq_trade_match_id"] = match["id"]
            st.success("Order pre-filled from notification — review and confirm below.")
        else:
            st.warning("Trade link expired or invalid — find the order in Today's Actions below.")
    elif invalid:
        st.warning("Trade link expired or invalid — find the order in Today's Actions below.")


def _render_toolbar(st) -> dict:
    """Compact toolbar row at the top of the panel: Refresh Signals / Send
    Alert Now. Caller (signal_dashboard.py) owns the actual pipeline/notifier
    invocation — this just returns which button was clicked this run, so the
    same toolbar can be reused from both the Overview and Full Dashboard nav
    routes without a circular import back into signal_dashboard.py."""
    st.markdown("<div class='pq-action-bar'>", unsafe_allow_html=True)
    col_ref, col_send = st.columns(2, gap="medium")
    with col_ref:
        refresh = st.button("Refresh Signals", width="stretch", key="ta_btn_refresh")
    with col_send:
        send_alert = st.button("Send Alert Now", width="stretch", key="ta_btn_alert")
    st.markdown("</div>", unsafe_allow_html=True)
    return {"refresh": refresh, "send_alert": send_alert}


def render_trade_actions(payload: dict, universe: dict) -> dict:
    """Render the Today's Actions order-ticket panel. Call once, at the top
    of the page, before any analytics sections. Returns the toolbar click
    state ({"refresh": bool, "send_alert": bool}) so the caller can trigger
    the actual signal refresh / alert send."""
    import streamlit as st
    from dashboard_theme import section_header, empty_state, status_pill

    conviction_holds = set((universe.get("conviction_holds") or {}).keys())
    trailing_stops = _load_trailing_stops()
    notifier_state = _load_notifier_state()
    inst_sentiment = _load_inst_sentiment()
    drawdown_alerts = _load_drawdown_alerts()
    mh = payload.get("market_health") or {}

    actions = build_action_list(
        payload,
        universe,
        conviction_holds=conviction_holds,
        trailing_stops=trailing_stops,
        last_cash_buffer_pct=notifier_state.get("last_cash_buffer_pct"),
        inst_sentiment=inst_sentiment,
        drawdown_alerts=drawdown_alerts,
    )

    date = payload.get("date", "")
    checklist = load_checklist_state(date)
    n_done = sum(1 for a in actions if checklist.get(a["id"]))

    data_valid = payload.get("data_valid", True)
    inst_stale = payload.get("inst_stale_data", False)
    crash_score = mh.get("crash_risk_score") or mh.get("score") or 0
    vix = mh.get("vix")

    st.markdown(
        section_header("Today's Actions", "execute in order — sells, cash move, buys", "list-checks"),
        unsafe_allow_html=True,
    )

    toolbar = _render_toolbar(st)

    _prefill_notice(st, actions)

    if inst_stale or not data_valid:
        msgs = []
        if inst_stale:
            msgs.append("13F institutional data is STALE")
        if not data_valid:
            msgs.append("Market-health indicators failed to fetch — crash-risk reading unreliable")
        st.error("DO NOT TRADE ON STALE DATA — " + " | ".join(msgs))

    data_ok = data_valid and not inst_stale
    st.markdown(
        "<div style='display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:4px'>"
        f"<span style='font-weight:700;font-size:15px'>{len(actions)} action"
        f"{'s' if len(actions) != 1 else ''} today &middot; {n_done} done</span>"
        + status_pill("DATA OK" if data_ok else "DATA STALE", "success" if data_ok else "danger", with_icon=False)
        + "</div>",
        unsafe_allow_html=True,
    )
    _crash_txt = f"crash {crash_score:.0f} — {_crash_band_label(crash_score)}"
    _cash_txt = "cash-buffer band unknown"
    if isinstance(vix, (int, float)):
        _band_label, _band_pct = _cash_buffer_band(float(vix))
        _cash_txt = f"VIX {vix:.1f} — band {_band_label} — hold {_band_pct}% cash sleeve"
    st.markdown(
        "<div style='display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px'>"
        + status_pill(_crash_txt, "warning" if crash_score >= 65 else "neutral", with_icon=False)
        + status_pill(_cash_txt, "info", with_icon=False)
        + "</div>",
        unsafe_allow_html=True,
    )

    if not actions:
        st.markdown(
            empty_state(
                "No action needed today",
                f"Nothing meets the BUY/SELL/cash-move/dry-powder gates right now "
                f"(crash {crash_score:.0f} — {_crash_band_label(crash_score)}).",
                "check-circle",
            ),
            unsafe_allow_html=True,
        )
        return toolbar

    _ACTION_COLOR = {
        "SELL": "#ef4444", "REVIEW": "#f59e0b", "MOVE CASH": "#6366f1",
        "DEPLOY CASH": "#6366f1", "BUY": "#10b981",
    }
    # Consume the deep-link match once — the dialog auto-opens this render only;
    # subsequent reruns (e.g. the user closing it) don't re-trigger it.
    _prefill_match_id = st.session_state.pop("_pq_trade_match_id", None)

    for i, a in enumerate(actions, start=1):
        cb_key = f"trade_action_done_{a['id']}"
        done = checklist.get(a["id"], False)
        col_chk, col_body = st.columns([0.06, 0.94])
        with col_chk:
            new_done = st.checkbox("", value=done, key=cb_key, label_visibility="collapsed")
        if new_done != done:
            save_checklist_state(date, a["id"], new_done)
            st.rerun()

        color = _ACTION_COLOR.get(a["action"], "#94a3b8")
        opacity = "0.45" if done else "1"
        strike = "line-through" if done else "none"
        ticker_txt = f" {a['ticker']}" if a.get("ticker") else ""
        amt_txt = _fmt_dollars(a["dollar_amount"])
        shares_txt = _fmt_shares(a["shares"]) if a.get("shares") else ""
        # Order-ticket phrasing: "BUY 5 NVDA — about $1,020 — Roth IRA".
        ticket_txt = f"{a['action']}{ticker_txt}"
        if shares_txt:
            ticket_txt = f"{a['action']} {shares_txt.replace(' sh', '')}{ticker_txt}"
        highlight = " ;box-shadow:0 0 0 1px #22d3ee66;border-radius:6px;padding-left:6px" if a["id"] == _prefill_match_id else ""
        with col_body:
            st.markdown(
                f"<div style='opacity:{opacity};padding:6px 0;border-bottom:1px solid #1f2937{highlight}'>"
                f"<span style='color:{color};font-weight:800;text-decoration:{strike}'>{i}. {ticket_txt}</span>"
                f"<span style='text-decoration:{strike}'> &mdash; about {amt_txt} &mdash; {a['account']}</span>"
                f"<div style='font-size:12.5px;color:#94a3b8;text-decoration:{strike}'>{a['reason']}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            _render_row_execution(st, a, universe, date, auto_open=(a["id"] == _prefill_match_id))

    lines = []
    for i, a in enumerate(actions, start=1):
        ticker_txt = f" {a['ticker']}" if a.get("ticker") else ""
        amt_txt = _fmt_dollars(a["dollar_amount"])
        shares_txt = _fmt_shares(a["shares"])
        lines.append(f"{i}. {a['action']}{ticker_txt} — {amt_txt} ({shares_txt}) — {a['account']} — {a['reason']}")
    with st.expander("Copy as plain text", expanded=False):
        st.code("\n".join(lines), language=None)

    return toolbar


# ── One-click execution rendering (Streamlit) ─────────────────────────────────
# These draw the per-row Execute / Reconnect / Manual surfaces. They are thin UI
# over the pure helpers above; all the tested logic (gating, payload, markers)
# lives in the pure section. No live API call ever runs in tests because tests
# never call these render functions (they mock the pure layer's schwab_client).

def _is_market_hours_et() -> bool:
    """Rough ET regular-session check (Mon-Fri 9:30a-4:00p ET)."""
    from datetime import datetime
    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        now = datetime.now()
    if now.weekday() >= 5:
        return False
    mins = now.hour * 60 + now.minute
    return 570 <= mins <= 960  # 09:30 → 16:00


def _placed_banner(placed: dict) -> str:
    oid = placed.get("order_id", "")
    stt = placed.get("status", "")
    return (
        f"<div style='padding:4px 0 8px 0;font-size:12.5px;color:#10b981;font-weight:600'>"
        f"Placed — order #{oid} {stt}</div>"
    )


def _render_row_execution(st, a: dict, universe: dict, date: str, auto_open: bool = False) -> None:
    row_type = classify_row(a, universe)
    if row_type in ("review", "advisory"):
        return
    ticker = a.get("ticker")
    side = "SELL" if a.get("action") == "SELL" else "BUY"
    account_key = a.get("account_key")

    if row_type in ("sofi", "manual"):
        _render_manual_card(st, a, date, ticker, account_key, side, expanded=auto_open)
        return

    # Schwab-routable
    placed = load_placed_marker(date, ticker, account_key, side)
    if placed and placed.get("order_id"):
        st.markdown(_placed_banner(placed), unsafe_allow_html=True)
        return
    _render_schwab_exec(st, a, universe, date, ticker, account_key, side, auto_open=auto_open)


def _render_schwab_exec(st, a, universe, date, ticker, account_key, side, auto_open: bool = False) -> None:
    import schwab_client as sc
    try:
        status = sc.get_auth_status()
    except Exception:
        status = None
    if not auth_ok(status):
        _render_reconnect(st, sc, a)
        return
    account_hash = _schwab_account_hash(account_key, universe)
    if not account_hash:
        st.caption("No Schwab account hash mapped for this account — place manually.")
        return
    # auto_open: deep-link from a notification pre-fills this row's confirm
    # card without requiring the click — the dialog's own dry-run preview +
    # type-to-confirm rails still gate every live submission unchanged.
    if st.button("Execute", key=f"exec_{a['id']}") or auto_open:
        _confirm_dialog(st, sc, a, universe, date, account_key, side, account_hash)


def _render_reconnect(st, sc, a) -> None:
    with st.expander("Reconnect Schwab", expanded=False):
        st.caption("Schwab login expired — reconnect once (~30 seconds).")
        try:
            st.link_button("Open Schwab login", sc.get_auth_url())
        except Exception as e:
            st.error(f"Cannot build the Schwab login URL: {e}")
        st.caption(
            "After you approve, your browser lands on a 127.0.0.1 error page — "
            "that is expected. Copy the FULL address-bar URL and paste it below."
        )
        pasted = st.text_input("Paste the full redirected URL", key=f"reauth_{a['id']}")
        if st.button("Submit reconnect", key=f"reauth_btn_{a['id']}"):
            if not (pasted or "").strip():
                st.warning("Paste the redirected URL first.")
            else:
                try:
                    sc.exchange_code_from_redirected_url(pasted.strip())
                    st.success("Schwab reconnected.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Reconnect failed: {e}")


def _render_manual_card(st, a, date, ticker, account_key, side, expanded: bool = False) -> None:
    qty = a.get("shares")
    px = row_fallback_price(a)
    if isinstance(qty, (int, float)):
        qty_txt = f"{int(qty)}" if float(qty).is_integer() else f"{qty:.2f}"
    else:
        qty_txt = "?"
    limit_txt = f" — limit {px:.2f}" if isinstance(px, (int, float)) else ""
    account_label = a.get("account")
    order_txt = f"{side} {qty_txt} {ticker}{limit_txt} — {account_label}"
    with st.expander(f"Manual order — {ticker} ({account_label})", expanded=expanded):
        st.caption("SoFi has no trading API — place this manually, then check done.")
        st.code(order_txt, language=None)
        marker = load_placed_marker(date, ticker, account_key, side) or {}
        was_done = bool(marker.get("manual_done"))
        done = st.checkbox("Done — placed manually", value=was_done, key=f"manual_{a['id']}")
        if done != was_done:
            save_manual_done(date, ticker, account_key, side, done)
            st.rerun()


def _confirm_dialog(st, sc, a, universe, date, account_key, side, account_hash) -> None:
    ticker = a.get("ticker")
    qty = int(a.get("shares") or 0)
    account_label = a.get("account")

    @st.dialog(f"Confirm {side} {ticker}")
    def _dlg():
        if qty <= 0:
            st.error("This row has no share quantity — cannot build an order.")
            return

        default_px = default_limit_price(a, sc) or 0.0
        limit = st.number_input(
            "Limit price", min_value=0.0, value=float(default_px),
            step=0.01, format="%.2f", key=f"lim_{a['id']}",
        )
        st.markdown(f"**{side} {qty} {ticker}** — LIMIT {limit:.2f} — DAY — {account_label}")

        if side == "BUY" and a.get("evidence_line"):
            st.info(a["evidence_line"])

        if not _is_market_hours_et():
            st.warning(
                "Outside 9:30a-4p ET — Schwab often auto-cancels after-hours equity "
                "orders. You can still send, but expect a possible rejection "
                "(workaround: place on Schwab.com)."
            )

        # Mandatory dry-run preview BEFORE any live submission (rail #1).
        preview_ok = False
        kwargs = build_order_kwargs(a, limit, account_hash)
        try:
            preview = sc.place_equity_order(**kwargs, dry_run=True)
            preview_ok = isinstance(preview, dict) and preview.get("status") == "DRY_RUN"
            if preview_ok:
                last4 = account_hash[-4:] if account_hash else "????"
                st.success("Dry-run preview OK — caps, LIMIT-only, tolerance all pass.")
                st.caption(
                    f"Exact submission: acct …{last4} · {side} {qty} {ticker} "
                    f"· LIMIT {limit:.2f} · DAY · NORMAL"
                )
            else:
                st.error(f"Preview did not pass — will not submit. ({preview})")
        except Exception as e:
            st.error(f"Preview rejected (rails blocked it): {e}")

        typed = st.text_input(f"Type {ticker} to confirm", key=f"confirm_{a['id']}")
        in_flight = bool(st.session_state.get(f"inflight_{a['id']}", False))
        ok, reason = can_submit(preview_ok, typed, ticker, in_flight=in_flight)

        c1, c2 = st.columns(2)
        if c1.button("Send order", disabled=not ok, key=f"send_{a['id']}"):
            st.session_state[f"inflight_{a['id']}"] = True
            try:
                out = execute_order(
                    sc, a, limit, account_hash, date, account_key, side,
                    preview_ok=True, typed_ticker=typed,
                )
                if out.get("submitted"):
                    res = out.get("result") or {}
                    oid = res.get("order_id", "") if isinstance(res, dict) else ""
                    stt = res.get("status", "") if isinstance(res, dict) else ""
                    try:
                        od = sc.get_order_status(account_hash, oid)
                        stt = (od.get("status") if isinstance(od, dict) else None) or stt
                        save_placed_marker(date, ticker, account_key, side, oid, stt,
                                           qty=qty, limit=round(float(limit), 2))
                    except Exception:
                        pass
                    st.success(f"Placed — order #{oid} {stt}")
                else:
                    st.error(out.get("reason", "Could not submit"))
            except Exception as e:
                st.error(f"Order failed: {e}")
            finally:
                st.session_state[f"inflight_{a['id']}"] = False
            st.rerun()
        if c2.button("Cancel", key=f"cancel_{a['id']}"):
            st.rerun()
        if not ok and not in_flight:
            st.caption(reason)

    _dlg()
