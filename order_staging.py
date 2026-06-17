"""
Order staging queue — persist orders to submit at market open.

Staged orders go through the same safety rails as live orders when submitted.
Daily cap enforcement counts PENDING staged orders + today's already-submitted orders.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Literal

from ticker_utils import is_tradeable_symbol

STAGED_ORDERS_PATH = Path(__file__).parent / "output" / "staged_orders.json"
ORDER_LOG_PATH = Path(__file__).parent / "output" / "order_history.json"

# Mirror schwab_client constants — don't import to avoid auth side-effects at module load
MAX_ORDER_DOLLARS = 5_000
MAX_ORDER_SHARES = 100
MAX_DAILY_DOLLARS = 20_000
MAX_DAILY_ORDERS = 20
EXPIRE_AFTER_TRADING_DAYS = 5

OrderStatus = Literal["PENDING", "SUBMITTED", "CANCELED", "EXPIRED"]


# ── helpers ──────────────────────────────────────────────────────────────────

def _load_staged() -> list[dict]:
    if not STAGED_ORDERS_PATH.exists():
        return []
    try:
        with open(STAGED_ORDERS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_staged(orders: list[dict]) -> None:
    STAGED_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STAGED_ORDERS_PATH, "w", encoding="utf-8") as f:
        json.dump(orders, f, indent=2)


def _count_trading_days(from_date: date, to_date: date) -> int:
    """Count weekdays (Mon-Fri) between two dates, inclusive of from, exclusive of to."""
    if to_date <= from_date:
        return 0
    count = 0
    current = from_date
    while current < to_date:
        if current.weekday() < 5:
            count += 1
        current += timedelta(days=1)
    return count


def _today_submitted_dollars_and_count() -> tuple[float, int]:
    """Sum estimated_value and count of truly-submitted orders today (not dry-run)."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    history: list[dict] = []
    if ORDER_LOG_PATH.exists():
        try:
            with open(ORDER_LOG_PATH, encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            pass
    submitted = [
        h for h in history
        if h.get("timestamp", "").startswith(today_str)
        and h.get("status") == "SUBMITTED"
        and not h.get("dry_run", False)
    ]
    dollars = sum(h.get("estimated_value", 0) for h in submitted)
    return dollars, len(submitted)


def _today_pending_staged_dollars_and_count() -> tuple[float, int]:
    """Sum estimated_value and count of PENDING staged orders (all days)."""
    orders = _load_staged()
    pending = [o for o in orders if o.get("status") == "PENDING"]
    dollars = sum(o.get("qty", 0) * o.get("limit_price", 0) for o in pending)
    return dollars, len(pending)


# ── public API ────────────────────────────────────────────────────────────────

def stage_order(
    ticker: str,
    account_name: str,
    action: str,
    qty: int,
    limit_price: float,
    duration: str = "DAY",
    session: str = "NORMAL",
    source: Literal["USER", "RECOMMENDATION"] = "USER",
    notes: str = "",
) -> dict:
    """
    Append a new PENDING order to staged_orders.json.

    Raises ValueError if:
      - ticker is not a tradeable symbol
      - adding this order would push today's total over MAX_DAILY_DOLLARS / MAX_DAILY_ORDERS
        (counts existing submitted + all current pending staged orders)
    """
    if not is_tradeable_symbol(ticker):
        raise ValueError(
            f"'{ticker}' is not a tradeable symbol (CUSIP/CVR/invalid). Stage aborted."
        )

    action = action.upper()
    if action not in ("BUY", "SELL"):
        raise ValueError(f"action must be BUY or SELL, got '{action}'")
    if qty <= 0:
        raise ValueError(f"qty must be positive, got {qty}")
    if limit_price <= 0:
        raise ValueError(f"limit_price must be positive, got {limit_price}")

    estimated_value = qty * limit_price

    # Daily cap check: submitted today + all pending staged (conservative)
    sub_dollars, sub_count = _today_submitted_dollars_and_count()
    pend_dollars, pend_count = _today_pending_staged_dollars_and_count()

    total_dollars = sub_dollars + pend_dollars + estimated_value
    total_count = sub_count + pend_count + 1

    if total_dollars > MAX_DAILY_DOLLARS:
        raise ValueError(
            f"Daily dollar cap would be exceeded: "
            f"${sub_dollars:.0f} submitted + ${pend_dollars:.0f} pending + "
            f"${estimated_value:.0f} new = ${total_dollars:.0f} > ${MAX_DAILY_DOLLARS}."
        )
    if total_count > MAX_DAILY_ORDERS:
        raise ValueError(
            f"Daily order count cap would be exceeded: "
            f"{sub_count} submitted + {pend_count} pending + 1 new = {total_count} > {MAX_DAILY_ORDERS}."
        )

    order: dict = {
        "id": str(uuid.uuid4()),
        "ticker": ticker.upper(),
        "account_name": account_name,
        "action": action,
        "qty": qty,
        "limit_price": round(limit_price, 2),
        "duration": duration.upper(),
        "session": session.upper(),
        "staged_at": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "notes": notes,
        "status": "PENDING",
    }

    orders = _load_staged()
    orders.append(order)
    _save_staged(orders)
    return order


def list_staged_orders(status_filter: str = "PENDING") -> list[dict]:
    """
    Return staged orders filtered by status, sorted by staged_at ascending.
    status_filter: comma-separated statuses or "ALL".
    """
    orders = _load_staged()
    if status_filter.upper() == "ALL":
        return sorted(orders, key=lambda o: o.get("staged_at", ""))
    allowed = {s.strip().upper() for s in status_filter.split(",")}
    return sorted(
        [o for o in orders if o.get("status", "").upper() in allowed],
        key=lambda o: o.get("staged_at", ""),
    )


def cancel_staged_order(order_id: str) -> dict:
    """Set a PENDING order to CANCELED. Returns the updated order."""
    orders = _load_staged()
    for order in orders:
        if order.get("id") == order_id:
            if order["status"] != "PENDING":
                raise ValueError(
                    f"Cannot cancel order {order_id} — status is {order['status']}"
                )
            order["status"] = "CANCELED"
            _save_staged(orders)
            return order
    raise KeyError(f"Staged order '{order_id}' not found")


def submit_staged_order(order_id: str, live: bool = False) -> dict:
    """
    Submit a PENDING staged order through place_equity_order safety rails.
    live=False → dry_run=True (DRY RUN default, nothing submitted to Schwab).
    live=True  → dry_run=False (real submission, requires Schwab auth).

    Updates status to SUBMITTED on success, or leaves PENDING on failure (raises).
    Caller is responsible for the type-to-confirm gate before passing live=True.
    """
    from schwab_client import place_equity_order, OrderError  # lazy import

    orders = _load_staged()
    target = None
    idx = -1
    for i, o in enumerate(orders):
        if o.get("id") == order_id:
            target = o
            idx = i
            break

    if target is None:
        raise KeyError(f"Staged order '{order_id}' not found")
    if target["status"] != "PENDING":
        raise ValueError(
            f"Cannot submit order {order_id} — status is {target['status']}"
        )

    # Look up account_hash from universe.yaml using account_name
    account_hash = _resolve_account_hash(target["account_name"])

    dry_run = not live
    result = place_equity_order(
        account_hash=account_hash,
        symbol=target["ticker"],
        quantity=target["qty"],
        action=target["action"],
        order_type="LIMIT",
        limit_price=target["limit_price"],
        duration=target["duration"],
        session=target["session"],
        dry_run=dry_run,
    )

    target["status"] = "SUBMITTED"
    target["submitted_at"] = datetime.now().isoformat(timespec="seconds")
    target["submit_result"] = {
        "dry_run": dry_run,
        "status": result.get("status"),
        "order_id": result.get("order_id"),
    }
    orders[idx] = target
    _save_staged(orders)
    return target


def expire_staged_orders() -> list[dict]:
    """
    Mark PENDING orders older than EXPIRE_AFTER_TRADING_DAYS trading days as EXPIRED.
    Returns list of newly expired orders.
    """
    orders = _load_staged()
    today = date.today()
    expired = []

    for order in orders:
        if order.get("status") != "PENDING":
            continue
        try:
            staged_date = datetime.fromisoformat(order["staged_at"]).date()
        except (KeyError, ValueError):
            continue
        trading_days_elapsed = _count_trading_days(staged_date, today)
        if trading_days_elapsed >= EXPIRE_AFTER_TRADING_DAYS:
            order["status"] = "EXPIRED"
            expired.append(order)

    if expired:
        _save_staged(orders)
    return expired


def cash_sleeve_pct(vix: float) -> int:
    """V4 graduated cash-sleeve target (% of account in BIL/cash) keyed off VIX.

    Mirrors the production bands in strategy_backtest._graduated_cash_w_from_vix
    and notifier._cash_buffer_band. Single source of band logic for order planning.
    """
    if vix >= 30:
        return 100
    if vix >= 22:
        return 75
    if vix >= 18:
        return 50
    if vix >= 14:
        return 25
    return 0


def compute_cash_buffer_orders(
    accounts_holdings: dict,
    vix: float,
    bil_price: float,
    bil_symbol: str = "BIL",
) -> list[dict]:
    """
    Dry-run planner: given current per-account holdings and today's VIX, compute the
    concrete BIL rebalance order each account needs to hit the V4 graduated cash sleeve.

    PURE FUNCTION — no orders staged, no Schwab calls. Operator-in-loop: this produces
    the plan; the operator reviews + executes (per exp197, there is no automated live rebalancer).

    Args:
        accounts_holdings: {account_name: {ticker: market_value_dollars, ...}}.
            The cash sleeve is held in `bil_symbol`; its current value is read from
            that key (0 if absent). All other tickers count as equity.
        vix: current VIX level (selects the band).
        bil_price: current BIL share price (to convert dollars→shares).
        bil_symbol: cash-sleeve instrument (default BIL).

    Returns one plan dict per account:
        {account_name, account_total, target_cash_pct, target_cash_dollars,
         current_cash_dollars, delta_dollars, action ("BUY"/"SELL"/"HOLD"),
         qty, exceeds_order_cap, exceeds_share_cap, exceeds_daily_cap, note}

    The cap flags warn that a full rebalance would breach the per-order ($5k/100sh) or
    daily ($20k) rails — IRA buffer moves routinely will, so they must be split across
    days or placed manually on Schwab.com (see V4_GOLIVE_CHECKLIST).
    """
    if bil_price <= 0:
        raise ValueError(f"bil_price must be positive, got {bil_price}")

    target_pct = cash_sleeve_pct(vix)
    plans: list[dict] = []
    running_daily_dollars = 0.0

    for account_name, holdings in accounts_holdings.items():
        holdings = holdings or {}
        total = sum(float(v or 0) for v in holdings.values())
        current_cash = float(holdings.get(bil_symbol, 0) or 0)
        target_cash = total * target_pct / 100.0
        delta = target_cash - current_cash  # >0 → buy BIL, <0 → sell BIL

        if abs(delta) < bil_price:  # less than one share of movement → nothing to do
            action, qty = "HOLD", 0
        elif delta > 0:
            action, qty = "BUY", int(delta // bil_price)
        else:
            action, qty = "SELL", int((-delta) // bil_price)

        order_dollars = qty * bil_price
        running_daily_dollars += order_dollars

        plans.append({
            "account_name": account_name,
            "account_total": round(total, 2),
            "target_cash_pct": target_pct,
            "target_cash_dollars": round(target_cash, 2),
            "current_cash_dollars": round(current_cash, 2),
            "delta_dollars": round(delta, 2),
            "action": action,
            "ticker": bil_symbol,
            "qty": qty,
            "limit_price": round(bil_price, 2),
            "exceeds_order_cap": order_dollars > MAX_ORDER_DOLLARS,
            "exceeds_share_cap": qty > MAX_ORDER_SHARES,
            "exceeds_daily_cap": running_daily_dollars > MAX_DAILY_DOLLARS,
            "note": (
                f"VIX {vix:.1f} → {target_pct}% cash sleeve; "
                f"{action} {qty} {bil_symbol} (~${order_dollars:,.0f})"
                + (" — EXCEEDS rails, split across days or place manually on Schwab.com"
                   if (order_dollars > MAX_ORDER_DOLLARS or qty > MAX_ORDER_SHARES) else "")
            ),
        })

    return plans


def compute_leveraged_etf_orders(
    accounts_holdings: dict,
    vix: float,
    lev_price: float,
    lev_ticker: str = "TQQQ",
    lev_vix_max: float = 18.0,
    lev_sleeve_pct: float = 0.55,
    lev_enabled: bool = True,
) -> list[dict]:
    """
    Dry-run planner: given current per-account holdings and today's VIX, compute
    the TQQQ (or configured leveraged ETF) rebalance orders each account needs to
    hit the V7 leveraged sleeve target.

    PURE FUNCTION — no orders staged, no Schwab calls. Operator-in-loop: this
    produces the plan; the operator reviews + executes (mirrors V4 cash-buffer pattern).

    When VIX >= lev_vix_max or lev_enabled=False: target is SELL all lev_ticker
    (return to V5 behavior). When VIX < lev_vix_max: target is lev_sleeve_pct
    of equity allocated to lev_ticker.

    Args:
        accounts_holdings: {account_name: {ticker: market_value_dollars, ...}}.
            lev_ticker current value read from that key (0 if absent).
            All other tickers (excluding BIL/cash) count as equity.
        vix: current VIX level.
        lev_price: current lev_ticker share price.
        lev_ticker: leveraged ETF ticker (default TQQQ).
        lev_vix_max: VIX threshold; sleeve active only when VIX < this.
        lev_sleeve_pct: target fraction of equity to allocate to lev_ticker.
        lev_enabled: if False, target is 0 (full exit).

    Returns one plan dict per account:
        {account_name, account_equity, sleeve_active, target_lev_pct,
         target_lev_dollars, current_lev_dollars, delta_dollars,
         action, ticker, qty, limit_price,
         exceeds_order_cap, exceeds_share_cap, exceeds_daily_cap, note}
    """
    if lev_price <= 0:
        raise ValueError(f"lev_price must be positive, got {lev_price}")

    sleeve_active = lev_enabled and (vix < lev_vix_max)
    target_pct = lev_sleeve_pct if sleeve_active else 0.0
    plans: list[dict] = []
    running_daily_dollars = 0.0
    _CASH_TICKERS = {"BIL", "SHV", "SGOV", "VMFXX"}

    for account_name, holdings in accounts_holdings.items():
        holdings = holdings or {}
        # Equity = total portfolio minus cash-sleeve tickers
        equity = sum(
            float(v or 0) for k, v in holdings.items()
            if k.upper() not in _CASH_TICKERS
        )
        current_lev = float(holdings.get(lev_ticker, 0) or 0)
        target_lev = equity * target_pct
        delta = target_lev - current_lev  # >0 → buy, <0 → sell

        if abs(delta) < lev_price:  # less than one share of movement → nothing to do
            action, qty = "HOLD", 0
        elif delta > 0:
            action, qty = "BUY", int(delta // lev_price)
        else:
            action, qty = "SELL", int((-delta) // lev_price)

        order_dollars = qty * lev_price
        running_daily_dollars += order_dollars

        status_str = (
            f"SLEEVE ON (VIX {vix:.1f} < {lev_vix_max})"
            if sleeve_active else
            f"SLEEVE OFF (VIX {vix:.1f} >= {lev_vix_max})"
        )
        plans.append({
            "account_name": account_name,
            "account_equity": round(equity, 2),
            "sleeve_active": sleeve_active,
            "target_lev_pct": round(target_pct * 100, 1),
            "target_lev_dollars": round(target_lev, 2),
            "current_lev_dollars": round(current_lev, 2),
            "delta_dollars": round(delta, 2),
            "action": action,
            "ticker": lev_ticker,
            "qty": qty,
            "limit_price": round(lev_price, 2),
            "exceeds_order_cap": order_dollars > MAX_ORDER_DOLLARS,
            "exceeds_share_cap": qty > MAX_ORDER_SHARES,
            "exceeds_daily_cap": running_daily_dollars > MAX_DAILY_DOLLARS,
            "note": (
                f"{status_str}: {action} {qty} {lev_ticker} (~${order_dollars:,.0f})"
                + (" — EXCEEDS rails, split across days or place manually on Schwab.com"
                   if (order_dollars > MAX_ORDER_DOLLARS or qty > MAX_ORDER_SHARES) else "")
            ),
        })

    return plans


def _resolve_account_hash(account_name: str) -> str:
    """
    Resolve a friendly account name (e.g. 'brokerage', 'Brokerage') to a
    Schwab account hash via universe.yaml::schwab_account_map.
    Returns the raw string if not found (allows passing hash directly).
    """
    try:
        import yaml
        path = Path(__file__).parent / "universe.yaml"
        uni = yaml.safe_load(open(path))
        acct_map = uni.get("schwab_account_map") or {}
        key = account_name.lower().replace(" ", "_")
        if key in acct_map and acct_map[key]:
            return acct_map[key]
        # Check if account_name is already a hash (long hex string)
        if len(account_name) > 20:
            return account_name
    except Exception:
        pass
    return account_name
