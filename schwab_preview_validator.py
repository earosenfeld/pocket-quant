"""
schwab_preview_validator.py

Automated dry-run validation of Schwab order arguments.
Does NOT place or preview orders against the live API.
Uses schwab_client.place_equity_order(dry_run=True) for schema round-trip.

Usage:
    python schwab_preview_validator.py --account brokerage
    python schwab_preview_validator.py --ticker AAPL --qty 2 --action SELL
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# ---- Schwab API schema constants (mirrors schwab_client.py) -----------------

VALID_ACTIONS    = {"BUY", "SELL"}
VALID_ORDER_TYPES = {"LIMIT", "MARKET"}
VALID_DURATIONS  = {"DAY", "GOOD_TILL_CANCEL", "IMMEDIATE_OR_CANCEL", "FILL_OR_KILL"}
VALID_SESSIONS   = {"NORMAL", "AM", "PM", "SEAMLESS"}

# Hard caps from schwab_client.py
MAX_ORDER_DOLLARS  = 5_000
MAX_ORDER_SHARES   = 100
LIMIT_DEVIATION_WARN_PCT = 50  # flag if limit is >50% off estimated market


# ---- Schema validation -------------------------------------------------------

def validate_order_args(order_dict: dict) -> dict:
    """
    Schema-check a Schwab order dict.

    Returns {"valid": bool, "errors": list[str], "warnings": list[str]}.
    Does NOT call the Schwab API.
    """
    errors = []
    warnings = []

    # Required fields
    required = ["symbol", "quantity", "action", "order_type", "duration", "session"]
    for field in required:
        if field not in order_dict:
            errors.append(f"Missing required field: '{field}'")

    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings}

    symbol     = str(order_dict.get("symbol", "")).strip().upper()
    quantity   = order_dict.get("quantity")
    action     = str(order_dict.get("action", "")).strip().upper()
    order_type = str(order_dict.get("order_type", "")).strip().upper()
    duration   = str(order_dict.get("duration", "")).strip().upper()
    session    = str(order_dict.get("session", "")).strip().upper()
    limit_price = order_dict.get("limit_price")

    # Symbol
    if not symbol:
        errors.append("symbol must be a non-empty string")

    # Quantity
    if not isinstance(quantity, (int, float)) or quantity != int(quantity):
        errors.append(f"quantity must be an integer, got: {quantity!r}")
    elif int(quantity) <= 0:
        errors.append(f"quantity must be > 0, got: {quantity}")
    else:
        qty_int = int(quantity)
        if qty_int > MAX_ORDER_SHARES:
            warnings.append(
                f"quantity {qty_int} exceeds {MAX_ORDER_SHARES}-share cap "
                f"(requires allow_oversize=True for live submission)"
            )

    # Action
    if action not in VALID_ACTIONS:
        errors.append(f"action '{action}' invalid; must be one of {VALID_ACTIONS}")

    # Order type
    if order_type not in VALID_ORDER_TYPES:
        errors.append(f"order_type '{order_type}' invalid; must be one of {VALID_ORDER_TYPES}")

    # Limit price
    if order_type == "LIMIT":
        if limit_price is None:
            errors.append("limit_price required for LIMIT order")
        elif not isinstance(limit_price, (int, float)):
            errors.append(f"limit_price must be numeric, got: {limit_price!r}")
        elif limit_price <= 0:
            errors.append(f"limit_price must be > 0, got: {limit_price}")
        else:
            # Estimate value and flag if over hard cap
            qty_int = int(quantity) if isinstance(quantity, (int, float)) else 1
            est_value = qty_int * float(limit_price)
            if est_value > MAX_ORDER_DOLLARS:
                warnings.append(
                    f"Estimated order value ${est_value:,.2f} exceeds "
                    f"${MAX_ORDER_DOLLARS:,} cap (requires allow_oversize=True)"
                )
            # Flag implausible limit prices
            market_ref = order_dict.get("_market_price_ref")
            if market_ref and market_ref > 0:
                deviation_pct = abs(float(limit_price) - market_ref) / market_ref * 100
                if deviation_pct > LIMIT_DEVIATION_WARN_PCT:
                    warnings.append(
                        f"limit_price ${limit_price:.2f} is {deviation_pct:.1f}% off "
                        f"estimated market ${market_ref:.2f} — verify before live submission"
                    )

    # Duration
    if duration not in VALID_DURATIONS:
        errors.append(f"duration '{duration}' invalid; must be one of {VALID_DURATIONS}")

    # Session
    if session not in VALID_SESSIONS:
        errors.append(f"session '{session}' invalid; must be one of {VALID_SESSIONS}")

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}


# ---- Build a deliberately non-fillable test order ---------------------------

def build_test_order(ticker: str = "SPY",
                     qty: int = 1,
                     action: str = "BUY",
                     limit_offset_pct: float = -5.0,
                     duration: str = "DAY",
                     session: str = "NORMAL") -> dict:
    """
    Build a test order with a limit price offset from current market.

    Default limit_offset_pct=-5.0 means limit = market * 0.95 (5% below bid),
    which won't fill immediately — safe to pass to dry_run_preview().

    Returns an order dict. Includes '_market_price_ref' for validation.
    Falls back to a fixed reference price if yfinance is unavailable.
    """
    import yfinance as yf
    market_price = 100.0  # fallback
    try:
        tick = yf.Ticker(ticker)
        hist = tick.history(period="1d", interval="1d")
        if not hist.empty:
            market_price = float(hist["Close"].iloc[-1])
    except Exception:
        pass

    limit_price = round(market_price * (1 + limit_offset_pct / 100.0), 2)
    if limit_price <= 0:
        limit_price = 0.01

    return {
        "symbol":           ticker.upper(),
        "quantity":         qty,
        "action":           action.upper(),
        "order_type":       "LIMIT",
        "limit_price":      limit_price,
        "duration":         duration.upper(),
        "session":          session.upper(),
        "_market_price_ref": market_price,
    }


# ---- Dry-run preview --------------------------------------------------------

def dry_run_preview(account_hash: str, order_dict: dict) -> dict:
    """
    Validate args then attempt a schwab_client dry-run.

    If schwab_client is importable and tokens are present, calls
    place_equity_order(dry_run=True).  Otherwise returns the schema
    validation result only.

    Returns a result dict with keys:
        mode: "api_dry_run" | "schema_only"
        validation: validate_order_args result
        api_response: place_equity_order result or None
        error: error string if api call failed
    """
    validation = validate_order_args(order_dict)
    result = {
        "mode": "schema_only",
        "account_hash": account_hash,
        "order_summary": {
            "symbol":      order_dict.get("symbol"),
            "qty":         order_dict.get("quantity"),
            "action":      order_dict.get("action"),
            "order_type":  order_dict.get("order_type"),
            "limit_price": order_dict.get("limit_price"),
            "duration":    order_dict.get("duration"),
            "session":     order_dict.get("session"),
        },
        "validation": validation,
        "api_response": None,
        "error": None,
    }

    if not validation["valid"]:
        return result

    try:
        from schwab_client import place_equity_order, SchwabAuthError
        api_resp = place_equity_order(
            account_hash=account_hash,
            symbol=order_dict["symbol"],
            quantity=int(order_dict["quantity"]),
            action=order_dict["action"],
            order_type=order_dict.get("order_type", "LIMIT"),
            limit_price=order_dict.get("limit_price"),
            duration=order_dict.get("duration", "DAY"),
            session=order_dict.get("session", "NORMAL"),
            dry_run=True,
            allow_oversize=False,
        )
        result["mode"] = "api_dry_run"
        result["api_response"] = api_resp
    except Exception as exc:
        result["error"] = str(exc)

    return result


# ---- CLI --------------------------------------------------------------------

def _print_result(result: dict) -> None:
    print("=" * 60)
    print("Schwab Preview Validator")
    print("=" * 60)
    print(f"Mode          : {result['mode']}")
    acct = result.get("account_hash", "")
    if acct:
        print(f"Account hash  : ...{acct[-8:] if len(acct) >= 8 else acct}")

    summary = result.get("order_summary", {})
    print(f"Symbol        : {summary.get('symbol')}")
    print(f"Action        : {summary.get('action')} {summary.get('qty')} sh "
          f"@ ${summary.get('limit_price', 0):.2f} LIMIT")
    print(f"Duration      : {summary.get('duration')}  Session: {summary.get('session')}")

    val = result.get("validation", {})
    print()
    if val.get("valid"):
        print("Schema        : PASS")
    else:
        print("Schema        : FAIL")
        for err in val.get("errors", []):
            print(f"  ERROR: {err}")

    for warn in val.get("warnings", []):
        print(f"  WARN : {warn}")

    if result.get("error"):
        print(f"API call      : SKIPPED ({result['error'][:120]})")
    elif result.get("api_response"):
        resp = result["api_response"]
        print(f"API dry-run   : {resp.get('status')} — {resp.get('message', '')}")

    print("=" * 60)


def _load_account_hash(account_label: str) -> str:
    """Resolve a friendly account label to hash via universe.yaml."""
    try:
        import yaml
        uni = yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
        account_map = uni.get("schwab_account_map") or {}
        # Try exact match then partial
        key = account_label.lower().replace("-", "_").replace(" ", "_")
        if key in account_map:
            return account_map[key]
        for k, v in account_map.items():
            if key in k:
                return v
    except Exception:
        pass
    return account_label  # caller passed a hash directly


def main() -> None:
    parser = argparse.ArgumentParser(description="Schwab order preview validator")
    parser.add_argument("--account",  default="brokerage",
                        help="Account label (brokerage/roth_ira/etc) or hash")
    parser.add_argument("--ticker",   default="SPY")
    parser.add_argument("--qty",      type=int, default=1)
    parser.add_argument("--action",   default="BUY", choices=["BUY", "SELL"])
    parser.add_argument("--offset",   type=float, default=-5.0,
                        help="Limit price offset %% from market (default -5 = 5%% below)")
    args = parser.parse_args()

    account_hash = _load_account_hash(args.account)
    order = build_test_order(
        ticker=args.ticker,
        qty=args.qty,
        action=args.action,
        limit_offset_pct=args.offset,
    )
    result = dry_run_preview(account_hash, order)
    _print_result(result)

    if not result["validation"]["valid"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
