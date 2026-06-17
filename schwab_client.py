"""
Schwab Individual Trader API client.

Handles OAuth 2.0, token refresh, and fetches live positions + balances
for all linked Schwab accounts (Fidelity accounts are NOT Schwab — only
accounts held at Charles Schwab brokerage).

First-time setup:
  python schwab_client.py --auth

Daily use (called automatically by runner.py):
  from schwab_client import get_schwab_holdings
  holdings = get_schwab_holdings()   # {account_hash: {"tickers": [...], "cash": float, "value": float}}
"""

import argparse
import base64
import json
import logging
import os
import sys
import time
import urllib.parse
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("schwab_client")

# Schwab API endpoints
AUTH_URL   = "https://api.schwabapi.com/v1/oauth/authorize"
TOKEN_URL  = "https://api.schwabapi.com/v1/oauth/token"
ACCOUNTS_URL = "https://api.schwabapi.com/trader/v1/accounts"

TOKEN_FILE = Path(".schwab_tokens.json")

# Schwab access tokens expire in 30 min; refresh tokens expire in 7 days.
ACCESS_TTL_SECONDS  = 1800   # 30 min
REFRESH_TTL_DAYS    = 7


class SchwabAuthError(Exception):
    pass


def _load_tokens() -> dict | None:
    if not TOKEN_FILE.exists():
        return None
    with open(TOKEN_FILE) as f:
        return json.load(f)


def _save_tokens(tokens: dict) -> None:
    with open(TOKEN_FILE, "w") as f:
        json.dump(tokens, f, indent=2)
    TOKEN_FILE.chmod(0o600)   # owner read/write only


def _basic_auth_header() -> str:
    client_id     = os.environ["SCHWAB_CLIENT_ID"]
    client_secret = os.environ["SCHWAB_CLIENT_SECRET"]
    creds = f"{client_id}:{client_secret}"
    return "Basic " + base64.b64encode(creds.encode()).decode()


def _exchange_code(code: str, redirect_uri: str) -> dict:
    resp = requests.post(
        TOKEN_URL,
        headers={
            "Authorization": _basic_auth_header(),
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    data["obtained_at"] = time.time()
    return data


def _refresh_access_token(refresh_token: str) -> dict:
    resp = requests.post(
        TOKEN_URL,
        headers={
            "Authorization": _basic_auth_header(),
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    data["obtained_at"] = time.time()
    return data


def _get_valid_access_token() -> str:
    """Return a valid access token, refreshing if needed."""
    tokens = _load_tokens()
    if not tokens:
        raise SchwabAuthError(
            "No Schwab tokens found. Run: python schwab_client.py --auth"
        )

    obtained_at = tokens.get("obtained_at", 0)
    elapsed = time.time() - obtained_at

    # Check if refresh token is expired (7 days)
    refresh_obtained = tokens.get("refresh_obtained_at", obtained_at)
    refresh_age_days = (time.time() - refresh_obtained) / 86400
    if refresh_age_days >= REFRESH_TTL_DAYS:
        raise SchwabAuthError(
            "Schwab refresh token expired (>7 days). Re-run: python schwab_client.py --auth"
        )

    # Refresh access token if within 60s of expiry
    if elapsed >= ACCESS_TTL_SECONDS - 60:
        logger.info("Schwab access token expired — refreshing...")
        new_tokens = _refresh_access_token(tokens["refresh_token"])
        new_tokens["refresh_obtained_at"] = tokens.get("refresh_obtained_at", obtained_at)
        _save_tokens(new_tokens)
        return new_tokens["access_token"]

    return tokens["access_token"]


def get_auth_url() -> str:
    """Return the Schwab OAuth authorization URL for the dashboard to open."""
    client_id    = os.environ.get("SCHWAB_CLIENT_ID", "")
    redirect_uri = os.environ.get("SCHWAB_REDIRECT_URI", "https://127.0.0.1")
    if not client_id:
        raise SchwabAuthError("SCHWAB_CLIENT_ID not set in .env")
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
    }
    return AUTH_URL + "?" + urllib.parse.urlencode(params)


def exchange_code_from_redirected_url(redirected_url: str) -> dict:
    """
    Take the URL Schwab redirected to (https://127.0.0.1/?code=...&session=...),
    extract the auth code, exchange for tokens, save to disk, return token info.
    """
    redirect_uri = os.environ.get("SCHWAB_REDIRECT_URI", "https://127.0.0.1")
    parsed = urllib.parse.urlparse(redirected_url.strip())
    qs = urllib.parse.parse_qs(parsed.query)
    code_list = qs.get("code", [])
    if not code_list:
        raise SchwabAuthError("No 'code' parameter in URL — paste the FULL redirected URL.")
    code = urllib.parse.unquote(code_list[0])
    tokens = _exchange_code(code, redirect_uri)
    tokens["refresh_obtained_at"] = tokens["obtained_at"]
    _save_tokens(tokens)
    return tokens


def get_auth_status() -> dict:
    """Return current Schwab auth status without prompting for new auth."""
    tokens = _load_tokens()
    if not tokens:
        return {"authenticated": False, "reason": "no tokens"}
    refresh_obtained = tokens.get("refresh_obtained_at", tokens.get("obtained_at", 0))
    age_days = (time.time() - refresh_obtained) / 86400
    if age_days >= REFRESH_TTL_DAYS:
        return {"authenticated": False, "reason": f"refresh token expired ({age_days:.1f} days old)"}
    return {
        "authenticated": True,
        "refresh_age_days": round(age_days, 1),
        "refresh_expires_in_days": round(REFRESH_TTL_DAYS - age_days, 1),
    }


def do_auth_flow() -> None:
    """Interactive first-time OAuth flow. Run once, tokens saved to disk."""
    client_id    = os.environ.get("SCHWAB_CLIENT_ID", "")
    redirect_uri = os.environ.get("SCHWAB_REDIRECT_URI", "https://127.0.0.1")

    if not client_id:
        print("ERROR: SCHWAB_CLIENT_ID not set in .env")
        sys.exit(1)

    # NOTE: no explicit scope parameter — Schwab grants whatever the app is
    # approved for. App was created with Accounts and Trading + Market Data,
    # so this OAuth grants both read AND trading access.
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
    }
    url = AUTH_URL + "?" + urllib.parse.urlencode(params)

    print("\n=== Schwab OAuth Setup ===")
    print("1. Opening browser to Schwab login...")
    print(f"   (if it doesn't open, paste this URL manually)\n   {url}\n")
    webbrowser.open(url)

    print("2. Log in to Schwab, approve access.")
    print("3. You'll be redirected to a URL starting with your redirect URI.")
    print("   It will look like: https://127.0.0.1/?code=XXXXXX&session=...\n")
    redirected = input("Paste the full redirected URL here: ").strip()

    parsed = urllib.parse.urlparse(redirected)
    qs = urllib.parse.parse_qs(parsed.query)
    code_list = qs.get("code", [])
    if not code_list:
        print("ERROR: No 'code' found in the URL. Try again.")
        sys.exit(1)

    code = urllib.parse.unquote(code_list[0])
    print("\nExchanging code for tokens...")
    tokens = _exchange_code(code, redirect_uri)
    tokens["refresh_obtained_at"] = tokens["obtained_at"]
    _save_tokens(tokens)

    print(f"Tokens saved to {TOKEN_FILE}")
    print("Schwab auth complete. Tokens valid for 7 days, then re-run --auth.\n")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _api_get(path: str, params: dict | None = None) -> dict:
    token = _get_valid_access_token()
    url = path if path.startswith("http") else ACCOUNTS_URL.rstrip("/") + "/" + path.lstrip("/")
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {token}"},
        params=params,
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Order placement — with hard safety rails
# ---------------------------------------------------------------------------

# Hard caps regardless of caller — defensive backstop against bugs
MAX_ORDER_DOLLARS = 5_000        # any single order > $5k requires explicit override
MAX_ORDER_SHARES = 100           # any single order > 100 shares requires override
MAX_DAILY_DOLLARS = 20_000       # total order volume per day cannot exceed this
MAX_DAILY_ORDERS = 20            # max submitted orders per day
LIMIT_PRICE_TOLERANCE_PCT = 2    # limit price must be within X% of current market
                                 # (tightened from 5% after PINS @ \$25.50 vs market \$24.53
                                 # snuck through at 3.95% deviation)

ORDERS_URL_TPL = "https://api.schwabapi.com/trader/v1/accounts/{account_hash}/orders"
ORDER_LOG_PATH = Path(__file__).parent / "output" / "order_history.json"
QUOTES_URL = "https://api.schwabapi.com/marketdata/v1/quotes"


def _get_quote(symbol: str) -> dict | None:
    """Fetch real-time bid/ask quote for a symbol — used to sanity-check limit prices."""
    try:
        token = _get_valid_access_token()
        resp = requests.get(QUOTES_URL,
                            headers={"Authorization": f"Bearer {token}"},
                            params={"symbols": symbol.upper()},
                            timeout=10)
        if resp.status_code != 200:
            return None
        data = resp.json()
        sym_data = data.get(symbol.upper(), {})
        return {
            "bid":   float(sym_data.get("quote", {}).get("bidPrice", 0)),
            "ask":   float(sym_data.get("quote", {}).get("askPrice", 0)),
            "last":  float(sym_data.get("quote", {}).get("lastPrice", 0)),
        }
    except Exception:
        return None


# ── Strategy-level pre-order enforcement (2026-05-07 refactor) ───────────────
# These functions enforce STRATEGY.md Sections 6, 7, 11 BEFORE order submission.
# They take explicit args so they can be tested without live Schwab calls.

def check_strategy_caps(ticker: str, action: str, proposed_dollars: float,
                        current_position_dollars: float,
                        portfolio_total: float) -> dict:
    """
    Enforce single-stock / conviction / sector caps BEFORE submitting a buy.
    Returns {"approved": bool, "reason": str}. SELL always passes (reduces risk).
    """
    if action.upper() != "BUY":
        return {"approved": True, "reason": "SELL/non-buy: no cap check needed"}
    if portfolio_total <= 0:
        return {"approved": False, "reason": "Cannot determine portfolio total"}

    try:
        import yaml
        uni = yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
        caps = uni.get("position_caps") or {}
        holds = uni.get("conviction_holds") or {}
    except Exception as e:
        return {"approved": False, "reason": f"universe.yaml unreadable: {e}"}

    new_position = current_position_dollars + proposed_dollars
    new_pct = new_position / portfolio_total

    # Determine applicable cap
    if ticker in holds:
        tier = holds[ticker].get("tier", "approved")
        cap_key = {"approved": "approved_conviction",
                   "speculative": "speculative_conviction",
                   "moonshot": "moonshot"}.get(tier, "approved_conviction")
        cap = caps.get(cap_key, 0.10)
        cap_label = f"{tier} conviction cap"
    else:
        cap = caps.get("normal_single_stock", 0.08)
        cap_label = "normal single-stock cap"

    if new_pct > cap:
        return {
            "approved": False,
            "reason": (f"Buy would push {ticker} to {new_pct:.1%} of portfolio "
                       f"(exceeds {cap:.0%} {cap_label})"),
        }
    return {"approved": True, "reason": f"Within {cap_label} ({new_pct:.1%} ≤ {cap:.0%})"}


def check_account_role(ticker: str, account_label: str) -> dict:
    """
    Enforce STRATEGY.md Section 3 account-role rules:
      - Bond ETFs (BND, TLT, AGG, BIL, VTIP) blocked from taxable Brokerage
      - Speculative growth blocked from Inherited IRA (forced 2031 deadline)
      - Income/REITs in Roth allowed only with deliberate intent (warns, not blocks)
    """
    bond_etfs = {"BND", "AGG", "TLT", "VGLT", "BIL", "VTEB", "IEF", "GOVT",
                 "VTIP", "SCHP", "SHY"}
    speculative_growth = {"POET", "INO", "SYRE", "ARKK", "ARKQ", "ARKW", "PLTR",
                          "PTON", "NIO", "EDIT", "INVZ"}
    label_lower = (account_label or "").lower()

    if ticker.upper() in bond_etfs and "brokerage" in label_lower:
        return {
            "approved": False,
            "reason": (f"{ticker} is a bond ETF — bond interest is taxed at ordinary "
                       f"income in taxable Brokerage. Use an IRA instead."),
        }

    if ticker.upper() in speculative_growth and "inherited" in label_lower:
        return {
            "approved": False,
            "warning": True,
            "reason": (f"{ticker} is high-volatility growth. Inherited IRA has forced "
                       f"2031 deadline (~5 yr left) — capital preservation tilt required."),
        }

    return {"approved": True, "reason": "Account role check passed"}


def check_cash_available(account_hash: str, required_dollars: float,
                         mock_cash: float | None = None) -> dict:
    """
    Verify the account has sufficient cash for the buy.
    `mock_cash` for testing; otherwise pulls live from Schwab.
    """
    if mock_cash is not None:
        cash = mock_cash
    else:
        try:
            balances = _api_get(f"/accounts/{account_hash}", params={"fields": ""})
            sa = (balances or {}).get("securitiesAccount", {})
            cash = float(sa.get("currentBalances", {}).get("cashBalance", 0) or 0)
        except Exception as e:
            return {"approved": False, "reason": f"Cannot fetch cash: {e}"}

    if cash < required_dollars:
        return {
            "approved": False,
            "reason": f"Insufficient cash: ${cash:,.2f} < ${required_dollars:,.2f}",
        }
    return {"approved": True, "reason": f"Cash available: ${cash:,.2f}"}


def check_plan_freshness(plan_age_hours: float | None = None,
                         plan_path: str | None = None) -> dict:
    """
    Per STRATEGY.md Section 10: any tactical plan older than 1 market day
    (≈24h) must be refreshed before execution.
    """
    if plan_age_hours is None:
        path = Path(plan_path or (Path(__file__).parent / "TOMORROW_PLAN.md"))
        if not path.exists():
            return {"approved": True, "reason": "No tactical plan file — skipping"}
        plan_age_hours = (time.time() - path.stat().st_mtime) / 3600

    if plan_age_hours > 24:
        return {
            "approved": False,
            "reason": (f"Tactical plan is {plan_age_hours:.0f}h old (max 24h). "
                       f"Refresh before execution."),
        }
    return {"approved": True, "reason": f"Plan {plan_age_hours:.0f}h old (within 24h window)"}


def _check_daily_caps(symbol: str, action: str, dollars: float) -> tuple[bool, str]:
    """Check if today's submitted (non-dry-run) orders are at/over daily caps."""
    today = datetime.now().strftime("%Y-%m-%d")
    history = []
    if ORDER_LOG_PATH.exists():
        try:
            with open(ORDER_LOG_PATH) as f:
                history = json.load(f)
        except Exception:
            pass
    today_submitted = [
        h for h in history
        if h.get("timestamp", "").startswith(today)
        and h.get("status") == "SUBMITTED"
        and not h.get("dry_run", False)
    ]
    n_today = len(today_submitted)
    dollars_today = sum(h.get("estimated_value", 0) for h in today_submitted)

    if n_today >= MAX_DAILY_ORDERS:
        return False, f"Daily order count cap hit ({n_today}/{MAX_DAILY_ORDERS}). Wait until tomorrow or override."
    if dollars_today + dollars > MAX_DAILY_DOLLARS:
        return False, (f"Daily dollar cap hit (${dollars_today:.0f} + ${dollars:.0f} > "
                       f"${MAX_DAILY_DOLLARS}). Wait or override.")
    return True, ""


class OrderError(Exception):
    pass


def _log_order(record: dict) -> None:
    """Append every order attempt to output/order_history.json."""
    ORDER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    history = []
    if ORDER_LOG_PATH.exists():
        try:
            with open(ORDER_LOG_PATH) as f:
                history = json.load(f)
        except Exception:
            history = []
    record["timestamp"] = datetime.now().isoformat(timespec="seconds")
    history.append(record)
    with open(ORDER_LOG_PATH, "w") as f:
        json.dump(history, f, indent=2)


def place_equity_order(account_hash: str,
                       symbol: str,
                       quantity: int,
                       action: str = "BUY",
                       order_type: str = "LIMIT",
                       limit_price: float | None = None,
                       duration: str = "DAY",
                       session: str = "NORMAL",
                       dry_run: bool = True,
                       allow_oversize: bool = False) -> dict:
    """
    Place a single equity order via Schwab Trader API. SAFETY DEFAULTS:
      - dry_run=True by default — won't actually submit unless explicitly False
      - LIMIT order by default (never market order — prevents slippage)
      - DAY duration (auto-cancels at 4pm ET if unfilled)
      - Hard caps: $5k / 100 shares per order without allow_oversize=True

    Returns dict with order info + actual submit status.
    Logs every attempt (success or failure) to output/order_history.json.

    Args:
        account_hash: Schwab account hash from get_schwab_holdings()
        symbol: ticker (e.g., "GOOGL")
        quantity: integer share count
        action: "BUY" or "SELL"
        order_type: "LIMIT" (recommended) or "MARKET" (refused unless allow_oversize)
        limit_price: required if order_type=LIMIT
        duration: "DAY" (recommended) or "GOOD_TILL_CANCEL"
        dry_run: if True, builds the order payload but does NOT submit
        allow_oversize: bypass the $5k / 100-share safety caps
    """
    action = action.upper()
    order_type = order_type.upper()
    duration = duration.upper()
    session = session.upper()

    # Validation
    if action not in ("BUY", "SELL"):
        raise OrderError(f"Invalid action '{action}' — must be BUY or SELL")
    if order_type not in ("LIMIT", "MARKET"):
        raise OrderError(f"Invalid order_type '{order_type}'")
    if quantity <= 0:
        raise OrderError(f"Invalid quantity {quantity}")
    if order_type == "LIMIT" and (limit_price is None or limit_price <= 0):
        raise OrderError("LIMIT order requires positive limit_price")
    _valid_dur = {"DAY", "GOOD_TILL_CANCEL", "IMMEDIATE_OR_CANCEL", "FILL_OR_KILL"}
    if duration not in _valid_dur:
        raise OrderError(f"Invalid duration '{duration}' — must be one of {_valid_dur}")
    _valid_sess = {"NORMAL", "AM", "PM", "SEAMLESS"}
    if session not in _valid_sess:
        raise OrderError(f"Invalid session '{session}' — must be one of {_valid_sess}")

    # SAFETY: refuse market orders without explicit override
    if order_type == "MARKET" and not allow_oversize:
        raise OrderError(
            "MARKET orders blocked by default — use LIMIT to control fill price. "
            "Pass allow_oversize=True if you really mean it."
        )

    # Compute estimated order value up-front — the strategy cap check below and
    # the $5k hard cap both reference it. (Hoisted 2026-05-28/exp253: it was
    # previously defined only after the pre-order block, so the live-BUY strategy
    # cap check hit UnboundLocalError, got swallowed by its except, and was
    # silently skipped on every live BUY.)
    estimated_value = quantity * (limit_price or 0)

    # ── STRATEGY-LEVEL PRE-ORDER CHECKS (2026-05-07 refactor) ────────────────
    # These enforce STRATEGY.md Sections 6, 7, 11. Bypass via allow_oversize.
    if not dry_run and not allow_oversize and action == "BUY":
        # 1. Account-role check (no bond ETFs in Brokerage; no growth in Inh IRA)
        # We need account_label for this. Pull from universe.yaml schwab_account_map.
        try:
            import yaml
            uni = yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
            hash_to_label = {v: k.replace("_", " ").title()
                             for k, v in (uni.get("schwab_account_map") or {}).items()}
            acct_label = hash_to_label.get(account_hash, "")
        except Exception:
            acct_label = ""

        if acct_label:
            role_check = check_account_role(symbol, acct_label)
            if not role_check.get("approved") and not role_check.get("warning"):
                raise OrderError(
                    f"Account role check failed: {role_check.get('reason')}. "
                    f"Use allow_oversize=True to override."
                )

        # 2. Strategy cap check — needs portfolio_total + current position
        try:
            holdings = get_schwab_holdings()
            portfolio_total = sum(float(h.get("total_value", 0) or 0) for h in holdings.values())
            current_pos = 0.0
            for h in holdings.values():
                cb = (h.get("cost_basis") or {}).get(symbol)
                if cb:
                    current_pos += float(cb.get("market_value", 0) or 0)
            cap_check = check_strategy_caps(
                ticker=symbol, action=action, proposed_dollars=estimated_value,
                current_position_dollars=current_pos, portfolio_total=portfolio_total,
            )
            if not cap_check.get("approved"):
                raise OrderError(
                    f"Strategy cap check failed: {cap_check.get('reason')}. "
                    f"Use allow_oversize=True to override."
                )
        except OrderError:
            raise
        except Exception as _ce:
            logger.warning("Strategy cap check skipped: %s", _ce)

        # 3. Stale plan check
        plan_check = check_plan_freshness()
        if not plan_check.get("approved"):
            raise OrderError(
                f"Plan freshness check failed: {plan_check.get('reason')}. "
                f"Refresh TOMORROW_PLAN.md or use allow_oversize=True."
            )

    # SAFETY: dollar / share cap
    if not allow_oversize:
        if estimated_value > MAX_ORDER_DOLLARS:
            raise OrderError(
                f"Order ${estimated_value:.0f} exceeds ${MAX_ORDER_DOLLARS} safety cap. "
                f"Use allow_oversize=True if intentional."
            )
        if quantity > MAX_ORDER_SHARES:
            raise OrderError(
                f"Order {quantity} shares exceeds {MAX_ORDER_SHARES}-share safety cap. "
                f"Use allow_oversize=True if intentional."
            )

    # SAFETY: limit price sanity check vs current market (only on real submits)
    if not dry_run and order_type == "LIMIT" and limit_price:
        quote = _get_quote(symbol)
        if quote and quote.get("ask") and quote.get("bid"):
            mid = (quote["bid"] + quote["ask"]) / 2
            if mid > 0:
                deviation_pct = abs(limit_price - mid) / mid * 100
                if deviation_pct > LIMIT_PRICE_TOLERANCE_PCT and not allow_oversize:
                    raise OrderError(
                        f"Limit price ${limit_price:.2f} is {deviation_pct:.1f}% off "
                        f"market mid ${mid:.2f} (bid ${quote['bid']:.2f}, ask ${quote['ask']:.2f}). "
                        f"Tolerance is ±{LIMIT_PRICE_TOLERANCE_PCT}%. "
                        f"This usually means a typo — verify before submitting."
                    )

    # SAFETY: daily caps (only on real submits)
    if not dry_run and not allow_oversize:
        ok, msg = _check_daily_caps(symbol, action, estimated_value)
        if not ok:
            raise OrderError(msg)

    # Build Schwab order payload
    instruction = "BUY" if action == "BUY" else "SELL"
    payload: dict = {
        "session": session,
        "duration": duration,
        "orderType": order_type,
        "complexOrderStrategyType": "NONE",
        "orderStrategyType": "SINGLE",
        "orderLegCollection": [{
            "instruction": instruction,
            "quantity": quantity,
            "instrument": {
                "symbol": symbol.upper(),
                "assetType": "EQUITY",
            },
        }],
    }
    if order_type == "LIMIT":
        payload["price"] = round(limit_price, 2)

    record = {
        "account_hash":  account_hash,
        "symbol":        symbol.upper(),
        "action":        action,
        "quantity":      quantity,
        "order_type":    order_type,
        "limit_price":   limit_price,
        "duration":      duration,
        "session":       session,
        "estimated_value": estimated_value,
        "dry_run":       dry_run,
        "allow_oversize": allow_oversize,
        "payload":       payload,
    }

    if dry_run:
        record["status"] = "DRY_RUN"
        record["message"] = "Order built but not submitted (dry_run=True)"
        _log_order(record)
        return record

    # LIVE submission
    token = _get_valid_access_token()
    url = ORDERS_URL_TPL.format(account_hash=account_hash)
    try:
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=15,
        )
        # Schwab returns 201 on success with the order ID in the Location header
        if resp.status_code in (200, 201):
            order_id = resp.headers.get("location", "").rsplit("/", 1)[-1]
            record["status"] = "SUBMITTED"
            record["order_id"] = order_id
            record["http_status"] = resp.status_code
            _log_order(record)
            return record
        else:
            record["status"] = "FAILED"
            record["http_status"] = resp.status_code
            record["error"] = resp.text[:500]
            _log_order(record)
            raise OrderError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    except OrderError:
        raise
    except Exception as e:
        record["status"] = "FAILED"
        record["error"] = str(e)
        _log_order(record)
        raise OrderError(f"Order submit failed: {e}")


def get_order_history() -> list[dict]:
    """Read order history log."""
    if not ORDER_LOG_PATH.exists():
        return []
    try:
        with open(ORDER_LOG_PATH) as f:
            return json.load(f)
    except Exception:
        return []


def cancel_order(account_hash: str, order_id: str) -> dict:
    """Cancel an open order."""
    token = _get_valid_access_token()
    url = f"{ORDERS_URL_TPL.format(account_hash=account_hash)}/{order_id}"
    resp = requests.delete(
        url,
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
    )
    return {"status": resp.status_code, "ok": resp.status_code in (200, 201, 204)}


def get_order_status(account_hash: str, order_id: str) -> dict:
    """
    Fetch full order detail from Schwab — includes status, fills, AND
    cancellation/reject reasons. This is the only way to see WHY Schwab
    auto-cancelled an order (the reason isn't in the submit response).
    """
    token = _get_valid_access_token()
    url = f"{ORDERS_URL_TPL.format(account_hash=account_hash)}/{order_id}"
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
    )
    if resp.status_code != 200:
        return {"http_status": resp.status_code, "error": resp.text[:500]}
    return resp.json()


# ---------------------------------------------------------------------------
# Holdings reader — used by runner.py for live position sync
# ---------------------------------------------------------------------------

def get_account_hashes() -> dict[str, str]:
    """
    Fetch the hash → accountNumber mapping from /accounts/accountNumbers.
    The hash is the value used in /accounts/{hash}/orders endpoints.
    Returns {account_number: hash_value}.
    """
    token = _get_valid_access_token()
    url = "https://api.schwabapi.com/trader/v1/accounts/accountNumbers"
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    out = {}
    for entry in data:
        acct_num = entry.get("accountNumber", "")
        hash_val = entry.get("hashValue", "")
        if acct_num and hash_val:
            out[acct_num] = hash_val
    return out


def auto_map_accounts(universe_yaml_path: str = "universe.yaml") -> dict:
    """
    Auto-detect which Schwab account corresponds to each universe.yaml account
    by matching holdings. holdings is now keyed by encrypted hash so we directly
    write the hash to universe.yaml.
    """
    import yaml
    holdings = get_schwab_holdings()   # NOW keyed by hash

    with open(universe_yaml_path) as f:
        universe = yaml.safe_load(f)

    report: dict = {}
    used_hashes: set = set()

    # Example per-account signature tickers — replace with your own holdings
    # so this can auto-map Schwab account hashes to logical account names.
    SIGNATURE_TICKERS = {
        "rollover_ira":  ["VTI"],
        "inherited_ira": ["VXUS", "BND"],
        "brokerage": ["VOO", "QQQ", "SCHD"],
    }

    for acct_key, signature in SIGNATURE_TICKERS.items():
        best_match = None
        best_overlap = 0
        for hash_val, info in holdings.items():
            if hash_val in used_hashes:
                continue
            tickers = set(info.get("tickers", []))
            overlap = sum(1 for t in signature if t in tickers)
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = (hash_val, info)
        if best_match and best_overlap > 0:
            hash_val, info = best_match
            report[acct_key] = {
                "account_number": info.get("account_number", ""),
                "hash": hash_val,
                "suffix": info.get("account_number_masked", ""),
                "value": info.get("total_value", 0),
                "matched_signature_count": best_overlap,
                "matched_signatures": [t for t in signature if t in info.get("tickers", [])],
            }
            used_hashes.add(hash_val)

    # Roth: smallest remaining funded account
    remaining = [(h, i) for h, i in holdings.items() if h not in used_hashes]
    if remaining:
        remaining.sort(key=lambda x: x[1].get("total_value", 0))
        for hash_val, info in remaining:
            if info.get("total_value", 0) > 0.5:
                report["roth_ira"] = {
                    "account_number": info.get("account_number", ""),
                    "hash": hash_val,
                    "suffix": info.get("account_number_masked", ""),
                    "value": info.get("total_value", 0),
                    "matched_signature_count": 0,
                    "matched_signatures": [],
                    "note": "matched as smallest remaining balance — verify",
                }
                used_hashes.add(hash_val)
                break

    if "schwab_account_map" not in universe or universe["schwab_account_map"] is None:
        universe["schwab_account_map"] = {}
    for acct_key, info in report.items():
        universe["schwab_account_map"][acct_key] = info["hash"]

    with open(universe_yaml_path, "w") as f:
        yaml.dump(universe, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    return report


def get_schwab_holdings() -> dict[str, dict]:
    """
    Fetch all Schwab accounts. Returns a dict keyed by HASH VALUE
    (the encrypted identifier required by /accounts/{hash}/orders),
    NOT by account number.

    {
      "<encrypted_hash>": {
        "account_number": "12345678",        # actual account number
        "account_number_masked": "...5678",  # for display
        "tickers": [...],
        "positions": {ticker: shares},
        "cash": float,
        "total_value": float,
        "account_type": "MARGIN" | "CASH",
      }
    }
    """
    try:
        accounts = _api_get(ACCOUNTS_URL, params={"fields": "positions"})
        hash_lookup = get_account_hashes()    # account_number → hashValue
    except SchwabAuthError:
        raise
    except Exception as e:
        logger.error("Schwab API error: %s", e)
        return {}

    result = {}
    for acct in accounts:
        sec = acct.get("securitiesAccount", {})
        acct_num  = sec.get("accountNumber", "unknown")
        acct_type = sec.get("type", "UNKNOWN")
        balances  = sec.get("currentBalances", {})
        raw_positions = sec.get("positions", [])

        # Look up encrypted hash for this account number
        hash_val = hash_lookup.get(acct_num, acct_num)   # fallback to acct_num if no hash

        positions: dict[str, float] = {}
        cost_basis: dict[str, dict] = {}   # ticker → {shares, avg_cost, total_cost, market_value, pl, pl_pct}
        for pos in raw_positions:
            instrument = pos.get("instrument", {})
            symbol = instrument.get("symbol", "")
            asset_type = instrument.get("assetType", "")
            qty = float(pos.get("longQuantity", 0))
            if symbol and qty > 0 and asset_type in ("EQUITY", "COLLECTIVE_INVESTMENT", "ETF", "MUTUAL_FUND"):
                positions[symbol] = qty

                # Capture cost basis fields if present
                avg_price = float(pos.get("averagePrice", 0))
                market_value = float(pos.get("marketValue", 0))
                total_cost = qty * avg_price
                pl_dollar = market_value - total_cost
                pl_pct = (pl_dollar / total_cost * 100) if total_cost > 0 else 0
                cost_basis[symbol] = {
                    "shares": qty,
                    "avg_cost": round(avg_price, 4),
                    "total_cost": round(total_cost, 2),
                    "market_value": round(market_value, 2),
                    "unrealized_pl": round(pl_dollar, 2),
                    "unrealized_pl_pct": round(pl_pct, 2),
                }

        result[hash_val] = {
            "account_number": acct_num,
            "account_number_masked": acct_num[-4:] if len(acct_num) >= 4 else acct_num,
            "tickers": sorted(positions.keys()),
            "positions": positions,
            "cost_basis": cost_basis,
            "cash": float(balances.get("cashBalance", 0)),
            "total_value": float(balances.get("liquidationValue", 0)),
            "account_type": acct_type,
        }

    return result


def get_positions_for_account(account_hash: str) -> dict[str, float]:
    """Convenience: ticker → shares for a single account hash."""
    holdings = get_schwab_holdings()
    return holdings.get(account_hash, {}).get("positions", {})


def import_cost_basis_to_yaml(universe_yaml_path: str = "universe.yaml",
                              dry_run: bool = False) -> dict:
    """
    Pull cost basis from Schwab API and write into universe.yaml::cost_basis.
    Also discovers any positions not in current_holdings and adds them.

    Returns summary dict: {accounts: N, positions: N, total_pl: float}.
    """
    import yaml

    holdings = get_schwab_holdings()
    if not holdings:
        return {"error": "No Schwab data returned"}

    # Load existing yaml
    with open(universe_yaml_path) as f:
        universe = yaml.safe_load(f)

    universe.setdefault("cost_basis", {})

    # Reverse-map: hash → friendly account key (e.g., "brokerage")
    hash_to_key = {h: k for k, h in (universe.get("schwab_account_map") or {}).items()}

    summary = {
        "accounts": 0,
        "positions": 0,
        "new_positions": [],
        "removed_positions": [],
        "total_market_value": 0.0,
        "total_cost_basis": 0.0,
        "total_unrealized_pl": 0.0,
    }

    # Build set of every ticker Schwab currently reports across all accounts
    schwab_tickers_by_acct = {}   # acct_key -> set(tickers)
    for acct_hash, data in holdings.items():
        acct_key = hash_to_key.get(acct_hash, f"unknown_{acct_hash[:8]}")
        cb_dict = data.get("cost_basis", {})
        schwab_tickers_by_acct.setdefault(acct_key, set()).update(cb_dict.keys())

    # ─── REMOVE positions that are no longer in Schwab ───
    # Catches sells we placed via Schwab.com that don't show in our local
    # order_history.json (which only logs API submissions).
    cb_existing = list(universe["cost_basis"].items())
    for ticker, info in cb_existing:
        if not isinstance(info, dict):
            continue
        acct_key = info.get("account")
        if acct_key in schwab_tickers_by_acct:
            if ticker not in schwab_tickers_by_acct[acct_key]:
                # Was tracked under this Schwab account, no longer present
                summary["removed_positions"].append((ticker, acct_key))
                del universe["cost_basis"][ticker]
                # Also remove from that account's current_holdings
                acct = universe.get("accounts", {}).get(acct_key, {})
                if acct.get("current_holdings") and ticker in acct["current_holdings"]:
                    acct["current_holdings"].remove(ticker)

    # ─── ADD/UPDATE positions Schwab currently reports ───
    for acct_hash, data in holdings.items():
        acct_key = hash_to_key.get(acct_hash, f"unknown_{acct_hash[:8]}")
        cb_dict = data.get("cost_basis", {})
        if not cb_dict:
            continue
        summary["accounts"] += 1

        account_holdings = (universe.get("accounts", {}).get(acct_key, {})
                                                       .get("current_holdings") or [])

        for ticker, info in cb_dict.items():
            summary["positions"] += 1
            summary["total_market_value"]   += info["market_value"]
            summary["total_cost_basis"]      += info["total_cost"]
            summary["total_unrealized_pl"]   += info["unrealized_pl"]

            universe["cost_basis"][ticker] = {
                "shares":      info["shares"],
                "avg_cost":    info["avg_cost"],
                "total_cost":  info["total_cost"],
                "account":     acct_key,
                "last_synced": datetime.now().strftime("%Y-%m-%d"),
            }

            if ticker not in account_holdings:
                summary["new_positions"].append((ticker, acct_key))

    if dry_run:
        return summary

    # Write back
    with open(universe_yaml_path, "w") as f:
        yaml.safe_dump(universe, f, sort_keys=False, default_flow_style=False, width=120)

    return summary


def print_holdings_summary() -> None:
    """Print a human-readable summary of all Schwab accounts."""
    holdings = get_schwab_holdings()
    if not holdings:
        print("No Schwab accounts returned (check auth or .env).")
        return

    for acct_hash, data in holdings.items():
        print(f"\n--- Account ...{data['account_number_masked']} ({data['account_type']}) ---")
        print(f"  Total value: ${data['total_value']:,.2f}  |  Cash: ${data['cash']:,.2f}")
        if data["positions"]:
            for ticker, shares in sorted(data["positions"].items()):
                print(f"  {ticker:<8} {shares:.4g} shares")
        else:
            print("  (no equity positions)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Schwab API client")
    parser.add_argument("--auth",    action="store_true", help="Run OAuth flow (first-time setup)")
    parser.add_argument("--status",  action="store_true", help="Print holdings summary")
    parser.add_argument("--sync-cost-basis", action="store_true",
                        help="Pull cost basis from Schwab and write to universe.yaml")
    parser.add_argument("--map", action="store_true",
                        help="Print account_number → hash mapping")
    args = parser.parse_args()

    if args.auth:
        do_auth_flow()
    elif args.status:
        print_holdings_summary()
    elif args.map:
        for h in (get_account_hashes() or {}).items():
            num, hsh = h
            print(f"  ...{num[-3:]}  →  {hsh[:8]}...{hsh[-4:]}")
    elif getattr(args, "sync_cost_basis", False):
        print("Pulling cost basis from Schwab...")
        summary = import_cost_basis_to_yaml()
        if "error" in summary:
            print(f"  Error: {summary['error']}")
        else:
            print(f"  ✓ Synced {summary['positions']} positions across {summary['accounts']} accounts")
            print(f"  Total market value: ${summary['total_market_value']:,.2f}")
            print(f"  Total cost basis:   ${summary['total_cost_basis']:,.2f}")
            print(f"  Unrealized P&L:     ${summary['total_unrealized_pl']:+,.2f}")
            if summary["new_positions"]:
                print(f"  New positions found: {summary['new_positions']}")
            print(f"  Written to universe.yaml::cost_basis")
    else:
        parser.print_help()
