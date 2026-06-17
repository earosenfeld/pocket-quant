"""
Cost basis tracking — unlocks real P&L, tax-loss harvesting (TLH),
and proper position sizing for sells.

Storage: a separate `cost_basis` section in universe.yaml (opt-in).
Tickers without cost basis data still work everywhere else; this module
just enriches them where data is available.

Schema:
  cost_basis:
    PLTR:
      shares: 55
      cost_per_share: 18.50
      purchase_date: 2024-08-15  # ISO format, used for wash-sale check
      account: sofi_invest        # account key (must match universe.accounts)

Capabilities:
  - Per-position unrealized P&L (current vs cost)
  - Total portfolio P&L (where cost basis is known)
  - TLH candidates (down >threshold + held >30 days for short-term loss
    harvesting, or specifically long-term losses)
  - Wash-sale awareness: don't buy the same ticker within 30 days of selling
"""

import json
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Substantially identical security groups for IRS wash-sale purposes.
# Selling a loss position and buying anything in the same group within 30 days
# triggers wash-sale disallowance.
_SUBSTANTIALLY_IDENTICAL: list[frozenset] = [
    frozenset({"SPY", "IVV", "VOO"}),   # S&P 500 trackers
    frozenset({"QQQ", "QQQM"}),          # Nasdaq-100 trackers
]

# Suggested 30-day replacement ETF per ticker (correlated but NOT substantially identical).
# The replacement gives sector exposure while avoiding the wash-sale window.
_REPLACEMENT_ETF: dict[str, str] = {
    # Tech / growth
    "PLTR": "QQQ", "NVDA": "SMH", "AMD": "SMH", "INTC": "SOXX",
    "TSLA": "QQQ", "META": "QQQ", "GOOGL": "QQQ", "AMZN": "QQQ",
    "SHOP": "QQQ", "PTON": "QQQ", "ZM": "QQQ", "PINS": "QQQ",
    "SMTC": "SOXX", "POET": "SOXX", "PATH": "QQQ",
    # China / EM
    "BABA": "EEM", "JD": "EEM", "NIO": "EEM", "BAYRY": "EWG",
    # Healthcare / biotech
    "JNJ": "XLV", "CVS": "XLV", "ILMN": "XBI", "INO": "XBI",
    "SYRE": "XBI", "EDIT": "XBI", "TDOC": "XLV",
    # Financials
    "BAC": "XLF", "USB": "XLF", "PYPL": "XLK",
    # Industrials
    "BA": "XLI", "MMM": "XLI",
    # Consumer
    "DIS": "XLY", "DG": "XLP", "TSN": "XLP",
    # Telecom / media
    "T": "XLC", "WBD": "XLC",
}
_DEFAULT_REPLACEMENT = "IVV"   # broad S&P 500 fallback

# Account keys that are taxable (TLH only applies here — no tax benefit in IRAs)
_TAXABLE_ACCOUNT_KEYS = {"brokerage", "sofi_invest"}


@dataclass
class PositionPL:
    ticker: str
    account: str
    shares: float
    cost_per_share: float
    cost_basis_total: float
    purchase_date: str
    days_held: int
    current_price: float
    current_value: float
    unrealized_pl: float
    unrealized_pct: float
    holding_period: str   # "SHORT_TERM" or "LONG_TERM" or "UNKNOWN"


def _holding_period(days: int) -> str:
    if days < 0:
        return "UNKNOWN"
    if days >= 365:
        return "LONG_TERM"
    return "SHORT_TERM"


def compute_position_pl(universe: dict, current_prices: dict[str, float]) -> list[PositionPL]:
    """
    Compute P&L for every position in cost_basis section.
    current_prices: dict of {ticker: latest close price}.
    Returns list of PositionPL, one per ticker with cost basis data.
    """
    cost_basis = universe.get("cost_basis", {}) or {}
    today = datetime.today().date()
    out: list[PositionPL] = []

    for ticker, info in cost_basis.items():
        try:
            shares = float(info.get("shares", 0))
            cost_per = float(info.get("cost_per_share", 0))
            account = info.get("account", "unknown")
            purchase_date = info.get("purchase_date", "")
            try:
                pd_date = datetime.strptime(purchase_date, "%Y-%m-%d").date()
                days_held = (today - pd_date).days
            except Exception:
                days_held = -1

            current_price = float(current_prices.get(ticker, 0))
            if current_price <= 0:
                continue

            cost_total = shares * cost_per
            current_value = shares * current_price
            pl = current_value - cost_total
            pl_pct = (pl / cost_total * 100) if cost_total > 0 else 0.0

            out.append(PositionPL(
                ticker=ticker,
                account=account,
                shares=shares,
                cost_per_share=cost_per,
                cost_basis_total=round(cost_total, 2),
                purchase_date=purchase_date,
                days_held=days_held,
                current_price=round(current_price, 2),
                current_value=round(current_value, 2),
                unrealized_pl=round(pl, 2),
                unrealized_pct=round(pl_pct, 2),
                holding_period=_holding_period(days_held),
            ))
        except Exception as e:
            logger.warning("cost basis compute failed for %s: %s", ticker, e)
            continue

    return out


def find_tlh_candidates(positions: list[PositionPL],
                        loss_threshold_pct: float = -10.0,
                        min_days_held: int = 30) -> list[PositionPL]:
    """
    Tax-loss harvest candidates:
      - Down at least loss_threshold_pct
      - Held at least min_days_held (avoid wash-sale conflict with recent buys)
    Sorted by largest loss first (highest TLH benefit).
    """
    candidates = [p for p in positions
                  if p.unrealized_pct <= loss_threshold_pct
                  and p.days_held >= min_days_held]
    return sorted(candidates, key=lambda p: p.unrealized_pct)


@dataclass
class TLHCandidate:
    ticker: str
    account: str
    account_key: str
    shares: float
    cost_per_share: float
    current_price: float
    unrealized_loss_dollars: float   # negative
    unrealized_loss_pct: float       # negative (e.g. -8.5 means -8.5%)
    wash_sale_safe: bool             # False = risk detected
    suggested_replacement: str


def tax_loss_harvest_candidates(
    universe: dict,
    current_prices: dict[str, float],
    loss_threshold_pct: float = -5.0,
    min_loss_dollars: float = 200.0,
) -> list[TLHCandidate]:
    """
    Return taxable-account TLH candidates ranked by largest absolute loss.

    Criteria:
      - Position is in a TAXABLE account (brokerage or sofi_invest)
      - Unrealized loss >= loss_threshold_pct (default -5%)
      - Absolute unrealized loss >= min_loss_dollars (default $200)

    wash_sale_safe is always True here; callers should update it using
    check_wash_sale_risk() after loading recent order history.
    """
    cost_basis_map = universe.get("cost_basis", {}) or {}
    accounts = universe.get("accounts", {}) or {}
    candidates: list[TLHCandidate] = []

    for ticker, cb_info in cost_basis_map.items():
        if not isinstance(cb_info, dict):
            continue
        account_key = cb_info.get("account", "")
        if account_key not in _TAXABLE_ACCOUNT_KEYS:
            continue

        shares = float(cb_info.get("shares", 0))
        # Support both field names: avg_cost (Schwab sync schema) and cost_per_share (manual schema)
        cost_per = float(cb_info.get("avg_cost") or cb_info.get("cost_per_share") or 0)
        if shares <= 0 or cost_per <= 0:
            continue

        current_price = float(current_prices.get(ticker, 0))
        if current_price <= 0:
            continue

        cost_total = shares * cost_per
        current_value = shares * current_price
        pl = current_value - cost_total
        pl_pct = (pl / cost_total * 100) if cost_total > 0 else 0.0

        if pl_pct > loss_threshold_pct or abs(pl) < min_loss_dollars:
            continue

        account_label = accounts.get(account_key, {}).get("label", account_key)
        replacement = _REPLACEMENT_ETF.get(ticker, _DEFAULT_REPLACEMENT)

        candidates.append(TLHCandidate(
            ticker=ticker,
            account=account_label,
            account_key=account_key,
            shares=shares,
            cost_per_share=round(cost_per, 4),
            current_price=round(current_price, 2),
            unrealized_loss_dollars=round(pl, 2),
            unrealized_loss_pct=round(pl_pct, 2),
            wash_sale_safe=True,
            suggested_replacement=replacement,
        ))

    candidates.sort(key=lambda c: c.unrealized_loss_dollars)
    return candidates


def check_wash_sale_risk(ticker: str, recent_orders: list[dict]) -> bool:
    """
    Return True if selling ticker now would trigger IRS wash-sale disallowance.

    Wash-sale risk exists when the same ticker OR a substantially identical
    security (SPY/IVV/VOO are equivalent; QQQ/QQQM are equivalent) was BOUGHT
    within the provided recent_orders list.

    recent_orders should already be filtered to the past 30 days via load_recent_orders().
    """
    target = ticker.upper()
    wash_set = {target}
    for group in _SUBSTANTIALLY_IDENTICAL:
        if target in group:
            wash_set |= group

    for order in recent_orders:
        action = (order.get("action") or "").upper()
        symbol = (order.get("symbol") or "").upper()
        if action == "BUY" and symbol in wash_set:
            return True
    return False


def load_recent_orders(
    order_history_path: str | Path = "output/order_history.json",
    lookback_days: int = 30,
) -> list[dict]:
    """Return orders from order_history.json placed within the last lookback_days."""
    path = Path(order_history_path)
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            orders = json.load(f)
        if not isinstance(orders, list):
            return []
        cutoff = datetime.now() - timedelta(days=lookback_days)
        recent = []
        for o in orders:
            ts_str = o.get("timestamp") or ""
            try:
                ts = datetime.fromisoformat(ts_str)
                if ts >= cutoff:
                    recent.append(o)
            except Exception:
                continue
        return recent
    except Exception as e:
        logger.warning("load_recent_orders failed: %s", e)
        return []


def portfolio_pl_summary(positions: list[PositionPL]) -> dict:
    """Aggregate P&L across all known-cost-basis positions."""
    if not positions:
        return {
            "total_cost_basis": 0.0, "total_current_value": 0.0,
            "total_unrealized_pl": 0.0, "total_unrealized_pct": 0.0,
            "n_winners": 0, "n_losers": 0, "n_positions": 0,
            "biggest_winner": None, "biggest_loser": None,
        }
    total_cb = sum(p.cost_basis_total for p in positions)
    total_cv = sum(p.current_value for p in positions)
    total_pl = total_cv - total_cb
    total_pct = (total_pl / total_cb * 100) if total_cb > 0 else 0.0
    winners = [p for p in positions if p.unrealized_pl > 0]
    losers = [p for p in positions if p.unrealized_pl < 0]
    biggest_winner = max(winners, key=lambda p: p.unrealized_pct) if winners else None
    biggest_loser = min(losers, key=lambda p: p.unrealized_pct) if losers else None

    return {
        "total_cost_basis": round(total_cb, 2),
        "total_current_value": round(total_cv, 2),
        "total_unrealized_pl": round(total_pl, 2),
        "total_unrealized_pct": round(total_pct, 2),
        "n_winners": len(winners),
        "n_losers": len(losers),
        "n_positions": len(positions),
        "biggest_winner": asdict(biggest_winner) if biggest_winner else None,
        "biggest_loser": asdict(biggest_loser) if biggest_loser else None,
    }


def positions_missing_cost_basis(universe: dict) -> list[tuple[str, str]]:
    """
    Return [(ticker, account_label), ...] for held positions WITHOUT cost basis.
    Lets the dashboard prompt for missing data.
    """
    cost_basis = universe.get("cost_basis", {}) or {}
    missing = []
    for acct_key, acct in universe.get("accounts", {}).items():
        for ticker in acct.get("current_holdings", []):
            if ticker not in cost_basis:
                missing.append((ticker, acct.get("label", acct_key)))
    return missing


def add_cost_basis(universe_yaml_path: str, ticker: str, shares: float,
                   cost_per_share: float, purchase_date: str, account: str) -> None:
    """Add or update a cost basis entry in universe.yaml."""
    import yaml
    with open(universe_yaml_path) as f:
        data = yaml.safe_load(f)
    if "cost_basis" not in data or data["cost_basis"] is None:
        data["cost_basis"] = {}
    data["cost_basis"][ticker.upper()] = {
        "shares": float(shares),
        "cost_per_share": float(cost_per_share),
        "purchase_date": purchase_date,
        "account": account,
    }
    with open(universe_yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import yaml
    with open("universe.yaml") as f:
        u = yaml.safe_load(f)

    cost_basis = u.get("cost_basis") or {}
    if not cost_basis:
        print("No cost_basis section in universe.yaml.")
        print("Add positions via the dashboard 'Add Cost Basis' form, or edit universe.yaml directly.")
        print()
        print("Held positions missing cost basis:")
        for t, label in positions_missing_cost_basis(u)[:15]:
            print(f"  {t:8s}  {label}")
        sys.exit(0)

    # Fetch current prices
    from data_pipeline import fetch_ohlcv
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=10)).strftime("%Y-%m-%d")
    prices = {}
    for ticker in cost_basis:
        df = fetch_ohlcv(ticker, start, end)
        if df is not None and not df.empty:
            prices[ticker] = float(df["Close"].iloc[-1])

    positions = compute_position_pl(u, prices)
    summary = portfolio_pl_summary(positions)

    print("=" * 70)
    print("PORTFOLIO P&L (positions with known cost basis)")
    print("=" * 70)
    print(f"Cost basis total:    ${summary['total_cost_basis']:>12,.0f}")
    print(f"Current value:       ${summary['total_current_value']:>12,.0f}")
    print(f"Unrealized P&L:      ${summary['total_unrealized_pl']:>+12,.0f}  ({summary['total_unrealized_pct']:+.1f}%)")
    print(f"Positions:           {summary['n_positions']} ({summary['n_winners']} winners, {summary['n_losers']} losers)")
    print()
    if summary["biggest_winner"]:
        bw = summary["biggest_winner"]
        print(f"Biggest winner: {bw['ticker']:6s}  {bw['unrealized_pct']:+.1f}%  (+${bw['unrealized_pl']:,.0f})")
    if summary["biggest_loser"]:
        bl = summary["biggest_loser"]
        print(f"Biggest loser:  {bl['ticker']:6s}  {bl['unrealized_pct']:+.1f}%  (${bl['unrealized_pl']:,.0f})")

    tlh = find_tlh_candidates(positions)
    if tlh:
        print()
        print("TLH candidates (down >10%, held >30 days):")
        for p in tlh:
            print(f"  {p.ticker:6s}  {p.unrealized_pct:+.1f}%  (${p.unrealized_pl:,.0f})  "
                  f"{p.holding_period}  ({p.days_held}d held)")
