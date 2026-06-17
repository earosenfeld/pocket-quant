"""
Asset Location Audit — flags suboptimal placements across tax-advantaged
and taxable accounts.

Based on Morningstar/Vanguard/BlackRock research showing ~30bps/yr free
performance lift from proper asset location, no risk change required.

Rules of thumb (well-validated):
  - ROTH IRA      → highest expected growth (small caps, EM, growth equity, AI)
  - TRAD/ROLL IRA → bonds, REITs, high-dividend, ordinary-income generators
  - TAXABLE       → broad index funds (low turnover), qualified-dividend stocks
  - INHERITED IRA → conservative (RMDs apply); bonds, defensive equity
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Asset class taxonomy. Each ticker maps to one class.
# Used to determine optimal account placement.
TICKER_CLASS: dict[str, str] = {
    # --- Bonds (fixed income) — best in tax-deferred IRA ---
    "BND": "BOND", "AGG": "BOND", "TLT": "BOND", "IEI": "BOND",
    "BIL": "BOND", "HYG": "BOND", "VTEB": "MUNI",

    # --- High-growth individual equities (no dividend, high upside) — best in Roth ---
    "PLTR": "HIGH_GROWTH", "TSLA": "HIGH_GROWTH", "NVDA": "HIGH_GROWTH",
    "AMD": "HIGH_GROWTH", "SHOP": "HIGH_GROWTH", "RBLX": "HIGH_GROWTH",
    "COIN": "HIGH_GROWTH", "HOOD": "HIGH_GROWTH", "U": "HIGH_GROWTH",
    "RKLB": "HIGH_GROWTH", "ARKK": "HIGH_GROWTH", "EDIT": "HIGH_GROWTH",
    "INO": "HIGH_GROWTH", "TDOC": "HIGH_GROWTH", "PATH": "HIGH_GROWTH",
    "PSKY": "HIGH_GROWTH", "POET": "HIGH_GROWTH", "SYRE": "HIGH_GROWTH",
    "PTON": "HIGH_GROWTH", "NIO": "HIGH_GROWTH", "PINS": "HIGH_GROWTH",
    "ZM": "HIGH_GROWTH", "WBD": "HIGH_GROWTH", "BABA": "HIGH_GROWTH",
    "JD": "HIGH_GROWTH", "BAYRY": "HIGH_GROWTH", "ILMN": "HIGH_GROWTH",
    "SOFI": "HIGH_GROWTH", "SMTC": "HIGH_GROWTH",

    # --- Mega-cap quality — Roth-preferred but OK in taxable (low turnover) ---
    "MSFT": "MEGA_CAP", "GOOGL": "MEGA_CAP", "GOOG": "MEGA_CAP",
    "META": "MEGA_CAP", "AMZN": "MEGA_CAP", "AAPL": "MEGA_CAP",
    "AVGO": "MEGA_CAP", "ORCL": "MEGA_CAP", "CRM": "MEGA_CAP",

    # --- Growth ETFs — Roth-preferred ---
    "QQQ": "GROWTH_ETF", "VGT": "GROWTH_ETF", "SCHG": "GROWTH_ETF",
    "MGK": "GROWTH_ETF", "SMH": "GROWTH_ETF", "XLK": "GROWTH_ETF",
    "IWY": "GROWTH_ETF", "BOTZ": "GROWTH_ETF",

    # --- Broad market ETFs — taxable-OK (low turnover, qualified dividends) ---
    "VTI": "BROAD_ETF", "VOO": "BROAD_ETF", "SPY": "BROAD_ETF",
    "VXUS": "BROAD_ETF", "IEMG": "BROAD_ETF", "EEM": "BROAD_ETF",

    # --- Dividend-heavy ETFs — better in IRA (ordinary income) ---
    "SCHD": "DIVIDEND_ETF", "VYM": "DIVIDEND_ETF",

    # --- REITs — best in IRA (REIT dividends are non-qualified) ---
    "VNQ": "REIT", "SCHH": "REIT",

    # --- Defensive sectors — IRA-preferred ---
    "VPU": "DEFENSIVE", "XLP": "DEFENSIVE", "XLU": "DEFENSIVE",
    "JNJ": "DEFENSIVE_STOCK", "CVS": "DEFENSIVE_STOCK", "T": "DIVIDEND_STOCK",

    # --- Financials/Industrials/Etc — taxable OK ---
    "BAC": "VALUE", "USB": "VALUE", "MMM": "VALUE", "BA": "VALUE",
    "DG": "VALUE", "DIS": "VALUE", "TSN": "VALUE", "AAP": "VALUE",
    "PYPL": "VALUE", "INTC": "VALUE",

    # --- Hedges — IRA-preferred ---
    "GLD": "HEDGE", "GLDM": "HEDGE",

    # --- Mutual funds (often have ordinary distributions) — IRA-preferred ---
    "PRVMF": "MUTUAL_FUND",
}

# Optimal account type per asset class.
# OK_TAXABLE = either tax-advantaged OR taxable is fine.
# IRA_PREFERRED = better in IRA but not catastrophic in taxable.
# ROTH_OPTIMAL = best in Roth IRA (highest growth potential, tax-free).
# IRA_ONLY = strongly belongs in IRA (significant tax drag in taxable).
OPTIMAL_LOCATION: dict[str, str] = {
    "BOND":            "IRA_ONLY",         # ordinary-income interest
    "MUNI":            "OK_TAXABLE",       # tax-exempt interest
    "REIT":            "IRA_ONLY",         # non-qualified dividends
    "DIVIDEND_ETF":    "IRA_PREFERRED",
    "DIVIDEND_STOCK":  "IRA_PREFERRED",
    "DEFENSIVE":       "IRA_PREFERRED",
    "DEFENSIVE_STOCK": "IRA_PREFERRED",
    "MUTUAL_FUND":     "IRA_PREFERRED",    # often has cap-gains distributions
    "HIGH_GROWTH":     "ROTH_OPTIMAL",     # tax-free compounding wins big
    "GROWTH_ETF":      "ROTH_OPTIMAL",
    "MEGA_CAP":        "ROTH_OPTIMAL",
    "BROAD_ETF":       "OK_TAXABLE",       # qualified divs, low turnover
    "VALUE":           "OK_TAXABLE",       # qualified divs
    "HEDGE":           "IRA_PREFERRED",    # gold has tricky tax (collectibles rate)
}

# Account type taxonomy
ROTH_KEYS = {"roth_ira"}
TRAD_IRA_KEYS = {"rollover_ira", "inherited_ira"}
TAXABLE_KEYS = {"brokerage", "sofi_invest"}


@dataclass
class LocationFinding:
    ticker: str
    current_account: str
    asset_class: str
    optimal_location: str
    severity: str   # GOOD / SUBOPTIMAL / WRONG
    recommendation: str


def _classify_account(account_key: str) -> str:
    if account_key in ROTH_KEYS:
        return "ROTH"
    if account_key in TRAD_IRA_KEYS:
        return "TRAD_IRA"
    if account_key in TAXABLE_KEYS:
        return "TAXABLE"
    return "UNKNOWN"


def _severity_for(asset_class: str, current_acct_type: str) -> tuple[str, str]:
    """Return (severity, recommendation) for given asset class in given account type."""
    optimal = OPTIMAL_LOCATION.get(asset_class, "OK_TAXABLE")

    if optimal == "IRA_ONLY":
        if current_acct_type in ("TRAD_IRA", "ROTH"):
            return "GOOD", f"{asset_class} correctly in tax-advantaged account."
        else:
            return "WRONG", f"{asset_class} generates ordinary income — move to TRAD/Rollover IRA."

    if optimal == "ROTH_OPTIMAL":
        if current_acct_type == "ROTH":
            return "GOOD", "High-growth asset in Roth — tax-free compounding."
        elif current_acct_type == "TRAD_IRA":
            return "SUBOPTIMAL", "OK in IRA but Roth is better for high-growth — future contributions to Roth."
        else:
            return "WRONG", "High-growth asset in taxable — direct future contributions to Roth IRA."

    if optimal == "IRA_PREFERRED":
        if current_acct_type in ("TRAD_IRA", "ROTH"):
            return "GOOD", "Income-generating asset correctly in IRA."
        else:
            return "SUBOPTIMAL", "Better in IRA but acceptable in taxable. Direct future buys to IRA."

    if optimal == "OK_TAXABLE":
        return "GOOD", "Tax-efficient asset, fine in any account."

    return "GOOD", "OK"


def audit_portfolio(universe: dict) -> list[LocationFinding]:
    """Return a list of findings, one per ticker per account it appears in."""
    findings: list[LocationFinding] = []
    for acct_key, acct in universe.get("accounts", {}).items():
        acct_type = _classify_account(acct_key)
        for ticker in acct.get("current_holdings", []):
            asset_class = TICKER_CLASS.get(ticker, "UNKNOWN")
            optimal = OPTIMAL_LOCATION.get(asset_class, "OK_TAXABLE")
            severity, rec = _severity_for(asset_class, acct_type)
            findings.append(LocationFinding(
                ticker=ticker,
                current_account=acct.get("label", acct_key),
                asset_class=asset_class,
                optimal_location=optimal,
                severity=severity,
                recommendation=rec,
            ))
    return findings


def summarize_audit(findings: list[LocationFinding]) -> dict:
    counts = {"GOOD": 0, "SUBOPTIMAL": 0, "WRONG": 0}
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
    issues = [f for f in findings if f.severity in ("WRONG", "SUBOPTIMAL")]
    return {"counts": counts, "issues": issues}


# ── Estimated annual tax drag by asset class when mislocated in taxable ──────
# HIGH_GROWTH: misses Roth tax-free compounding (~20%/yr growth × ~6% tax-drag rate).
# BOND/REIT: ordinary-income interest/dividends taxed at marginal rate vs 0% in IRA.
_TAX_DRAG: dict[str, float] = {
    "HIGH_GROWTH":     0.012,
    "GROWTH_ETF":      0.010,
    "MEGA_CAP":        0.008,
    "BOND":            0.015,
    "MUNI":            0.000,
    "REIT":            0.014,
    "DIVIDEND_ETF":    0.009,
    "DIVIDEND_STOCK":  0.007,
    "DEFENSIVE":       0.006,
    "DEFENSIVE_STOCK": 0.005,
    "MUTUAL_FUND":     0.008,
    "HEDGE":           0.006,
    "BROAD_ETF":       0.001,
    "VALUE":           0.003,
}

_ST_TAX_RATE = 0.35   # short-term cap gains — ordinary income (conservative top estimate)
_LT_TAX_RATE = 0.20   # long-term cap gains top rate


def _target_account_key(asset_class: str, accounts: dict) -> tuple[str, str] | tuple[None, None]:
    """Return (account_key, label) of the best target for this asset class."""
    optimal = OPTIMAL_LOCATION.get(asset_class, "OK_TAXABLE")
    if optimal == "ROTH_OPTIMAL":
        for k, v in accounts.items():
            if k in ROTH_KEYS:
                return k, v.get("label", k)
        for k, v in accounts.items():
            if k in TRAD_IRA_KEYS:
                return k, v.get("label", k)
    if optimal in ("IRA_ONLY", "IRA_PREFERRED"):
        for k, v in accounts.items():
            if k in TRAD_IRA_KEYS:
                return k, v.get("label", k)
        for k, v in accounts.items():
            if k in ROTH_KEYS:
                return k, v.get("label", k)
    return None, None


def compute_rebalance_actions(
    universe: dict,
    current_prices: dict[str, float] | None = None,
    recent_orders: list[dict] | None = None,
    monthly_budget: float = 2000.0,
) -> list[dict]:
    """
    Generate structured asset-location rebalancing actions for all misaligned positions.

    For each WRONG/SUBOPTIMAL position:
      REDIRECT_FUTURE_BUYS — always safe; next DCA contribution goes to target account.
      PARTIAL_TRANSFER — sell N shares from source (taxable), buy in target IRA.
        Only suggested when: source is taxable, target has capital > 0, and either
        the position is a gain OR wash-sale risk is clear.

    Returns list of action dicts sorted by alpha_estimate_per_year_dollars (highest first).
    Side-effect: writes output/asset_location_actions.json.
    """
    from cost_basis import check_wash_sale_risk

    if current_prices is None:
        current_prices = {}
    if recent_orders is None:
        recent_orders = []

    accounts = universe.get("accounts", {})
    cost_basis_map = universe.get("cost_basis", {}) or {}
    today = datetime.today().date()

    findings = audit_portfolio(universe)
    actions: list[dict] = []

    for finding in findings:
        if finding.severity == "GOOD":
            continue

        ticker = finding.ticker
        asset_class = finding.asset_class

        # Find the account key that holds this ticker with matching label
        source_key = None
        for acct_key, acct in accounts.items():
            if ticker in acct.get("current_holdings", []):
                if acct.get("label", acct_key) == finding.current_account:
                    source_key = acct_key
                    break
        if source_key is None:
            continue

        source_acct_type = _classify_account(source_key)
        target_key, target_label = _target_account_key(asset_class, accounts)
        if target_key is None:
            continue

        # Cost basis and price data
        cb = cost_basis_map.get(ticker)
        current_price = float(current_prices.get(ticker, 0.0))
        position_value = 0.0
        unrealized_pl: float | None = None
        holding_period = "UNKNOWN"
        days_held = -1
        shares_held = 0.0

        if cb:
            shares_held = float(cb.get("shares", 0))
            cost_per = float(cb.get("avg_cost") or cb.get("cost_per_share") or 0)
            purchase_date_str = cb.get("purchase_date", "")
            if purchase_date_str:
                try:
                    pd_date = datetime.strptime(purchase_date_str, "%Y-%m-%d").date()
                    days_held = (today - pd_date).days
                except Exception:
                    pass
            holding_period = "LONG_TERM" if days_held >= 365 else ("SHORT_TERM" if days_held >= 0 else "UNKNOWN")

            if current_price > 0 and cost_per > 0 and shares_held > 0:
                position_value = shares_held * current_price
                unrealized_pl = round(position_value - shares_held * cost_per, 2)

        # Alpha estimate: tax drag on position value (fall back to monthly_budget estimate)
        drag_rate = _TAX_DRAG.get(asset_class, 0.003)
        alpha_per_year = round((position_value if position_value > 0 else monthly_budget) * drag_rate, 2)

        # Determine PARTIAL_TRANSFER eligibility
        is_taxable_source = source_acct_type == "TAXABLE"
        target_capital = float(accounts.get(target_key, {}).get("capital", 0))
        has_target_capacity = target_capital > 0

        # Wash-sale: relevant only when selling a loss position in a taxable account
        selling_at_loss = unrealized_pl is not None and unrealized_pl < -50
        wash_sale_safe = True
        if is_taxable_source and selling_at_loss:
            if check_wash_sale_risk(ticker, recent_orders):
                wash_sale_safe = False
            # Also flag if bought within 30 days (purchase_date available but not in order_history)
            elif 0 <= days_held < 30:
                wash_sale_safe = False

        # Tax impact for taxable-source sells
        estimated_tax = 0.0
        if is_taxable_source and unrealized_pl is not None:
            if unrealized_pl > 0:
                rate = _LT_TAX_RATE if holding_period == "LONG_TERM" else _ST_TAX_RATE
                estimated_tax = round(unrealized_pl * rate, 2)
            elif unrealized_pl < 0:
                # Negative = tax benefit from harvesting the loss
                estimated_tax = round(unrealized_pl * _ST_TAX_RATE, 2)

        # Choose action type
        can_partial_transfer = (
            is_taxable_source
            and has_target_capacity
            and wash_sale_safe
        )

        if can_partial_transfer:
            action_type = "PARTIAL_TRANSFER"
            if shares_held > 0 and current_price > 0:
                shares_for_budget = monthly_budget / current_price
                suggested_shares: float | None = round(min(shares_held, max(1.0, shares_for_budget)), 4)
            else:
                suggested_shares = None
        else:
            action_type = "REDIRECT_FUTURE_BUYS"
            suggested_shares = None

        # Build notes
        notes_parts: list[str] = []
        if not wash_sale_safe:
            notes_parts.append(
                "Wash-sale risk: recently bought — wait 30d before selling at a loss."
            )
        if action_type == "PARTIAL_TRANSFER":
            if estimated_tax > 0:
                term = "LT" if holding_period == "LONG_TERM" else "ST"
                notes_parts.append(f"Est. {term} cap-gains tax on sale: ${estimated_tax:,.0f}.")
            elif estimated_tax < 0:
                notes_parts.append(
                    f"Selling at a loss (${abs(unrealized_pl or 0):,.0f}) — potential TLH benefit."
                )
        if not is_taxable_source:
            notes_parts.append("In IRA — redirect future contributions to correct IRA type.")
        if not has_target_capacity and is_taxable_source:
            notes_parts.append("Target account has no capital on record — redirect future DCA only.")
        notes_parts.append(finding.recommendation)

        actions.append({
            "action_type": action_type,
            "ticker": ticker,
            "source_account": finding.current_account,
            "source_account_key": source_key,
            "target_account": target_label,
            "target_account_key": target_key,
            "asset_class": asset_class,
            "severity": finding.severity,
            "shares": suggested_shares,
            "estimated_tax_impact_dollars": estimated_tax,
            "alpha_estimate_per_year_dollars": alpha_per_year,
            "wash_sale_safe": wash_sale_safe,
            "holding_period": holding_period,
            "unrealized_pl": unrealized_pl,
            "notes": " ".join(notes_parts),
        })

    actions.sort(key=lambda a: a["alpha_estimate_per_year_dollars"], reverse=True)

    _write_rebalance_actions(actions)
    return actions


def _write_rebalance_actions(actions: list[dict]) -> None:
    """Persist rebalance actions to output/asset_location_actions.json."""
    payload = {
        "generated_at": datetime.now().isoformat(),
        "action_count": len(actions),
        "actions": actions,
    }
    Path("output").mkdir(exist_ok=True)
    with open("output/asset_location_actions.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def load_rebalance_actions() -> list[dict]:
    """Load cached rebalance actions from output/asset_location_actions.json."""
    path = Path("output/asset_location_actions.json")
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("actions", [])
    except Exception as e:
        logger.warning("load_rebalance_actions failed: %s", e)
        return []


if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import yaml
    with open("universe.yaml") as f:
        universe = yaml.safe_load(f)
    findings = audit_portfolio(universe)
    summary = summarize_audit(findings)
    print(f"Audit: {summary['counts']}")
    print()
    if summary["issues"]:
        print("Issues:")
        for f in summary["issues"]:
            print(f"  [{f.severity:11s}] {f.ticker:6s}  in {f.current_account}  "
                  f"({f.asset_class} -> optimal: {f.optimal_location})")
            print(f"               -> {f.recommendation}")
