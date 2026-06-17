"""
Recommended portfolio allocation given current crash risk regime.

Translates the abstract crash risk score (0-100) into a concrete
target allocation: equity / bonds / cash / hedge.

Based on Bridgewater All-Weather framework + crash-risk-driven tilts:
  LOW risk        → 75/15/5/5   (heavy equity)
  MODERATE        → 65/20/10/5
  ELEVATED        → 55/25/15/5
  HIGH            → 40/30/20/10 (defensive tilt)
  CRITICAL        → 25/35/30/10 (cash-heavy)

Compares to user's CURRENT allocation across all accounts + HYSA cash to
identify drift.

Glide-path targets (glide_targets) use a refined band definition with
10-point hysteresis zones centered on each boundary to prevent snap-to-band
churn when crash score crosses a threshold by a single point.
"""

import logging
from dataclasses import dataclass, asdict
from typing import Optional

logger = logging.getLogger(__name__)


# Target allocations by crash risk band
TARGETS_BY_BAND = {
    "LOW":      {"equity": 0.75, "bonds": 0.15, "cash": 0.05, "hedge": 0.05},
    "MODERATE": {"equity": 0.65, "bonds": 0.20, "cash": 0.10, "hedge": 0.05},
    "ELEVATED": {"equity": 0.55, "bonds": 0.25, "cash": 0.15, "hedge": 0.05},
    "HIGH":     {"equity": 0.40, "bonds": 0.30, "cash": 0.20, "hedge": 0.10},
    "CRITICAL": {"equity": 0.25, "bonds": 0.35, "cash": 0.30, "hedge": 0.10},
}

# Glide-path band targets — more defensive than the legacy step-function above.
# These are used exclusively by glide_targets() / rebalance_deltas().
GLIDE_TARGETS_BY_BAND = {
    "LOW":      {"equity": 0.80, "bonds": 0.10, "cash": 0.05, "hedge": 0.05},
    "MODERATE": {"equity": 0.65, "bonds": 0.20, "cash": 0.10, "hedge": 0.05},
    "ELEVATED": {"equity": 0.45, "bonds": 0.25, "cash": 0.20, "hedge": 0.10},
    "HIGH":     {"equity": 0.25, "bonds": 0.30, "cash": 0.30, "hedge": 0.15},
    "CRITICAL": {"equity": 0.10, "bonds": 0.35, "cash": 0.35, "hedge": 0.20},
}
_GLIDE_BAND_ORDER = ["LOW", "MODERATE", "ELEVATED", "HIGH", "CRITICAL"]
# Score thresholds where bands change (lower bound of the NEXT band).
_GLIDE_BOUNDARIES = [30, 50, 70, 85]

# Tickers that count as "bonds"
BOND_TICKERS = {"BND", "AGG", "TLT", "BIL", "IEI", "HYG", "VTEB"}
HEDGE_TICKERS = {"GLD", "GLDM", "SLV"}


@dataclass
class AllocationFinding:
    band: str
    target_equity_pct: float
    target_bonds_pct: float
    target_cash_pct: float
    target_hedge_pct: float
    actual_equity_pct: float
    actual_bonds_pct: float
    actual_cash_pct: float
    actual_hedge_pct: float
    actions: list[str]


def _crash_band(score: float) -> str:
    if score >= 85: return "CRITICAL"
    if score >= 70: return "HIGH"
    if score >= 50: return "ELEVATED"
    if score >= 25: return "MODERATE"
    return "LOW"


def _classify_ticker(ticker: str) -> str:
    """Classify ticker into equity/bonds/hedge."""
    if ticker in BOND_TICKERS:
        return "bonds"
    if ticker in HEDGE_TICKERS:
        return "hedge"
    return "equity"


def compute_allocation(universe: dict, crash_score: float) -> AllocationFinding:
    """Compute current vs target allocation."""
    band = _crash_band(crash_score)
    targets = TARGETS_BY_BAND[band]

    # Account for cash — HYSA dry powder
    dp = universe.get("dry_powder", {})
    cash_total = float(dp.get("ufb_savings", 0)) + float(dp.get("sofi_savings", 0))

    # Categorize each account's invested capital by holdings (rough split: assume each
    # holding contributes equal share of account capital — this is approximate but
    # works without per-position dollar amounts)
    equity_total = 0.0
    bonds_total = 0.0
    hedge_total = 0.0
    for acct in universe.get("accounts", {}).values():
        cap = float(acct.get("capital", 0))
        holdings = acct.get("current_holdings", [])
        if not holdings:
            equity_total += cap   # unallocated cash inside account counts as equity-bound
            continue
        per_position = cap / len(holdings)
        for ticker in holdings:
            cat = _classify_ticker(ticker)
            if cat == "bonds":
                bonds_total += per_position
            elif cat == "hedge":
                hedge_total += per_position
            else:
                equity_total += per_position

    grand_total = equity_total + bonds_total + hedge_total + cash_total
    if grand_total <= 0:
        return AllocationFinding(
            band=band, target_equity_pct=targets["equity"]*100,
            target_bonds_pct=targets["bonds"]*100,
            target_cash_pct=targets["cash"]*100,
            target_hedge_pct=targets["hedge"]*100,
            actual_equity_pct=0, actual_bonds_pct=0,
            actual_cash_pct=0, actual_hedge_pct=0,
            actions=["No portfolio data."],
        )

    actual_eq = equity_total / grand_total * 100
    actual_bd = bonds_total / grand_total * 100
    actual_cs = cash_total / grand_total * 100
    actual_hd = hedge_total / grand_total * 100

    # Generate actions for material drifts (>=5pp from target)
    actions = []
    eq_drift = actual_eq - targets["equity"] * 100
    bd_drift = actual_bd - targets["bonds"] * 100
    cs_drift = actual_cs - targets["cash"] * 100
    hd_drift = actual_hd - targets["hedge"] * 100

    if eq_drift > 10:
        actions.append(f"⚠️ Equity {actual_eq:.0f}% vs target {targets['equity']*100:.0f}% — overexposed for {band} regime.")
    elif eq_drift < -10:
        actions.append(f"📉 Equity {actual_eq:.0f}% vs target {targets['equity']*100:.0f}% — under-deployed; consider increasing.")

    if bd_drift < -8:
        actions.append(f"📊 Bonds only {actual_bd:.0f}% vs target {targets['bonds']*100:.0f}% — add BND/TLT for hedge.")

    if hd_drift < -3 and band in ("HIGH", "CRITICAL"):
        actions.append(f"🛡️ Hedge only {actual_hd:.0f}% vs target {targets['hedge']*100:.0f}% — add GLD given {band} regime.")

    if cs_drift > 15:
        actions.append(f"💵 Cash {actual_cs:.0f}% vs target {targets['cash']*100:.0f}% — significant cash drag; deploy gradually.")
    elif cs_drift < -8 and band in ("ELEVATED", "HIGH", "CRITICAL"):
        actions.append(f"🚨 Cash only {actual_cs:.0f}% vs target {targets['cash']*100:.0f}% — build buffer for {band} regime.")

    if not actions:
        actions.append(f"✓ Allocation broadly aligned with {band} regime targets.")

    return AllocationFinding(
        band=band,
        target_equity_pct=round(targets["equity"]*100, 1),
        target_bonds_pct=round(targets["bonds"]*100, 1),
        target_cash_pct=round(targets["cash"]*100, 1),
        target_hedge_pct=round(targets["hedge"]*100, 1),
        actual_equity_pct=round(actual_eq, 1),
        actual_bonds_pct=round(actual_bd, 1),
        actual_cash_pct=round(actual_cs, 1),
        actual_hedge_pct=round(actual_hd, 1),
        actions=actions,
    )


def glide_targets(crash_score: float, transition_width: float = 10.0) -> dict:
    """Return interpolated allocation targets using a soft glide path.

    Within ±transition_width/2 of each band boundary the result is a linear
    blend of the two adjacent bands.  Outside any transition zone the pure band
    target is returned.  The returned dict always sums to 1.0.

    Boundaries: LOW|MODERATE=30, MODERATE|ELEVATED=50,
                ELEVATED|HIGH=70, HIGH|CRITICAL=85.
    """
    half_w = transition_width / 2.0
    for i, boundary in enumerate(_GLIDE_BOUNDARIES):
        dist = crash_score - boundary
        if -half_w <= dist <= half_w:
            # t=0 → lower band, t=1 → upper band
            t = (crash_score - (boundary - half_w)) / transition_width
            t = max(0.0, min(1.0, t))
            lower = GLIDE_TARGETS_BY_BAND[_GLIDE_BAND_ORDER[i]]
            upper = GLIDE_TARGETS_BY_BAND[_GLIDE_BAND_ORDER[i + 1]]
            blended = {k: (1.0 - t) * lower[k] + t * upper[k] for k in lower}
            # Renormalise to absorb floating-point residual
            total = sum(blended.values())
            return {k: v / total for k, v in blended.items()}

    # Pure band — no transition
    if crash_score >= 85:
        band = "CRITICAL"
    elif crash_score >= 70:
        band = "HIGH"
    elif crash_score >= 50:
        band = "ELEVATED"
    elif crash_score >= 30:
        band = "MODERATE"
    else:
        band = "LOW"
    return dict(GLIDE_TARGETS_BY_BAND[band])


def rebalance_deltas(
    current_allocation: dict,
    target_allocation: dict,
    total_portfolio_value: float,
    min_delta_pct: float = 0.03,
) -> dict:
    """Compute dollar moves needed to hit glide-path targets.

    Args:
        current_allocation: {asset: fraction} e.g. {"equity": 0.72, ...}
        target_allocation:  {asset: fraction} from glide_targets()
        total_portfolio_value: total portfolio $ value
        min_delta_pct: ignore deltas smaller than this fraction (hysteresis)

    Returns:
        {asset: dollars_to_move} — positive = buy, negative = sell.
        Assets with |delta| < min_delta_pct are omitted.
    """
    deltas: dict = {}
    for asset in ["equity", "bonds", "cash", "hedge"]:
        current_frac = current_allocation.get(asset, 0.0)
        target_frac = target_allocation.get(asset, 0.0)
        delta_frac = target_frac - current_frac
        if abs(delta_frac) >= min_delta_pct:
            deltas[asset] = round(delta_frac * total_portfolio_value, 2)
    return deltas


if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import yaml, json
    with open("universe.yaml") as f:
        u = yaml.safe_load(f)
    # Use latest cached crash score
    from pathlib import Path
    files = sorted(Path("output").glob("signals_*.json"), reverse=True)
    if files:
        latest = json.load(open(files[0]))
        cr = latest.get("market_health", {}).get("crash_risk_score", 50)
    else:
        cr = 50
    f = compute_allocation(u, cr)
    print()
    print("=" * 60)
    print(f"ALLOCATION ANALYSIS — Crash risk: {cr:.0f} ({f.band})")
    print("=" * 60)
    print(f"{'Bucket':<10}{'Current':<12}{'Target':<12}{'Drift'}")
    print(f"{'Equity':<10}{f.actual_equity_pct:>5.1f}%      {f.target_equity_pct:>5.1f}%      {f.actual_equity_pct - f.target_equity_pct:+5.1f}pp")
    print(f"{'Bonds':<10}{f.actual_bonds_pct:>5.1f}%      {f.target_bonds_pct:>5.1f}%      {f.actual_bonds_pct - f.target_bonds_pct:+5.1f}pp")
    print(f"{'Hedge':<10}{f.actual_hedge_pct:>5.1f}%      {f.target_hedge_pct:>5.1f}%      {f.actual_hedge_pct - f.target_hedge_pct:+5.1f}pp")
    print(f"{'Cash':<10}{f.actual_cash_pct:>5.1f}%      {f.target_cash_pct:>5.1f}%      {f.actual_cash_pct - f.target_cash_pct:+5.1f}pp")
    print()
    print("Actions:")
    for a in f.actions:
        print(f"  {a}")
