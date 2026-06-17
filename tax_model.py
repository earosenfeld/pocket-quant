"""
Tax model for taxable Brokerage activity.

Per audit Q14: "After-tax results for taxable Brokerage. Show estimated tax
drag from trims, short term gains, long term gains, dividends, bond interest,
gold collectible treatment, and tax loss harvesting."

This module estimates the federal + state tax drag on a taxable Brokerage.
It does NOT replace a CPA. It does NOT file taxes. It estimates impact of
proposed/actual trades so the dashboard can show "after-tax" numbers
alongside gross P/L.

⚠️ Limitations honestly documented:
  - Federal brackets are 2025 figures; state defaults to CA
  - Wash-sale detection is best-effort (within-account only; doesn't catch
    cross-account or spouse-account purchases)
  - NIIT applied uniformly above threshold; doesn't model investment vs ordinary
    income split exactly
  - Foreign withholding (e.g. ADR dividends from BABA, BAYRY) not modeled
  - Estimated taxes only — actual liability depends on full return

Inputs are explicit. Outputs are dicts that can be rendered in the dashboard
or attached to backtest results.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"

# ── Tax constants (2025 figures) ────────────────────────────────────────────

# Federal long-term capital gains brackets (single filer, 2025)
LTCG_BRACKETS_SINGLE_2025 = [
    (47025, 0.00),       # ≤ $47,025 → 0%
    (518900, 0.15),      # ≤ $518,900 → 15%
    (float("inf"), 0.20),# above → 20%
]
# Federal LTCG brackets — married filing jointly (MFJ), 2025
LTCG_BRACKETS_MFJ_2025 = [
    (94050, 0.00),
    (583750, 0.15),
    (float("inf"), 0.20),
]
# Federal ordinary income brackets, 2025 (used for STCG + bond interest + non-qualified div)
ORDINARY_BRACKETS_SINGLE_2025 = [
    (11600, 0.10), (47150, 0.12), (100525, 0.22), (191950, 0.24),
    (243725, 0.32), (609350, 0.35), (float("inf"), 0.37),
]
ORDINARY_BRACKETS_MFJ_2025 = [
    (23200, 0.10), (94300, 0.12), (201050, 0.22), (383900, 0.24),
    (487450, 0.32), (731200, 0.35), (float("inf"), 0.37),
]
# NIIT (Net Investment Income Tax) — 3.8% above MAGI threshold
NIIT_RATE = 0.038
NIIT_THRESHOLD_SINGLE = 200_000
NIIT_THRESHOLD_MFJ = 250_000

# Collectibles tax rate (gold ETFs treated as collectibles): 28% federal max LTCG
COLLECTIBLES_LTCG_MAX = 0.28
GOLD_ETFS = {"GLD", "IAU", "SGOL", "GLDM", "PHYS", "PSLV", "BAR"}

# CA state tax — capital gains taxed as ordinary income
CA_BRACKETS_SINGLE = [
    (10412, 0.01), (24684, 0.02), (38959, 0.04), (54081, 0.06),
    (68350, 0.08), (349137, 0.093), (418961, 0.103), (698271, 0.113),
    (float("inf"), 0.123),
]
CA_BRACKETS_MFJ = [
    (20824, 0.01), (49368, 0.02), (77918, 0.04), (108162, 0.06),
    (136700, 0.08), (698274, 0.093), (837922, 0.103), (1396542, 0.113),
    (float("inf"), 0.123),
]

# Wash sale window
WASH_SALE_DAYS = 30


# ── Tax profile (configurable per user) ─────────────────────────────────────

@dataclass
class TaxProfile:
    filing_status: str = "single"        # "single" or "mfj"
    state: str = "CA"
    estimated_agi: float = 200_000        # used for bracket lookup; defaults to mid bracket
    # Optional overrides — set these if user wants to use specific brackets
    ltcg_rate_override: Optional[float] = None
    stcg_rate_override: Optional[float] = None
    state_rate_override: Optional[float] = None


def _bracket_rate(income: float, brackets: list[tuple[float, float]]) -> float:
    """Return marginal rate for income at top of given brackets."""
    for cap, rate in brackets:
        if income <= cap:
            return rate
    return brackets[-1][1]


def _effective_ltcg_rate(profile: TaxProfile) -> float:
    if profile.ltcg_rate_override is not None:
        return profile.ltcg_rate_override
    brackets = (LTCG_BRACKETS_MFJ_2025 if profile.filing_status == "mfj"
                else LTCG_BRACKETS_SINGLE_2025)
    return _bracket_rate(profile.estimated_agi, brackets)


def _effective_stcg_rate(profile: TaxProfile) -> float:
    if profile.stcg_rate_override is not None:
        return profile.stcg_rate_override
    brackets = (ORDINARY_BRACKETS_MFJ_2025 if profile.filing_status == "mfj"
                else ORDINARY_BRACKETS_SINGLE_2025)
    return _bracket_rate(profile.estimated_agi, brackets)


def _effective_state_rate(profile: TaxProfile) -> float:
    if profile.state_rate_override is not None:
        return profile.state_rate_override
    if profile.state.upper() != "CA":
        return 0.0    # only CA modeled in v1
    brackets = CA_BRACKETS_MFJ if profile.filing_status == "mfj" else CA_BRACKETS_SINGLE
    return _bracket_rate(profile.estimated_agi, brackets)


def _niit_applies(profile: TaxProfile) -> bool:
    threshold = NIIT_THRESHOLD_MFJ if profile.filing_status == "mfj" else NIIT_THRESHOLD_SINGLE
    return profile.estimated_agi > threshold


# ── Per-trade tax calculation ───────────────────────────────────────────────

@dataclass
class TaxCalculation:
    ticker: str
    action: str                    # "SELL" / "DIVIDEND" / "INTEREST"
    gross_proceeds: float
    cost_basis: float
    gain_loss: float
    holding_period_days: Optional[int]
    holding_term: str              # "SHORT_TERM" / "LONG_TERM" / "N/A"
    asset_class: str               # "STOCK" / "GOLD" / "BOND" / "DIVIDEND"
    federal_rate: float
    state_rate: float
    niit_rate: float
    federal_tax: float
    state_tax: float
    niit_tax: float
    total_tax: float
    net_proceeds: float
    notes: list[str] = field(default_factory=list)


def calculate_sell_tax(
    ticker: str, shares: float, sell_price: float, cost_basis_per_share: float,
    holding_period_days: int, profile: Optional[TaxProfile] = None,
) -> TaxCalculation:
    """Estimate tax impact of selling a position."""
    profile = profile or TaxProfile()
    gross = shares * sell_price
    cost = shares * cost_basis_per_share
    gain = gross - cost
    notes: list[str] = []

    # Asset class detection
    is_gold = ticker.upper() in GOLD_ETFS
    asset_class = "GOLD" if is_gold else "STOCK"

    # Holding term
    if holding_period_days < 365:
        term = "SHORT_TERM"
    else:
        term = "LONG_TERM"

    # Determine federal rate
    if gain <= 0:
        federal_rate = 0.0     # no tax on losses; harvested for offset
        notes.append(f"Loss of ${abs(gain):,.0f} — harvestable to offset gains")
    elif term == "SHORT_TERM":
        federal_rate = _effective_stcg_rate(profile)
        notes.append(f"Short-term (<1yr): taxed as ordinary at {federal_rate*100:.0f}%")
    elif is_gold:
        # Gold ETFs: IRS collectibles rule — taxed at LOWER of (ordinary marginal, 28%).
        # So high-bracket filers pay 28% cap; mid-bracket filers pay their ordinary rate.
        ordinary_rate = _effective_stcg_rate(profile)
        federal_rate = min(ordinary_rate, COLLECTIBLES_LTCG_MAX)
        notes.append(
            f"Gold ETF — collectibles rule: min(ordinary {ordinary_rate*100:.0f}%, "
            f"cap 28%) = {federal_rate*100:.0f}%"
        )
    else:
        federal_rate = _effective_ltcg_rate(profile)
        notes.append(f"Long-term: federal LTCG {federal_rate*100:.0f}%")

    # State tax (CA: gains taxed as ordinary)
    state_rate = _effective_state_rate(profile) if gain > 0 else 0.0
    if gain > 0 and profile.state.upper() == "CA":
        notes.append(f"CA state: gains taxed as ordinary at {state_rate*100:.1f}%")

    # NIIT
    niit_rate = NIIT_RATE if (gain > 0 and _niit_applies(profile)) else 0.0
    if niit_rate > 0:
        notes.append(f"NIIT 3.8% applies (AGI > threshold)")

    federal_tax = max(0, gain * federal_rate)
    state_tax = max(0, gain * state_rate)
    niit_tax = max(0, gain * niit_rate)
    total_tax = federal_tax + state_tax + niit_tax

    net = gross - total_tax

    return TaxCalculation(
        ticker=ticker, action="SELL",
        gross_proceeds=round(gross, 2), cost_basis=round(cost, 2),
        gain_loss=round(gain, 2), holding_period_days=holding_period_days,
        holding_term=term, asset_class=asset_class,
        federal_rate=federal_rate, state_rate=state_rate, niit_rate=niit_rate,
        federal_tax=round(federal_tax, 2), state_tax=round(state_tax, 2),
        niit_tax=round(niit_tax, 2), total_tax=round(total_tax, 2),
        net_proceeds=round(net, 2),
        notes=notes,
    )


def calculate_dividend_tax(
    ticker: str, dividend_amount: float, qualified: bool = True,
    profile: Optional[TaxProfile] = None,
) -> TaxCalculation:
    """Estimate tax on a dividend payment.
    Qualified dividends use LTCG rates; non-qualified use ordinary."""
    profile = profile or TaxProfile()
    if qualified:
        federal_rate = _effective_ltcg_rate(profile)
        notes = [f"Qualified dividend: federal {federal_rate*100:.0f}%"]
    else:
        federal_rate = _effective_stcg_rate(profile)
        notes = [f"Non-qualified dividend: ordinary at {federal_rate*100:.0f}%"]

    state_rate = _effective_state_rate(profile)
    niit_rate = NIIT_RATE if _niit_applies(profile) else 0.0

    federal_tax = dividend_amount * federal_rate
    state_tax = dividend_amount * state_rate
    niit_tax = dividend_amount * niit_rate
    total_tax = federal_tax + state_tax + niit_tax

    return TaxCalculation(
        ticker=ticker, action="DIVIDEND",
        gross_proceeds=dividend_amount, cost_basis=0.0, gain_loss=dividend_amount,
        holding_period_days=None, holding_term="N/A", asset_class="DIVIDEND",
        federal_rate=federal_rate, state_rate=state_rate, niit_rate=niit_rate,
        federal_tax=round(federal_tax, 2), state_tax=round(state_tax, 2),
        niit_tax=round(niit_tax, 2), total_tax=round(total_tax, 2),
        net_proceeds=round(dividend_amount - total_tax, 2),
        notes=notes,
    )


def calculate_bond_interest_tax(
    ticker: str, interest_amount: float, profile: Optional[TaxProfile] = None,
) -> TaxCalculation:
    """Bond interest from corporate / Treasury / muni ETFs.
    All taxed at ordinary rates (Treasury exempt from state; muni exempt from federal —
    not modeled in v1)."""
    profile = profile or TaxProfile()
    federal_rate = _effective_stcg_rate(profile)
    state_rate = _effective_state_rate(profile)

    # Treasury ETFs (BIL, GOVT, IEF, TLT, VGLT) — exempt from state
    treasury_etfs = {"BIL", "GOVT", "IEF", "TLT", "VGLT", "VTIP", "SCHP", "SHY"}
    if ticker.upper() in treasury_etfs:
        state_rate = 0.0
        notes = [f"Treasury ETF: federal ordinary {federal_rate*100:.0f}%, state-exempt"]
    else:
        notes = [f"Bond interest: federal ordinary {federal_rate*100:.0f}% + state {state_rate*100:.1f}%"]

    niit_rate = NIIT_RATE if _niit_applies(profile) else 0.0

    federal_tax = interest_amount * federal_rate
    state_tax = interest_amount * state_rate
    niit_tax = interest_amount * niit_rate
    total_tax = federal_tax + state_tax + niit_tax

    return TaxCalculation(
        ticker=ticker, action="INTEREST",
        gross_proceeds=interest_amount, cost_basis=0.0, gain_loss=interest_amount,
        holding_period_days=None, holding_term="N/A", asset_class="BOND",
        federal_rate=federal_rate, state_rate=state_rate, niit_rate=niit_rate,
        federal_tax=round(federal_tax, 2), state_tax=round(state_tax, 2),
        niit_tax=round(niit_tax, 2), total_tax=round(total_tax, 2),
        net_proceeds=round(interest_amount - total_tax, 2),
        notes=notes,
    )


# ── Wash-sale detection ─────────────────────────────────────────────────────

def detect_wash_sale(
    ticker: str, sell_date: date,
    buy_history: list[tuple[str, date]],
) -> dict:
    """
    Returns {"is_wash_sale": bool, "matching_buys": [...]}.

    Wash sale = sell at a loss + buy 'substantially identical' security within
    30 days before OR after. v1 detects exact-ticker matches only — does NOT
    catch substantially-identical (e.g., SCHX vs SPY).
    """
    window_start = sell_date - timedelta(days=WASH_SALE_DAYS)
    window_end = sell_date + timedelta(days=WASH_SALE_DAYS)
    matching = []
    for buy_ticker, buy_date in buy_history:
        if buy_ticker.upper() != ticker.upper():
            continue
        if window_start <= buy_date <= window_end and buy_date != sell_date:
            matching.append({
                "ticker": buy_ticker,
                "buy_date": buy_date.isoformat(),
                "days_from_sell": (buy_date - sell_date).days,
            })
    return {
        "is_wash_sale": len(matching) > 0,
        "matching_buys": matching,
        "warning": (
            f"Wash sale detected — loss disallowed; cost basis adjusted to next buy"
            if matching else None
        ),
    }


# ── Aggregate tax drag for a backtest ──────────────────────────────────────

def estimate_backtest_tax_drag(
    trades: list[dict], profile: Optional[TaxProfile] = None,
) -> dict:
    """
    Run through a list of backtest trades and estimate cumulative tax drag.
    `trades` should be list of dicts with: action, ticker, shares, price,
    dollars, date, and (for SELLs) matched_buy_price + holding_period_days.

    Returns aggregate report.
    """
    profile = profile or TaxProfile()
    total_gross_gains = 0.0
    total_gross_losses = 0.0
    total_federal_tax = 0.0
    total_state_tax = 0.0
    total_niit = 0.0
    n_short = 0
    n_long = 0
    per_trade: list[dict] = []

    # Pair sells to buys (FIFO per ticker)
    open_buys: dict[str, list[dict]] = {}
    for t in trades:
        action = t.get("action") or t.get("Action")
        ticker = t.get("ticker") or t.get("Ticker")
        if action == "BUY":
            open_buys.setdefault(ticker, []).append(t)
        elif action == "SELL":
            queue = open_buys.get(ticker, [])
            if not queue:
                continue
            buy = queue.pop(0)
            buy_date = datetime.fromisoformat(buy["date"]).date()
            sell_date = datetime.fromisoformat(t["date"]).date()
            held_days = (sell_date - buy_date).days
            calc = calculate_sell_tax(
                ticker=ticker,
                shares=float(t.get("shares", buy.get("shares", 0))),
                sell_price=float(t.get("price", 0)),
                cost_basis_per_share=float(buy.get("price", 0)),
                holding_period_days=held_days,
                profile=profile,
            )
            per_trade.append(asdict(calc))
            if calc.gain_loss > 0:
                total_gross_gains += calc.gain_loss
                total_federal_tax += calc.federal_tax
                total_state_tax += calc.state_tax
                total_niit += calc.niit_tax
            else:
                total_gross_losses += abs(calc.gain_loss)
            if calc.holding_term == "SHORT_TERM" and calc.gain_loss > 0:
                n_short += 1
            elif calc.holding_term == "LONG_TERM" and calc.gain_loss > 0:
                n_long += 1

    # Net offset (losses reduce taxable gains)
    net_taxable = max(0, total_gross_gains - total_gross_losses)
    # Recompute tax on net (approximation: use blended LTCG rate)
    blended_rate = (
        (total_federal_tax + total_state_tax + total_niit) /
        max(total_gross_gains, 1)
    )
    net_tax = net_taxable * blended_rate

    return {
        "profile": asdict(profile),
        "n_taxable_sells": n_short + n_long,
        "n_short_term": n_short,
        "n_long_term": n_long,
        "total_gross_gains": round(total_gross_gains, 2),
        "total_gross_losses": round(total_gross_losses, 2),
        "net_taxable_gains": round(net_taxable, 2),
        "estimated_federal_tax": round(total_federal_tax, 2),
        "estimated_state_tax": round(total_state_tax, 2),
        "estimated_niit": round(total_niit, 2),
        "estimated_total_tax": round(total_federal_tax + total_state_tax + total_niit, 2),
        "estimated_total_tax_post_offset": round(net_tax, 2),
        "blended_effective_rate": round(blended_rate, 4),
        "per_trade_count": len(per_trade),
    }


# ── Tax-loss harvest scoring ────────────────────────────────────────────────

def score_tlh_candidate(
    ticker: str, current_price: float, cost_basis_per_share: float,
    shares: float, holding_period_days: int,
    profile: Optional[TaxProfile] = None,
) -> dict:
    """Estimate tax savings from harvesting a loss now."""
    profile = profile or TaxProfile()
    unrealized_loss = (current_price - cost_basis_per_share) * shares
    if unrealized_loss >= 0:
        return {"harvestable": False, "reason": "position is at gain, not loss"}

    # Loss saves taxes equal to: |loss| × marginal_rate
    # Assume STCG rate as upper-bound saving (since losses offset other STCG first)
    federal_rate = _effective_stcg_rate(profile)
    state_rate = _effective_state_rate(profile)
    niit_rate = NIIT_RATE if _niit_applies(profile) else 0.0
    total_rate = federal_rate + state_rate + niit_rate

    estimated_savings = abs(unrealized_loss) * total_rate

    return {
        "harvestable": True,
        "ticker": ticker,
        "shares": shares,
        "current_price": current_price,
        "cost_basis_per_share": cost_basis_per_share,
        "unrealized_loss": round(unrealized_loss, 2),
        "holding_term": "SHORT_TERM" if holding_period_days < 365 else "LONG_TERM",
        "marginal_rate_used": round(total_rate, 4),
        "estimated_tax_savings": round(estimated_savings, 2),
        "warning": "Wash-sale rule: do not buy substantially identical within 30 days",
    }


# ── CLI / smoke ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    profile = TaxProfile(filing_status="single", state="CA", estimated_agi=200_000)

    print("=== Sell BABA 5 sh @ $141 (cost $83.44, held 18mo) ===")
    calc = calculate_sell_tax("BABA", 5, 141, 83.44, 540, profile)
    print(f"  Gain: ${calc.gain_loss}  Net after tax: ${calc.net_proceeds}")
    print(f"  Federal {calc.federal_rate*100:.0f}% | State {calc.state_rate*100:.1f}% | NIIT {calc.niit_rate*100:.1f}%")
    print(f"  Total tax: ${calc.total_tax}")

    print("\n=== Sell GLDM 30 sh @ $93 (cost $80, held 14mo) ===")
    calc = calculate_sell_tax("GLDM", 30, 93, 80, 420, profile)
    print(f"  Gain: ${calc.gain_loss}  Net: ${calc.net_proceeds}")
    print(f"  Notes: {calc.notes[0]}")

    print("\n=== TLH PYPL 5 sh ($46 current, $66 cost) ===")
    tlh = score_tlh_candidate("PYPL", 46, 66.14, 5, 365, profile)
    print(f"  Tax savings: ${tlh['estimated_tax_savings']}")
    print(f"  Warning: {tlh['warning']}")
