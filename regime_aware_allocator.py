"""
Regime-aware allocation framework.

Smooth (non-step) target allocation across equity / bonds / cash / hedge as a
function of crash score, VIX, V-recovery state, and HYSA cash-tier readiness.

Wraps -- does NOT replace -- allocation_framework.py. The legacy module uses
discrete crash bands (LOW/MODERATE/.../CRITICAL); this one returns a continuous
target so allocation drift recommendations don't jump at band boundaries.

Public API:
  compute_target_allocation(crash_score, vix, recovery_active, hysa_tier) -> dict
  compute_drift(current_holdings_value, target_allocation) -> dict
  build_regime_payload(universe, crash_score, vix, recovery_active, hysa_tier) -> dict

All percentages are returned as fractions (0.0-1.0). Use *100 for display.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

# Smooth de-risking curve: equity allocation as a sigmoid of (crash_score - midpoint).
# At crash_score=0  -> ~0.78 equity (LOW regime)
# At crash_score=60 -> 0.50 equity (midpoint; ELEVATED-to-HIGH transition)
# At crash_score=100 -> ~0.22 equity (CRITICAL)
_EQUITY_MAX = 0.78
_EQUITY_MIN = 0.22
_EQUITY_MIDPOINT = 60.0
_EQUITY_STEEPNESS = 0.08

# Hedge curve: gradually rises with crash score, capped at 12%.
_HEDGE_MIN = 0.04
_HEDGE_MAX = 0.12
_HEDGE_MIDPOINT = 65.0
_HEDGE_STEEPNESS = 0.10

# VIX modifiers
_VIX_HIGH = 25.0   # above -> push toward bonds/cash
_VIX_LOW = 14.0    # below -> push toward equity
_VIX_EQUITY_DELTA = 0.05  # max +/- shift from VIX

# V-recovery boost: when SPY drawdown triggers recovery mode, lean back into equity.
_RECOVERY_EQUITY_BOOST = 0.05
_RECOVERY_CASH_REDUCTION = 0.05

# HYSA tier coupling: more cash buffer unlocks higher equity tolerance.
# tier 0 = below crash dry-powder target -> shrink equity
# tier 1 = at target -> neutral
# tier 2 = surplus dry powder -> grow equity
_HYSA_TIER_EQUITY = {0: -0.04, 1: 0.0, 2: 0.03, 3: 0.05}


@dataclass
class RegimeTarget:
    equity_pct: float
    bond_pct: float
    cash_pct: float
    hedge_pct: float

    def as_dict(self) -> dict:
        # Round to 4dp but absorb rounding residual into the largest bucket so
        # the four percentages sum to exactly 1.0.
        raw = {
            "equity_pct": round(self.equity_pct, 4),
            "bond_pct": round(self.bond_pct, 4),
            "cash_pct": round(self.cash_pct, 4),
            "hedge_pct": round(self.hedge_pct, 4),
        }
        residual = round(1.0 - sum(raw.values()), 4)
        if residual != 0.0:
            biggest = max(raw, key=raw.get)
            raw[biggest] = round(raw[biggest] + residual, 4)
        return raw


def _sigmoid(x: float, midpoint: float, steepness: float) -> float:
    return 1.0 / (1.0 + math.exp(-steepness * (x - midpoint)))


def _equity_curve(crash_score: float) -> float:
    """Smooth equity allocation; high at low crash, low at high crash."""
    s = _sigmoid(crash_score, _EQUITY_MIDPOINT, _EQUITY_STEEPNESS)
    return _EQUITY_MAX - (_EQUITY_MAX - _EQUITY_MIN) * s


def _hedge_curve(crash_score: float) -> float:
    s = _sigmoid(crash_score, _HEDGE_MIDPOINT, _HEDGE_STEEPNESS)
    return _HEDGE_MIN + (_HEDGE_MAX - _HEDGE_MIN) * s


def _vix_equity_shift(vix: float) -> float:
    """Above _VIX_HIGH shifts equity down; below _VIX_LOW shifts equity up."""
    if vix >= _VIX_HIGH:
        # Linear up to +5 above threshold, capped.
        over = min(vix - _VIX_HIGH, 10.0)
        return -_VIX_EQUITY_DELTA * (over / 10.0)
    if vix <= _VIX_LOW:
        under = min(_VIX_LOW - vix, 6.0)
        return _VIX_EQUITY_DELTA * (under / 6.0)
    return 0.0


def compute_target_allocation(
    crash_score: float,
    vix: float = 18.0,
    recovery_active: bool = False,
    hysa_tier: int = 1,
) -> dict:
    """
    Smooth target allocation given regime inputs.

    Args:
      crash_score: 0-100 composite crash risk.
      vix: spot VIX level.
      recovery_active: True if V-recovery rule is engaged (SPY > -5% from peak
          inside 30d window per backtest_engine).
      hysa_tier: 0 (under-funded), 1 (at target), 2+ (surplus dry powder).

    Returns dict with equity_pct, bond_pct, cash_pct, hedge_pct (fractions
    summing to 1.0).
    """
    cs = max(0.0, min(100.0, float(crash_score)))

    equity = _equity_curve(cs)
    hedge = _hedge_curve(cs)

    equity += _vix_equity_shift(float(vix))
    equity += _HYSA_TIER_EQUITY.get(int(hysa_tier), _HYSA_TIER_EQUITY[3] if hysa_tier > 3 else 0.0)

    cash_floor = 0.05 + 0.20 * _sigmoid(cs, 55.0, 0.08)

    if recovery_active:
        equity += _RECOVERY_EQUITY_BOOST
        cash_floor = max(0.03, cash_floor - _RECOVERY_CASH_REDUCTION)

    # Clamp equity to sane band.
    equity = max(0.15, min(0.85, equity))
    hedge = max(0.02, min(0.15, hedge))
    cash = max(0.03, min(0.45, cash_floor))

    # Bonds absorb the residual; floor at 0.05.
    bond = 1.0 - equity - cash - hedge
    if bond < 0.05:
        # Pull from equity then cash.
        shortfall = 0.05 - bond
        take_equity = min(shortfall, equity - 0.15)
        equity -= take_equity
        shortfall -= take_equity
        if shortfall > 0:
            cash = max(0.03, cash - shortfall)
        bond = 1.0 - equity - cash - hedge

    target = RegimeTarget(equity, bond, cash, hedge)
    return target.as_dict()


def compute_drift(
    current_holdings_value: Mapping[str, float],
    target_allocation: Mapping[str, float],
) -> dict:
    """
    Per-bucket drift = actual_pct - target_pct (fraction units, signed).

    Args:
      current_holdings_value: {"equity": $, "bonds": $, "cash": $, "hedge": $}.
          Extra keys ignored. Missing buckets treated as 0.
      target_allocation: output of compute_target_allocation (or any dict with
          *_pct keys).

    Returns:
      {
        "actual": {equity_pct, bond_pct, cash_pct, hedge_pct},
        "target": {...},
        "drift": {equity_pct, bond_pct, cash_pct, hedge_pct},  # signed pp / 100
        "total_value": float,
        "rebalance_dollars": {equity, bonds, cash, hedge},  # +buy / -sell to hit target
      }
    """
    eq = float(current_holdings_value.get("equity", 0.0))
    bd = float(current_holdings_value.get("bonds", 0.0))
    cs = float(current_holdings_value.get("cash", 0.0))
    hd = float(current_holdings_value.get("hedge", 0.0))
    total = eq + bd + cs + hd

    if total <= 0:
        zero = {"equity_pct": 0.0, "bond_pct": 0.0, "cash_pct": 0.0, "hedge_pct": 0.0}
        return {
            "actual": zero,
            "target": {k: float(target_allocation.get(k, 0.0)) for k in zero},
            "drift": zero,
            "total_value": 0.0,
            "rebalance_dollars": {"equity": 0.0, "bonds": 0.0, "cash": 0.0, "hedge": 0.0},
        }

    actual = {
        "equity_pct": eq / total,
        "bond_pct": bd / total,
        "cash_pct": cs / total,
        "hedge_pct": hd / total,
    }
    tgt = {k: float(target_allocation.get(k, 0.0)) for k in actual}
    drift = {k: round(actual[k] - tgt[k], 4) for k in actual}

    rebalance = {
        "equity": round((tgt["equity_pct"] - actual["equity_pct"]) * total, 2),
        "bonds":  round((tgt["bond_pct"]   - actual["bond_pct"])   * total, 2),
        "cash":   round((tgt["cash_pct"]   - actual["cash_pct"])   * total, 2),
        "hedge":  round((tgt["hedge_pct"]  - actual["hedge_pct"])  * total, 2),
    }

    return {
        "actual": {k: round(v, 4) for k, v in actual.items()},
        "target": {k: round(v, 4) for k, v in tgt.items()},
        "drift": drift,
        "total_value": round(total, 2),
        "rebalance_dollars": rebalance,
    }


# Tickers known to be bonds / hedges. Anything else counts as equity.
_BOND_TICKERS = {"BND", "AGG", "TLT", "BIL", "IEI", "HYG", "VTEB", "EDV", "SHY", "GOVT"}
_HEDGE_TICKERS = {"GLD", "GLDM", "SLV", "IAU", "PHYS"}


def _classify(ticker: str) -> str:
    t = ticker.upper()
    if t in _BOND_TICKERS:
        return "bonds"
    if t in _HEDGE_TICKERS:
        return "hedge"
    return "equity"


def _bucket_universe(universe: Mapping) -> dict:
    """Roll up universe.yaml accounts + dry_powder into bucket dollars."""
    eq = bd = hd = 0.0
    for acct in universe.get("accounts", {}).values():
        cap = float(acct.get("capital", 0) or 0)
        holdings = acct.get("current_holdings", []) or []
        if cap <= 0:
            continue
        if not holdings:
            eq += cap
            continue
        share = cap / len(holdings)
        for t in holdings:
            cat = _classify(t)
            if cat == "bonds":
                bd += share
            elif cat == "hedge":
                hd += share
            else:
                eq += share
    dp = universe.get("dry_powder", {}) or {}
    cs = sum(float(v or 0) for v in dp.values())
    return {"equity": eq, "bonds": bd, "cash": cs, "hedge": hd}


def _per_account_drift(universe: Mapping, target_allocation: Mapping) -> list:
    """Per-account drift narratives (account-level, equity-vs-cash flavor)."""
    out = []
    for name, acct in universe.get("accounts", {}).items():
        cap = float(acct.get("capital", 0) or 0)
        holdings = acct.get("current_holdings", []) or []
        if cap <= 0:
            continue
        if not holdings:
            actual_eq = 0.0
        else:
            non_cash = sum(1 for t in holdings if _classify(t) in ("equity", "bonds", "hedge"))
            actual_eq = non_cash / len(holdings)
        drift_eq = actual_eq - float(target_allocation.get("equity_pct", 0.0))
        out.append({
            "account": name,
            "capital": round(cap, 2),
            "actual_invested_pct": round(actual_eq, 4),
            "target_equity_pct": float(target_allocation.get("equity_pct", 0.0)),
            "drift_pct": round(drift_eq, 4),
        })
    return out


def build_regime_payload(
    universe: Mapping,
    crash_score: float,
    vix: float = 18.0,
    recovery_active: bool = False,
    hysa_tier: int = 1,
) -> dict:
    """Top-level entrypoint for signal-payload integration."""
    target = compute_target_allocation(crash_score, vix, recovery_active, hysa_tier)
    current = _bucket_universe(universe)
    drift = compute_drift(current, target)
    per_acct = _per_account_drift(universe, target)
    return {
        "inputs": {
            "crash_score": round(float(crash_score), 2),
            "vix": round(float(vix), 2),
            "recovery_active": bool(recovery_active),
            "hysa_tier": int(hysa_tier),
        },
        "target_allocation": target,
        "current_buckets": {k: round(v, 2) for k, v in current.items()},
        "portfolio_drift": drift,
        "per_account_drift": per_acct,
    }


if __name__ == "__main__":
    import json
    import yaml
    from pathlib import Path

    try:
        with open("universe.yaml") as f:
            u = yaml.safe_load(f)
    except FileNotFoundError:
        u = {"accounts": {}, "dry_powder": {}}

    files = sorted(Path("output").glob("signals_*.json"), reverse=True)
    if files:
        latest = json.load(open(files[0]))
        cs = latest.get("market_health", {}).get("crash_risk_score", 50)
        vix = latest.get("market_health", {}).get("vix", 18.0)
    else:
        cs, vix = 50, 18.0

    payload = build_regime_payload(u, cs, vix, recovery_active=False, hysa_tier=1)
    print(json.dumps(payload, indent=2))
