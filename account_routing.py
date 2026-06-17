"""
Tax-aware multi-account routing analyzer.

When a BUY signal fires, recommends which account should receive the new position
based on the ticker's tax characteristics and each account's tax treatment.

READ-ONLY: produces recommendations only. Does not execute trades or modify
universe.yaml or any Schwab order flow.

Account tax treatments:
  roth_ira      - Tax-free growth + withdrawals. Best for high-vol/high-growth.
  rollover_ira  - Tax-deferred. Best for high-dividend, bonds, REITs.
  inherited_ira - Must drain by 2031 (SECURE Act 10yr). Best for short/medium-horizon plays.
  brokerage     - Cap gains rates. Best for low-turnover long holds, qualified-div equities.
  sofi_invest   - Similar to brokerage taxable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Account metadata: tax type and drain deadline where applicable.
ACCOUNT_TAX_TYPE: dict[str, str] = {
    "roth_ira":     "ROTH",
    "rollover_ira": "TRAD_IRA",
    "inherited_ira": "INHERITED_IRA",
    "brokerage":    "TAXABLE",
    "sofi_invest":  "TAXABLE",
}

# Hard deadline for Inherited IRA (SECURE Act 10yr rule from account open).
INHERITED_IRA_DRAIN_YEAR = 2031

# Beta threshold above which we consider a ticker high-volatility/speculative.
HIGH_VOL_BETA_THRESHOLD = 1.5

# Dividend yield threshold (decimal) above which we prefer tax-deferred shelter.
HIGH_DIV_YIELD_THRESHOLD = 0.03   # 3%

# Short-horizon threshold in months — below this, Inherited IRA is appropriate
# (matches drain deadline horizon for short/medium plays).
SHORT_HORIZON_MONTHS = 6


@dataclass
class RoutingRecommendation:
    ticker: str
    primary_account: str          # account_key (e.g. "roth_ira")
    primary_label: str            # human label (e.g. "Roth IRA (Schwab)")
    reason: str
    alternates: list[dict]        # [{account_key, label, reason}]
    warnings: list[str]           # e.g. "roth_ira near annual contribution limit"
    ticker_profile: dict          # {beta, dividend_yield, asset_class, ...} for display


def _get_ticker_characteristics(ticker: str) -> dict:
    """
    Pull beta, dividend yield, and asset class for routing decisions.
    Uses yfinance for live data; falls back to asset_location.py taxonomy
    for asset class. Never raises — returns conservative defaults on failure.
    """
    beta = 1.0
    dividend_yield = 0.0
    asset_class = "UNKNOWN"
    sector = "Unknown"

    # Asset class from static taxonomy first (fast, no network)
    try:
        from asset_location import TICKER_CLASS
        asset_class = TICKER_CLASS.get(ticker.upper(), "UNKNOWN")
    except Exception:
        pass

    # Beta and dividend yield from yfinance
    try:
        from ticker_utils import is_tradeable_symbol
        if not is_tradeable_symbol(ticker):
            raise ValueError(f"non-tradeable: {ticker}")
        import yfinance as yf
        info = yf.Ticker(ticker).info
        beta = float(info.get("beta") or 1.0)
        raw_yield = info.get("dividendYield") or info.get("yield") or 0.0
        dividend_yield = float(raw_yield)
        sector = info.get("sector") or info.get("category") or "Unknown"
    except Exception as e:
        logger.debug("yfinance lookup failed for %s: %s", ticker, e)

    return {
        "beta": beta,
        "dividend_yield": dividend_yield,
        "asset_class": asset_class,
        "sector": sector,
    }


def _is_bond_or_reit(asset_class: str, ticker: str) -> bool:
    bond_classes = {"BOND", "MUNI", "REIT", "DIVIDEND_ETF", "DEFENSIVE", "MUTUAL_FUND"}
    if asset_class in bond_classes:
        return True
    # Simple heuristic for unknown tickers with bond-like names
    bond_etf_suffixes = ("BND", "AGG", "TLT", "IEI", "HYG", "LQD", "SHY", "GOVT", "TIPS")
    return ticker.upper() in bond_etf_suffixes


def _is_high_growth(asset_class: str) -> bool:
    return asset_class in {"HIGH_GROWTH", "GROWTH_ETF", "MEGA_CAP"}


def _rank_accounts(
    ticker: str,
    profile: dict,
    holdings_per_account: dict[str, dict],
    signal_metadata: dict,
) -> list[tuple[str, str]]:
    """
    Return ordered list of (account_key, reason) from best to worst fit.

    holdings_per_account: {account_key: {"balance": float, "tickers": [...]}}
    signal_metadata: optional keys — hold_horizon_months (int), is_speculative (bool)
    """
    beta = profile.get("beta", 1.0)
    div_yield = profile.get("dividend_yield", 0.0)
    asset_class = profile.get("asset_class", "UNKNOWN")
    hold_months = signal_metadata.get("hold_horizon_months", None)

    is_high_vol   = beta > HIGH_VOL_BETA_THRESHOLD
    is_high_div   = div_yield > HIGH_DIV_YIELD_THRESHOLD
    is_bond_reit  = _is_bond_or_reit(asset_class, ticker)
    is_growth     = _is_high_growth(asset_class)
    is_short_term = (hold_months is not None) and (hold_months < SHORT_HORIZON_MONTHS)
    is_speculative = signal_metadata.get("is_speculative", False) or is_high_vol

    scores: dict[str, tuple[int, str]] = {}  # account_key -> (priority, reason)

    for acct_key, tax_type in ACCOUNT_TAX_TYPE.items():
        acct_info = holdings_per_account.get(acct_key, {})
        balance = acct_info.get("balance", 0.0)

        if tax_type == "ROTH":
            if balance <= 0:
                # Roth unfunded for 2026 — exclude from consideration
                continue
            if is_speculative or is_growth:
                scores[acct_key] = (10, "High-vol/growth asset: tax-free compounding maximizes upside in Roth")
            elif is_bond_reit or is_high_div:
                scores[acct_key] = (3, "Bonds/REITs better in Rollover IRA for ordinary-income shelter; Roth is backup")
            else:
                scores[acct_key] = (6, "Standard equity: Roth is fine, good tax-free growth")

        elif tax_type == "TRAD_IRA":
            if is_bond_reit or is_high_div:
                scores[acct_key] = (10, "High-dividend / bond / REIT: shelters ordinary income from tax drag in Rollover IRA")
            elif is_speculative or is_growth:
                scores[acct_key] = (4, "Speculative/growth better in Roth (tax-free vs tax-deferred)")
            else:
                scores[acct_key] = (6, "Standard equity: Rollover IRA is fine for tax-deferred growth")

        elif tax_type == "INHERITED_IRA":
            if is_short_term:
                scores[acct_key] = (10, f"Short-horizon play (~{hold_months}mo): matches Inherited IRA drain deadline (2031)")
            elif is_bond_reit or is_high_div:
                scores[acct_key] = (5, "Income-generating asset OK in Inherited IRA; Rollover IRA preferred")
            else:
                scores[acct_key] = (2, "Inherited IRA: use for short-horizon plays or required drains; standard equity goes elsewhere")

        elif tax_type == "TAXABLE":
            if is_bond_reit or is_high_div:
                scores[acct_key] = (2, "High-dividend / bond creates taxable income drag — prefer IRA")
            elif is_speculative or is_growth:
                scores[acct_key] = (5, "Speculative/growth: taxable works but Roth gives better after-tax outcome")
            else:
                scores[acct_key] = (8, "Standard equity with qualified dividends or low turnover: taxable brokerage is efficient")

    if not scores:
        # Fallback: all accounts excluded (e.g. Roth unfunded + everything else filtered)
        # Default to brokerage
        scores["brokerage"] = (1, "Conservative default — Roth unfunded, no preferred account identified")

    ranked = sorted(scores.items(), key=lambda x: x[1][0], reverse=True)
    return [(acct_key, reason) for acct_key, (_, reason) in ranked]


def _build_labels(holdings_per_account: dict[str, dict], config: dict) -> dict[str, str]:
    """Map account_key to human label from config or fallback."""
    labels: dict[str, str] = {
        "roth_ira":     "Roth IRA",
        "rollover_ira": "Rollover IRA",
        "inherited_ira": "Inherited IRA",
        "brokerage":    "Individual Brokerage",
        "sofi_invest":  "SoFi Invest",
    }
    for acct_key, acct in config.get("accounts", {}).items():
        if "label" in acct:
            labels[acct_key] = acct["label"]
    return labels


def _build_warnings(
    primary_account: str,
    holdings_per_account: dict[str, dict],
    profile: dict,
) -> list[str]:
    warnings: list[str]  = []
    acct_info = holdings_per_account.get(primary_account, {})
    balance = acct_info.get("balance", 0.0)

    if primary_account == "roth_ira":
        if balance < 1000:
            warnings.append("Roth IRA balance is low — verify 2026 contribution headroom ($7k limit)")

    if primary_account == "inherited_ira":
        warnings.append("Inherited IRA must be fully drained by 2031 (SECURE Act 10yr rule) — confirm exit horizon")

    div_yield = profile.get("dividend_yield", 0.0)
    if primary_account in ("brokerage", "sofi_invest") and div_yield > HIGH_DIV_YIELD_THRESHOLD:
        warnings.append(
            f"Dividend yield {div_yield:.1%} will generate taxable ordinary income in this account — "
            "consider Rollover IRA instead"
        )

    return warnings


def compute_account_routing(
    ticker: str,
    current_holdings_per_account: dict[str, dict],
    signal_metadata: Optional[dict] = None,
    config: Optional[dict] = None,
) -> RoutingRecommendation:
    """
    Recommend which account should receive a new BUY for `ticker`.

    Parameters
    ----------
    ticker : str
        Ticker symbol.
    current_holdings_per_account : dict
        {account_key: {"balance": float, "tickers": [str, ...]}}
        balance=0 means unfunded / no available cash.
    signal_metadata : dict, optional
        Keys (all optional):
          hold_horizon_months (int)  — expected hold period
          is_speculative (bool)      — override speculative classification
    config : dict, optional
        Full universe.yaml config; used for account labels.

    Returns
    -------
    RoutingRecommendation
    """
    if signal_metadata is None:
        signal_metadata = {}
    if config is None:
        config = {}

    ticker = ticker.upper()
    profile = _get_ticker_characteristics(ticker)
    ranked = _rank_accounts(ticker, profile, current_holdings_per_account, signal_metadata)

    labels = _build_labels(current_holdings_per_account, config)

    primary_key, primary_reason = ranked[0]
    primary_label = labels.get(primary_key, primary_key)

    alternates = []
    for acct_key, reason in ranked[1:3]:   # top 2 alternates
        alternates.append({
            "account_key": acct_key,
            "label": labels.get(acct_key, acct_key),
            "reason": reason,
        })

    warnings = _build_warnings(primary_key, current_holdings_per_account, profile)

    return RoutingRecommendation(
        ticker=ticker,
        primary_account=primary_key,
        primary_label=primary_label,
        reason=primary_reason,
        alternates=alternates,
        warnings=warnings,
        ticker_profile=profile,
    )


def format_routing_recommendation(rec: RoutingRecommendation) -> str:
    """Human-readable single-line summary for logging / dashboard display."""
    alts = " | ".join(f"{a['label']}" for a in rec.alternates)
    warn = f" [WARN: {'; '.join(rec.warnings)}]" if rec.warnings else ""
    return (
        f"{rec.ticker} -> {rec.primary_label}: {rec.reason}"
        + (f" (alts: {alts})" if alts else "")
        + warn
    )
