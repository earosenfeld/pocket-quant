"""
Factor Exposure Analysis — maps holdings to factor categories so the
'24 stocks = 24 independent bets' illusion is exposed.

Categories chosen to match the factors that actually drive correlated
moves in retail portfolios: AI/Mega-Cap Tech, Chinese Consumer, Defensive,
Value/Financials, Bond/Hedge, Broad Index, Speculative Growth.
"""

# Factor → list of tickers (ticker may appear in only one factor for cleanliness)
FACTOR_MAP: dict[str, list[str]] = {
    "AI/Mega-Cap Tech": [
        "NVDA", "MSFT", "GOOGL", "GOOG", "META", "AMZN", "AAPL", "TSLA",
        "AMD", "AVGO", "ORCL", "CRM", "PLTR", "SHOP", "QQQ", "VGT",
        "SCHG", "MGK", "SMH", "XLK", "IWY", "BOTZ", "ARKK",
    ],
    "Chinese Consumer/EM": [
        "BABA", "JD", "NIO", "BAYRY", "EEM", "IEMG", "VXUS",
    ],
    "Defensive/Income": [
        "JNJ", "CVS", "T", "VPU", "XLP", "XLU", "SCHD", "VYM",
        "MMM", "TSN",
    ],
    "Value/Financials": [
        "BAC", "USB", "PYPL", "INTC", "DG", "DIS", "AAP", "BA",
    ],
    "Bonds/Hedge": [
        "BND", "AGG", "TLT", "BIL", "IEI", "HYG", "VTEB", "GLD", "GLDM",
    ],
    "REIT": [
        "VNQ", "SCHH",
    ],
    "Broad Index": [
        "VTI", "VOO", "SPY", "ILMN",
    ],
    "Speculative Growth": [
        "EDIT", "INO", "TDOC", "WBD", "PINS", "ZM", "PTON", "PSKY",
        "PATH", "POET", "SMTC", "SYRE", "RBLX", "COIN", "HOOD", "U",
        "RKLB", "SOFI",
    ],
    "Mutual Fund (legacy)": [
        "PRVMF",
    ],
}


def _ticker_to_factor(ticker: str) -> str:
    for factor, tickers in FACTOR_MAP.items():
        if ticker in tickers:
            return factor
    return "Unclassified"


def compute_factor_exposure(universe: dict) -> dict:
    """
    Return per-factor breakdown of held positions.
    Returns dict: {factor_name: {"count": N, "tickers": [...], "pct": float}}
    """
    all_held = []
    for acct in universe.get("accounts", {}).values():
        for t in acct.get("current_holdings", []):
            all_held.append(t)

    total = len(all_held)
    if total == 0:
        return {}

    factor_counts: dict[str, list[str]] = {}
    for t in all_held:
        f = _ticker_to_factor(t)
        factor_counts.setdefault(f, []).append(t)

    result = {}
    for f, tickers in sorted(factor_counts.items(), key=lambda x: -len(x[1])):
        result[f] = {
            "count": len(tickers),
            "tickers": tickers,
            "pct": round(len(tickers) / total * 100, 1),
        }
    return result


def diversification_warnings(exposure: dict) -> list[str]:
    """Return list of warnings about concentrated factor exposure."""
    warnings = []
    for factor, data in exposure.items():
        pct = data["pct"]
        if pct >= 50:
            warnings.append(
                f"⚠️ {pct:.0f}% of positions in {factor} ({data['count']} tickers) — "
                f"these will move together if {factor.lower()} factor rotates."
            )
        elif pct >= 35:
            warnings.append(
                f"⚠️ {pct:.0f}% concentrated in {factor} — high correlation risk."
            )
    return warnings


def concentration_penalty(factor: str, current_exposures: dict, candidate_ticker: str = "") -> float:
    """
    Soft penalty [0, 1] for adding a candidate that belongs to `factor`.

    Penalty ramps linearly from 0 at 20% → 1 at 30% post-add concentration.
    Above 30% returns 1.0 (max — existing hard gate also fires there).
    Below 20% returns 0.0 (no penalty; adding the candidate improves diversity).

    `current_exposures` is the dict returned by compute_factor_exposure().
    `candidate_ticker` is unused in the math but accepted for call-site clarity.
    """
    factor_data = current_exposures.get(factor, {})
    current_count = factor_data.get("count", 0)
    total = sum(d.get("count", 0) for d in current_exposures.values())

    if total == 0:
        return 0.0

    new_pct = (current_count + 1) / (total + 1) * 100

    if new_pct <= 20.0:
        return 0.0
    if new_pct >= 30.0:
        return 1.0
    return (new_pct - 20.0) / 10.0


def factor_adjusted_score(candidate: dict, base_score: float, current_exposures: dict) -> float:
    """
    Returns base_score softly penalized by factor concentration.

    At max penalty (1.0): adjusted = base_score * 0.5 (halved, not zeroed).
    At zero penalty: adjusted = base_score (unchanged).
    """
    ticker = candidate.get("ticker", "")
    factor = _ticker_to_factor(ticker)
    penalty = concentration_penalty(factor, current_exposures, ticker)
    return base_score * (1.0 - penalty * 0.5)


if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import yaml
    with open("universe.yaml") as f:
        universe = yaml.safe_load(f)
    exp = compute_factor_exposure(universe)
    print("Factor Exposure:")
    for f, d in exp.items():
        print(f"  {f:25s}  {d['count']:>2d} positions ({d['pct']:>5.1f}%)  {', '.join(d['tickers'][:6])}")
    print()
    for w in diversification_warnings(exp):
        print(w)
