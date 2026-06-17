#!/usr/bin/env python3
"""
Watchlist curation: auto-suggest universe.yaml additions from Form 4 discovery.

Public API:
    compute_sustained_signal(ticker, lookback_days=30) -> dict
    suggest_watchlist_adds(discovery_cache_path) -> list[dict]
    generate_suggestions_report(suggestions) -> str

Isolation: read-only. Never modifies universe.yaml.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import yaml

from form4_signal import compute_form4_intensity  # noqa: E402 — after stdlib/third-party

CWD = Path(__file__).parent
OUTPUT_DIR = CWD / "output"
UNIVERSE_PATH = CWD / "universe.yaml"
DEFAULT_DISCOVERY_CACHE = "output/discovery_form4_candidates.json"

SUSTAINED_THRESHOLD = 5.0        # form4_score must exceed this to count as "active" on a given day
SUSTAINED_MIN_FRACTION = 2.0 / 3  # fraction of sample days that must show signal for "sustained"
SUSTAINED_BONUS = 10.0            # curation score bonus for sustained signal
SECTOR_DIVERSITY_BONUS = 5.0      # bonus for sectors not already in watchlist


def _load_universe_tickers() -> set[str]:
    """Return all tickers from universe.yaml (watchlist tickers + current_holdings)."""
    try:
        uni = yaml.safe_load(open(UNIVERSE_PATH))
    except Exception:
        return set()
    seen: set[str] = set()
    for acct in (uni.get("accounts") or {}).values():
        for tk in acct.get("tickers", []) or []:
            if isinstance(tk, str):
                seen.add(tk.upper())
        for tk in acct.get("current_holdings", []) or []:
            if isinstance(tk, str):
                seen.add(tk.upper())
    return seen


def _watchlist_sectors() -> dict[str, int]:
    """Return sector -> count for tickers already in universe (best-effort via yfinance)."""
    sectors: dict[str, int] = {}
    try:
        import yfinance as yf
        known = _load_universe_tickers()
        for tk in list(known)[:40]:
            try:
                info = yf.Ticker(tk).info or {}
                sector = info.get("sector") or "Unknown"
                sectors[sector] = sectors.get(sector, 0) + 1
            except Exception:
                pass
    except ImportError:
        pass
    return sectors


def compute_sustained_signal(
    ticker: str,
    lookback_days: int = 30,
    asof_date: Optional[str] = None,
    sample_stride: int = 5,
) -> dict:
    """
    Check whether Form 4 signal for ticker is sustained over lookback_days.

    Samples form4_score at evenly-spaced dates (sample_stride days apart) within
    [asof_date - lookback_days, asof_date]. "Sustained" if score > SUSTAINED_THRESHOLD
    on >= 2/3 of sampled days.

    Returns:
        ticker, sustained (bool), mean_signal, peak_signal, low_signal,
        days_with_signal, days_sampled
    """
    if asof_date is None:
        asof_date = date.today().isoformat()

    asof_dt = date.fromisoformat(asof_date)
    sample_dates: list[str] = []
    d = asof_dt
    while d >= asof_dt - timedelta(days=lookback_days):
        sample_dates.append(d.isoformat())
        d = d - timedelta(days=sample_stride)

    scores: list[float] = []
    for sample_date in sample_dates:
        result = compute_form4_intensity(
            ticker,
            asof_date=sample_date,
            lookback_days=lookback_days,
        )
        scores.append(result.get("form4_score", 0.0))

    days_sampled = len(scores)
    days_with_signal = sum(1 for s in scores if s > SUSTAINED_THRESHOLD)
    sustained = (
        (days_with_signal / days_sampled) >= SUSTAINED_MIN_FRACTION
        if days_sampled > 0
        else False
    )

    return {
        "ticker": ticker.upper(),
        "sustained": sustained,
        "mean_signal": round(sum(scores) / days_sampled, 2) if days_sampled > 0 else 0.0,
        "peak_signal": round(max(scores), 2) if scores else 0.0,
        "low_signal": round(min(scores), 2) if scores else 0.0,
        "days_with_signal": days_with_signal,
        "days_sampled": days_sampled,
    }


def suggest_watchlist_adds(
    discovery_cache_path: str = DEFAULT_DISCOVERY_CACHE,
    top_n: int = 5,
    asof_date: Optional[str] = None,
    _universe_tickers: Optional[set[str]] = None,  # injectable for tests
    _sector_map: Optional[dict[str, int]] = None,  # injectable for tests
) -> list[dict]:
    """
    Suggest universe.yaml watchlist additions from Form 4 discovery candidates.

    Steps:
      1. Load current watchlist/holdings from universe.yaml.
      2. Load Form 4 discovery candidates from cache file.
      3. Filter to candidates NOT already in universe.
      4. Compute sustained_signal for each remaining candidate.
      5. Score = composite_score + sustained bonus + sector diversity bonus.
      6. Sector-diverse ranking (max 2 per sector), return top_n.

    Returns list of suggestion dicts with rationale and risk_flags.
    Never modifies universe.yaml.
    """
    cache_path = Path(discovery_cache_path)
    if not cache_path.is_absolute():
        cache_path = CWD / discovery_cache_path

    if not cache_path.exists():
        return []

    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    candidates = cache.get("candidates", [])
    if not candidates:
        return []

    known = _universe_tickers if _universe_tickers is not None else _load_universe_tickers()
    novel = [c for c in candidates if c.get("ticker", "").upper() not in known]
    if not novel:
        return []

    watchlist_sector_counts = _sector_map if _sector_map is not None else {}

    scored: list[dict] = []
    for c in novel:
        ticker = c.get("ticker", "").upper()
        sustained_info = compute_sustained_signal(ticker, asof_date=asof_date)

        base_score = float(c.get("composite_score", c.get("form4_score", 0.0)))
        sustained_bonus = SUSTAINED_BONUS if sustained_info["sustained"] else 0.0
        sector = c.get("sector", "Unknown") or "Unknown"
        diversity_bonus = SECTOR_DIVERSITY_BONUS if watchlist_sector_counts.get(sector, 0) == 0 else 0.0
        curation_score = base_score + sustained_bonus + diversity_bonus

        rationale_parts: list[str] = []
        n_ins = c.get("num_insiders", 0)
        n_cs = c.get("num_csuite", 0)
        dollars = c.get("total_dollar_buys", 0.0)
        mom = c.get("momentum_63d_pct")
        if n_ins:
            rationale_parts.append(f"{n_ins} insider buy{'s' if n_ins != 1 else ''}")
        if n_cs:
            rationale_parts.append(f"{n_cs} C-suite")
        if dollars:
            rationale_parts.append(f"${dollars / 1e3:.0f}k total purchases")
        if sustained_info["sustained"]:
            rationale_parts.append("sustained signal across 30d window")
        if mom is not None:
            rationale_parts.append(f"{mom:+.1f}% 63d momentum")

        risk_flags: list[str] = []
        mktcap = c.get("market_cap_b")
        if mktcap is not None and mktcap < 2.0:
            risk_flags.append("small cap (<$2B)")
        if mom is not None and mom < -10.0:
            risk_flags.append("negative momentum (>10%)")
        if sector in ("Energy", "Unknown"):
            risk_flags.append(f"sector concentration risk ({sector})")

        scored.append({
            "ticker": ticker,
            "form4_score": c.get("form4_score", 0.0),
            "composite_score": base_score,
            "curation_score": round(curation_score, 2),
            "sector": sector,
            "sustained": sustained_info["sustained"],
            "sustained_mean_signal": sustained_info["mean_signal"],
            "days_with_signal": sustained_info["days_with_signal"],
            "days_sampled": sustained_info["days_sampled"],
            "num_insiders": n_ins,
            "num_csuite": n_cs,
            "total_dollar_buys": dollars,
            "current_price": c.get("current_price"),
            "market_cap_b": mktcap,
            "momentum_63d_pct": mom,
            "rationale": "; ".join(rationale_parts) or "Form 4 signal above threshold",
            "risk_flags": risk_flags,
            "auto_promotion": False,
            "manual_review_required": True,
        })

    scored.sort(key=lambda x: -x["curation_score"])

    # Sector-diverse selection: max 2 per sector in top slots
    sector_counts: dict[str, int] = {}
    diverse: list[dict] = []
    remainder: list[dict] = []
    for s in scored:
        if sector_counts.get(s["sector"], 0) < 2:
            diverse.append(s)
            sector_counts[s["sector"]] = sector_counts.get(s["sector"], 0) + 1
        else:
            remainder.append(s)

    return (diverse + remainder)[:top_n]


def generate_suggestions_report(suggestions: list[dict]) -> str:
    """Render top suggestions as a markdown report string."""
    lines = [
        "# Suggested Watchlist Additions",
        "",
        "Form 4 insider-buy candidates NOT currently in universe.yaml.",
        "All entries require manual review before adding. Never auto-promoted.",
        "",
    ]

    if not suggestions:
        lines += ["No candidates above threshold.", ""]
    else:
        for i, s in enumerate(suggestions, 1):
            price_str = f"${s['current_price']:.2f}" if s.get("current_price") else "N/A"
            mktcap_str = f"${s['market_cap_b']:.1f}B" if s.get("market_cap_b") else "N/A"
            sustained_str = "YES" if s["sustained"] else "NO"
            lines += [
                f"## {i}. {s['ticker']}",
                "",
                f"- **Form 4 score**: {s['form4_score']:.1f} / 100",
                f"- **Curation score**: {s['curation_score']:.1f} (includes sustained + diversity bonus)",
                f"- **Sector**: {s['sector']}",
                f"- **Sustained signal**: {sustained_str} ({s['days_with_signal']}/{s['days_sampled']} sample days above threshold)",
                f"- **Insiders**: {s['num_insiders']} ({s['num_csuite']} C-suite)",
                f"- **Total purchases**: ${s['total_dollar_buys'] / 1e3:.0f}k",
                f"- **Price / Market cap**: {price_str} / {mktcap_str}",
                f"- **63d momentum**: {s['momentum_63d_pct']:+.1f}%" if s.get("momentum_63d_pct") is not None else "- **63d momentum**: N/A",
                f"- **Why add**: {s['rationale']}",
                f"- **Risk flags**: {', '.join(s['risk_flags']) if s['risk_flags'] else 'none'}",
                "",
            ]

    lines += [
        "---",
        "",
        "## How to add",
        "",
        "Edit `universe.yaml` and append the ticker to the appropriate account's `tickers:` list.",
        "Example:",
        "```yaml",
        "  brokerage:",
        "    tickers:",
        "    - EXISTING_TICKER",
        "    - NEW_TICKER   # added from Form 4 watchlist curation",
        "```",
        "",
        "Re-run `runner.py --mode signal` after editing.",
        "",
        "> **Note**: These suggestions are research aids. Apply your own fundamental",
        "> and macro context before adding any ticker to a live account watchlist.",
        "",
    ]
    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("Watchlist curation: computing suggestions...")
    suggestions = suggest_watchlist_adds()
    print(f"Found {len(suggestions)} suggestion(s).")
    for i, s in enumerate(suggestions, 1):
        print(
            f"  {i}. {s['ticker']:<6}  score={s['curation_score']:.1f}"
            f"  form4={s['form4_score']:.1f}"
            f"  sustained={'Y' if s['sustained'] else 'N'}"
            f"  sector={s['sector']}"
        )

    report = generate_suggestions_report(suggestions)
    out_path = OUTPUT_DIR / "suggested_watchlist_additions.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Report written to {out_path}")
