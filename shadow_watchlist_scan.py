"""
Shadow-mode scan of the full 56-ticker defensive watchlist (universe.yaml
top-level `watchlist:` key).

Context: output/live_buy_coverage_findings.md (commit d8205512) found the
watchlist is never fed into any live BUY-decision path (wiring gap), and
even if wired, 54/56 tickers would be structurally blocked by (a) missing
`_NAME_TO_TICKER` issuer-name mappings, or (b) the top-10-movers-per-
institution cap in `sec_monitor.get_institutional_ticker_sentiment()`.

This script does NOT wire the watchlist into any live path. It scores the
full watchlist read-only, via the same uncapped `inst_score_lookup.py`
parity mechanism the backtest engine and the d5eca7ad universe-track fix
use (true SEC filingDate, >=1d lag, no look-ahead), and records what BUY
verdict each ticker WOULD get under the production gate
(inst_score > 0.03, crash_risk < 65, no earnings <= 7d, factor
concentration <= 30%). Output goes only to a new shadow log file —
nothing here touches today_recommendation.py, notifier.py,
deployment_plan.py, or signal_dashboard.py.

Run: python shadow_watchlist_scan.py
"""

from __future__ import annotations

import glob
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"

# Config flag guard — this script is shadow-only. It must never be imported
# by runner.py / notifier.py / deployment_plan.py / signal_dashboard.py.
SHADOW_WATCHLIST_SCAN_ENABLED = True

INST_SCORE_BUY_THRESHOLD = 0.03   # production global gate (per-ticker overrides all reverted 2026-06-15)
CRASH_RISK_GATE = 65.0
EARNINGS_BLOCK_DAYS = 7
FACTOR_CONCENTRATION_GATE_PCT = 30.0


def _load_watchlist() -> list[str]:
    import yaml
    with open(Path(__file__).parent / "universe.yaml", encoding="utf-8") as f:
        u = yaml.safe_load(f)
    return list(u.get("watchlist", []))


def _latest_crash_risk() -> tuple[float, str]:
    """Read crash_risk_score from the most recent output/signals_<date>.json
    (already computed for today by the normal pipeline run — read-only,
    not recomputed here)."""
    files = sorted(glob.glob(str(OUTPUT_DIR / "signals_*.json")))
    if not files:
        return 50.0, ""
    latest = files[-1]
    try:
        payload = json.loads(Path(latest).read_text(encoding="utf-8"))
        mh = payload.get("market_health", {})
        return float(mh.get("crash_risk_score", 50.0)), payload.get("date", "")
    except Exception as e:
        logger.warning("shadow_watchlist_scan: could not read %s: %s", latest, e)
        return 50.0, ""


def _mapped_tickers() -> set[str]:
    from sec_monitor import _NAME_TO_TICKER
    return set(_NAME_TO_TICKER.values())


def _fetch_inst_scores(tickers: list[str], as_of: date | None = None) -> dict[str, float]:
    """inst_score per watchlist ticker via inst_score_lookup.compute_inst_score_history()
    — the same uncapped, filingDate-lagged parity path used by strategy_backtest.py
    and the d5eca7ad universe-track fix. Bypasses sec_monitor's top-10-per-institution
    cap (which only applies to get_institutional_ticker_sentiment(), the mechanism
    runner.py's live path uses).

    Lag-safe: looked up as of YESTERDAY relative to `as_of`, never same-day.
    """
    if as_of is None:
        as_of = date.today()
    lookup_date = as_of - timedelta(days=1)
    date_str = lookup_date.isoformat()
    try:
        from inst_score_lookup import compute_inst_score_history
        lookup = compute_inst_score_history(
            tickers=list(tickers), start_date=date_str, end_date=date_str,
        )
    except Exception as exc:
        logger.warning("shadow_watchlist_scan: inst_score_lookup failed for %s: %s", date_str, exc)
        return {}
    return {t: lookup.get((t, date_str), 0.0) for t in tickers}


def _earnings_block(ticker: str) -> bool:
    try:
        from earnings import _get_next_earnings_date
        ed_str = _get_next_earnings_date(ticker)
        if ed_str:
            ed = datetime.fromisoformat(ed_str).date()
            days_to = (ed - date.today()).days
            return 0 <= days_to <= EARNINGS_BLOCK_DAYS
    except Exception:
        pass
    return False


def _over_concentrated_factors() -> set[str]:
    try:
        import yaml
        from factor_exposure import compute_factor_exposure
        with open(Path(__file__).parent / "universe.yaml", encoding="utf-8") as f:
            universe = yaml.safe_load(f)
        exposure = compute_factor_exposure(universe)
        return {f for f, d in exposure.items() if d.get("pct", 0) >= FACTOR_CONCENTRATION_GATE_PCT}
    except Exception as e:
        logger.warning("shadow_watchlist_scan: factor exposure unavailable: %s", e)
        return set()


def _ticker_factor(ticker: str) -> str:
    try:
        from factor_exposure import _ticker_to_factor
        return _ticker_to_factor(ticker)
    except Exception:
        return "Unclassified"


def run_shadow_scan(as_of: date | None = None) -> dict:
    if not SHADOW_WATCHLIST_SCAN_ENABLED:
        return {}
    if as_of is None:
        as_of = date.today()

    watchlist = _load_watchlist()
    mapped = _mapped_tickers()
    crash_risk, crash_asof_date = _latest_crash_risk()
    over_concentrated = _over_concentrated_factors()
    inst_scores = _fetch_inst_scores(watchlist, as_of=as_of)

    tickers_out = {}
    nonzero_count = 0
    buy_count = 0
    unmapped = []

    for ticker in watchlist:
        is_mapped = ticker in mapped
        if not is_mapped:
            unmapped.append(ticker)
        inst_score = inst_scores.get(ticker, 0.0)
        if inst_score != 0.0:
            nonzero_count += 1

        reasons = []
        if not is_mapped:
            reasons.append("unmapped")
        if inst_score <= INST_SCORE_BUY_THRESHOLD:
            reasons.append("no_inst_signal")
        earnings_block = _earnings_block(ticker)
        if earnings_block:
            reasons.append("earnings_within_7d")
        if crash_risk >= CRASH_RISK_GATE:
            reasons.append("crash_risk_elevated")
        factor = _ticker_factor(ticker)
        factor_blocked = factor in over_concentrated
        if factor_blocked:
            reasons.append("factor_over_concentrated")

        would_buy = (
            is_mapped
            and inst_score > INST_SCORE_BUY_THRESHOLD
            and not earnings_block
            and crash_risk < CRASH_RISK_GATE
            and not factor_blocked
        )
        if would_buy:
            buy_count += 1

        tickers_out[ticker] = {
            "mapped": is_mapped,
            "inst_score": inst_score,
            "factor": factor,
            "earnings_block": earnings_block,
            "would_buy": would_buy,
            "reasons": reasons if not would_buy else [],
        }

    result = {
        "date": as_of.isoformat(),
        "shadow_mode": True,
        "note": (
            "SHADOW ONLY — for evaluation of the watchlist-wiring-gap fix "
            "(output/live_buy_coverage_findings.md, commit d8205512). "
            "NOT fed into today_recommendation, notifier, deployment_plan, "
            "or signal_dashboard. Production live gates are unchanged."
        ),
        "crash_risk_score": crash_risk,
        "crash_risk_as_of_signals_date": crash_asof_date,
        "gates": {
            "inst_score_buy_threshold": INST_SCORE_BUY_THRESHOLD,
            "crash_risk_gate": CRASH_RISK_GATE,
            "earnings_block_days": EARNINGS_BLOCK_DAYS,
            "factor_concentration_gate_pct": FACTOR_CONCENTRATION_GATE_PCT,
        },
        "summary": {
            "total_watchlist": len(watchlist),
            "nonzero_inst_score": nonzero_count,
            "would_buy_count": buy_count,
            "unmapped_count": len(unmapped),
            "unmapped_tickers": sorted(unmapped),
        },
        "tickers": tickers_out,
    }
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    result = run_shadow_scan()
    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"shadow_watchlist_signals_{result['date']}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    s = result["summary"]
    print(
        f"shadow_watchlist_scan: {s['nonzero_inst_score']}/{s['total_watchlist']} "
        f"tickers have nonzero inst_score, {s['would_buy_count']} would BUY today, "
        f"{s['unmapped_count']} still unmapped: {s['unmapped_tickers']}"
    )
    print(f"Written to {out_path}")


if __name__ == "__main__":
    main()
