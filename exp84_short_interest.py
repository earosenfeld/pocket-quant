"""exp84: Short interest as a free signal — feasibility + live snapshot.

DATA REALITY (discovered at runtime, see findings.md):
  yfinance exposes ONLY a current snapshot (sharesShort, shortPercentOfFloat,
  shortRatio) plus one prior-month value. There is NO historical time series
  available from yfinance. FINRA bi-monthly short interest files exist but
  require a separate ingestion pipeline (proposed as exp85).

What this script does given that gap:
  1. Pulls current short snapshot for watchlist + conviction holds + a small
     set of notorious high-short names.
  2. Computes the ONLY change signal yfinance gives us: MoM delta
     (sharesShort vs sharesShortPriorMonth) and short_ratio (days-to-cover).
  3. Scores each ticker against V1/V2/V4 rules — live ranking only.
  4. V3 (combined with inst_score) and the 2022-2025 W6 backtest are
     ABSTAINED: cannot be done without historical short-interest data.

Verdict: INSUFFICIENT_DATA for backtest. Live snapshot produced; ship decision
deferred to exp85 (FINRA scraper).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
import yfinance as yf

OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)

# Notorious high-short / squeeze-candidate names to enrich the universe so V4
# has anything to score. Static list, not used as a signal itself.
HIGH_SHORT_WATCH = [
    "GME", "AMC", "BBBY", "BYND", "CVNA", "UPST", "FFIE", "MSTR",
    "TSLA", "NIO", "PLTR", "RIVN", "LCID", "HOOD", "COIN",
]


@dataclass
class ShortSnapshot:
    ticker: str
    short_pct_of_float: float | None
    short_ratio: float | None  # days-to-cover
    shares_short: float | None
    shares_short_prior_month: float | None
    short_pct_delta_mom_abs: float | None  # absolute pp change (current - prior)
    short_pct_delta_mom_rel: float | None  # relative % change
    date_short_interest: str | None
    price: float | None
    ret_5d: float | None
    error: str | None = None


def _ts_to_iso(ts: int | None) -> str | None:
    if not ts:
        return None
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).date().isoformat()
    except Exception:
        return None


def fetch_snapshot(ticker: str) -> ShortSnapshot:
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
        spf = info.get("shortPercentOfFloat")
        sr = info.get("shortRatio")
        ss = info.get("sharesShort")
        ssp = info.get("sharesShortPriorMonth")
        float_shares = info.get("floatShares")

        # Convert MoM share-count change into pp short_pct_of_float delta if possible
        delta_abs = None
        delta_rel = None
        if ss is not None and ssp is not None and float_shares:
            curr_pct = ss / float_shares
            prior_pct = ssp / float_shares
            delta_abs = (curr_pct - prior_pct) * 100.0  # in percentage points
            if prior_pct > 0:
                delta_rel = (ss - ssp) / ssp * 100.0

        # 5d return for V4 squeeze trigger
        ret_5d = None
        price = info.get("regularMarketPrice") or info.get("currentPrice")
        try:
            hist = t.history(period="10d", auto_adjust=True)
            if len(hist) >= 6:
                ret_5d = float(hist["Close"].iloc[-1] / hist["Close"].iloc[-6] - 1.0) * 100.0
                if price is None:
                    price = float(hist["Close"].iloc[-1])
        except Exception:
            pass

        return ShortSnapshot(
            ticker=ticker,
            short_pct_of_float=spf,
            short_ratio=sr,
            shares_short=ss,
            shares_short_prior_month=ssp,
            short_pct_delta_mom_abs=delta_abs,
            short_pct_delta_mom_rel=delta_rel,
            date_short_interest=_ts_to_iso(info.get("dateShortInterest")),
            price=price,
            ret_5d=ret_5d,
        )
    except Exception as e:
        return ShortSnapshot(
            ticker=ticker, short_pct_of_float=None, short_ratio=None,
            shares_short=None, shares_short_prior_month=None,
            short_pct_delta_mom_abs=None, short_pct_delta_mom_rel=None,
            date_short_interest=None, price=None, ret_5d=None, error=str(e),
        )


def score_v1_short_covering(s: ShortSnapshot) -> dict[str, Any]:
    """V1: BUY when short_pct falling fast (covering)."""
    if s.short_pct_delta_mom_abs is None:
        return {"strategy": "V1_short_covering", "signal": None, "reason": "no_delta"}
    # Threshold scaled from -2pp/4w to -1pp/1mo (about half the window)
    if s.short_pct_delta_mom_abs <= -1.0:
        return {"strategy": "V1_short_covering", "signal": "BUY",
                "delta_mom_pp": round(s.short_pct_delta_mom_abs, 3)}
    return {"strategy": "V1_short_covering", "signal": "HOLD",
            "delta_mom_pp": round(s.short_pct_delta_mom_abs, 3)}


def score_v2_short_piling(s: ShortSnapshot) -> dict[str, Any]:
    """V2: AVOID/SELL when short_pct rising fast."""
    if s.short_pct_delta_mom_abs is None:
        return {"strategy": "V2_short_piling", "signal": None, "reason": "no_delta"}
    if s.short_pct_delta_mom_abs >= 1.0:
        return {"strategy": "V2_short_piling", "signal": "AVOID",
                "delta_mom_pp": round(s.short_pct_delta_mom_abs, 3)}
    return {"strategy": "V2_short_piling", "signal": "HOLD",
            "delta_mom_pp": round(s.short_pct_delta_mom_abs, 3)}


def score_v4_squeeze(s: ShortSnapshot) -> dict[str, Any]:
    """V4: high short_pct + positive 5d momentum = squeeze starting."""
    if s.short_pct_of_float is None or s.ret_5d is None:
        return {"strategy": "V4_squeeze", "signal": None, "reason": "missing_data"}
    spf_pct = s.short_pct_of_float * 100.0
    if spf_pct >= 20.0 and s.ret_5d >= 5.0:
        return {"strategy": "V4_squeeze", "signal": "BUY_SQUEEZE",
                "short_pct": round(spf_pct, 2), "ret_5d": round(s.ret_5d, 2)}
    return {"strategy": "V4_squeeze", "signal": "HOLD",
            "short_pct": round(spf_pct, 2), "ret_5d": round(s.ret_5d, 2)}


def main() -> int:
    started = time.time()
    with open("universe.yaml") as f:
        universe = yaml.safe_load(f)

    tickers = sorted(set(
        list(universe.get("watchlist", []))
        + list((universe.get("conviction_holds") or {}).keys())
        + list((universe.get("cost_basis") or {}).keys())
        + HIGH_SHORT_WATCH
    ))
    # Drop CUSIP-style placeholders
    tickers = [t for t in tickers if all(c.isalnum() or c == "-" for c in t)
               and not (len(t) > 6 and t[:3].isdigit())]

    print(f"[exp84] Fetching short snapshot for {len(tickers)} tickers...")
    snapshots: list[ShortSnapshot] = []
    for i, tk in enumerate(tickers):
        s = fetch_snapshot(tk)
        snapshots.append(s)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(tickers)}: {tk} spf={s.short_pct_of_float} delta={s.short_pct_delta_mom_abs}")

    # Score everything
    results: list[dict[str, Any]] = []
    for s in snapshots:
        if s.error:
            continue
        row = asdict(s)
        row["v1"] = score_v1_short_covering(s)
        row["v2"] = score_v2_short_piling(s)
        row["v4"] = score_v4_squeeze(s)
        results.append(row)

    # Aggregations
    coverage_total = len(results)
    coverage_with_spf = sum(1 for r in results if r.get("short_pct_of_float") is not None)
    coverage_with_delta = sum(1 for r in results if r.get("short_pct_delta_mom_abs") is not None)

    v1_buys = [r for r in results if r["v1"]["signal"] == "BUY"]
    v2_avoids = [r for r in results if r["v2"]["signal"] == "AVOID"]
    v4_squeezes = [r for r in results if r["v4"]["signal"] == "BUY_SQUEEZE"]

    # Lead/lag and inst_score comparison ABSTAINED — needs historical short data
    out = {
        "experiment": "exp84_short_interest",
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(time.time() - started, 1),
        "data_source": "yfinance.Ticker.info",
        "data_limitations": {
            "history_available": False,
            "snapshots_provided": "current + prior_month only",
            "implication": "Cannot run 2022-2025 W6 backtest; only live snapshot scoring possible.",
        },
        "coverage": {
            "tickers_attempted": len(tickers),
            "tickers_with_data": coverage_total,
            "tickers_with_short_pct": coverage_with_spf,
            "tickers_with_mom_delta": coverage_with_delta,
        },
        "live_signals": {
            "v1_short_covering_buys": [
                {"ticker": r["ticker"], **r["v1"]} for r in v1_buys
            ],
            "v2_short_piling_avoids": [
                {"ticker": r["ticker"], **r["v2"]} for r in v2_avoids
            ],
            "v4_squeeze_candidates": [
                {"ticker": r["ticker"], **r["v4"]} for r in v4_squeezes
            ],
        },
        "abstained": {
            "backtest_W6_2022_2025": "no historical short-interest time series",
            "v3_inst_score_combined": "needs aligned historical short series for inst_score windows",
            "lead_lag_cross_correlation": "needs >= 30d historical short-interest series",
        },
        "verdict": "INSUFFICIENT_DATA — live snapshot only; ship decision deferred to exp85 (FINRA scraper).",
        "snapshots": results,
    }

    out_path = OUT_DIR / "exp84_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[exp84] Wrote {out_path}")
    print(f"  coverage: {coverage_total}/{len(tickers)} tickers, {coverage_with_delta} with MoM delta")
    print(f"  V1 (short covering) BUYs: {len(v1_buys)}")
    print(f"  V2 (short piling) AVOIDs: {len(v2_avoids)}")
    print(f"  V4 (squeeze) candidates: {len(v4_squeezes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
