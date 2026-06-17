"""
exp81 — Measure real Schwab fill slippage vs the 3 bps/side assumption used in
all backtests (BacktestConfig.slippage_bps_per_side).

Inputs:
  output/order_history.json  — every order attempt logged by schwab_client._log_order

Outputs:
  output/exp81_findings.md
  output/exp81_slippage_by_ticker.json

Status as of 2026-05-20: order_history.json does NOT currently capture the two
fields we need (fill_price, market_mid_at_submit), so this script's primary job
right now is to (a) report that cleanly and (b) measure whatever it CAN —
limit-vs-mid intent, action mix, size buckets — so the scaffolding is ready
the moment schwab_client starts persisting fills.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
ORDER_LOG = ROOT / "output" / "order_history.json"
FINDINGS_MD = ROOT / "output" / "exp81_findings.md"
PER_TICKER_JSON = ROOT / "output" / "exp81_slippage_by_ticker.json"

ASSUMED_BPS_PER_SIDE = 3.0  # BacktestConfig.slippage_bps_per_side default


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _bps(numer: float, denom: float) -> float:
    if denom <= 0:
        return float("nan")
    return (numer / denom) * 10000.0


def _signed_slippage_bps(fill: float, mid: float, action: str) -> float:
    if mid <= 0 or fill <= 0:
        return float("nan")
    sign = 1.0 if action.upper() == "BUY" else -1.0
    return ((fill - mid) * sign / mid) * 10000.0


def _time_bucket(ts: str) -> str:
    try:
        h = datetime.fromisoformat(ts).hour
    except Exception:
        return "unknown"
    if h < 10:
        return "open"
    if h >= 15:
        return "close"
    return "mid"


def _size_bucket(qty: int) -> str:
    if qty < 100:
        return "<100sh"
    if qty < 500:
        return "100-500sh"
    return ">=500sh"


def _summary(vals: list[float]) -> dict:
    vals = [v for v in vals if not (v is None or math.isnan(v))]
    if not vals:
        return {"n": 0}
    vals_sorted = sorted(vals)
    n = len(vals)

    def pct(p: float) -> float:
        if n == 1:
            return vals_sorted[0]
        i = max(0, min(n - 1, int(round(p * (n - 1)))))
        return vals_sorted[i]

    return {
        "n": n,
        "mean": round(statistics.fmean(vals), 3),
        "median": round(statistics.median(vals), 3),
        "p05": round(pct(0.05), 3),
        "p95": round(pct(0.95), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------
def load_orders() -> list[dict[str, Any]]:
    if not ORDER_LOG.exists():
        return []
    with open(ORDER_LOG) as f:
        return json.load(f)


def analyze(orders: list[dict]) -> dict:
    submitted = [o for o in orders if o.get("status") == "SUBMITTED" and not o.get("dry_run", True)]
    dry = [o for o in orders if o.get("dry_run")]

    # Records with the fields we'd need for true slippage measurement
    with_fill = [
        o for o in submitted
        if isinstance(o.get("fill_price"), (int, float))
        and isinstance(o.get("market_mid_at_submit"), (int, float))
    ]

    result: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "assumed_bps_per_side": ASSUMED_BPS_PER_SIDE,
        "counts": {
            "total_orders_logged": len(orders),
            "dry_run": len(dry),
            "submitted_live": len(submitted),
            "submitted_with_fill_data": len(with_fill),
        },
        "data_quality": {},
        "limit_intent": {},
        "by_ticker": {},
        "by_action": {},
        "by_time_of_day": {},
        "by_size_bucket": {},
        "headline_bps": None,
        "verdict": None,
    }

    # Data-quality flags
    missing_fields = []
    for f in ("fill_price", "market_mid_at_submit", "fill_timestamp"):
        present = sum(1 for o in submitted if f in o)
        if present < len(submitted):
            missing_fields.append({"field": f, "present": present, "expected": len(submitted)})
    result["data_quality"]["missing_fields_in_submitted"] = missing_fields

    # If we have NO fill data, we still report what we can about LIMIT intent.
    # limit_price is captured for every order. Without market mid at submit, we
    # cannot compute true slippage — only intent statistics.
    submitted_breakdown = {
        "by_action": dict(Counter(o.get("action") for o in submitted)),
        "by_session": dict(Counter(o.get("session") or o.get("payload", {}).get("session") for o in submitted)),
        "tickers": sorted({o.get("symbol") for o in submitted if o.get("symbol")}),
        "limit_price_range_usd": (
            (min(o["limit_price"] for o in submitted),
             max(o["limit_price"] for o in submitted))
            if submitted else None
        ),
    }
    result["limit_intent"]["submitted_breakdown"] = submitted_breakdown

    if not with_fill:
        result["verdict"] = (
            "INSUFFICIENT_DATA — order_history.json has no fill_price / "
            "market_mid_at_submit fields. Cannot validate 3 bps assumption. "
            "See schema proposal in findings.md."
        )
        return result

    # ---- We have fill data — do the real measurement ---------------------
    per_ticker_signed: dict[str, list[float]] = defaultdict(list)
    per_action_signed: dict[str, list[float]] = defaultdict(list)
    per_tod_signed: dict[str, list[float]] = defaultdict(list)
    per_size_signed: dict[str, list[float]] = defaultdict(list)
    all_signed: list[float] = []
    all_abs: list[float] = []
    fill_vs_limit_bps: list[float] = []   # >0 means filled WORSE than limit, <0 means price improvement

    for o in with_fill:
        fill = float(o["fill_price"])
        mid = float(o["market_mid_at_submit"])
        action = o.get("action", "BUY")
        signed = _signed_slippage_bps(fill, mid, action)
        all_signed.append(signed)
        all_abs.append(abs(signed))
        per_ticker_signed[o.get("symbol", "?")].append(signed)
        per_action_signed[action].append(signed)
        per_tod_signed[_time_bucket(o.get("timestamp", ""))].append(signed)
        per_size_signed[_size_bucket(int(o.get("quantity", 0)))].append(signed)

        lim = o.get("limit_price")
        if isinstance(lim, (int, float)) and lim > 0:
            # Direction-aware: did fill beat limit?
            if action.upper() == "BUY":
                fill_vs_limit_bps.append(_bps(fill - lim, lim))   # >0 = paid above limit (shouldn't happen on LIMIT)
            else:
                fill_vs_limit_bps.append(_bps(lim - fill, lim))   # >0 = sold below limit

    result["by_ticker"] = {k: _summary(v) for k, v in per_ticker_signed.items()}
    result["by_action"] = {k: _summary(v) for k, v in per_action_signed.items()}
    result["by_time_of_day"] = {k: _summary(v) for k, v in per_tod_signed.items()}
    result["by_size_bucket"] = {k: _summary(v) for k, v in per_size_signed.items()}
    result["headline_bps"] = {
        "signed_slippage": _summary(all_signed),   # >0 = adverse, <0 = price improvement
        "abs_slippage": _summary(all_abs),
        "fill_vs_limit_bps": _summary(fill_vs_limit_bps),
    }

    mean_abs = result["headline_bps"]["abs_slippage"].get("mean", float("nan"))
    if math.isnan(mean_abs):
        result["verdict"] = "INSUFFICIENT_DATA"
    elif mean_abs > 5.0:
        result["verdict"] = (
            f"OPTIMISTIC — measured {mean_abs:.2f} bps mean vs assumed "
            f"{ASSUMED_BPS_PER_SIDE} bps. Propose raising "
            f"BacktestConfig.slippage_bps_per_side to {round(mean_abs)}; "
            f"re-run W6 and document Sharpe/CAGR delta."
        )
    elif mean_abs < 2.0:
        result["verdict"] = (
            f"CONSERVATIVE — measured {mean_abs:.2f} bps mean vs assumed "
            f"{ASSUMED_BPS_PER_SIDE} bps. Backtest costs are overstated; "
            f"production edge is modestly understated. No change required."
        )
    else:
        result["verdict"] = (
            f"VALIDATED — measured {mean_abs:.2f} bps mean ≈ assumed "
            f"{ASSUMED_BPS_PER_SIDE} bps. No change required."
        )

    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
SCHEMA_PROPOSAL = """\
### Proposed schema additions to `output/order_history.json`

Add to every SUBMITTED record in `schwab_client._log_order` / a follow-up
enrichment pass:

| Field                       | Source                                                       | Notes |
|-----------------------------|--------------------------------------------------------------|-------|
| `market_mid_at_submit`      | `(bid + ask) / 2` from a fresh quote right before submit     | Capture in `place_equity_order` immediately after validation, before the POST. Use `get_quote(symbol)` (or yfinance fallback) to get bid/ask. |
| `market_bid_at_submit`      | Same quote                                                   | For asymmetric-spread analysis. |
| `market_ask_at_submit`      | Same quote                                                   | Same. |
| `fill_price`                | `get_order_status(order_hash, order_id)` → `orderActivityCollection[0].executionLegs[*].price` (qty-weighted if multiple legs) | Populate via a nightly enrichment job after Schwab finalises the fill. |
| `fill_quantity`             | Same orderActivityCollection                                  | For partial-fill handling. |
| `fill_timestamp`            | Same                                                          | For latency / time-of-day slippage analysis. |

Suggested enrichment job (separate from `place_equity_order` so live submission
stays fast and resilient): a small `enrich_fills.py` that scans
`order_history.json` for `status == "SUBMITTED"` records lacking `fill_price`,
calls `get_order_status(...)`, and writes back. Run as part of `refresh_nightly.py`.
"""


def write_findings(report: dict) -> None:
    counts = report["counts"]
    lines: list[str] = []
    lines.append("# exp81 — Real Schwab Slippage vs 3 bps Assumption\n")
    lines.append(f"_Generated: {report['generated_at']}_\n")
    lines.append("## Headline\n")
    lines.append(f"**Verdict:** {report['verdict']}\n")
    lines.append("")
    lines.append("## Order log coverage\n")
    lines.append(f"- Total orders logged: **{counts['total_orders_logged']}**")
    lines.append(f"- Dry-run previews: **{counts['dry_run']}**")
    lines.append(f"- Live SUBMITTED: **{counts['submitted_live']}**")
    lines.append(f"- SUBMITTED with usable fill+mid fields: **{counts['submitted_with_fill_data']}**")
    lines.append("")

    if report["headline_bps"] is None:
        lines.append("## Why we can't compute slippage today\n")
        lines.append(
            "`output/order_history.json` records every order attempt but never "
            "persists (a) the market mid-quote captured at submit time, or "
            "(b) the actual Schwab fill price returned via "
            "`get_order_status(...)`. Both are required to compute "
            "`(fill - mid) / mid * 10_000` per fill.\n"
        )
        missing = report["data_quality"]["missing_fields_in_submitted"]
        if missing:
            lines.append("Missing fields on live SUBMITTED records:")
            for m in missing:
                lines.append(f"- `{m['field']}`: present {m['present']}/{m['expected']}")
            lines.append("")
        lines.append("### What we CAN see from the existing data\n")
        intent = report["limit_intent"]["submitted_breakdown"]
        lines.append(f"- Live submitted by action: `{intent['by_action']}`")
        lines.append(f"- Live submitted by session: `{intent['by_session']}`")
        lines.append(f"- Tickers traded live: `{intent['tickers']}`")
        if intent["limit_price_range_usd"]:
            lo, hi = intent["limit_price_range_usd"]
            lines.append(f"- Limit-price range (USD): ${lo:.2f} — ${hi:.2f}")
        lines.append("")
        lines.append("Sample size (6 SUBMITTED, all penny/single-share probes) is "
                     "additionally too small for any statistical claim about slippage "
                     "even if the fields existed — measured fills on $1–$11 tickers "
                     "would be dominated by the $0.01 tick, producing 50–100+ bps "
                     "noise that wouldn't generalize.\n")
        lines.append("## Recommendation\n")
        lines.append("1. **Do NOT change** `BacktestConfig.slippage_bps_per_side` "
                     "(currently 3.0). The 3 bps figure is a reasonable literature "
                     "default for liquid US equities; there is zero live evidence "
                     "to override it.\n")
        lines.append("2. **Instrument first, measure later.** Land the schema "
                     "additions proposed below so that the next ~30 real fills "
                     "(target: by end of Q3 2026) are measurable. Re-run this "
                     "script then.\n")
        lines.append("3. **No CLAUDE.md change** — the 3 bps note in "
                     "`strategy_backtest.py` section of CLAUDE.md remains accurate. "
                     "Add a one-line note that real measurement is pending (exp81).\n")
        lines.append(SCHEMA_PROPOSAL)
        FINDINGS_MD.write_text("\n".join(lines), encoding="utf-8")
        return

    # ---- We had data — write the real report -----------------------------
    hb = report["headline_bps"]
    lines.append("## Headline numbers\n")
    lines.append(f"- Mean |slippage|: **{hb['abs_slippage']['mean']:.2f} bps** "
                 f"(median {hb['abs_slippage']['median']:.2f}, "
                 f"p95 {hb['abs_slippage']['p95']:.2f}, n={hb['abs_slippage']['n']})")
    lines.append(f"- Mean signed slippage (>0 = adverse): "
                 f"**{hb['signed_slippage']['mean']:+.2f} bps**")
    lines.append(f"- Assumed in backtests: **{ASSUMED_BPS_PER_SIDE:.1f} bps/side**\n")

    lines.append("## By action\n")
    for k, v in report["by_action"].items():
        lines.append(f"- {k}: mean {v.get('mean','?')} bps, n={v['n']}")
    lines.append("\n## By time-of-day\n")
    for k, v in report["by_time_of_day"].items():
        lines.append(f"- {k}: mean {v.get('mean','?')} bps, n={v['n']}")
    lines.append("\n## By size bucket\n")
    for k, v in report["by_size_bucket"].items():
        lines.append(f"- {k}: mean {v.get('mean','?')} bps, n={v['n']}")
    lines.append("\n## Limit vs fill\n")
    lines.append(f"- Fill-vs-limit mean: {hb['fill_vs_limit_bps'].get('mean','?')} bps "
                 f"(positive = filled worse than limit; should be ~0 for true LIMIT orders)")
    lines.append("")
    FINDINGS_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> dict:
    orders = load_orders()
    report = analyze(orders)
    write_findings(report)
    PER_TICKER_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(PER_TICKER_JSON, "w") as f:
        json.dump({
            "generated_at": report["generated_at"],
            "assumed_bps_per_side": ASSUMED_BPS_PER_SIDE,
            "counts": report["counts"],
            "by_ticker": report["by_ticker"],
            "verdict": report["verdict"],
        }, f, indent=2)
    print("verdict:", report["verdict"])
    print("counts:", report["counts"])
    return report


if __name__ == "__main__":
    main()
