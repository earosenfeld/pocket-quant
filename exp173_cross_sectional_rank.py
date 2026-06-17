"""
exp173 — Cross-sectional inst_score ranking BUY variants.

Hypothesis: an absolute threshold (inst_score > 0.03) floods in bull markets
and starves in bear markets. A relative (cross-sectional rank) gate adapts.
Academic standard for factor strategies (Fama-French, Asness).

Variants tested on W6 (2022-04-01 -> 2025-04-01):
  V_ABSOLUTE_BASELINE  : inst_score > 0.03 (current production)
  V_RANK_TOP1          : top 1 ticker by inst_score each trading day
  V_RANK_TOP3          : top 3 per day
  V_RANK_TOP5          : top 5 per day
  V_RANK_TOP_DECILE    : top 10% (~4 tickers on ~38-ticker universe)
  V_RANK_PERCENTILE_75 : tickers with inst_score in top 25% of today's universe

Rank variants additionally require the chosen ticker's score > 0 (no
"least-negative" picks when nobody is buying).

Metrics per variant:
  - signals per day (mean / median)
  - unique BUYs over the window
  - 5d / 20d hit rate (return > 0)
  - beat-SPY rate (forward return > SPY return over same window)
  - mean alpha vs SPY (5d, 20d)
  - HHI on ticker frequency

Decision rule:
  SURVIVES (deploy)   : 20d hit-rate >= baseline + 2pp AND top-1 ticker fraction <= 25%
  INCONCLUSIVE        : in between
  NOISE               : worse than baseline

If any variant SURVIVES, append a "NEEDS OOS VALIDATION" section to findings.
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from inst_score_lookup import compute_inst_score_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exp173")

ROOT = Path(__file__).parent
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)

W6_START, W6_END = "2022-04-01", "2025-04-01"
BASELINE_T = 0.03
FWD_5 = 5
FWD_20 = 20
SURVIVES_LIFT_PP = 2.0
SURVIVES_MAX_TICKER_FRAC = 0.25


def load_tickers() -> list[str]:
    u = yaml.safe_load(open(ROOT / "universe.yaml"))
    ts: set[str] = set()
    accts = u["accounts"]
    accts_iter = accts.values() if isinstance(accts, dict) else accts
    for a in accts_iter:
        if not isinstance(a, dict):
            continue
        for t in (a.get("tickers") or []):
            ts.add(t)
        for t in (a.get("current_holdings") or []):
            ts.add(t)
    for t in (u.get("watchlist") or []):
        ts.add(t)
    return sorted([t for t in ts if t.replace(".", "").isalpha() and len(t) <= 5])


def fetch_close(ticker: str, start: str, end: str) -> pd.Series | None:
    end_buf = (pd.Timestamp(end) + pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    delays = [30, 60, 120]
    for attempt in range(3):
        try:
            df = yf.download(ticker, start=start, end=end_buf, progress=False, auto_adjust=True)
            if df is None or df.empty:
                raise ValueError("empty")
            close = df["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.dropna()
            if close.index.tz is not None:
                close.index = close.index.tz_localize(None)
            return close.sort_index()
        except Exception as e:
            if attempt == 2:
                log.warning("price fetch failed for %s: %s", ticker, e)
                return None
            time.sleep(delays[attempt])
    return None


def build_score_panel(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Return DataFrame indexed by date (calendar daily), columns=tickers, values=inst_score
    (0.0 where absent)."""
    log.info("Building inst_score history %s -> %s ...", start, end)
    lookup = compute_inst_score_history(tickers, start, end)
    log.info("inst_score lookup entries: %d", len(lookup))
    by_date: dict[pd.Timestamp, dict[str, float]] = defaultdict(dict)
    for (tk, dstr), v in lookup.items():
        by_date[pd.Timestamp(dstr)][tk] = float(v)
    if not by_date:
        return pd.DataFrame(columns=tickers)
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    df = pd.DataFrame(0.0, index=idx, columns=tickers)
    for d, m in by_date.items():
        if d in df.index:
            for tk, v in m.items():
                if tk in df.columns:
                    df.at[d, tk] = v
    return df


def forward_return(prices: pd.Series, entry_date: pd.Timestamp, fwd_days: int) -> float | None:
    if prices is None or prices.empty:
        return None
    idx = prices.index.searchsorted(entry_date)
    if idx >= len(prices):
        return None
    exit_idx = idx + fwd_days
    if exit_idx >= len(prices):
        return None
    p0 = float(prices.iloc[idx])
    p1 = float(prices.iloc[exit_idx])
    if p0 <= 0 or not np.isfinite(p0) or not np.isfinite(p1):
        return None
    return (p1 - p0) / p0


def pick_for_day(scores_today: pd.Series, variant: str) -> list[str]:
    """Return list of tickers BUY'd this day under the given variant.

    scores_today: Series indexed by ticker, value = inst_score on this trading day.
    """
    s = scores_today.dropna()
    if s.empty:
        return []
    if variant == "V_ABSOLUTE_BASELINE":
        return s[s > BASELINE_T].index.tolist()

    # Rank variants: must have positive conviction (>0). "Least-negative" is not a BUY.
    s_pos = s[s > 0.0]
    if s_pos.empty:
        return []
    ranked = s_pos.sort_values(ascending=False)
    n_universe = len(s)  # rank denominator is full universe (incl. zeros)

    if variant == "V_RANK_TOP1":
        return ranked.index[:1].tolist()
    if variant == "V_RANK_TOP3":
        return ranked.index[:3].tolist()
    if variant == "V_RANK_TOP5":
        return ranked.index[:5].tolist()
    if variant == "V_RANK_TOP_DECILE":
        k = max(1, math.ceil(n_universe * 0.10))
        return ranked.index[:k].tolist()
    if variant == "V_RANK_PERCENTILE_75":
        # Top 25% of *today's universe* by score (incl. zeros).
        cutoff = s.quantile(0.75)
        # require score strictly > cutoff and > 0
        sel = ranked[ranked > cutoff]
        return sel.index.tolist()
    raise ValueError(f"unknown variant {variant}")


def compute_variant_metrics(
    variant: str,
    panel: pd.DataFrame,            # inst_score panel, daily index
    prices: dict[str, pd.Series],
    spy: pd.Series,
    trading_dates: pd.DatetimeIndex,
) -> dict:
    """Walk forward; compute hit rate / beat-SPY / alpha at 5d and 20d horizons."""
    fires_per_day: list[int] = []
    ticker_freq: Counter = Counter()
    records: list[dict] = []   # (date, ticker, ret5, ret20, spy5, spy20)

    for d in trading_dates:
        if d not in panel.index:
            continue
        scores_today = panel.loc[d]
        picks = pick_for_day(scores_today, variant)
        fires_per_day.append(len(picks))
        for tk in picks:
            if tk not in prices:
                continue
            r5 = forward_return(prices[tk], d, FWD_5)
            r20 = forward_return(prices[tk], d, FWD_20)
            s5 = forward_return(spy, d, FWD_5)
            s20 = forward_return(spy, d, FWD_20)
            if r20 is None or s20 is None:
                continue
            ticker_freq[tk] += 1
            records.append({
                "date": d.strftime("%Y-%m-%d"),
                "ticker": tk,
                "ret5": r5, "ret20": r20,
                "spy5": s5, "spy20": s20,
                "alpha5": (r5 - s5) if (r5 is not None and s5 is not None) else None,
                "alpha20": (r20 - s20) if (r20 is not None and s20 is not None) else None,
            })

    n = len(records)
    if n == 0:
        return {
            "variant": variant, "n_signals": 0, "n_unique_buys": 0,
            "signals_per_day_mean": 0.0, "signals_per_day_median": 0.0,
            "hit_5d": None, "hit_20d": None,
            "beat_spy_5d": None, "beat_spy_20d": None,
            "mean_alpha_5d_pp": None, "mean_alpha_20d_pp": None,
            "hhi": None, "top_ticker_fraction": None,
            "top_ticker": None,
        }

    def safe_rate(predicate, key) -> float:
        vals = [r for r in records if r[key] is not None]
        if not vals:
            return float("nan")
        return sum(1 for r in vals if predicate(r)) / len(vals)

    hit_5d = safe_rate(lambda r: r["ret5"] > 0, "ret5")
    hit_20d = safe_rate(lambda r: r["ret20"] > 0, "ret20")
    beat5 = safe_rate(lambda r: (r["ret5"] is not None and r["spy5"] is not None and r["ret5"] > r["spy5"]), "ret5")
    beat20 = safe_rate(lambda r: (r["ret20"] is not None and r["spy20"] is not None and r["ret20"] > r["spy20"]), "ret20")

    a5 = [r["alpha5"] for r in records if r["alpha5"] is not None]
    a20 = [r["alpha20"] for r in records if r["alpha20"] is not None]
    mean_a5 = (sum(a5) / len(a5)) if a5 else None
    mean_a20 = (sum(a20) / len(a20)) if a20 else None

    total = sum(ticker_freq.values())
    hhi = sum((c / total) ** 2 for c in ticker_freq.values()) if total else None
    top_tk, top_n = ticker_freq.most_common(1)[0] if ticker_freq else (None, 0)
    top_frac = top_n / total if total else None

    return {
        "variant": variant,
        "n_signals": n,
        "n_unique_buys": len(ticker_freq),
        "signals_per_day_mean": float(np.mean(fires_per_day)) if fires_per_day else 0.0,
        "signals_per_day_median": float(np.median(fires_per_day)) if fires_per_day else 0.0,
        "hit_5d": float(hit_5d) if hit_5d == hit_5d else None,
        "hit_20d": float(hit_20d) if hit_20d == hit_20d else None,
        "beat_spy_5d": float(beat5) if beat5 == beat5 else None,
        "beat_spy_20d": float(beat20) if beat20 == beat20 else None,
        "mean_alpha_5d_pp": (mean_a5 * 100.0) if mean_a5 is not None else None,
        "mean_alpha_20d_pp": (mean_a20 * 100.0) if mean_a20 is not None else None,
        "hhi": float(hhi) if hhi is not None else None,
        "top_ticker_fraction": float(top_frac) if top_frac is not None else None,
        "top_ticker": top_tk,
        "ticker_freq": dict(ticker_freq.most_common(10)),
    }


def main() -> int:
    tickers = load_tickers()
    log.info("Universe: %d tickers", len(tickers))

    panel = build_score_panel(tickers, W6_START, W6_END)
    if panel.empty:
        log.error("inst_score panel empty — aborting")
        return 1
    nonzero_by_day = (panel != 0).sum(axis=1)
    log.info("inst_score panel shape: %s; mean tickers-with-score/day = %.1f",
             panel.shape, float(nonzero_by_day.mean()))

    log.info("Fetching prices for %d tickers + SPY...", len(tickers))
    prices: dict[str, pd.Series] = {}
    for tk in tickers:
        p = fetch_close(tk, W6_START, W6_END)
        if p is not None and len(p) > 0:
            prices[tk] = p
    spy = fetch_close("SPY", W6_START, W6_END)
    if spy is None:
        log.error("SPY fetch failed")
        return 1
    log.info("Got prices for %d/%d tickers + SPY", len(prices), len(tickers))

    # Trading dates from SPY index, restricted to W6 window
    trading_dates = spy.index[(spy.index >= pd.Timestamp(W6_START)) &
                              (spy.index < pd.Timestamp(W6_END))]
    log.info("Trading days in W6: %d", len(trading_dates))

    variants = [
        "V_ABSOLUTE_BASELINE",
        "V_RANK_TOP1",
        "V_RANK_TOP3",
        "V_RANK_TOP5",
        "V_RANK_TOP_DECILE",
        "V_RANK_PERCENTILE_75",
    ]
    results = []
    for v in variants:
        log.info("Evaluating %s ...", v)
        r = compute_variant_metrics(v, panel, prices, spy, trading_dates)
        results.append(r)
        log.info("  n=%d hit20=%s beat20=%s alpha20=%s hhi=%s top=%s(%s)",
                 r["n_signals"],
                 f"{r['hit_20d']:.3f}" if r["hit_20d"] is not None else "—",
                 f"{r['beat_spy_20d']:.3f}" if r["beat_spy_20d"] is not None else "—",
                 f"{r['mean_alpha_20d_pp']:+.2f}pp" if r["mean_alpha_20d_pp"] is not None else "—",
                 f"{r['hhi']:.3f}" if r["hhi"] is not None else "—",
                 r["top_ticker"], r["top_ticker_fraction"])

    # Decision
    baseline = next(r for r in results if r["variant"] == "V_ABSOLUTE_BASELINE")
    base_hit = baseline["hit_20d"] or 0.0
    for r in results:
        if r["variant"] == "V_ABSOLUTE_BASELINE":
            r["verdict"] = "BASELINE"
            continue
        if r["n_signals"] < 30 or r["hit_20d"] is None:
            r["verdict"] = "INSUFFICIENT_DATA"
            continue
        lift_pp = (r["hit_20d"] - base_hit) * 100.0
        too_concentrated = (r["top_ticker_fraction"] or 1.0) > SURVIVES_MAX_TICKER_FRAC
        if lift_pp >= SURVIVES_LIFT_PP and not too_concentrated:
            r["verdict"] = "SURVIVES"
        elif lift_pp < 0:
            r["verdict"] = "NOISE"
        else:
            r["verdict"] = "INCONCLUSIVE"

    survivors = [r for r in results if r["verdict"] == "SURVIVES"]

    # Write JSON
    (OUTPUT / "exp173_results.json").write_text(
        json.dumps({
            "window": {"start": W6_START, "end": W6_END},
            "universe_size": len(tickers),
            "tickers_with_prices": len(prices),
            "trading_days": len(trading_dates),
            "baseline_threshold": BASELINE_T,
            "decision_rule": {
                "survives_lift_pp": SURVIVES_LIFT_PP,
                "survives_max_top_ticker_fraction": SURVIVES_MAX_TICKER_FRAC,
            },
            "results": results,
        }, indent=2, default=float)
    )

    # Findings markdown
    def fmt_pct(x):
        return "—" if x is None else f"{x:.3f}"

    def fmt_pp(x):
        return "—" if x is None else f"{x:+.2f}pp"

    md = []
    md.append("# exp173 — Cross-Sectional inst_score Ranking BUY Variants\n")
    md.append(f"**Window (W6):** {W6_START} -> {W6_END}")
    md.append(f"**Universe:** {len(tickers)} tickers from universe.yaml ({len(prices)} with price data)")
    md.append(f"**Trading days:** {len(trading_dates)}")
    md.append(f"**Baseline:** inst_score > {BASELINE_T} (current production gate)")
    md.append("**Forward horizons:** 5d, 20d (close-to-close)\n")

    md.append("## Variant definitions\n")
    md.append("- `V_ABSOLUTE_BASELINE` — fire every day inst_score > 0.03 (production)")
    md.append("- `V_RANK_TOP1` — top 1 ticker by inst_score each day (score > 0 required)")
    md.append("- `V_RANK_TOP3` — top 3 per day")
    md.append("- `V_RANK_TOP5` — top 5 per day")
    md.append(f"- `V_RANK_TOP_DECILE` — top 10% by count (~{max(1, math.ceil(len(tickers) * 0.10))} of {len(tickers)})")
    md.append("- `V_RANK_PERCENTILE_75` — tickers with inst_score in top 25% of today's distribution\n")

    md.append("## Results\n")
    md.append("| Variant | n | unique | sig/day mean | hit 5d | hit 20d | beat SPY 5d | beat SPY 20d | alpha 5d | alpha 20d | HHI | top tk | top % | Verdict |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:---:|")
    for r in results:
        md.append("| {v} | {n} | {u} | {sd:.1f} | {h5} | {h20} | {b5} | {b20} | {a5} | {a20} | {hhi} | {tt} | {tf} | {vd} |".format(
            v=r["variant"], n=r["n_signals"], u=r["n_unique_buys"],
            sd=r["signals_per_day_mean"],
            h5=fmt_pct(r["hit_5d"]), h20=fmt_pct(r["hit_20d"]),
            b5=fmt_pct(r["beat_spy_5d"]), b20=fmt_pct(r["beat_spy_20d"]),
            a5=fmt_pp(r["mean_alpha_5d_pp"]), a20=fmt_pp(r["mean_alpha_20d_pp"]),
            hhi="—" if r["hhi"] is None else f"{r['hhi']:.3f}",
            tt=(r["top_ticker"] or "—"),
            tf="—" if r["top_ticker_fraction"] is None else f"{r['top_ticker_fraction']*100:.0f}%",
            vd=r["verdict"],
        ))
    md.append("")

    md.append("## Decision rule\n")
    md.append(f"- **SURVIVES**: 20d hit-rate >= baseline + {SURVIVES_LIFT_PP}pp AND top-ticker concentration <= {int(SURVIVES_MAX_TICKER_FRAC*100)}%")
    md.append("- **NOISE**: worse than baseline on 20d hit-rate")
    md.append("- **INCONCLUSIVE**: in between\n")

    md.append("## VERDICT\n")
    if survivors:
        md.append("**Survivors:** " + ", ".join(s["variant"] for s in survivors))
        md.append("")
        md.append("## NEEDS OOS VALIDATION\n")
        md.append("Schedule exp173a: rerun the surviving variant(s) on W3 (2019-04-01 -> 2022-04-01).")
        md.append("Survival rule on W3: 20d hit-rate >= V_ABSOLUTE_BASELINE on W3 + 1pp AND n >= 30.")
        md.append("")
        md.append("### Integration plan (if W3 also survives)")
        md.append("1. Add `inst_score_buy_mode` config (\"absolute\" | \"rank_topN\" | \"rank_percentile\") to `BacktestConfig` and runner.")
        md.append("2. Default remains \"absolute\" (production-safe). New mode is opt-in.")
        md.append("3. Wire ranking logic into `runner.py::_get_signal` BUY gate; for rank modes, collect today's universe scores first then fire on the top-N (replaces `inst_score > T` check).")
        md.append("4. Validate aggregate W6 + W3 hit rates match this experiment after wiring.")
        md.append("5. the operator reviews + flips default in `config.yaml` if numbers reconfirm.")
    else:
        winners_by_hit = sorted([r for r in results if r["variant"] != "V_ABSOLUTE_BASELINE" and r["hit_20d"] is not None],
                                key=lambda x: x["hit_20d"], reverse=True)
        if winners_by_hit:
            top = winners_by_hit[0]
            lift = (top["hit_20d"] - base_hit) * 100.0
            md.append(f"**No variant survives.** Best rank variant ({top['variant']}) shows {lift:+.2f}pp lift vs baseline (need +{SURVIVES_LIFT_PP}pp).")
            md.append("")
            md.append("**SHIP DECISION: REJECT.** Cross-sectional ranking does not beat the absolute 0.03 threshold on W6. Keep current production gate.")
        else:
            md.append("**SHIP DECISION: REJECT.** No variant produced enough signals to evaluate.")

    md.append("")
    md.append(f"- Experiment date: {date.today().isoformat()}")
    (OUTPUT / "exp173_findings.md").write_text("\n".join(md), encoding="utf-8")

    log.info("=== exp173 done ===")
    log.info("Baseline 20d hit: %.4f (n=%d)", base_hit, baseline["n_signals"])
    for r in results:
        if r["variant"] == "V_ABSOLUTE_BASELINE":
            continue
        log.info("%-25s n=%4d hit20=%s verdict=%s",
                 r["variant"], r["n_signals"],
                 f"{r['hit_20d']:.4f}" if r["hit_20d"] is not None else "—",
                 r["verdict"])
    log.info("Survivors: %d", len(survivors))
    return 0


if __name__ == "__main__":
    sys.exit(main())
