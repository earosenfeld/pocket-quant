"""
exp174 — inst_score CROSSING-event BUY semantics test.

Hypothesis: alpha is concentrated in the first few days after inst_score crosses
from ≤0.03 to >0.03 (the "crossing event"). Daily-fires while above the
threshold are dilutive — equivalent to averaging-down on the same conviction.

Variants tested on W6 (2022-04-01 → 2025-04-01):

  V_BASELINE         : every day inst_score > 0.03 (current production)
  V_CROSSING_ONLY    : only day-0 of each run above 0.03 (one fire per crossing)
  V_CROSSING_3DAY    : days 0-2 after each crossing
  V_CROSSING_DELTA   : day where inst_score increased ≥0.02 vs value 7 trading
                       days prior AND inst_score > 0.03 (momentum in conviction)
  V_COOLDOWN         : day-0 of each run, plus subsequent days above-threshold
                       only if ≥14 calendar days since prior fire (no daily DCA)

Metrics per variant: n_signals, 5d/20d hit rate, beat-SPY rate, mean alpha,
per-ticker concentration. Plus an ALPHA-DECAY curve computed on V_BASELINE
showing mean alpha by "days since crossing".

Decision rules:
  SURVIVES: V_CROSSING_ONLY or V_CROSSING_3DAY beats V_BASELINE hit rate by
            ≥3pp AND n≥30 → schedule W3 OOS validation.
  INCONCLUSIVE: borderline.
  NOISE: otherwise.

Per reliability-first: positive → NEEDS OOS VALIDATION (W3).
"""
from __future__ import annotations

import json
import logging
import statistics as st
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from inst_score_lookup import compute_inst_score_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exp174")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

W6_START = "2022-04-01"
W6_END = "2025-04-01"
THRESHOLD = 0.03
DELTA_LOOKBACK = 7         # trading days for V_CROSSING_DELTA
DELTA_MIN = 0.02           # min inst_score increase over lookback
COOLDOWN_DAYS = 14         # calendar days for V_COOLDOWN
HORIZONS = (5, 20)
DECAY_MAX_DAYS = 30        # alpha-decay curve length


def load_tickers() -> list[str]:
    u = yaml.safe_load(open("universe.yaml"))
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


def fetch_prices(tickers: list[str], start: str, end: str) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    end_buf = (pd.Timestamp(end) + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
    for tk in tickers:
        for attempt, wait in enumerate((0, 30, 60, 120)):
            if wait:
                time.sleep(wait)
            try:
                df = yf.download(tk, start=start, end=end_buf, progress=False, auto_adjust=True)
                if df is None or df.empty:
                    raise ValueError("empty")
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close.index = pd.to_datetime(close.index).tz_localize(None)
                out[tk] = close.sort_index()
                break
            except Exception as e:
                if attempt == 3:
                    log.warning("price fetch failed for %s: %s", tk, e)
    return out


def fetch_spy(start: str, end: str) -> pd.Series:
    return fetch_prices(["SPY"], start, end)["SPY"]


def build_signal_dates(score: pd.Series, variant: str) -> list[pd.Timestamp]:
    """Return signal-fire trading dates per variant, given a per-ticker daily inst_score series.

    Assumes score is indexed by *all calendar days* (the inst_score_lookup builds a daily
    calendar). We intersect with trading dates downstream via price index.
    """
    s = score.sort_index()
    above = s > THRESHOLD
    # crossing = day where above is True and the prior day was not True
    prior = above.shift(1, fill_value=False)
    crossings = above & ~prior  # boolean
    crossing_dates = list(crossings.index[crossings.values])

    if variant == "V_BASELINE":
        return list(s.index[above.values])

    if variant == "V_CROSSING_ONLY":
        return crossing_dates

    if variant == "V_CROSSING_3DAY":
        out = []
        # For each crossing, take that day + the next two calendar days where above remains True
        idx_list = list(s.index)
        idx_pos = {d: i for i, d in enumerate(idx_list)}
        for cd in crossing_dates:
            i0 = idx_pos[cd]
            for k in range(3):
                j = i0 + k
                if j >= len(idx_list):
                    break
                if above.iloc[j]:
                    out.append(idx_list[j])
                else:
                    break
        return out

    if variant == "V_CROSSING_DELTA":
        # Compute 7-trading-day prior delta. Use trading-day shift via dropna(score)
        out = []
        s_nonan = s.dropna()
        delta = s_nonan - s_nonan.shift(DELTA_LOOKBACK)
        gate = (s_nonan > THRESHOLD) & (delta >= DELTA_MIN)
        out = list(gate.index[gate.values])
        return out

    if variant == "V_COOLDOWN":
        out = []
        last_fire: pd.Timestamp | None = None
        for d, is_above in above.items():
            if not is_above:
                continue
            if last_fire is None or (d - last_fire).days >= COOLDOWN_DAYS:
                out.append(d)
                last_fire = d
        return out

    raise ValueError(variant)


def compute_returns(
    signal_dates: list[pd.Timestamp],
    price: pd.Series,
    spy: pd.Series,
    horizon: int,
) -> list[dict]:
    """For each signal date, compute forward return + alpha vs SPY at horizon."""
    rows = []
    for d in signal_dates:
        # snap to the next trading day in price index
        try:
            idx = price.index.searchsorted(d)
        except Exception:
            continue
        if idx >= len(price):
            continue
        entry_date = price.index[idx]
        exit_idx = idx + horizon
        if exit_idx >= len(price):
            continue
        p0 = float(price.iloc[idx])
        p1 = float(price.iloc[exit_idx])
        if p0 <= 0 or not np.isfinite(p0) or not np.isfinite(p1):
            continue
        ret = (p1 - p0) / p0
        # SPY alpha
        sidx = spy.index.searchsorted(entry_date)
        sj = sidx + horizon
        if sidx >= len(spy) or sj >= len(spy):
            continue
        s0 = float(spy.iloc[sidx])
        s1 = float(spy.iloc[sj])
        if s0 <= 0:
            continue
        spy_ret = (s1 - s0) / s0
        rows.append({
            "entry_date": entry_date,
            "ret": ret,
            "spy_ret": spy_ret,
            "alpha": ret - spy_ret,
        })
    return rows


def summarize_variant(per_ticker_rows: dict[str, list[dict]], horizon: int) -> dict:
    flat = [r for rows in per_ticker_rows.values() for r in rows]
    n = len(flat)
    if n == 0:
        return {"n": 0, "horizon": horizon}
    rets = [r["ret"] for r in flat]
    alphas = [r["alpha"] for r in flat]
    hit_pos = sum(1 for r in rets if r > 0) / n
    beat_spy = sum(1 for a in alphas if a > 0) / n
    mean_ret = st.mean(rets)
    mean_alpha = st.mean(alphas)
    t_stat = None
    if n > 1:
        sd = st.stdev(alphas)
        if sd > 0:
            t_stat = mean_alpha / (sd / n ** 0.5)
    # per-ticker concentration
    per_tk_counts = {tk: len(rows) for tk, rows in per_ticker_rows.items() if rows}
    counts = list(per_tk_counts.values())
    return {
        "horizon": horizon,
        "n": n,
        "hit_rate_pos": round(hit_pos, 4),
        "beat_spy_rate": round(beat_spy, 4),
        "mean_return": round(mean_ret, 5),
        "mean_alpha": round(mean_alpha, 5),
        "alpha_t": round(t_stat, 3) if t_stat is not None else None,
        "n_tickers_firing": len(per_tk_counts),
        "signals_per_ticker_p50": int(np.percentile(counts, 50)) if counts else 0,
        "signals_per_ticker_p90": int(np.percentile(counts, 90)) if counts else 0,
        "signals_per_ticker_max": max(counts) if counts else 0,
    }


def compute_alpha_decay(
    score: pd.Series,
    price: pd.Series,
    spy: pd.Series,
    horizon: int = 20,
    max_days: int = DECAY_MAX_DAYS,
) -> list[dict]:
    """
    For the BASELINE strategy, attribute each fire to "days since crossing"
    and bucket mean alpha by that bucket.
    """
    s = score.sort_index()
    above = s > THRESHOLD
    prior = above.shift(1, fill_value=False)
    is_crossing = (above & ~prior)
    # walk through and assign each "above" day a days_since_crossing counter
    counter = -1
    rows = []
    for d, ab in above.items():
        if not ab:
            counter = -1
            continue
        if is_crossing.loc[d]:
            counter = 0
        else:
            if counter < 0:
                continue
            counter += 1
        if counter > max_days:
            continue
        # compute forward return + alpha
        idx = price.index.searchsorted(d)
        if idx >= len(price):
            continue
        entry_date = price.index[idx]
        exit_idx = idx + horizon
        if exit_idx >= len(price):
            continue
        p0 = float(price.iloc[idx]); p1 = float(price.iloc[exit_idx])
        if p0 <= 0 or not np.isfinite(p0) or not np.isfinite(p1):
            continue
        ret = (p1 - p0) / p0
        sidx = spy.index.searchsorted(entry_date); sj = sidx + horizon
        if sidx >= len(spy) or sj >= len(spy):
            continue
        s0 = float(spy.iloc[sidx]); s1 = float(spy.iloc[sj])
        if s0 <= 0:
            continue
        alpha = ret - (s1 - s0) / s0
        rows.append({"days_since_cross": counter, "ret": ret, "alpha": alpha})
    return rows


def main() -> int:
    log.info("=== exp174 inst_score CROSSING-event BUY semantics ===")
    tickers = load_tickers()
    log.info("Universe: %d tickers", len(tickers))

    log.info("Building inst_score history %s → %s ...", W6_START, W6_END)
    lookup = compute_inst_score_history(tickers, W6_START, W6_END)
    log.info("inst_score lookup entries: %d", len(lookup))

    # Reshape to per-ticker daily series
    by_ticker: dict[str, dict[pd.Timestamp, float]] = {tk: {} for tk in tickers}
    for (tk, dstr), v in lookup.items():
        if tk in by_ticker:
            by_ticker[tk][pd.Timestamp(dstr)] = float(v)
    scores: dict[str, pd.Series] = {}
    for tk in tickers:
        if by_ticker[tk]:
            scores[tk] = pd.Series(by_ticker[tk]).sort_index()
        else:
            scores[tk] = pd.Series(dtype=float)
    tickers_with_data = [t for t in tickers if len(scores[t]) > 0]
    log.info("Tickers with inst_score data: %d", len(tickers_with_data))

    log.info("Fetching SPY ...")
    spy = fetch_spy(W6_START, W6_END)
    log.info("Fetching prices for %d tickers ...", len(tickers_with_data))
    prices = fetch_prices(tickers_with_data, W6_START, W6_END)
    log.info("Got prices for %d", len(prices))

    universe = [t for t in tickers_with_data if t in prices]
    log.info("Final universe: %d", len(universe))

    variants = [
        "V_BASELINE",
        "V_CROSSING_ONLY",
        "V_CROSSING_3DAY",
        "V_CROSSING_DELTA",
        "V_COOLDOWN",
    ]

    # For each variant × horizon collect per-ticker rows
    variant_results = {}
    for v in variants:
        per_ticker_h = {h: {} for h in HORIZONS}
        for tk in universe:
            dates = build_signal_dates(scores[tk], v)
            if not dates:
                continue
            for h in HORIZONS:
                rows = compute_returns(dates, prices[tk], spy, h)
                if rows:
                    per_ticker_h[h][tk] = rows
        variant_results[v] = {
            f"{h}d": summarize_variant(per_ticker_h[h], h) for h in HORIZONS
        }
        log.info("%s: 20d n=%d hit=%.4f beat_spy=%.4f alpha=%.5f",
                 v, variant_results[v]["20d"]["n"],
                 variant_results[v]["20d"].get("hit_rate_pos", float("nan")),
                 variant_results[v]["20d"].get("beat_spy_rate", float("nan")),
                 variant_results[v]["20d"].get("mean_alpha", float("nan")))

    # ── Alpha decay curve on BASELINE ──────────────────────────────────────
    log.info("Computing alpha-decay curve on BASELINE ...")
    decay_rows: list[dict] = []
    for tk in universe:
        decay_rows.extend(compute_alpha_decay(scores[tk], prices[tk], spy, horizon=20))
    decay_df = pd.DataFrame(decay_rows)
    decay_curve = []
    if not decay_df.empty:
        # bucket into single-day for 0..7, then 8-14, 15-21, 22-30
        single_buckets = list(range(0, 8))
        range_buckets = [(8, 14), (15, 21), (22, 30)]
        for d in single_buckets:
            grp = decay_df[decay_df["days_since_cross"] == d]
            if len(grp):
                decay_curve.append({
                    "bucket": str(d),
                    "n": int(len(grp)),
                    "mean_ret": round(float(grp["ret"].mean()), 5),
                    "mean_alpha": round(float(grp["alpha"].mean()), 5),
                    "beat_spy_rate": round(float((grp["alpha"] > 0).mean()), 4),
                })
        for lo, hi in range_buckets:
            grp = decay_df[(decay_df["days_since_cross"] >= lo) & (decay_df["days_since_cross"] <= hi)]
            if len(grp):
                decay_curve.append({
                    "bucket": f"{lo}-{hi}",
                    "n": int(len(grp)),
                    "mean_ret": round(float(grp["ret"].mean()), 5),
                    "mean_alpha": round(float(grp["alpha"].mean()), 5),
                    "beat_spy_rate": round(float((grp["alpha"] > 0).mean()), 4),
                })

    # ── Verdict ────────────────────────────────────────────────────────────
    base_hit = variant_results["V_BASELINE"]["20d"].get("hit_rate_pos", 0) or 0
    base_alpha = variant_results["V_BASELINE"]["20d"].get("mean_alpha", 0) or 0

    def verdict_for(v: dict) -> str:
        s = v["20d"]
        n = s.get("n", 0)
        hit = s.get("hit_rate_pos", 0) or 0
        if n < 30:
            return "INSUFFICIENT_N"
        if hit - base_hit >= 0.03:
            return "SURVIVES_W6"
        if hit - base_hit >= 0.01:
            return "INCONCLUSIVE"
        return "NOISE"

    for v in variants:
        variant_results[v]["verdict"] = verdict_for(variant_results[v])

    payload = {
        "experiment": "exp174",
        "title": "inst_score crossing-event BUY semantics",
        "window": [W6_START, W6_END],
        "threshold": THRESHOLD,
        "universe_size": len(universe),
        "tickers_with_data": len(tickers_with_data),
        "variants": variant_results,
        "alpha_decay_baseline_20d": decay_curve,
        "decision_rule_20d": (
            f"SURVIVES if hit_pos − BASELINE hit_pos ≥ +3pp AND n ≥ 30."
        ),
    }
    (OUT / "exp174_results.json").write_text(json.dumps(payload, indent=2, default=str))
    log.info("Wrote output/exp174_results.json")

    # ── Findings markdown ──────────────────────────────────────────────────
    md = ["# exp174 — inst_score CROSSING-event BUY semantics",
          "",
          f"**Window:** {W6_START} → {W6_END} (W6)",
          f"**Threshold:** {THRESHOLD}",
          f"**Universe:** {len(universe)} tickers (with inst_score history)",
          "",
          "## Hypothesis",
          "",
          "Production BUY gate fires *every day* `inst_score > 0.03`. If a ticker has been "
          "above the threshold for 30 days, we BUY 30 times — functionally averaging-down "
          "on the same conviction. Academic literature on post-news drift (PEAD, "
          "post-13F-publication) suggests alpha is concentrated in the first few days "
          "after the *crossing event*.",
          "",
          "## Variant table (20d horizon — primary)",
          "",
          "| Variant | n | hit_pos | beat_SPY | mean_alpha | alpha_t | tickers | sigs/tk p50 / p90 / max | Verdict |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for v in variants:
        s = variant_results[v]["20d"]
        n = s.get("n", 0)
        if n == 0:
            md.append(f"| {v} | 0 | - | - | - | - | - | - | NO_DATA |")
            continue
        md.append(
            f"| {v} | {n} | {s['hit_rate_pos']:.4f} | {s['beat_spy_rate']:.4f} | "
            f"{s['mean_alpha']:+.5f} | {s.get('alpha_t','-')} | "
            f"{s['n_tickers_firing']} | "
            f"{s['signals_per_ticker_p50']} / {s['signals_per_ticker_p90']} / {s['signals_per_ticker_max']} | "
            f"{variant_results[v]['verdict']} |"
        )

    md += ["", "## Variant table (5d horizon — secondary)", "",
           "| Variant | n | hit_pos | beat_SPY | mean_alpha | alpha_t |",
           "|---|---:|---:|---:|---:|---:|"]
    for v in variants:
        s = variant_results[v]["5d"]
        n = s.get("n", 0)
        if n == 0:
            md.append(f"| {v} | 0 | - | - | - | - |")
            continue
        md.append(
            f"| {v} | {n} | {s['hit_rate_pos']:.4f} | {s['beat_spy_rate']:.4f} | "
            f"{s['mean_alpha']:+.5f} | {s.get('alpha_t','-')} |"
        )

    # alpha decay
    md += ["", "## Alpha-decay curve (BASELINE, 20d forward, by days-since-crossing)", "",
           "| Days since cross | n | mean_ret | mean_alpha | beat_SPY |",
           "|---|---:|---:|---:|---:|"]
    for r in decay_curve:
        md.append(
            f"| {r['bucket']} | {r['n']} | {r['mean_ret']:+.5f} | {r['mean_alpha']:+.5f} | {r['beat_spy_rate']:.4f} |"
        )

    # verdict block
    survivors = [v for v in ("V_CROSSING_ONLY", "V_CROSSING_3DAY")
                 if variant_results[v]["verdict"] == "SURVIVES_W6"]
    md += ["", "## Verdict", ""]
    for v in variants:
        md.append(f"- **{v}**: {variant_results[v]['verdict']}")
    md.append("")
    if survivors:
        md.append(f"**Recommendation:** {survivors} cleared the +3pp / n≥30 bar vs BASELINE on W6 → "
                   "NEEDS OOS VALIDATION on W3 (2019-04-01 → 2022-04-01) before applying. "
                   "Do not auto-promote.")
    else:
        md.append("**Recommendation:** No crossing-variant clears the +3pp / n≥30 bar vs BASELINE on W6. "
                  "Crossing semantics do not produce a tradeable lift in this window. Keep production "
                  "daily-fire gate. See the alpha-decay table above for the actual decay shape — useful "
                  "calibration data even though no variant wins.")
    if survivors:
        md += ["", "## NEEDS OOS VALIDATION",
               "",
               "Per reliability-first policy, re-run exp174 logic on W3 (2019-04-01 → 2022-04-01) "
               "for the survivor(s) before applying. Survivor must reproduce ≥+1pp lift vs BASELINE "
               "with n≥30 on W3."]
    md.append("")
    (OUT / "exp174_findings.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Wrote output/exp174_findings.md")

    # console summary
    print("\n=== exp174 SUMMARY (20d) ===")
    for v in variants:
        s = variant_results[v]["20d"]
        print(f"  {v:20s} n={s.get('n',0):5d}  hit={s.get('hit_rate_pos','-')}  "
              f"beat_spy={s.get('beat_spy_rate','-')}  alpha={s.get('mean_alpha','-')}  "
              f"verdict={variant_results[v]['verdict']}")
    print("\nAlpha decay (first 8 days):")
    for r in decay_curve[:8]:
        print(f"  day {r['bucket']:>4}: n={r['n']:4d}  mean_alpha={r['mean_alpha']:+.5f}  beat_spy={r['beat_spy_rate']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
