"""
exp167 — Per-ticker inst_score threshold optimization.

Discovery on W6 (2022-04-01 → 2025-04-01), OOS validate on W3 (2019-04-01 → 2022-04-01).

For each ticker:
  - Build daily inst_score series across both windows.
  - For thresholds T in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]:
        - A "signal" = day where inst_score crosses from <=T to >T (first cross only,
          then must drop back below T before re-firing).
        - Compute 20d forward return per signal; hit = return > 0.
  - On W6 pick best T subject to n_signals >= 10. Ties: higher n.
  - On W3, evaluate the W6-chosen T. Survives if hit(W3, T*) - hit(W3, 0.03) >= +1pp
    AND n_signals(W3) >= 5.

Writes:
  output/exp167_findings.md
  output/exp167_proposed_thresholds.json   (survivors)
  output/exp167_killed_thresholds.json     (in-sample winners that died OOS)
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from inst_score_lookup import compute_inst_score_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exp167")

OUTPUT = Path(__file__).parent / "output"
OUTPUT.mkdir(exist_ok=True)

W3_START, W3_END = "2019-04-01", "2022-04-01"
W6_START, W6_END = "2022-04-01", "2025-04-01"
THRESHOLDS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
FWD_DAYS = 20
MIN_DISCOVERY_N = 30   # daily fires => 30+ days above threshold during W6
MIN_OOS_N = 15
OOS_LIFT_PP = 1.0   # +1pp over baseline 0.03 on W3
MIN_OOS_HIT = 0.50  # absolute floor: must clear 50% on W3 — "less bad" is not an edge
BASELINE_T = 0.03


def load_tickers() -> list[str]:
    u = yaml.safe_load(open("universe.yaml"))
    ts: set[str] = set()
    accts = u["accounts"]
    if isinstance(accts, dict):
        accts_iter = accts.values()
    else:
        accts_iter = accts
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
    """Return per-ticker daily close series. 3 retries each."""
    out: dict[str, pd.Series] = {}
    # buffer the end by 40 calendar days so we have FWD_DAYS trading days
    end_buf = (pd.Timestamp(end) + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
    for tk in tickers:
        for attempt in range(3):
            try:
                df = yf.download(tk, start=start, end=end_buf, progress=False, auto_adjust=True)
                if df is None or df.empty:
                    raise ValueError("empty")
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                out[tk] = close
                break
            except Exception as e:
                if attempt == 2:
                    log.warning("price fetch failed for %s: %s", tk, e)
                else:
                    time.sleep(1.0)
    return out


def evaluate_threshold(
    scores: pd.Series,
    prices: pd.Series,
    threshold: float,
    window_start: str,
    window_end: str,
) -> dict:
    """
    Daily-fire signal: every day in [window_start, window_end) where inst_score > threshold
    is a signal. 20d forward-return hit-rate.  This matches the production gate semantics
    (the BUY gate checks `inst_score > T` daily, not transitions).
    """
    if prices is None or len(prices) == 0:
        return {"n": 0, "hits": 0, "hit_rate": float("nan")}
    ws, we = pd.Timestamp(window_start), pd.Timestamp(window_end)
    in_win = scores[(scores.index >= ws) & (scores.index < we)].dropna()
    fires = in_win[in_win > threshold]
    if fires.empty:
        return {"n": 0, "hits": 0, "hit_rate": float("nan")}
    px = prices.copy()
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    px = px.sort_index()
    hits = 0
    n = 0
    for fdate, _ in fires.items():
        cd_naive = fdate.tz_localize(None) if fdate.tz is not None else fdate
        idx = px.index.searchsorted(cd_naive)
        if idx >= len(px):
            continue
        entry_idx = idx
        exit_idx = entry_idx + FWD_DAYS
        if exit_idx >= len(px):
            continue
        p0 = float(px.iloc[entry_idx])
        p1 = float(px.iloc[exit_idx])
        if p0 <= 0 or not np.isfinite(p0) or not np.isfinite(p1):
            continue
        ret = (p1 - p0) / p0
        n += 1
        if ret > 0:
            hits += 1
    hit_rate = hits / n if n > 0 else float("nan")
    return {"n": n, "hits": hits, "hit_rate": hit_rate}


def main() -> int:
    tickers = load_tickers()
    log.info("Universe: %d tickers", len(tickers))

    # 1) Build inst_score lookup over the union of both windows.
    log.info("Building inst_score history %s → %s ...", W3_START, W6_END)
    lookup = compute_inst_score_history(tickers, W3_START, W6_END)
    log.info("inst_score lookup entries: %d", len(lookup))

    # Reshape into per-ticker daily Series.
    by_ticker: dict[str, dict[pd.Timestamp, float]] = {tk: {} for tk in tickers}
    for (tk, dstr), v in lookup.items():
        if tk in by_ticker:
            by_ticker[tk][pd.Timestamp(dstr)] = float(v)
    scores: dict[str, pd.Series] = {}
    for tk in tickers:
        if by_ticker[tk]:
            s = pd.Series(by_ticker[tk]).sort_index()
            scores[tk] = s
        else:
            scores[tk] = pd.Series(dtype=float)

    tickers_with_data = [t for t in tickers if len(scores[t]) > 0]
    log.info("Tickers with any inst_score data: %d", len(tickers_with_data))

    # 2) Fetch prices once across full span.
    log.info("Fetching prices for %d tickers ...", len(tickers_with_data))
    prices = fetch_prices(tickers_with_data, W3_START, W6_END)
    log.info("Got prices for %d", len(prices))

    # 3) For each ticker × threshold, eval on W6 and W3.
    rows = []
    for tk in tickers_with_data:
        if tk not in prices:
            continue
        s = scores[tk]
        row: dict = {"ticker": tk}
        for t in THRESHOLDS:
            w6 = evaluate_threshold(s, prices[tk], t, W6_START, W6_END)
            w3 = evaluate_threshold(s, prices[tk], t, W3_START, W3_END)
            row[f"w6_n_{t:.2f}"] = w6["n"]
            row[f"w6_hit_{t:.2f}"] = w6["hit_rate"]
            row[f"w3_n_{t:.2f}"] = w3["n"]
            row[f"w3_hit_{t:.2f}"] = w3["hit_rate"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT / "exp167_full_grid.csv", index=False)
    log.info("Wrote per-ticker × threshold grid: %d rows", len(df))

    # 4) Pick per-ticker W6 winner.
    candidates: list[dict] = []
    for _, r in df.iterrows():
        tk = r["ticker"]
        best_t = None
        best_hit = -1.0
        best_n = 0
        for t in THRESHOLDS:
            n = r[f"w6_n_{t:.2f}"]
            hit = r[f"w6_hit_{t:.2f}"]
            if n is None or pd.isna(n) or n < MIN_DISCOVERY_N:
                continue
            if pd.isna(hit):
                continue
            if hit > best_hit or (hit == best_hit and n > best_n):
                best_hit = hit
                best_n = int(n)
                best_t = t
        baseline_hit_w6 = r.get(f"w6_hit_{BASELINE_T:.2f}", float("nan"))
        baseline_n_w6 = r.get(f"w6_n_{BASELINE_T:.2f}", 0)
        if best_t is None:
            candidates.append({
                "ticker": tk, "w6_best_t": None, "w6_best_hit": None, "w6_best_n": 0,
                "w6_baseline_hit": baseline_hit_w6, "w6_baseline_n": int(baseline_n_w6 or 0),
                "w6_lift_pp": None,
                "w3_at_best_t_hit": None, "w3_at_best_t_n": 0,
                "w3_baseline_hit": r.get(f"w3_hit_{BASELINE_T:.2f}"),
                "w3_baseline_n": int(r.get(f"w3_n_{BASELINE_T:.2f}") or 0),
                "w3_lift_pp": None,
                "survives": False,
                "reason": "no W6 threshold met n>=10",
            })
            continue
        w3_hit_best = r.get(f"w3_hit_{best_t:.2f}")
        w3_n_best = int(r.get(f"w3_n_{best_t:.2f}") or 0)
        w3_baseline = r.get(f"w3_hit_{BASELINE_T:.2f}")
        w3_baseline_n = int(r.get(f"w3_n_{BASELINE_T:.2f}") or 0)
        # Survival rule: best_t != baseline AND OOS lift on W3 vs baseline_t >= 1pp AND n >= 5
        survives = False
        reason = ""
        if best_t == BASELINE_T:
            survives = False
            reason = "winner = baseline (no override needed)"
        elif w3_n_best < MIN_OOS_N:
            survives = False
            reason = f"W3 n={w3_n_best} < {MIN_OOS_N}"
        elif pd.isna(w3_hit_best) or pd.isna(w3_baseline):
            survives = False
            reason = "missing W3 metric"
        else:
            lift = (w3_hit_best - w3_baseline) * 100.0
            if lift < OOS_LIFT_PP:
                survives = False
                reason = f"OOS lift {lift:+.2f}pp < +{OOS_LIFT_PP}pp"
            elif w3_hit_best < MIN_OOS_HIT:
                survives = False
                reason = f"OOS lift {lift:+.2f}pp but abs hit {w3_hit_best:.3f} < {MIN_OOS_HIT:.2f} floor"
            else:
                survives = True
                reason = f"OOS lift +{lift:.2f}pp, abs hit {w3_hit_best:.3f}"
        candidates.append({
            "ticker": tk,
            "w6_best_t": best_t,
            "w6_best_hit": float(best_hit),
            "w6_best_n": best_n,
            "w6_baseline_hit": None if pd.isna(baseline_hit_w6) else float(baseline_hit_w6),
            "w6_baseline_n": int(baseline_n_w6 or 0),
            "w6_lift_pp": (None if pd.isna(baseline_hit_w6) else float((best_hit - baseline_hit_w6) * 100.0)),
            "w3_at_best_t_hit": None if pd.isna(w3_hit_best) else float(w3_hit_best),
            "w3_at_best_t_n": w3_n_best,
            "w3_baseline_hit": None if pd.isna(w3_baseline) else float(w3_baseline),
            "w3_baseline_n": w3_baseline_n,
            "w3_lift_pp": (None if (pd.isna(w3_hit_best) or pd.isna(w3_baseline))
                           else float((w3_hit_best - w3_baseline) * 100.0)),
            "survives": survives,
            "reason": reason,
        })

    survivors = [c for c in candidates if c["survives"]]
    killed = [c for c in candidates if (c["w6_best_t"] is not None
                                          and c["w6_best_t"] != BASELINE_T
                                          and not c["survives"])]

    # Aggregate hit rates on each window
    def agg_hit(df_: pd.DataFrame, window: str, thresh_map: dict[str, float]) -> tuple[int, float]:
        n_total = 0
        hits_total = 0
        for _, r in df_.iterrows():
            tk = r["ticker"]
            t = thresh_map.get(tk, BASELINE_T)
            n = int(r.get(f"{window}_n_{t:.2f}") or 0)
            hit = r.get(f"{window}_hit_{t:.2f}")
            if n == 0 or pd.isna(hit):
                continue
            n_total += n
            hits_total += int(round(hit * n))
        return n_total, (hits_total / n_total if n_total else float("nan"))

    baseline_map: dict[str, float] = {}
    discovery_map = {c["ticker"]: (c["w6_best_t"] or BASELINE_T) for c in candidates}
    survivor_map = {c["ticker"]: (c["w6_best_t"] if c["survives"] else BASELINE_T) for c in candidates}

    w6_base_n, w6_base_hit = agg_hit(df, "w6", baseline_map)
    w6_disc_n, w6_disc_hit = agg_hit(df, "w6", discovery_map)
    w6_surv_n, w6_surv_hit = agg_hit(df, "w6", survivor_map)
    w3_base_n, w3_base_hit = agg_hit(df, "w3", baseline_map)
    w3_disc_n, w3_disc_hit = agg_hit(df, "w3", discovery_map)
    w3_surv_n, w3_surv_hit = agg_hit(df, "w3", survivor_map)

    # Write outputs
    proposed = {c["ticker"]: c["w6_best_t"] for c in survivors}
    killed_map = {c["ticker"]: {
        "w6_best_t": c["w6_best_t"], "w6_lift_pp": c["w6_lift_pp"],
        "w3_lift_pp": c["w3_lift_pp"], "reason": c["reason"],
    } for c in killed}

    (OUTPUT / "exp167_proposed_thresholds.json").write_text(
        json.dumps(proposed, indent=2, sort_keys=True))
    (OUTPUT / "exp167_killed_thresholds.json").write_text(
        json.dumps(killed_map, indent=2, sort_keys=True))
    (OUTPUT / "exp167_candidates.json").write_text(
        json.dumps(candidates, indent=2, sort_keys=True, default=float))

    # Findings markdown
    md = []
    md.append("# exp167 — Per-Ticker inst_score Threshold Optimization\n")
    md.append("**Discovery window (W6):** 2022-04-01 → 2025-04-01")
    md.append("**OOS window (W3):**       2019-04-01 → 2022-04-01")
    md.append("**Thresholds tested:** " + ", ".join(f"{t:.2f}" for t in THRESHOLDS))
    md.append(f"**Signal definition:** every day in window where inst_score > T fires (matches production daily gate). 20d fwd return; hit = return > 0.")
    md.append(f"**Survival rule:** W6 winner != 0.03 AND W3 hit(best_t) - W3 hit(0.03) >= +{OOS_LIFT_PP:.1f}pp AND W3 n(best_t) >= {MIN_OOS_N} AND W3 hit(best_t) >= {MIN_OOS_HIT:.2f} (absolute floor).\n")

    md.append("## Aggregate hit rates (n-weighted)\n")
    md.append("| Config | W6 hit | W6 n | W3 hit | W3 n |")
    md.append("|---|---:|---:|---:|---:|")
    md.append(f"| Baseline 0.03 globally | {w6_base_hit:.4f} | {w6_base_n} | {w3_base_hit:.4f} | {w3_base_n} |")
    md.append(f"| W6 in-sample winners (all)| {w6_disc_hit:.4f} | {w6_disc_n} | {w3_disc_hit:.4f} | {w3_disc_n} |")
    md.append(f"| OOS-surviving overrides    | {w6_surv_hit:.4f} | {w6_surv_n} | {w3_surv_hit:.4f} | {w3_surv_n} |")
    md.append("")

    md.append("## Per-ticker proposals\n")
    md.append("| Ticker | W6 best_t | W6 hit (n) | W6 lift vs 0.03 | W3 hit @best_t (n) | W3 hit @0.03 (n) | W3 lift (pp) | Survives | Reason |")
    md.append("|---|---:|---|---:|---|---|---:|:---:|---|")
    for c in sorted(candidates, key=lambda x: (not x["survives"], x["ticker"])):
        def fmt_hit(h, n):
            if h is None: return "—"
            return f"{h:.3f} (n={n})"
        def fmt_pp(x):
            if x is None: return "—"
            return f"{x:+.2f}"
        md.append("| {tk} | {bt} | {wh} | {wl} | {w3} | {w3b} | {w3l} | {sv} | {rsn} |".format(
            tk=c["ticker"],
            bt=("—" if c["w6_best_t"] is None else f"{c['w6_best_t']:.2f}"),
            wh=fmt_hit(c["w6_best_hit"], c["w6_best_n"]),
            wl=fmt_pp(c["w6_lift_pp"]),
            w3=fmt_hit(c["w3_at_best_t_hit"], c["w3_at_best_t_n"]),
            w3b=fmt_hit(c["w3_baseline_hit"], c["w3_baseline_n"]),
            w3l=fmt_pp(c["w3_lift_pp"]),
            sv=("✅" if c["survives"] else "❌"),
            rsn=c["reason"],
        ))
    md.append("")

    md.append("## VERDICT\n")
    md.append(f"- Per-ticker overrides proposed (W6 in-sample, t != 0.03): **{sum(1 for c in candidates if c['w6_best_t'] not in (None, BASELINE_T))}**")
    md.append(f"- Survivors after W3 OOS validation: **{len(survivors)}**")
    md.append(f"- Killed by OOS: **{len(killed)}**\n")

    if not survivors:
        md.append("**SHIP DECISION: REJECT.** No per-ticker override survives W3 OOS. Keep global 0.03 gate.")
    else:
        md.append("**SHIP DECISION: ship the survivors only.** Per-ticker overrides for: " +
                  ", ".join(f"{c['ticker']}→{c['w6_best_t']:.2f}" for c in survivors))
        md.append("")
        md.append("### Integration plan")
        md.append("- Add an optional `inst_threshold_override` map in `universe.yaml` (one entry per survivor).")
        md.append("- In `strategy_backtest.py::_buy_gate` and the runner BUY gate, look up the per-ticker override; fall back to global 0.03.")
        md.append("- Re-run signal pipeline; verify aggregate W6 + W3 hit deltas match this experiment's numbers.")
        md.append("- the operator reviews + applies manually (do not auto-edit sec_monitor.py).")

    md.append("")
    md.append(f"- Experiment date: {date.today().isoformat()}")
    (OUTPUT / "exp167_findings.md").write_text("\n".join(md), encoding="utf-8")

    log.info("=== exp167 done ===")
    log.info("W6 baseline 0.03 hit: %.4f (n=%d)", w6_base_hit, w6_base_n)
    log.info("W6 discovery-best hit: %.4f (n=%d)", w6_disc_hit, w6_disc_n)
    log.info("W3 baseline 0.03 hit: %.4f (n=%d)", w3_base_hit, w3_base_n)
    log.info("W3 discovery-best hit: %.4f (n=%d)", w3_disc_hit, w3_disc_n)
    log.info("W3 survivors-only hit: %.4f (n=%d)", w3_surv_hit, w3_surv_n)
    log.info("Survivors: %d  Killed: %d", len(survivors), len(killed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
