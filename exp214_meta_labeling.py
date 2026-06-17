"""
exp214 — Meta-labeling (Lopez de Prado, AFML ch.3) on the inst_score>0.03 BUY gate.

Primary model: the production gate (inst_score > 0.03) sets DIRECTION (always long).
Secondary (meta) model: a GBM trained on the OUTCOMES of those primary BUYs, using
features the primary ignores (momentum, realized vol, RSI, distance-from-200MA,
drawdown, market-relative strength, VIX regime, days-since-cross, inst_score level).
It learns "when is the inst_score gate trustworthy?" -> filter false positives + size.

Evaluation
----------
- Primary signal universe: every (ticker, day) in a window where inst_score > 0.03.
  Outcome label: 20d forward return > 0  (win=1).
- WITHIN-W6 (honest, no lookahead): PurgedTimeSeriesSplit(embargo=20) over the
  date-sorted W6 signals -> out-of-fold meta-P for every W6 signal. Filter on OOF P.
- OOS (transfer): train meta-model on ALL W6 signals, apply to W3 signals, filter.
- Threshold sweep on meta-P. Report filtered hit rate, retained count, precision, recall.

SHIP rule: filtered hit rate beats unfiltered by >= 3pp on BOTH W6 (OOF) and W3,
with adequate retained n (>= 30 on each window at the chosen threshold).

Deliverables: output/exp214_findings.md, output/exp214_results.json, this file.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

from inst_score_lookup import compute_inst_score_history
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exp214")

OUTPUT = Path(__file__).parent / "output"
OUTPUT.mkdir(exist_ok=True)

W3_START, W3_END = "2019-04-01", "2022-04-01"
W6_START, W6_END = "2022-04-01", "2025-04-01"
GATE = 0.03           # production BUY gate
FWD_DAYS = 20         # forward horizon for outcome label
MIN_RETAINED = 30     # adequate-n floor per window at chosen threshold
SHIP_LIFT_PP = 3.0    # filtered must beat unfiltered by this much on BOTH windows
META_THRESHOLDS = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

FEATURE_COLS = [
    "mom_20", "mom_60", "vol_20", "rsi_14", "dist_200ma",
    "drawdown_60", "rel_strength_60", "vix", "days_since_cross", "inst_score",
]


# ── universe / data ─────────────────────────────────────────────────────────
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


def fetch_close(tk: str, start: str, end_buf: str) -> pd.Series | None:
    for attempt in range(3):
        try:
            df = yf.download(tk, start=start, end=end_buf, progress=False, auto_adjust=True)
            if df is None or df.empty:
                raise ValueError("empty")
            close = df["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.copy()
            if close.index.tz is not None:
                close.index = close.index.tz_localize(None)
            return close.sort_index()
        except Exception as e:
            if attempt == 2:
                log.warning("price fetch failed for %s: %s", tk, e)
            else:
                time.sleep(1.0)
    return None


def fetch_prices(tickers: list[str], start: str, end: str) -> dict[str, pd.Series]:
    end_buf = (pd.Timestamp(end) + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
    out: dict[str, pd.Series] = {}
    for tk in tickers:
        s = fetch_close(tk, start, end_buf)
        if s is not None and len(s) > 0:
            out[tk] = s
    return out


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = roll_up / roll_down.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_feature_frame(close: pd.Series, spy_close: pd.Series) -> pd.DataFrame:
    """Per-ticker daily feature frame. All features use ONLY data up to that row."""
    f = pd.DataFrame(index=close.index)
    f["close"] = close
    f["mom_20"] = close.pct_change(20)
    f["mom_60"] = close.pct_change(60)
    f["vol_20"] = close.pct_change().rolling(20).std()
    f["rsi_14"] = wilder_rsi(close, 14)
    f["dist_200ma"] = close / close.rolling(200).mean() - 1.0
    f["drawdown_60"] = close / close.rolling(60).max() - 1.0
    spy_aligned = spy_close.reindex(close.index).ffill()
    f["rel_strength_60"] = close.pct_change(60) - spy_aligned.pct_change(60)
    return f


# ── signal + label + feature assembly ───────────────────────────────────────
def reindex_daily_scores(s: pd.Series, full_index: pd.DatetimeIndex) -> pd.Series:
    """Score series -> daily, missing filled 0.0 (no active filing => 0)."""
    return s.reindex(full_index).fillna(0.0)


def run_length_above(daily_scores: pd.Series, gate: float) -> pd.Series:
    """Consecutive-day run length of (score > gate) ending at each day."""
    above = (daily_scores > gate).astype(int)
    grp = (above == 0).cumsum()
    return above.groupby(grp).cumsum()


def assemble_signals(
    tickers_with_data: list[str],
    scores: dict[str, pd.Series],
    prices: dict[str, pd.Series],
    spy_close: pd.Series,
    vix_close: pd.Series,
    full_cal: pd.DatetimeIndex,
    win_start: str,
    win_end: str,
) -> pd.DataFrame:
    ws, we = pd.Timestamp(win_start), pd.Timestamp(win_end)
    rows = []
    vix = vix_close.copy()
    if vix.index.tz is not None:
        vix.index = vix.index.tz_localize(None)
    vix = vix.sort_index()
    for tk in tickers_with_data:
        if tk not in prices:
            continue
        px = prices[tk]
        feats = build_feature_frame(px, spy_close)
        daily_scores = reindex_daily_scores(scores[tk], full_cal)
        runlen = run_length_above(daily_scores, GATE)
        # signal days: inst_score > gate within window
        fires = daily_scores[(daily_scores.index >= ws) & (daily_scores.index < we)]
        fires = fires[fires > GATE]
        for fdate, sval in fires.items():
            # map calendar fire date -> trading day on/after
            idx = px.index.searchsorted(fdate)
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
            trade_day = px.index[entry_idx]
            frow = feats.loc[trade_day]
            vix_idx = vix.index.searchsorted(fdate)
            vix_val = float(vix.iloc[min(vix_idx, len(vix) - 1)]) if len(vix) else np.nan
            rl = float(runlen.get(fdate, 1.0))
            rows.append({
                "ticker": tk,
                "date": fdate,
                "ret_20d": ret,
                "win": int(ret > 0),
                "mom_20": float(frow["mom_20"]),
                "mom_60": float(frow["mom_60"]),
                "vol_20": float(frow["vol_20"]),
                "rsi_14": float(frow["rsi_14"]),
                "dist_200ma": float(frow["dist_200ma"]),
                "drawdown_60": float(frow["drawdown_60"]),
                "rel_strength_60": float(frow["rel_strength_60"]),
                "vix": vix_val,
                "days_since_cross": rl,
                "inst_score": float(sval),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("date").reset_index(drop=True)


# ── metrics ─────────────────────────────────────────────────────────────────
def filter_metrics(win: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    """win: 0/1 outcomes. prob: meta-P(win). thr: take if prob > thr."""
    take = prob > thr
    n_take = int(take.sum())
    total_wins = int(win.sum())
    if n_take == 0:
        return {"threshold": thr, "retained": 0, "retained_frac": 0.0,
                "filtered_hit": float("nan"), "precision": float("nan"),
                "recall": 0.0, "wins_captured": 0}
    filtered_hit = float(win[take].mean())  # == precision (positive class = win)
    recall = float(win[take].sum() / total_wins) if total_wins else float("nan")
    return {
        "threshold": thr,
        "retained": n_take,
        "retained_frac": round(n_take / len(win), 4),
        "filtered_hit": round(filtered_hit, 4),
        "precision": round(filtered_hit, 4),
        "recall": round(recall, 4),
        "wins_captured": int(win[take].sum()),
    }


def main() -> int:
    tickers = load_tickers()
    log.info("Universe: %d tickers", len(tickers))

    log.info("Building inst_score history %s -> %s ...", W3_START, W6_END)
    lookup = compute_inst_score_history(tickers, W3_START, W6_END)
    log.info("inst_score lookup entries: %d", len(lookup))

    by_ticker: dict[str, dict[pd.Timestamp, float]] = {tk: {} for tk in tickers}
    for (tk, dstr), v in lookup.items():
        if tk in by_ticker:
            by_ticker[tk][pd.Timestamp(dstr)] = float(v)
    scores = {tk: (pd.Series(by_ticker[tk]).sort_index() if by_ticker[tk]
                   else pd.Series(dtype=float)) for tk in tickers}
    tickers_with_data = [t for t in tickers if len(scores[t]) > 0]
    log.info("Tickers with inst_score data: %d", len(tickers_with_data))

    log.info("Fetching prices for %d tickers + SPY + VIX ...", len(tickers_with_data))
    prices = fetch_prices(tickers_with_data, W3_START, W6_END)
    spy = fetch_prices(["SPY"], W3_START, W6_END).get("SPY")
    vix = fetch_prices(["^VIX"], W3_START, W6_END).get("^VIX")
    if spy is None or vix is None:
        log.error("Could not fetch SPY/VIX — aborting.")
        return 1
    log.info("Got prices for %d tickers", len(prices))

    full_cal = pd.date_range(W3_START, W6_END, freq="D")

    # CHECKPOINT 1: primary signal series
    w6 = assemble_signals(tickers_with_data, scores, prices, spy, vix, full_cal, W6_START, W6_END)
    w3 = assemble_signals(tickers_with_data, scores, prices, spy, vix, full_cal, W3_START, W3_END)
    w6 = w6.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    w3 = w3.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    log.info("CHECKPOINT primary: W6 signals=%d (unfiltered hit %.4f), W3 signals=%d (hit %.4f)",
             len(w6), w6["win"].mean() if len(w6) else float("nan"),
             len(w3), w3["win"].mean() if len(w3) else float("nan"))

    if len(w6) < 100 or len(w3) < 50:
        log.error("Too few signals (W6=%d, W3=%d) — aborting.", len(w6), len(w3))
        return 1

    Xw6 = w6[FEATURE_COLS].to_numpy(dtype=float)
    yw6 = w6["win"].to_numpy(dtype=int)
    Xw3 = w3[FEATURE_COLS].to_numpy(dtype=float)
    yw3 = w3["win"].to_numpy(dtype=int)

    unfiltered_w6 = float(yw6.mean())
    unfiltered_w3 = float(yw3.mean())

    # WITHIN-W6: OOF meta-predictions via PurgedTimeSeriesSplit (date-sorted)
    log.info("CHECKPOINT meta-train: OOF meta-predictions on W6 (PurgedTimeSeriesSplit) ...")
    oof = np.full(len(w6), np.nan)
    cv = PurgedTimeSeriesSplit(n_splits=5, embargo=FWD_DAYS)
    for tr, te in cv.split(Xw6):
        if len(np.unique(yw6[tr])) < 2:
            continue
        clf = GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=42)
        clf.fit(Xw6[tr], yw6[tr])
        oof[te] = clf.predict_proba(Xw6[te])[:, 1]
    mask = ~np.isnan(oof)
    n_oof = int(mask.sum())
    log.info("OOF coverage: %d / %d W6 signals", n_oof, len(w6))
    oof_win = yw6[mask]
    oof_prob = oof[mask]
    oof_unfiltered = float(oof_win.mean())

    w6_sweep = [filter_metrics(oof_win, oof_prob, t) for t in META_THRESHOLDS]

    # OOS: train on ALL W6, apply to W3
    log.info("CHECKPOINT OOS: train meta-model on all W6, score W3 ...")
    clf_full = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=42)
    clf_full.fit(Xw6, yw6)
    w3_prob = clf_full.predict_proba(Xw3)[:, 1]
    w3_sweep = [filter_metrics(yw3, w3_prob, t) for t in META_THRESHOLDS]

    importances = dict(zip(FEATURE_COLS, [round(float(v), 4) for v in clf_full.feature_importances_]))

    # Pick best threshold: maximize min(W6 lift, W3 lift) subject to retained>=MIN on both
    best = None
    for i, t in enumerate(META_THRESHOLDS):
        m6, m3 = w6_sweep[i], w3_sweep[i]
        if m6["retained"] < MIN_RETAINED or m3["retained"] < MIN_RETAINED:
            continue
        if np.isnan(m6["filtered_hit"]) or np.isnan(m3["filtered_hit"]):
            continue
        lift6 = (m6["filtered_hit"] - oof_unfiltered) * 100
        lift3 = (m3["filtered_hit"] - unfiltered_w3) * 100
        score = min(lift6, lift3)
        if best is None or score > best["score"]:
            best = {"threshold": t, "lift6": lift6, "lift3": lift3, "score": score,
                    "m6": m6, "m3": m3}

    ship = bool(best and best["lift6"] >= SHIP_LIFT_PP and best["lift3"] >= SHIP_LIFT_PP
                and best["m6"]["retained"] >= MIN_RETAINED and best["m3"]["retained"] >= MIN_RETAINED)
    verdict = "SHIP" if ship else "NO-SHIP"

    results = {
        "experiment": "exp214_meta_labeling",
        "date": date.today().isoformat(),
        "windows": {"W6": [W6_START, W6_END], "W3": [W3_START, W3_END]},
        "gate": GATE, "fwd_days": FWD_DAYS, "features": FEATURE_COLS,
        "n_signals": {"W6": len(w6), "W6_oof": n_oof, "W3": len(w3)},
        "unfiltered_hit": {"W6": round(unfiltered_w6, 4), "W6_oof": round(oof_unfiltered, 4),
                            "W3": round(unfiltered_w3, 4)},
        "w6_oof_sweep": w6_sweep,
        "w3_oos_sweep": w3_sweep,
        "feature_importances": importances,
        "best_threshold": best,
        "ship_rule": f"filtered hit beats unfiltered by >= {SHIP_LIFT_PP}pp on BOTH W6(OOF) and W3, retained >= {MIN_RETAINED} each",
        "verdict": verdict,
    }
    (OUTPUT / "exp214_results.json").write_text(json.dumps(results, indent=2, default=float))

    # findings markdown
    md = []
    md.append("# exp214 — Meta-Labeling on the inst_score>0.03 BUY gate\n")
    md.append("**Technique:** Lopez de Prado meta-labeling (AFML ch.3). Primary = production gate "
              "(`inst_score > 0.03`, always long). Secondary GBM trained on primary BUY outcomes "
              "to filter false positives + enable confidence sizing.\n")
    md.append(f"- **W6 (discovery/CV):** {W6_START} -> {W6_END}")
    md.append(f"- **W3 (OOS transfer):** {W3_START} -> {W3_END}")
    md.append(f"- **Outcome label:** 20d forward return > 0")
    md.append(f"- **Features:** {', '.join(FEATURE_COLS)}")
    md.append(f"- **W6 eval:** out-of-fold meta-P via PurgedTimeSeriesSplit (n_splits=5, embargo={FWD_DAYS}) — no lookahead.")
    md.append(f"- **W3 eval:** meta-model trained on ALL W6, applied to W3 (true transfer test).\n")

    md.append("## Unfiltered (primary-only) baseline")
    md.append(f"- W6 all signals: **{unfiltered_w6:.4f}** hit (n={len(w6)})")
    md.append(f"- W6 OOF subset:  **{oof_unfiltered:.4f}** hit (n={n_oof})")
    md.append(f"- W3 all signals: **{unfiltered_w3:.4f}** hit (n={len(w3)})\n")

    def sweep_table(sweep, base):
        out = ["| meta-P thr | retained | retained % | filtered hit | lift vs unfilt | precision | recall |",
               "|---:|---:|---:|---:|---:|---:|---:|"]
        for m in sweep:
            fh = m["filtered_hit"]
            lift = "—" if np.isnan(fh) else f"{(fh-base)*100:+.2f}pp"
            fhs = "—" if np.isnan(fh) else f"{fh:.4f}"
            prc = "—" if np.isnan(m['precision']) else f"{m['precision']:.4f}"
            out.append(f"| {m['threshold']:.2f} | {m['retained']} | {m['retained_frac']*100:.1f}% | "
                       f"{fhs} | {lift} | {prc} | {m['recall']:.4f} |")
        return out

    md.append("## W6 out-of-fold sweep (honest, no lookahead)\n")
    md += sweep_table(w6_sweep, oof_unfiltered)
    md.append("")
    md.append("## W3 OOS sweep (trained on W6)\n")
    md += sweep_table(w3_sweep, unfiltered_w3)
    md.append("")

    md.append("## Feature importances (full-W6 model)\n")
    md.append("| feature | importance |")
    md.append("|---|---:|")
    for k, v in sorted(importances.items(), key=lambda x: -x[1]):
        md.append(f"| {k} | {v:.4f} |")
    md.append("")

    md.append("## VERDICT\n")
    if best:
        md.append(f"- Best joint threshold: **meta-P > {best['threshold']:.2f}**")
        md.append(f"  - W6 OOF: filtered {best['m6']['filtered_hit']:.4f} vs unfilt {oof_unfiltered:.4f} = **{best['lift6']:+.2f}pp** (retained {best['m6']['retained']})")
        md.append(f"  - W3 OOS: filtered {best['m3']['filtered_hit']:.4f} vs unfilt {unfiltered_w3:.4f} = **{best['lift3']:+.2f}pp** (retained {best['m3']['retained']})")
    else:
        md.append("- No threshold retained >= %d signals on BOTH windows." % MIN_RETAINED)
    md.append("")
    md.append(f"**SHIP DECISION: {verdict}.** Rule: filtered beats unfiltered by >= {SHIP_LIFT_PP}pp "
              f"on BOTH W6(OOF) and W3, retained >= {MIN_RETAINED} each.")
    md.append("")
    if not ship:
        md.append("Meta-labeling does not clear the bar: the secondary model cannot reliably "
                  "separate winning inst_score BUYs from losers using free OHLCV/VIX features that "
                  "transfers OOS. Keep the unconditional inst_score>0.03 gate.")
    md.append(f"\n- Experiment date: {date.today().isoformat()}")
    (OUTPUT / "exp214_findings.md").write_text("\n".join(md), encoding="utf-8")

    log.info("=== exp214 done: %s ===", verdict)
    if best:
        log.info("best thr %.2f: W6 lift %+.2fpp (ret %d), W3 lift %+.2fpp (ret %d)",
                 best["threshold"], best["lift6"], best["m6"]["retained"],
                 best["lift3"], best["m3"]["retained"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
