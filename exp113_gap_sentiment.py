"""
exp113: Gap-based sentiment proxy.

Large overnight gaps reflect news shocks (earnings, M&A, regulatory, sector
rotation) priced in before the open. Gap_up >3% with volume confirmation is
a positive-sentiment signal; gap_down >3% is a negative-sentiment signal.
Tested as a standalone strategy and as overlays on the inst_score gate.

Variants
--------
BASELINE    inst_score>0.03 weekly rebalance, ≤16 positions (production W6).
V1_gap_up   Standalone: BUY on day after gap_up >3% AND volume >1.5× avg,
            hold 5 trading days, no overlap per ticker.
V2_avoid    BASELINE + skip BUY if any of last 5 days had gap_down >3%.
V3_overlay  BASELINE + skip BUY if any of last 3 days had gap_down >3%
            (tighter avoidance window).
V4_defensive_sell  BASELINE + force SELL when a held position gaps down >3%.

Window: 2022-04-01 → 2025-04-01 (W6).
Costs: 3 bps slippage/side + 5 bps spread.

Verdict
-------
- Standalone V1 Sharpe > 1.0  → SHIP_STANDALONE
- Best overlay (V2/V3/V4) Sharpe ≥ BASELINE + 0.10 → SHIP_OVERLAY
- Otherwise → NO_SHIP
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp113")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2021-01-01"
SLIP_BPS = 3.0
SPREAD_BPS = 5.0
INITIAL_CAPITAL = 100_000.0
MAX_POS = 16
INST_THRESHOLD = 0.03
POSITION_SIZE_PCT = 0.08

GAP_UP_PCT = 0.03
GAP_DOWN_PCT = -0.03
VOL_CONFIRM_MULT = 1.5
V1_HOLD_DAYS = 5
V2_AVOID_WINDOW = 5
V3_AVOID_WINDOW = 3

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]


# ── Data loading ───────────────────────────────────────────────────────────

def load_ohlcv(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Returns ticker -> DataFrame with Open, Close, Volume."""
    log.info("Loading OHLCV for %d tickers", len(tickers))
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=DATA_START, end="2025-04-30",
                                      auto_adjust=True)
            if df is None or df.empty:
                continue
            df.index = df.index.tz_localize(None)
            out[t] = df[["Open", "Close", "Volume"]].copy()
        except Exception as e:
            log.debug("OHLCV load failed %s: %s", t, e)
    return out


def load_inst_lookup(tickers: list[str]) -> dict:
    from inst_score_lookup import compute_inst_score_history
    return compute_inst_score_history(
        tickers=tickers,
        start_date=DATA_START,
        end_date="2025-04-30",
    )


# ── Gap signal computation ────────────────────────────────────────────────

def compute_gap_features(ohlcv: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """For each ticker, compute gap_pct (open vs prior close) and volume ratio."""
    out: dict[str, pd.DataFrame] = {}
    for t, df in ohlcv.items():
        if len(df) < 60:
            continue
        d = df.copy()
        d["prev_close"] = d["Close"].shift(1)
        d["gap_pct"] = (d["Open"] - d["prev_close"]) / d["prev_close"]
        d["vol_avg30"] = d["Volume"].rolling(30, min_periods=10).mean().shift(1)
        d["vol_ratio"] = d["Volume"] / d["vol_avg30"]
        d["abs_gap_avg30"] = d["gap_pct"].abs().rolling(30, min_periods=10).mean().shift(1)
        d["gap_zscore"] = d["gap_pct"] / d["abs_gap_avg30"].replace(0, np.nan)
        out[t] = d
    return out


def count_gap_events(gap_feats: dict[str, pd.DataFrame], start, end) -> dict:
    """Count gap_up / gap_down events in window per year (capacity)."""
    up = 0
    down = 0
    confirmed_up = 0
    for t, d in gap_feats.items():
        w = d.loc[start:end]
        up_mask = w["gap_pct"] > GAP_UP_PCT
        down_mask = w["gap_pct"] < GAP_DOWN_PCT
        up += int(up_mask.sum())
        down += int(down_mask.sum())
        confirmed = up_mask & (w["vol_ratio"] > VOL_CONFIRM_MULT)
        confirmed_up += int(confirmed.sum())
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    return {
        "gap_up_events_total": up,
        "gap_up_confirmed_total": confirmed_up,
        "gap_down_events_total": down,
        "gap_up_per_year": round(up / years, 1),
        "gap_up_confirmed_per_year": round(confirmed_up / years, 1),
        "gap_down_per_year": round(down / years, 1),
    }


# ── Helpers shared across variants ─────────────────────────────────────────

def trading_dates(ohlcv: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Master date index (union across tickers, restricted to window)."""
    idx = None
    for t, d in ohlcv.items():
        i = d.loc[TEST_START:TEST_END].index
        idx = i if idx is None else idx.union(i)
    return idx.sort_values() if idx is not None else pd.DatetimeIndex([])


def get_price_on(df: pd.DataFrame, d: pd.Timestamp, col: str = "Close") -> float | None:
    try:
        return float(df.loc[d, col])
    except (KeyError, IndexError):
        return None


def recent_gap_down(gap_df: pd.DataFrame, d: pd.Timestamp, window: int) -> bool:
    """True if any of the last `window` rows (up to and including d) had gap_down<-3%."""
    try:
        idx = gap_df.index.get_loc(d)
    except KeyError:
        return False
    lo = max(0, idx - window + 1)
    sl = gap_df.iloc[lo:idx + 1]
    return bool((sl["gap_pct"] < GAP_DOWN_PCT).any())


def gap_down_today(gap_df: pd.DataFrame, d: pd.Timestamp) -> bool:
    try:
        return float(gap_df.loc[d, "gap_pct"]) < GAP_DOWN_PCT
    except (KeyError, ValueError):
        return False


# ── Backtest engines ───────────────────────────────────────────────────────

@dataclass
class BTResult:
    name: str
    equity: pd.Series
    metrics: dict
    n_trades: int
    n_signals: int = 0


def run_v1_standalone(gap_feats: dict[str, pd.DataFrame]) -> BTResult:
    """V1: BUY day after confirmed gap_up, hold 5d.

    Sized at POSITION_SIZE_PCT of NAV per slot, max MAX_POS overlap.
    Same-ticker positions don't stack (single concurrent position per ticker).
    """
    dates = trading_dates(gap_feats)
    cash = INITIAL_CAPITAL
    positions: dict[str, dict] = {}  # ticker -> {shares, exit_date}
    equity: list[tuple[pd.Timestamp, float]] = []
    n_trades = 0
    n_signals = 0
    slip = SLIP_BPS / 10_000
    spread = SPREAD_BPS / 10_000

    for d in dates:
        nav = cash
        for tk, pos in positions.items():
            px = get_price_on(gap_feats[tk], d)
            if px is not None:
                nav += pos["shares"] * px
        equity.append((d, nav))

        # Exits at hold horizon
        for tk in list(positions.keys()):
            pos = positions[tk]
            if d >= pos["exit_date"]:
                px = get_price_on(gap_feats[tk], d)
                if px is None:
                    continue
                sell = px * (1 - slip)
                cash += pos["shares"] * sell * (1 - spread)
                positions.pop(tk)
                n_trades += 1

        # Entries: detect gap_up CONFIRMED on day d-1 (signal day) -> buy at open of d.
        # We use today's `Open` for entry (signal observed yesterday at close).
        # To enforce no-lookahead we condition on the PRIOR day's gap_pct/vol_ratio
        # against PRIOR day's close — but the gap is open vs prev_close which is
        # known at the open of the SIGNAL day itself; the trade fills the next day.
        # Implementation: at date d, look at SIGNAL = d's prior trading day's row.
        # If that row had gap_pct>3% AND vol_ratio>1.5x (volume known at close),
        # enter at d's open price.
        slots = MAX_POS - len(positions)
        if slots <= 0:
            continue
        candidates = []
        for tk, gdf in gap_feats.items():
            if tk in positions:
                continue
            try:
                idx_today = gdf.index.get_loc(d)
            except KeyError:
                continue
            if idx_today < 1:
                continue
            signal_row = gdf.iloc[idx_today - 1]
            g = signal_row.get("gap_pct", np.nan)
            v = signal_row.get("vol_ratio", np.nan)
            if pd.isna(g) or pd.isna(v):
                continue
            if g > GAP_UP_PCT and v > VOL_CONFIRM_MULT:
                open_px = get_price_on(gdf, d, "Open")
                if open_px is None or open_px <= 0:
                    continue
                candidates.append({"ticker": tk, "score": float(g), "price": open_px,
                                   "idx_today": idx_today})
        candidates.sort(key=lambda c: -c["score"])
        for c in candidates[:slots]:
            n_signals += 1
            target = nav * POSITION_SIZE_PCT
            target = min(target, cash * 0.95)
            if target < 100:
                continue
            buy_fill = c["price"] * (1 + slip)
            shares = target / buy_fill
            cost = shares * buy_fill * (1 + spread)
            if cost > cash:
                continue
            cash -= cost
            # Set exit date = current idx + V1_HOLD_DAYS
            gdf = gap_feats[c["ticker"]]
            exit_idx = min(c["idx_today"] + V1_HOLD_DAYS, len(gdf.index) - 1)
            exit_date = gdf.index[exit_idx]
            positions[c["ticker"]] = {"shares": shares, "exit_date": exit_date}
            n_trades += 1

    eq = pd.Series({d: v for d, v in equity}).sort_index()
    return BTResult("V1_gap_up_standalone", eq, compute_metrics(eq), n_trades, n_signals)


def run_inst_variant(ohlcv: dict[str, pd.DataFrame],
                     gap_feats: dict[str, pd.DataFrame],
                     inst_lookup: dict,
                     name: str,
                     avoid_gap_down_window: int | None = None,
                     defensive_sell: bool = False) -> BTResult:
    """BASELINE-style inst_score weekly rebalance, optionally with gap-down avoidance
    or defensive sell-on-gap-down."""
    universe = [t for t in UNIVERSE if t in ohlcv]
    # build a closes panel for valuation
    closes = pd.DataFrame({t: ohlcv[t]["Close"] for t in universe}).ffill()
    dates = closes.loc[TEST_START:TEST_END].index
    if len(dates) < 50:
        raise RuntimeError("Insufficient dates")

    cash = INITIAL_CAPITAL
    positions: dict[str, float] = {}
    entry_dates: dict[str, str] = {}
    equity: list[tuple[pd.Timestamp, float]] = []
    n_trades = 0
    n_signals = 0
    n_defensive_exits = 0

    rebal_idx: set[int] = set()
    last_period = None
    for i, d in enumerate(dates):
        key = (d.year, d.isocalendar()[1])
        if key != last_period:
            rebal_idx.add(i)
            last_period = key

    slip = SLIP_BPS / 10_000
    spread = SPREAD_BPS / 10_000

    for i, d in enumerate(dates):
        nav = cash
        for tk, sh in positions.items():
            px = float(closes[tk].iloc[i]) if not pd.isna(closes[tk].iloc[i]) else 0.0
            nav += sh * px
        equity.append((d, nav))

        # Defensive sell-on-gap-down (every day, not just rebal)
        if defensive_sell:
            for tk in list(positions.keys()):
                gdf = gap_feats.get(tk)
                if gdf is None:
                    continue
                if gap_down_today(gdf, d):
                    px = float(closes[tk].iloc[i])
                    if not pd.isna(px):
                        sh = positions.pop(tk)
                        sell = px * (1 - slip)
                        cash += sh * sell * (1 - spread)
                        entry_dates.pop(tk, None)
                        n_trades += 1
                        n_defensive_exits += 1

        if i not in rebal_idx:
            continue

        date_iso = d.date().isoformat()

        # Standard SELL exits (inst_score lost OR held>90d)
        for tk in list(positions.keys()):
            score = inst_lookup.get((tk, date_iso), 0.0)
            entry = entry_dates.get(tk)
            held_days = (d.date() - pd.Timestamp(entry).date()).days if entry else 0
            px = float(closes[tk].iloc[i])
            if pd.isna(px):
                continue
            if score <= INST_THRESHOLD or held_days > 90:
                sh = positions.pop(tk)
                sell = px * (1 - slip)
                cash += sh * sell * (1 - spread)
                entry_dates.pop(tk, None)
                n_trades += 1

        # BUY candidates
        candidates = []
        for tk in universe:
            if tk in positions:
                continue
            score = inst_lookup.get((tk, date_iso), 0.0)
            if score <= INST_THRESHOLD:
                continue
            if avoid_gap_down_window is not None:
                gdf = gap_feats.get(tk)
                if gdf is not None and recent_gap_down(gdf, d, avoid_gap_down_window):
                    continue
            px = float(closes[tk].iloc[i])
            if pd.isna(px) or px <= 0:
                continue
            candidates.append({"ticker": tk, "score": score, "price": px})
        candidates.sort(key=lambda c: -c["score"])

        slots = MAX_POS - len(positions)
        for c in candidates[:slots]:
            n_signals += 1
            target = nav * POSITION_SIZE_PCT
            target = min(target, cash * 0.95)
            if target < 100:
                continue
            buy_fill = c["price"] * (1 + slip)
            shares = target / buy_fill
            cost = shares * buy_fill * (1 + spread)
            if cost > cash:
                continue
            cash -= cost
            positions[c["ticker"]] = positions.get(c["ticker"], 0) + shares
            entry_dates[c["ticker"]] = date_iso
            n_trades += 1

    eq = pd.Series({d: v for d, v in equity}).sort_index()
    res = BTResult(name, eq, compute_metrics(eq), n_trades, n_signals)
    res.metrics["defensive_exits"] = n_defensive_exits if defensive_sell else 0
    return res


# ── Metrics ────────────────────────────────────────────────────────────────

def compute_metrics(eq: pd.Series) -> dict:
    if eq.empty or len(eq) < 2:
        return {"error": "insufficient_data"}
    ret = eq.pct_change().dropna()
    days = (eq.index[-1] - eq.index[0]).days
    years = max(days / 365.25, 0.001)
    final = float(eq.iloc[-1])
    init = float(eq.iloc[0])
    cagr = (final / init) ** (1 / years) - 1
    vol = float(ret.std() * math.sqrt(TRADING_DAYS))
    sharpe = (ret.mean() * TRADING_DAYS) / vol if vol > 0 else 0.0
    peak = eq.expanding().max()
    dd = (eq - peak) / peak
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0
    return {
        "cagr_pct": round(cagr * 100, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "calmar": round(calmar, 2),
        "vol_ann_pct": round(vol * 100, 2),
        "final_value": round(final, 2),
        "years": round(years, 2),
    }


# ── Signal correlation ────────────────────────────────────────────────────

def compute_signal_correlation(gap_feats: dict[str, pd.DataFrame],
                               inst_lookup: dict) -> float:
    """Correlation between binary gap_up signal and binary inst_score>0.03 signal."""
    rows = []
    for t, d in gap_feats.items():
        w = d.loc[TEST_START:TEST_END]
        for date, row in w.iterrows():
            g = row.get("gap_pct", np.nan)
            v = row.get("vol_ratio", np.nan)
            if pd.isna(g) or pd.isna(v):
                continue
            gap_signal = 1 if (g > GAP_UP_PCT and v > VOL_CONFIRM_MULT) else 0
            inst = inst_lookup.get((t, date.date().isoformat()), 0.0)
            inst_signal = 1 if inst > INST_THRESHOLD else 0
            rows.append((gap_signal, inst_signal))
    if not rows:
        return float("nan")
    arr = np.array(rows)
    a, b = arr[:, 0], arr[:, 1]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ── Driver ─────────────────────────────────────────────────────────────────

def run_all() -> dict:
    ohlcv = load_ohlcv(UNIVERSE + ["SPY"])
    if "SPY" not in ohlcv:
        raise RuntimeError("SPY load failed")
    gap_feats = compute_gap_features(ohlcv)
    log.info("Computed gap features for %d tickers", len(gap_feats))
    log.info("Loading inst_lookup")
    inst_lookup = load_inst_lookup(UNIVERSE)
    log.info("inst_lookup entries: %d", len(inst_lookup))

    capacity = count_gap_events(gap_feats, TEST_START, TEST_END)
    log.info("Capacity: %s", capacity)

    corr = compute_signal_correlation(
        {t: g for t, g in gap_feats.items() if t in UNIVERSE}, inst_lookup,
    )
    log.info("Signal corr(gap_up_confirmed, inst_score>0.03) = %.3f", corr)

    results: dict[str, dict] = {}

    # BASELINE: no overlay
    log.info("Running BASELINE")
    base = run_inst_variant(ohlcv, gap_feats, inst_lookup,
                            name="BASELINE_inst_score")
    results["BASELINE_inst_score"] = _pack(base)

    # V1 standalone
    log.info("Running V1_gap_up_standalone")
    v1 = run_v1_standalone({t: g for t, g in gap_feats.items() if t in ohlcv})
    results["V1_gap_up_standalone"] = _pack(v1)

    # V2 avoid 5d
    log.info("Running V2_avoid_5d")
    v2 = run_inst_variant(ohlcv, gap_feats, inst_lookup,
                          name="V2_avoid_5d",
                          avoid_gap_down_window=V2_AVOID_WINDOW)
    results["V2_avoid_5d"] = _pack(v2)

    # V3 avoid 3d
    log.info("Running V3_avoid_3d")
    v3 = run_inst_variant(ohlcv, gap_feats, inst_lookup,
                          name="V3_avoid_3d",
                          avoid_gap_down_window=V3_AVOID_WINDOW)
    results["V3_avoid_3d"] = _pack(v3)

    # V4 defensive sell
    log.info("Running V4_defensive_sell")
    v4 = run_inst_variant(ohlcv, gap_feats, inst_lookup,
                          name="V4_defensive_sell",
                          defensive_sell=True)
    results["V4_defensive_sell"] = _pack(v4)

    # SPY
    spy_close = ohlcv["SPY"]["Close"]
    spy_window = spy_close.loc[TEST_START:TEST_END]
    spy_eq = (spy_window / float(spy_window.iloc[0])) * INITIAL_CAPITAL
    results["SPY_buyhold"] = {
        "metrics": compute_metrics(spy_eq),
        "n_trades": 0,
        "n_signals": 0,
    }

    return {
        "results": results,
        "capacity": capacity,
        "signal_correlation_vs_inst": round(corr, 4),
    }


def _pack(r: BTResult) -> dict:
    return {
        "metrics": r.metrics,
        "n_trades": r.n_trades,
        "n_signals": r.n_signals,
    }


def verdict_for(results: dict) -> tuple[str, dict]:
    base = results["BASELINE_inst_score"]["metrics"]["sharpe"]
    per_variant = {"BASELINE_inst_score": "BASELINE"}
    overlay_lifts = []
    for name in ["V1_gap_up_standalone", "V2_avoid_5d", "V3_avoid_3d", "V4_defensive_sell"]:
        m = results[name]["metrics"]
        s = m.get("sharpe", 0)
        per_variant[name] = f"Sharpe {s:.2f} vs base {base:.2f} (Δ {s - base:+.2f}), MaxDD {m.get('max_dd_pct','—')}%"
        if name != "V1_gap_up_standalone":
            overlay_lifts.append((name, s - base))
    per_variant["SPY_buyhold"] = "BENCHMARK"

    v1_sharpe = results["V1_gap_up_standalone"]["metrics"].get("sharpe", 0)
    best_overlay_name, best_overlay_lift = max(overlay_lifts, key=lambda x: x[1]) if overlay_lifts else ("", 0)

    if v1_sharpe > 1.0:
        overall = f"SHIP_STANDALONE ({v1_sharpe:.2f})"
    elif best_overlay_lift >= 0.10:
        overall = f"SHIP_OVERLAY ({best_overlay_name}, +{best_overlay_lift:.2f})"
    else:
        overall = "NO_SHIP"
    return overall, per_variant


def write_findings(payload: dict, overall: str, per_variant: dict) -> Path:
    path = OUT / "exp113_findings.md"
    results = payload["results"]
    cap = payload["capacity"]
    corr = payload["signal_correlation_vs_inst"]
    lines = [
        "# exp113: Gap-based sentiment proxy\n\n",
        "**Window:** 2022-04-01 → 2025-04-01 (W6 holdout)\n",
        "**Universe:** 30 large-cap (overlaps ticker_kelly_params.json)\n",
        "**Costs:** 3 bps slippage/side + 5 bps spread\n",
        "**Gap thresholds:** |gap_pct| > 3%; vol confirm 1.5× 30d avg (V1 only)\n\n",
        f"## Overall verdict: **{overall}**\n\n",
        "## Capacity (signal frequency in window)\n\n",
        f"- gap_up >3% events: **{cap['gap_up_events_total']}** "
        f"(~{cap['gap_up_per_year']}/yr across {len(UNIVERSE)} tickers)\n",
        f"- gap_up CONFIRMED (vol>1.5×): **{cap['gap_up_confirmed_total']}** "
        f"(~{cap['gap_up_confirmed_per_year']}/yr) — V1 actionable signals\n",
        f"- gap_down <-3% events: **{cap['gap_down_events_total']}** "
        f"(~{cap['gap_down_per_year']}/yr)\n",
        f"- Signal correlation vs inst_score>0.03: **{corr:.3f}** (Phi coefficient)\n\n",
        "## Results\n\n",
        "| Variant | Sharpe | CAGR | MaxDD | Calmar | Vol | Trades | Signals |\n",
        "|---|---|---|---|---|---|---|---|\n",
    ]
    for name in ["BASELINE_inst_score", "V1_gap_up_standalone", "V2_avoid_5d",
                 "V3_avoid_3d", "V4_defensive_sell", "SPY_buyhold"]:
        r = results[name]
        m = r["metrics"]
        lines.append(
            f"| {name} | {m.get('sharpe','—')} | {m.get('cagr_pct','—')}% | "
            f"{m.get('max_dd_pct','—')}% | {m.get('calmar','—')} | "
            f"{m.get('vol_ann_pct','—')}% | {r.get('n_trades','—')} | "
            f"{r.get('n_signals','—')} |\n"
        )
    lines.append("\n## Per-variant verdict\n\n")
    for k, v in per_variant.items():
        lines.append(f"- **{k}** — {v}\n")
    v4 = results.get("V4_defensive_sell", {})
    if v4.get("metrics", {}).get("defensive_exits"):
        lines.append(f"\nV4 defensive exits triggered: {v4['metrics']['defensive_exits']}\n")
    lines.append("\n## Notes\n\n")
    lines.append("- V1 entry: BUY at day-after-signal OPEN (no lookahead — signal observed at prior close).\n")
    lines.append("- V1 hold = 5 trading days; per-ticker single concurrent position.\n")
    lines.append("- Overlay verdict requires lift ≥ +0.10 Sharpe vs BASELINE.\n")
    lines.append("- Gap signal correlation: Phi coefficient on binary same-day fires.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return path


def main():
    log.info("exp113 starting")
    payload = run_all()
    overall, per_variant = verdict_for(payload["results"])
    payload["verdict"] = overall
    payload["per_variant_verdict"] = per_variant
    json_path = OUT / "exp113_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    md_path = write_findings(payload, overall, per_variant)
    log.info("Overall verdict: %s", overall)
    log.info("Wrote %s", json_path)
    log.info("Wrote %s", md_path)
    print(f"VERDICT={overall}")
    for name in ["BASELINE_inst_score", "V1_gap_up_standalone", "V2_avoid_5d",
                 "V3_avoid_3d", "V4_defensive_sell", "SPY_buyhold"]:
        m = payload["results"][name]["metrics"]
        print(f"  {name:30s} Sharpe={m.get('sharpe','—')} "
              f"CAGR={m.get('cagr_pct','—')}% MaxDD={m.get('max_dd_pct','—')}%")


if __name__ == "__main__":
    main()
