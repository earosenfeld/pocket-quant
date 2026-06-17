"""
V4 paper-trade forward-tracker (exp201)
=======================================
V4 is backtest-validated (30yr Sharpe ~1.40 graduated, exp168) but has ZERO
live track record. This module accumulates an honest forward record of the V4
strategy's actual daily signals + realized outcomes, so we can watch V4 play
out before scaling real capital.

COLLECTION ONLY — this NEVER places a live order. It snapshots the V4 state
already written to output/signals_<date>.json and, once enough calendar days
have elapsed, fills realized 5d/20d forward returns and rolls up a running
paper-portfolio Sharpe / hit-rate / vs-SPY.

Mirrors the exp172 Form 4 forward-collection pattern (form4_insider_signal.py)
and the forward-return helper in live_signal_tracker.py so outcome measurement
stays consistent across the dashboard.

Public entry points
-------------------
- record_v4_state(date=None)        # snapshot today's V4 signals + cash band
- resolve_v4_outcomes(asof=None)    # fill realized returns once horizon elapses
- compute_track_record()            # running paper Sharpe / hit / vs-SPY
- backfill_from_signals()           # initialize from existing signals_*.json
- run_tracker()                     # record + resolve + write summary (runner.py)
- paper_track_status()              # dashboard widget payload

Paper-portfolio model (honest + simple)
---------------------------------------
Each snapshot's BUY signals form an equal-weight paper cohort. The equity
exposure for that snapshot is (1 - cash_pct) where cash_pct is the V4 graduated
cash-buffer band keyed off VIX. The snapshot's paper return at horizon h is:

    equity_exposure * mean(forward_return_h of that snapshot's BUY signals)

Cash sleeve earns 0 (conservative). The vs-SPY column measures SPY's return
over the same window. Sharpe is computed over the snapshot-return series and
annualized for the horizon. No continuous position book is modeled — this is a
signal-cohort track record, not a full portfolio simulation, and is labeled as
such in the dashboard.
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics
from datetime import date, datetime, timedelta
from typing import Optional

ROOT = pathlib.Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
SIGNALS_GLOB = "signals_*.json"
PAPER_TRADES_PATH = OUTPUT_DIR / "v4_paper_trades.json"
SUMMARY_PATH = OUTPUT_DIR / "v4_paper_track_record.json"

GUARD_5D_DAYS = 7    # calendar days before 5d return is measurable
GUARD_20D_DAYS = 28  # calendar days before 20d return is measurable
TARGET_N_FOR_SIGNIFICANCE = 100

# Annualization factors (trading days / horizon).
_TRADING_DAYS_YR = 252


# ── V4 graduated cash-buffer band (mirrors strategy_backtest.py:637-643) ──────

def v4_cash_buffer_band(vix: Optional[float]) -> tuple[float, str]:
    """Return (cash_pct, band_label) for the V4 graduated overlay given VIX.

    Bands (exp168 promotion):
        VIX < 14      -> 0%   ("<14")
        14 <= VIX <18 -> 25%  ("14-18")
        18 <= VIX <22 -> 50%  ("18-22")
        22 <= VIX <30 -> 75%  ("22-30")
        VIX >= 30     -> 100% (">=30")
    """
    if vix is None:
        return 0.0, "unknown"
    v = float(vix)
    if v < 14:
        return 0.0, "<14"
    if v < 18:
        return 0.25, "14-18"
    if v < 22:
        return 0.50, "18-22"
    if v < 30:
        return 0.75, "22-30"
    return 1.00, ">=30"


# ── Persistence ───────────────────────────────────────────────────────────────

def _load_paper_trades() -> list[dict]:
    if not PAPER_TRADES_PATH.exists():
        return []
    try:
        return json.loads(PAPER_TRADES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_paper_trades(snapshots: list[dict]) -> None:
    PAPER_TRADES_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshots.sort(key=lambda s: s.get("date", ""))
    PAPER_TRADES_PATH.write_text(json.dumps(snapshots, indent=2, default=str),
                                 encoding="utf-8")


# ── Snapshot extraction from a signals payload ────────────────────────────────

def _snapshot_from_payload(payload: dict, snap_date: str) -> Optional[dict]:
    """Build a V4 paper snapshot dict from a signals_<date>.json payload.

    Returns None if the payload has no usable date. A snapshot is always created
    even with zero BUY signals (records the cash-buffer band + held context).
    """
    if not snap_date:
        return None

    mh = payload.get("market_health") or {}
    vix = mh.get("vix") if isinstance(mh, dict) else None
    cash_pct, band = v4_cash_buffer_band(vix)
    equity_exposure = round(1.0 - cash_pct, 4)

    buys: list[dict] = []
    sells: list[dict] = []
    positions: list[str] = []
    for sig in payload.get("signals", []):
        stype = sig.get("signal")
        ticker = sig.get("ticker", "")
        if stype == "BUY":
            buys.append({
                "ticker": ticker,
                "account": sig.get("account_label") or sig.get("account"),
                "entry_price": sig.get("current_price"),
                "confidence_pct": sig.get("confidence_pct"),
                "inst_score": sig.get("inst_score"),
                "position_pct": sig.get("position_pct"),
                "return_5d": None,
                "return_20d": None,
            })
        elif stype in ("SELL", "SELL_REVIEW"):
            sells.append({"ticker": ticker, "signal": stype})
        # any held position appears as a non-BUY context signal
        if ticker and stype in ("SELL", "SELL_REVIEW", "HOLD"):
            positions.append(ticker)

    return {
        "date": snap_date,
        "vix": round(float(vix), 2) if vix is not None else None,
        "cash_buffer_pct": cash_pct,
        "cash_buffer_band": band,
        "equity_exposure": equity_exposure,
        "n_buys": len(buys),
        "n_sells": len(sells),
        "buys": buys,
        "sells": sells,
        "positions_held": sorted(set(positions)),
        # paper-portfolio per-snapshot returns (filled by resolve_v4_outcomes)
        "paper_return_5d": None,
        "paper_return_20d": None,
        "spy_return_5d": None,
        "spy_return_20d": None,
        "logged_at": datetime.utcnow().isoformat() + "Z",
    }


# ── Recording ─────────────────────────────────────────────────────────────────

def record_v4_state(snap_date: Optional[str] = None) -> dict:
    """Snapshot the V4 state for `snap_date` (default = today) from its
    signals_<date>.json file and append to output/v4_paper_trades.json.

    Idempotent — dedupes by date (re-records overwrite the same date's snapshot
    so a re-run after the signal file changed picks up the latest). Returns the
    snapshot dict, or {"status": "no_signal_file"} if no payload exists.
    """
    if snap_date is None:
        snap_date = date.today().isoformat()

    sig_path = OUTPUT_DIR / f"signals_{snap_date}.json"
    if not sig_path.exists():
        return {"status": "no_signal_file", "date": snap_date}

    try:
        payload = json.loads(sig_path.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "bad_signal_file", "date": snap_date}

    snap = _snapshot_from_payload(payload, snap_date)
    if snap is None:
        return {"status": "no_date", "date": snap_date}

    snapshots = _load_paper_trades()
    # Preserve already-resolved outcomes if re-recording the same date.
    existing = next((s for s in snapshots if s.get("date") == snap_date), None)
    if existing is not None:
        # Carry over any resolved returns keyed by ticker so we don't lose work.
        prev_buy_ret = {b["ticker"]: (b.get("return_5d"), b.get("return_20d"))
                        for b in existing.get("buys", [])}
        for b in snap["buys"]:
            if b["ticker"] in prev_buy_ret:
                r5, r20 = prev_buy_ret[b["ticker"]]
                b["return_5d"] = r5
                b["return_20d"] = r20
        for k in ("paper_return_5d", "paper_return_20d",
                  "spy_return_5d", "spy_return_20d"):
            snap[k] = existing.get(k)
        snapshots = [s for s in snapshots if s.get("date") != snap_date]

    snapshots.append(snap)
    _save_paper_trades(snapshots)
    return {"status": "recorded", **snap}


# ── Forward-return helper (mirrors live_signal_tracker._fetch_forward_return) ──

def _fetch_forward_return(ticker: str, signal_date: str, horizon_days: int,
                          _yf_download=None) -> Optional[float]:
    """horizon-day forward return for `ticker` starting on `signal_date`.

    Uses yfinance daily close; returns None if insufficient/future data.
    `_yf_download` injectable for tests.
    """
    try:
        start = date.fromisoformat(signal_date)
    except ValueError:
        return None

    try:
        from ticker_utils import is_tradeable_symbol
        if not is_tradeable_symbol(ticker):
            return None
    except Exception:
        pass

    end = start + timedelta(days=horizon_days + 14)
    if _yf_download is None:
        import yfinance as yf
        _yf_download = yf.download

    try:
        df = _yf_download(ticker, start=start.isoformat(), end=end.isoformat(),
                          auto_adjust=True, progress=False)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None

    closes = df["Close"]
    if hasattr(closes, "squeeze"):
        closes = closes.squeeze()
    closes = closes.dropna()
    if len(closes) < 2:
        return None

    entry = float(closes.iloc[0])
    if entry == 0:
        return None
    target = start + timedelta(days=horizon_days)
    valid = closes[closes.index.date <= target + timedelta(days=7)]
    if valid.empty or len(valid) < 2:
        return None
    exit_p = float(valid.iloc[-1])
    return (exit_p - entry) / entry


# ── Outcome resolution ────────────────────────────────────────────────────────

def _resolve_snapshot_paper_returns(snap: dict) -> None:
    """Recompute paper_return_5d/20d and spy_return for a snapshot from its
    per-buy realized returns + equity exposure. In-place."""
    exposure = snap.get("equity_exposure", 0.0) or 0.0
    for horizon in ("5d", "20d"):
        key = f"return_{horizon}"
        rets = [b[key] for b in snap.get("buys", []) if b.get(key) is not None]
        if rets:
            snap[f"paper_return_{horizon}"] = round(exposure * statistics.mean(rets), 6)
        # SPY benchmark filled separately below.


def resolve_v4_outcomes(asof: Optional[datetime] = None,
                        _yf_download=None) -> dict:
    """Fill realized 5d/20d forward returns for any snapshot whose horizon has
    elapsed, recompute paper-portfolio returns + SPY benchmark. Idempotent.

    Returns counts. Best-effort: never raises on a single ticker failure.
    """
    asof = asof or datetime.now()
    snapshots = _load_paper_trades()
    if not snapshots:
        return {"checked": 0, "filled_5d": 0, "filled_20d": 0}

    filled5 = filled20 = 0
    for snap in snapshots:
        sd = snap.get("date")
        if not sd:
            continue
        try:
            d = datetime.fromisoformat(sd)
        except ValueError:
            continue
        age = (asof - d).days

        measurable_5d = age >= GUARD_5D_DAYS
        measurable_20d = age >= GUARD_20D_DAYS

        for b in snap.get("buys", []):
            tkr = b.get("ticker")
            if not tkr:
                continue
            if b.get("return_5d") is None and measurable_5d:
                r5 = _fetch_forward_return(tkr, sd, 5, _yf_download)
                if r5 is not None:
                    b["return_5d"] = round(r5, 6)
                    filled5 += 1
            if b.get("return_20d") is None and measurable_20d:
                r20 = _fetch_forward_return(tkr, sd, 20, _yf_download)
                if r20 is not None:
                    b["return_20d"] = round(r20, 6)
                    filled20 += 1

        _resolve_snapshot_paper_returns(snap)

        # SPY benchmark over the same window (only when we have paper return)
        if snap.get("spy_return_5d") is None and measurable_5d:
            spy5 = _fetch_forward_return("SPY", sd, 5, _yf_download)
            if spy5 is not None:
                snap["spy_return_5d"] = round(spy5, 6)
        if snap.get("spy_return_20d") is None and measurable_20d:
            spy20 = _fetch_forward_return("SPY", sd, 20, _yf_download)
            if spy20 is not None:
                snap["spy_return_20d"] = round(spy20, 6)

    _save_paper_trades(snapshots)
    return {"checked": len(snapshots), "filled_5d": filled5, "filled_20d": filled20}


# ── Track-record rollup ───────────────────────────────────────────────────────

def _sharpe(returns: list[float], horizon_days: int) -> Optional[float]:
    """Annualized Sharpe of a per-snapshot return series at `horizon_days`."""
    if len(returns) < 2:
        return None
    mean = statistics.mean(returns)
    sd = statistics.pstdev(returns)
    if sd == 0:
        return None
    periods_per_year = _TRADING_DAYS_YR / horizon_days
    return (mean / sd) * math.sqrt(periods_per_year)


def compute_track_record(snapshots: Optional[list[dict]] = None) -> dict:
    """Running paper Sharpe / hit rate / vs-SPY from accumulated snapshots."""
    if snapshots is None:
        snapshots = _load_paper_trades()

    # Per-buy realized trades (the hit-rate unit).
    buy_rets_5d = [b["return_5d"] for s in snapshots for b in s.get("buys", [])
                   if b.get("return_5d") is not None]
    buy_rets_20d = [b["return_20d"] for s in snapshots for b in s.get("buys", [])
                    if b.get("return_20d") is not None]

    # Per-snapshot paper-portfolio returns (the Sharpe unit) — only snapshots
    # that actually had BUY signals with a resolved return.
    paper_5d = [s["paper_return_5d"] for s in snapshots
                if s.get("paper_return_5d") is not None]
    paper_20d = [s["paper_return_20d"] for s in snapshots
                 if s.get("paper_return_20d") is not None]
    spy_5d = [s["spy_return_5d"] for s in snapshots
              if s.get("paper_return_5d") is not None and s.get("spy_return_5d") is not None]
    spy_20d = [s["spy_return_20d"] for s in snapshots
               if s.get("paper_return_20d") is not None and s.get("spy_return_20d") is not None]

    def _hit(rets):
        if not rets:
            return None
        return round(sum(1 for r in rets if r > 0) / len(rets) * 100, 1)

    def _mean_pct(rets):
        return round(statistics.mean(rets) * 100, 3) if rets else None

    # Cash-buffer band history (chronological).
    band_history = [
        {"date": s.get("date"), "vix": s.get("vix"),
         "band": s.get("cash_buffer_band"), "cash_pct": s.get("cash_buffer_pct")}
        for s in snapshots
    ]

    n_days = len(snapshots)
    n_buy_trades = sum(s.get("n_buys", 0) for s in snapshots)
    days_to_sig = max(0, TARGET_N_FOR_SIGNIFICANCE - n_buy_trades)

    return {
        "generated": datetime.utcnow().isoformat() + "Z",
        "days_tracked": n_days,
        "total_buy_paper_trades": n_buy_trades,
        "buy_trades_resolved_5d": len(buy_rets_5d),
        "buy_trades_resolved_20d": len(buy_rets_20d),
        "hit_rate_5d_pct": _hit(buy_rets_5d),
        "hit_rate_20d_pct": _hit(buy_rets_20d),
        "avg_buy_return_5d_pct": _mean_pct(buy_rets_5d),
        "avg_buy_return_20d_pct": _mean_pct(buy_rets_20d),
        "paper_sharpe_5d": round(_sharpe(paper_5d, 5), 3) if _sharpe(paper_5d, 5) is not None else None,
        "paper_sharpe_20d": round(_sharpe(paper_20d, 20), 3) if _sharpe(paper_20d, 20) is not None else None,
        "paper_avg_snapshot_return_5d_pct": _mean_pct(paper_5d),
        "paper_avg_snapshot_return_20d_pct": _mean_pct(paper_20d),
        "spy_avg_return_5d_pct": _mean_pct(spy_5d),
        "spy_avg_return_20d_pct": _mean_pct(spy_20d),
        "vs_spy_5d_pct": (round((statistics.mean(paper_5d) - statistics.mean(spy_5d)) * 100, 3)
                          if paper_5d and spy_5d else None),
        "vs_spy_20d_pct": (round((statistics.mean(paper_20d) - statistics.mean(spy_20d)) * 100, 3)
                           if paper_20d and spy_20d else None),
        "target_n_buy_trades": TARGET_N_FOR_SIGNIFICANCE,
        "buy_trades_toward_significance": min(n_buy_trades, TARGET_N_FOR_SIGNIFICANCE),
        "buy_trades_remaining_for_significance": days_to_sig,
        "cash_buffer_band_history": band_history,
    }


# ── Backfill from existing signal history ─────────────────────────────────────

def backfill_from_signals(verbose: bool = False) -> int:
    """Initialize output/v4_paper_trades.json from every existing
    signals_<date>.json. Idempotent — preserves already-resolved outcomes for
    dates already present. Returns count of snapshots after backfill."""
    snapshots = _load_paper_trades()
    by_date = {s.get("date"): s for s in snapshots}

    for path in sorted(OUTPUT_DIR.glob(SIGNALS_GLOB)):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        snap_date = payload.get("date", "")
        if not snap_date or snap_date in by_date:
            continue
        snap = _snapshot_from_payload(payload, snap_date)
        if snap is None:
            continue
        by_date[snap_date] = snap
        if verbose:
            print(f"  backfilled {snap_date}: {snap['n_buys']} BUY, band={snap['cash_buffer_band']}")

    snapshots = list(by_date.values())
    _save_paper_trades(snapshots)
    return len(snapshots)


# ── Dashboard payload ─────────────────────────────────────────────────────────

def paper_track_status() -> dict:
    """Compact payload for the dashboard 'V4 Paper Track Record' widget."""
    rec = compute_track_record()
    # last ~30 band-history entries keep the widget light
    hist = rec.get("cash_buffer_band_history", [])
    rec["cash_buffer_band_history"] = hist[-30:]
    return rec


# ── Runner entry point ────────────────────────────────────────────────────────

def run_tracker(_yf_download=None) -> dict:
    """Daily entry point: record today's state, resolve elapsed outcomes, write
    the running track-record summary. COLLECTION ONLY — no orders."""
    record_v4_state()
    resolve_v4_outcomes(_yf_download=_yf_download)
    rec = compute_track_record()
    SUMMARY_PATH.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    return rec


if __name__ == "__main__":
    import sys
    if "--backfill" in sys.argv:
        n = backfill_from_signals(verbose=True)
        print(f"Backfilled — {n} snapshots in {PAPER_TRADES_PATH.name}")
    if "--resolve" in sys.argv:
        res = resolve_v4_outcomes()
        print(f"Resolve: {res}")
    rec = compute_track_record()
    SUMMARY_PATH.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print(f"V4 paper track record: {rec['days_tracked']} days, "
          f"{rec['total_buy_paper_trades']} BUY paper trades, "
          f"5d hit={rec['hit_rate_5d_pct']}, Sharpe5d={rec['paper_sharpe_5d']}")
    print(f"Wrote {SUMMARY_PATH.name}")
    sys.exit(0)
