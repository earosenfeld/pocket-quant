"""
Options-Derived Features Signal (exp246)
========================================
Free options-positioning features via yfinance option chains — the closest free
proxy to paid options-flow data (e.g. Unusual Whales). Options
positioning carries FORWARD-LOOKING information that price/volume features lack:

- put/call open-interest ratio   — hedging / bearish positioning
- put/call volume ratio          — fresh directional flow
- IV skew (~25-delta put − call) — crash-fear premium ("smile" asymmetry)
- ATM implied volatility         — expected near-term move
- term-structure slope           — contango/backwardation of expected vol
- IV rank/percentile             — where current ATM IV sits in its own history

KNOWN HARD LIMIT
----------------
yfinance `.option_chain` returns the CURRENT chain ONLY — there is NO history.
So skew / PC-ratio / IV cannot be backfilled, and a historical OOS backtest is
IMPOSSIBLE today (same constraint as Form 4 / exp172 and SEC Form 4 sparsity).

DELIVERABLE is therefore FORWARD-COLLECTION INFRASTRUCTURE (mirrors exp172):
every signal pass appends today's options-feature snapshot per ticker to
output/options_features.json and tags realized 5d / 20d forward returns once the
horizon elapses. After ~3-6 months we accumulate an honest dataset that supports
a real backtest. IV rank also requires this accumulated history to be meaningful
(needs ≥ ~60 daily ATM-IV observations per ticker before it is non-null).

NOT wired to the BUY/SELL gate. Collection + display only.

Public entry points
-------------------
- extract_ticker_features(ticker)            # current options features (live)
- collect_options_features(asof, tickers)    # append today's snapshot per ticker
- record_options_outcomes(asof)              # backfill 5d/20d realized returns
- forward_collection_status()                # dashboard widget struct
- backtest_options_features()                # OOS read once outcomes accumulate
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
FEATURES_PATH = ROOT / "output" / "options_features.json"

# Forward-return measurement guards (calendar days before a horizon is fillable)
HORIZON_5D_GUARD = 7
HORIZON_20D_GUARD = 28

# Chain-selection knobs
MIN_DTE = 20            # skip 0-DTE / weekly noise for ATM + skew
TARGET_NEAR_DTE = 30    # nearest expiration we want for ATM/skew
TARGET_FAR_DTE = 90     # far leg for term-structure slope
SKEW_MONEYNESS = 0.10   # ~25-delta proxy: put @ 0.90*spot, call @ 1.10*spot
IV_FLOOR = 0.01         # filter yfinance dummy IVs (seen as 0.00001)
IV_CEIL = 5.0           # filter absurd IVs
IV_RANK_MIN_HISTORY = 60  # min prior daily ATM-IV obs before IV-rank is non-null

REQ_DELAY = 0.4         # politeness pause between option-chain pulls


# ── yfinance access with retry/backoff ────────────────────────────────────────

def _ticker(symbol: str):
    import yfinance as yf
    return yf.Ticker(symbol)


def _get_spot(tk) -> float | None:
    """Last price via fast_info, falling back to a 1d history close."""
    try:
        fi = tk.fast_info
        px = None
        try:
            px = fi.last_price  # attribute style
        except Exception:
            px = fi.get("lastPrice") if hasattr(fi, "get") else None
        if px and px > 0:
            return float(px)
    except Exception:
        pass
    try:
        h = tk.history(period="1d")
        if h is not None and len(h):
            return float(h["Close"].iloc[-1])
    except Exception:
        pass
    return None


def _list_expirations(tk, retries: int = 3) -> list[str]:
    for attempt in range(retries):
        try:
            exps = tk.options
            if exps:
                return list(exps)
        except Exception:
            pass
        if attempt < retries - 1:
            time.sleep(2 ** attempt)
    return []


def _chain(tk, expiry: str, retries: int = 3):
    for attempt in range(retries):
        try:
            return tk.option_chain(expiry)
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None


def _dte(expiry: str, asof: datetime) -> int:
    try:
        d = datetime.strptime(expiry, "%Y-%m-%d")
        return (d - asof).days
    except ValueError:
        return -1


def _pick_expiry(exps: list[str], asof: datetime, target_dte: int) -> str | None:
    """Nearest expiration with DTE >= MIN_DTE, minimizing |dte - target|."""
    cands = [(e, _dte(e, asof)) for e in exps]
    cands = [(e, d) for e, d in cands if d >= MIN_DTE]
    if not cands:
        # fall back to any positive-DTE expiry
        cands = [(e, _dte(e, asof)) for e in exps if _dte(e, asof) > 0]
        if not cands:
            return None
    return min(cands, key=lambda x: abs(x[1] - target_dte))[0]


def _clean_iv(series):
    """Drop dummy/absurd IVs."""
    return series[(series >= IV_FLOOR) & (series <= IV_CEIL)]


def _atm_iv(chain, spot: float) -> float | None:
    """IV at the strike nearest spot, averaging the call & put leg."""
    vals = []
    for df in (chain.calls, chain.puts):
        if df is None or len(df) == 0:
            continue
        d = df.dropna(subset=["impliedVolatility", "strike"])
        d = d[(d["impliedVolatility"] >= IV_FLOOR) & (d["impliedVolatility"] <= IV_CEIL)]
        if len(d) == 0:
            continue
        idx = (d["strike"] - spot).abs().idxmin()
        vals.append(float(d.loc[idx, "impliedVolatility"]))
    if not vals:
        return None
    return sum(vals) / len(vals)


def _leg_iv_at_moneyness(df, target_strike: float) -> float | None:
    """IV of the contract whose strike is nearest target_strike."""
    if df is None or len(df) == 0:
        return None
    d = df.dropna(subset=["impliedVolatility", "strike"])
    d = d[(d["impliedVolatility"] >= IV_FLOOR) & (d["impliedVolatility"] <= IV_CEIL)]
    if len(d) == 0:
        return None
    idx = (d["strike"] - target_strike).abs().idxmin()
    return float(d.loc[idx, "impliedVolatility"])


def _sum_field(df, field: str) -> float:
    if df is None or len(df) == 0 or field not in df.columns:
        return 0.0
    s = df[field].fillna(0)
    return float(s[s >= 0].sum())


# ── Feature extraction (current chain) ────────────────────────────────────────

def extract_ticker_features(ticker: str, asof: datetime | None = None) -> dict | None:
    """Compute today's options-positioning features for one ticker from the
    CURRENT chain. Returns None if no usable options data. IV-rank is filled in
    later by collect_options_features() using accumulated history (None here)."""
    asof = asof or datetime.now()
    tk = _ticker(ticker)
    spot = _get_spot(tk)
    if not spot or spot <= 0:
        return None
    exps = _list_expirations(tk)
    if not exps:
        return None

    near = _pick_expiry(exps, asof, TARGET_NEAR_DTE)
    if not near:
        return None
    near_chain = _chain(tk, near)
    time.sleep(REQ_DELAY)
    if near_chain is None:
        return None

    # Put/call ratios — pooled over the near expiration's full strike ladder
    call_oi = _sum_field(near_chain.calls, "openInterest")
    put_oi = _sum_field(near_chain.puts, "openInterest")
    call_vol = _sum_field(near_chain.calls, "volume")
    put_vol = _sum_field(near_chain.puts, "volume")
    pc_oi = (put_oi / call_oi) if call_oi > 0 else None
    pc_vol = (put_vol / call_vol) if call_vol > 0 else None

    # ATM IV + ~25-delta skew (OTM put IV − OTM call IV)
    atm_iv = _atm_iv(near_chain, spot)
    put_iv = _leg_iv_at_moneyness(near_chain.puts, spot * (1 - SKEW_MONEYNESS))
    call_iv = _leg_iv_at_moneyness(near_chain.calls, spot * (1 + SKEW_MONEYNESS))
    iv_skew = (put_iv - call_iv) if (put_iv is not None and call_iv is not None) else None

    # Term-structure slope = far ATM IV − near ATM IV
    term_slope = None
    far = _pick_expiry([e for e in exps if e != near], asof, TARGET_FAR_DTE)
    if far:
        far_chain = _chain(tk, far)
        time.sleep(REQ_DELAY)
        if far_chain is not None:
            far_atm = _atm_iv(far_chain, spot)
            if far_atm is not None and atm_iv is not None:
                term_slope = far_atm - atm_iv

    return {
        "date": asof.strftime("%Y-%m-%d"),
        "ticker": ticker,
        "spot": round(spot, 4),
        "near_expiry": near,
        "near_dte": _dte(near, asof),
        "put_call_oi_ratio": round(pc_oi, 4) if pc_oi is not None else None,
        "put_call_vol_ratio": round(pc_vol, 4) if pc_vol is not None else None,
        "atm_iv": round(atm_iv, 4) if atm_iv is not None else None,
        "iv_skew_25d": round(iv_skew, 4) if iv_skew is not None else None,
        "term_slope": round(term_slope, 4) if term_slope is not None else None,
        "iv_rank": None,       # filled by collector from accumulated history
        "iv_percentile": None,
        "outcome_5d": None,
        "outcome_20d": None,
        "logged_at": datetime.utcnow().isoformat() + "Z",
    }


# ── Forward collection (exp246, mirrors exp172) ───────────────────────────────

def _load_features() -> list[dict]:
    if not FEATURES_PATH.exists():
        return []
    try:
        return json.loads(FEATURES_PATH.read_text())
    except Exception:
        return []


def _save_features(rows: list[dict]) -> None:
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEATURES_PATH.write_text(json.dumps(rows, indent=2, default=str))


def _compute_iv_rank(ticker: str, atm_iv: float | None,
                     history: list[dict]) -> tuple[float | None, float | None]:
    """IV rank + percentile of `atm_iv` vs this ticker's accumulated ATM-IV
    history. Needs ≥ IV_RANK_MIN_HISTORY prior observations to be meaningful.

    - iv_percentile: fraction of prior obs below current (0..100)
    - iv_rank: (cur - min) / (max - min) * 100  (classic IV-rank definition)
    """
    if atm_iv is None:
        return None, None
    prior = [r["atm_iv"] for r in history
             if r.get("ticker") == ticker and r.get("atm_iv") is not None]
    if len(prior) < IV_RANK_MIN_HISTORY:
        return None, None
    lo, hi = min(prior), max(prior)
    iv_rank = ((atm_iv - lo) / (hi - lo) * 100) if hi > lo else None
    below = sum(1 for v in prior if v < atm_iv)
    iv_pct = below / len(prior) * 100
    return (round(iv_rank, 1) if iv_rank is not None else None, round(iv_pct, 1))


def collect_options_features(asof: datetime | None = None,
                             tickers: list[str] | None = None,
                             max_tickers: int | None = None) -> int:
    """Append today's options-feature snapshot per ticker to
    output/options_features.json. Idempotent — dedupes by (date, ticker).
    Returns count of newly appended rows. Best-effort; never raises."""
    asof = asof or datetime.now()
    if tickers is None:
        try:
            import yaml
            u = yaml.safe_load(open(ROOT / "universe.yaml"))
            tickers = u.get("watchlist", []) or []
        except Exception:
            tickers = []
    if max_tickers:
        tickers = tickers[:max_tickers]

    rows = _load_features()
    seen = {(r.get("date"), r.get("ticker")) for r in rows}
    today = asof.strftime("%Y-%m-%d")
    added = 0
    for tk in tickers:
        if (today, tk) in seen:
            continue
        try:
            feat = extract_ticker_features(tk, asof=asof)
        except Exception:
            feat = None
        if not feat:
            continue
        rank, pct = _compute_iv_rank(tk, feat.get("atm_iv"), rows)
        feat["iv_rank"] = rank
        feat["iv_percentile"] = pct
        rows.append(feat)
        seen.add((today, tk))
        added += 1
    if added:
        rows.sort(key=lambda r: (r.get("date", ""), r.get("ticker", "")))
        _save_features(rows)
    return added


def _fetch_forward_return(ticker: str, signal_date: str, horizon_days: int,
                          _yf_download=None) -> float | None:
    """Realized forward return from signal_date close to ~horizon_days later.
    Mirrors form4_insider_signal._fetch_forward_return for consistency."""
    try:
        start = datetime.strptime(signal_date, "%Y-%m-%d").date()
    except ValueError:
        return None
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


def record_options_outcomes(asof: datetime | None = None,
                            _yf_download=None) -> dict:
    """Backfill outcome_5d / outcome_20d for any logged snapshot whose horizon
    has elapsed. Idempotent. Returns counts."""
    asof = asof or datetime.now()
    rows = _load_features()
    if not rows:
        return {"checked": 0, "filled_5d": 0, "filled_20d": 0}
    filled5 = filled20 = 0
    for r in rows:
        sd = r.get("date")
        if not sd:
            continue
        try:
            d = datetime.strptime(sd, "%Y-%m-%d")
        except ValueError:
            continue
        age = (asof - d).days
        if r.get("outcome_5d") is None and age >= HORIZON_5D_GUARD:
            v = _fetch_forward_return(r["ticker"], sd, 5, _yf_download)
            if v is not None:
                r["outcome_5d"] = v
                filled5 += 1
        if r.get("outcome_20d") is None and age >= HORIZON_20D_GUARD:
            v = _fetch_forward_return(r["ticker"], sd, 20, _yf_download)
            if v is not None:
                r["outcome_20d"] = v
                filled20 += 1
    if filled5 or filled20:
        _save_features(rows)
    return {"checked": len(rows), "filled_5d": filled5, "filled_20d": filled20}


# ── Dashboard status + (future) backtest ──────────────────────────────────────

def forward_collection_status() -> dict:
    """Summary for the dashboard 'Options-flow paper trading' widget."""
    rows = _load_features()
    n = len(rows)
    n5 = sum(1 for r in rows if r.get("outcome_5d") is not None)
    n20 = sum(1 for r in rows if r.get("outcome_20d") is not None)
    n_iv_rank = sum(1 for r in rows if r.get("iv_rank") is not None)
    dates = sorted({r.get("date") for r in rows if r.get("date")})
    n_days = len(dates)
    tickers = sorted({r.get("ticker") for r in rows if r.get("ticker")})
    hit5 = hit20 = None
    if n5:
        hit5 = sum(1 for r in rows if (r.get("outcome_5d") or 0) > 0) / n5 * 100
    if n20:
        hit20 = sum(1 for r in rows if (r.get("outcome_20d") or 0) > 0) / n20 * 100
    return {
        "n_snapshots": n,
        "n_days": n_days,
        "n_tickers": len(tickers),
        "n_with_5d": n5,
        "n_with_20d": n20,
        "n_with_iv_rank": n_iv_rank,
        "hit_rate_5d_pct": round(hit5, 1) if hit5 is not None else None,
        "hit_rate_20d_pct": round(hit20, 1) if hit20 is not None else None,
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "target_n": 100,
        "progress_pct": round(min(n20, 100), 1),
        "latest_snapshot": [r for r in rows if r.get("date") == dates[-1]] if dates else [],
    }


def _ic(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation (information coefficient). None if degenerate."""
    n = len(xs)
    if n < 5:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx <= 0 or vy <= 0:
        return None
    return cov / math.sqrt(vx * vy)


def backtest_options_features(horizon: str = "20d") -> dict:
    """OOS read on accumulated forward-collected data. Returns per-feature IC
    vs realized forward return + decile hit rates. UNDERPOWERED until n≥100;
    the status field flags reliability.

    horizon: '5d' or '20d'.
    """
    rows = _load_features()
    out_key = f"outcome_{horizon}"
    sample = [r for r in rows if r.get(out_key) is not None]
    n = len(sample)
    feats = ["put_call_oi_ratio", "put_call_vol_ratio", "iv_skew_25d",
             "term_slope", "atm_iv", "iv_rank"]
    ics: dict[str, float | None] = {}
    for f in feats:
        pairs = [(r[f], r[out_key]) for r in sample if r.get(f) is not None]
        if len(pairs) >= 5:
            xs = [p[0] for p in pairs]
            ys = [p[1] for p in pairs]
            ics[f] = round(_ic(xs, ys), 4) if _ic(xs, ys) is not None else None
        else:
            ics[f] = None
    if n == 0:
        status = "NO_DATA — collection just started; no elapsed outcomes yet"
    elif n < 30:
        status = f"UNDERPOWERED (n={n}) — pure noise; ignore"
    elif n < 100:
        status = f"DIRECTIONAL (n={n}) — not yet OOS-valid; need n≥100"
    else:
        status = f"OOS-VALID (n={n}) — apply reliability gates (|IC|≥0.03, t≥1.5)"
    return {
        "horizon": horizon,
        "n_outcomes": n,
        "feature_ic": ics,
        "status": status,
    }


if __name__ == "__main__":
    import sys
    if "--collect" in sys.argv:
        added = collect_options_features()
        print(f"Collected {added} new options-feature snapshots")
        filled = record_options_outcomes()
        print(f"Outcomes filled: {filled}")
    elif "--backtest" in sys.argv:
        print(json.dumps(backtest_options_features("5d"), indent=2))
        print(json.dumps(backtest_options_features("20d"), indent=2))
    elif "--status" in sys.argv:
        print(json.dumps(forward_collection_status(), indent=2, default=str))
    else:
        # quick smoke: one ticker
        t = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
        print(json.dumps(extract_ticker_features(t), indent=2, default=str))
