#!/usr/bin/env python3
"""
Form 4 longer-hold sleeve experiment.

Tests whether a SEPARATE sleeve with a fixed N-day hold horizon captures the
insider-buy alpha documented in exp10/exp16 / form4_findings.md (30d IC=0.0816,
t=6.25, top quintile 90d return 7.2%). Production strategy_backtest holds tend
to be shorter than the 12wk+ insider alpha cycle, so the prior ranking-helper
integration was zero-delta. This sleeve is additive and lives outside the
production BUY/SELL gates.

Mechanics:
  - At each monthly entry date in [start_date, end_date]:
      * compute PIT-safe form4_score for every ticker in `universe`
      * take the top `top_n` by score (require score > 0)
      * equal-weight: each new position sized at `sleeve_pct` of current
        portfolio value (cash + mark-to-market positions)
      * hold exactly `hold_days` calendar days, then liquidate at next
        available trading close
  - Daily portfolio value is the sum of cash + mark-to-market of open positions.
  - Transaction cost: 5 bps round-trip applied to each entry / exit.

PIT-safe: scores at month t use only filings with filing_date <= t.

Run: .venv/Scripts/python.exe form4_sleeve_backtest.py
"""
from __future__ import annotations

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import json
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CWD    = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

PRICE_CACHE   = OUTPUT / "exp_form4_price_cache.parquet"
SPY_CACHE     = OUTPUT / "form4_sleeve_spy_cache.parquet"
TRADING_DAYS  = 252

# W6 window matches exp5/exp8/exp11/exp_form4_signal
W6_START = "2022-04-01"
W6_END   = "2025-04-01"

# Default sleeve universe — same as exp_form4_signal.BT_UNIVERSE (mega-cap focus)
DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass
class SleeveConfig:
    start_date:        str       = W6_START
    end_date:          str       = W6_END
    universe:          list[str] = field(default_factory=lambda: list(DEFAULT_UNIVERSE))
    hold_days:         int       = 90
    top_n:             int       = 8
    sleeve_pct:        float     = 0.05    # per-ticker weight at entry
    initial_capital:   float     = 100_000.0
    transaction_bps:   float     = 5.0     # round-trip
    lookback_days:     int       = 90      # form4 score lookback window
    entry_frequency:   str       = "MS"    # monthly start (pandas freq)
    min_score:         float     = 0.0     # exclude zero-score tickers
    enable_form4_sleeve: bool    = False   # production knob; default OFF


# ── Form 4 score panel ────────────────────────────────────────────────────────

def _load_legacy_transactions() -> list[dict]:
    """Load cached Form 4 P-code purchases from exp10/exp16 legacy caches."""
    legacy = [
        OUTPUT / "insider_form4_cache.json",
        OUTPUT / "insider_form4_midcap_cache.json",
    ]
    all_txns: list[dict] = []
    for p in legacy:
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            all_txns.extend(d.get("transactions", []))
        except Exception as e:
            print(f"  [WARN] {p.name} unreadable: {e}")
    return all_txns


def build_form4_score_panel(
    transactions: list[dict],
    universe:     list[str],
    entry_dates:  pd.DatetimeIndex,
    lookback_days: int = 90,
) -> pd.DataFrame:
    """
    Build a (entry_date x ticker) form4_score panel.

    score = sum(role_weight * dollar_value) over P-code transactions
            with filing_date in (asof - lookback_days, asof].

    PIT-safe. Returns DataFrame indexed by entry_dates, columns universe.
    Tickers/months without signal are 0.0.
    """
    panel = pd.DataFrame(0.0, index=entry_dates, columns=universe)
    if not transactions:
        return panel

    df = pd.DataFrame(transactions)
    if df.empty:
        return panel

    df["filing_date"] = pd.to_datetime(df["filing_date"].astype(str).str[:10], errors="coerce")
    df = df.dropna(subset=["filing_date"])
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df = df[df["ticker"].isin(set(universe))]
    if df.empty:
        return panel

    df["weighted_value"] = df["role_weight"].astype(float) * df["dollar_value"].astype(float)

    for asof in entry_dates:
        lo = asof - pd.Timedelta(days=lookback_days)
        win = df[(df["filing_date"] > lo) & (df["filing_date"] <= asof)]
        if win.empty:
            continue
        agg = win.groupby("ticker")["weighted_value"].sum()
        for tk, v in agg.items():
            if tk in panel.columns:
                panel.at[asof, tk] = float(v)
    return panel


# ── Price loader ──────────────────────────────────────────────────────────────

def load_prices(tickers: list[str]) -> pd.DataFrame:
    """Load cached daily closes; download missing tickers if needed."""
    if not PRICE_CACHE.exists():
        return _download_prices(tickers, PRICE_CACHE, start="2016-01-01", end="2025-06-01")
    df = pd.read_parquet(PRICE_CACHE)
    missing = [t for t in tickers if t not in df.columns]
    if missing:
        try:
            import yfinance as yf
            extra = yf.download(missing, start="2016-01-01", end="2025-06-01",
                                auto_adjust=True, progress=False)
            if isinstance(extra.columns, pd.MultiIndex):
                extra = extra["Close"]
            df = pd.concat([df, extra], axis=1)
            df = df.loc[:, ~df.columns.duplicated()]
            df.to_parquet(PRICE_CACHE)
        except Exception as e:
            print(f"  [WARN] yfinance fetch failed: {e}")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


def _download_prices(tickers, path, start, end):
    import yfinance as yf
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw
    prices.to_parquet(path)
    return prices


def load_spy(start_date: str, end_date: str) -> pd.Series:
    """Daily SPY close for benchmark."""
    if SPY_CACHE.exists():
        s = pd.read_parquet(SPY_CACHE)
        s.index = pd.to_datetime(s.index)
        if s.index.tz is not None:
            s.index = s.index.tz_localize(None)
        col = s.columns[0]
        return s[col]
    try:
        import yfinance as yf
        raw = yf.download("SPY", start=start_date, end=end_date,
                          auto_adjust=True, progress=False)
        s = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        if isinstance(s, pd.Series):
            s = s.to_frame("SPY")
        s.to_parquet(SPY_CACHE)
        return s.iloc[:, 0]
    except Exception as e:
        print(f"  [WARN] SPY fetch failed: {e}")
        return pd.Series(dtype=float)


# ── Core backtest ─────────────────────────────────────────────────────────────

def run_form4_sleeve_backtest(
    cfg: SleeveConfig,
    prices: Optional[pd.DataFrame] = None,
    score_panel: Optional[pd.DataFrame] = None,
    transactions: Optional[list[dict]] = None,
) -> dict:
    """
    Replay the sleeve over [cfg.start_date, cfg.end_date].

    Returns dict with metrics + equity curve + trade log.
    """
    if not (0 < cfg.sleeve_pct <= 1.0):
        raise ValueError(f"sleeve_pct must be in (0, 1], got {cfg.sleeve_pct}")
    if cfg.top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {cfg.top_n}")
    if cfg.hold_days < 1:
        raise ValueError(f"hold_days must be >= 1, got {cfg.hold_days}")

    if prices is None:
        prices = load_prices(cfg.universe)

    # Restrict to window
    start_dt = pd.Timestamp(cfg.start_date)
    end_dt   = pd.Timestamp(cfg.end_date)
    p = prices.copy()
    p.index = pd.to_datetime(p.index)
    if p.index.tz is not None:
        p.index = p.index.tz_localize(None)
    p = p[(p.index >= start_dt) & (p.index <= end_dt)]
    universe = [t for t in cfg.universe if t in p.columns]
    p = p[universe]

    # Monthly entry dates within window
    entry_grid = pd.date_range(start_dt, end_dt, freq=cfg.entry_frequency)
    # snap each entry-date to next available trading day
    snap_entries = []
    for d in entry_grid:
        idx = p.index.searchsorted(d)
        if idx < len(p.index):
            snap_entries.append(p.index[idx])
    snap_entries = pd.DatetimeIndex(sorted(set(snap_entries)))

    if score_panel is None:
        if transactions is None:
            transactions = _load_legacy_transactions()
        score_panel = build_form4_score_panel(
            transactions, universe, snap_entries, lookback_days=cfg.lookback_days,
        )

    cash       = cfg.initial_capital
    open_pos:  list[dict] = []
    closed:    list[dict] = []
    equity     = pd.Series(index=p.index, dtype=float)
    fee_rate   = cfg.transaction_bps / 10000.0
    max_open   = 0

    entry_set = set(snap_entries)

    for ts in p.index:
        # 1. Exits whose hold expired (on/before today)
        still_open = []
        for pos in open_pos:
            if ts >= pos["exit_date"]:
                px = float(p[pos["ticker"]].loc[ts]) if pos["ticker"] in p.columns else float("nan")
                if not np.isfinite(px) or px <= 0:
                    # carry forward — try next day
                    still_open.append(pos)
                    continue
                proceeds = pos["shares"] * px * (1 - fee_rate)
                cash += proceeds
                pos["actual_exit_date"]  = ts
                pos["exit_price"]        = px
                pos["pnl"]               = proceeds - pos["cost"]
                pos["return_pct"]        = (px / pos["entry_price"]) - 1.0
                closed.append(pos)
            else:
                still_open.append(pos)
        open_pos = still_open

        # 2. Entries — only on monthly entry dates
        if ts in entry_set and ts in score_panel.index:
            scores = score_panel.loc[ts]
            scores = scores[scores > cfg.min_score].sort_values(ascending=False)
            picks  = scores.head(cfg.top_n).index.tolist()

            for tk in picks:
                if tk not in p.columns:
                    continue
                px = float(p[tk].loc[ts])
                if not np.isfinite(px) or px <= 0:
                    continue
                # Snapshot portfolio value at entry
                pv = _portfolio_value(cash, open_pos, p, ts)
                budget = pv * cfg.sleeve_pct
                gross_shares = budget / (px * (1 + fee_rate))
                if gross_shares <= 0:
                    continue
                cost = gross_shares * px * (1 + fee_rate)
                if cost > cash:
                    # not enough free cash; skip rather than borrow
                    continue
                exit_date = ts + pd.Timedelta(days=cfg.hold_days)
                cash -= cost
                open_pos.append({
                    "ticker":      tk,
                    "entry_date":  ts,
                    "exit_date":   exit_date,
                    "shares":      gross_shares,
                    "entry_price": px,
                    "cost":        cost,
                    "score":       float(scores[tk]),
                })

        max_open = max(max_open, len(open_pos))
        equity.loc[ts] = _portfolio_value(cash, open_pos, p, ts)

    # Force-close any still-open positions at last bar to free cash for metrics
    if not p.empty:
        last_ts = p.index[-1]
        for pos in open_pos:
            tk = pos["ticker"]
            if tk not in p.columns:
                continue
            px = float(p[tk].loc[last_ts])
            if not np.isfinite(px) or px <= 0:
                continue
            proceeds = pos["shares"] * px * (1 - fee_rate)
            cash += proceeds
            pos["actual_exit_date"] = last_ts
            pos["exit_price"]       = px
            pos["pnl"]              = proceeds - pos["cost"]
            pos["return_pct"]       = (px / pos["entry_price"]) - 1.0
            pos["forced_close"]     = True
            closed.append(pos)
        open_pos = []
        equity.iloc[-1] = cash

    equity = equity.ffill().dropna()
    metrics = _compute_metrics(equity, closed, cfg)
    metrics["max_position_count"] = int(max_open)
    metrics["n_trades"]           = len(closed)

    return {
        "config":  {
            "hold_days":  cfg.hold_days,
            "top_n":      cfg.top_n,
            "sleeve_pct": cfg.sleeve_pct,
            "start_date": cfg.start_date,
            "end_date":   cfg.end_date,
        },
        "metrics": metrics,
        "equity":  equity,
        "trades":  closed,
    }


def _portfolio_value(cash, positions, prices, ts) -> float:
    pv = cash
    for pos in positions:
        tk = pos["ticker"]
        if tk in prices.columns:
            try:
                px = float(prices[tk].loc[ts])
            except KeyError:
                px = pos["entry_price"]
            if not np.isfinite(px) or px <= 0:
                px = pos["entry_price"]
            pv += pos["shares"] * px
        else:
            pv += pos["shares"] * pos["entry_price"]
    return pv


def _compute_metrics(equity: pd.Series, trades: list[dict], cfg: SleeveConfig) -> dict:
    if equity.empty or equity.iloc[0] <= 0:
        return {"sharpe": 0.0, "cagr": 0.0, "max_drawdown": 0.0,
                "win_rate": 0.0, "total_return": 0.0, "n_days": 0}

    rets = equity.pct_change().fillna(0.0)
    n_days = max(len(equity), 1)
    years  = n_days / TRADING_DAYS

    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / max(years, 1e-9)) - 1.0 if years > 0 else 0.0

    mu     = rets.mean()
    sigma  = rets.std(ddof=1)
    sharpe = float(mu / sigma * np.sqrt(TRADING_DAYS)) if sigma > 0 else 0.0

    running_max = equity.cummax()
    dd          = (equity / running_max - 1.0)
    max_dd      = float(dd.min()) if len(dd) else 0.0

    win_rate = 0.0
    if trades:
        wins = sum(1 for t in trades if t.get("return_pct", 0.0) > 0)
        win_rate = wins / len(trades)

    return {
        "sharpe":        round(sharpe, 4),
        "cagr":          round(float(cagr), 4),
        "max_drawdown":  round(float(max_dd), 4),
        "win_rate":      round(float(win_rate), 4),
        "total_return":  round(float(total_return), 4),
        "n_days":        int(n_days),
    }


# ── Benchmark + bootstrap ─────────────────────────────────────────────────────

def spy_metrics(spy: pd.Series, start_date: str, end_date: str) -> dict:
    if spy.empty:
        return {"sharpe": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "total_return": 0.0}
    s = spy.copy()
    s = s[(s.index >= pd.Timestamp(start_date)) & (s.index <= pd.Timestamp(end_date))]
    if s.empty:
        return {"sharpe": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "total_return": 0.0}
    rets   = s.pct_change().fillna(0.0)
    years  = len(s) / TRADING_DAYS
    cagr   = (s.iloc[-1] / s.iloc[0]) ** (1 / max(years, 1e-9)) - 1.0
    mu, sd = rets.mean(), rets.std(ddof=1)
    sharpe = float(mu / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    running_max = s.cummax()
    dd          = (s / running_max - 1.0)
    return {
        "sharpe":       round(sharpe, 4),
        "cagr":         round(float(cagr), 4),
        "max_drawdown": round(float(dd.min()), 4),
        "total_return": round(float(s.iloc[-1] / s.iloc[0] - 1.0), 4),
    }


def bootstrap_sharpe_diff(
    sleeve_rets: pd.Series,
    spy_rets:    pd.Series,
    n_boot:      int = 1000,
    seed:        int = 42,
) -> dict:
    """Bootstrap 95% CI on (Sharpe_sleeve - Sharpe_spy) via paired-day resample."""
    df = pd.concat([sleeve_rets, spy_rets], axis=1, keys=["sleeve", "spy"]).dropna()
    if df.empty:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "excludes_zero": False}

    rng = np.random.default_rng(seed)
    n   = len(df)
    if n < 30:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "excludes_zero": False}

    def _sharpe(r):
        sd = r.std(ddof=1)
        return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0

    point = _sharpe(df["sleeve"]) - _sharpe(df["spy"])

    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub = df.iloc[idx]
        diffs.append(_sharpe(sub["sleeve"]) - _sharpe(sub["spy"]))
    arr = np.array(diffs)
    lo  = float(np.percentile(arr, 2.5))
    hi  = float(np.percentile(arr, 97.5))
    return {
        "point":         round(point, 4),
        "ci_low":        round(lo, 4),
        "ci_high":       round(hi, 4),
        "excludes_zero": (lo > 0) or (hi < 0),
    }


# ── Sweep + decision ──────────────────────────────────────────────────────────

def verdict_for(sleeve: dict, spy: dict, ci: dict) -> str:
    sleeve_m = sleeve["metrics"]
    if sleeve_m["sharpe"] < 0.5:
        return "NO-SHIP"
    if sleeve_m["max_drawdown"] < (spy["max_drawdown"] - 0.20):
        return "NO-SHIP"
    sharpe_ok = sleeve_m["sharpe"] >= (spy["sharpe"] - 0.1)
    cagr_ok   = sleeve_m["cagr"]   >= (spy["cagr"]   - 0.02)
    mdd_ok    = sleeve_m["max_drawdown"] >= spy["max_drawdown"]   # less negative
    ci_ok     = ci.get("excludes_zero", False) and (ci.get("point", 0.0) > 0)
    if sharpe_ok and cagr_ok and mdd_ok and ci_ok:
        return "SHIP"
    return "PARK"


def run_sweep(
    holds:        list[int],
    top_ns:       list[int],
    sleeve_pct:   float = 0.05,
    start_date:   str = W6_START,
    end_date:     str = W6_END,
    universe:     Optional[list[str]] = None,
    transactions: Optional[list[dict]] = None,
    prices:       Optional[pd.DataFrame] = None,
    spy:          Optional[pd.Series] = None,
    n_boot:       int = 1000,
) -> list[dict]:
    if universe is None:
        universe = DEFAULT_UNIVERSE
    if transactions is None:
        transactions = _load_legacy_transactions()
    if prices is None:
        prices = load_prices(universe)
    if spy is None:
        spy = load_spy(start_date, end_date)
    spy_m = spy_metrics(spy, start_date, end_date)
    spy_rets = spy.pct_change().fillna(0.0)

    results: list[dict] = []
    for hold in holds:
        for n in top_ns:
            cfg = SleeveConfig(
                start_date=start_date, end_date=end_date,
                universe=universe, hold_days=hold, top_n=n,
                sleeve_pct=sleeve_pct,
            )
            res = run_form4_sleeve_backtest(cfg, prices=prices, transactions=transactions)
            sleeve_rets = res["equity"].pct_change().fillna(0.0)
            ci = bootstrap_sharpe_diff(sleeve_rets, spy_rets, n_boot=n_boot)
            verdict = verdict_for(res, spy_m, ci)
            entry = {
                "hold_days":          hold,
                "top_n":              n,
                "sleeve_pct":         sleeve_pct,
                "sleeve_metrics":     res["metrics"],
                "spy_metrics":        spy_m,
                "bootstrap_ci":       ci,
                "verdict":            verdict,
            }
            # Persist per-combo
            out_path = OUTPUT / f"exp_form4_sleeve_{hold}_{n}.json"
            out_path.write_text(json.dumps(entry, indent=2, default=str), encoding="utf-8")
            results.append(entry)
            print(f"  hold={hold:3d}d top_n={n:2d} sharpe={res['metrics']['sharpe']:+.3f} "
                  f"cagr={res['metrics']['cagr']:+.3f} mdd={res['metrics']['max_drawdown']:+.3f} "
                  f"win={res['metrics']['win_rate']:.2f} trades={res['metrics']['n_trades']:3d} "
                  f"ci=[{ci['ci_low']:+.3f},{ci['ci_high']:+.3f}] {verdict}")
    return results


def write_findings(results: list[dict], spy_m: dict, out_path: Path) -> str:
    """Write findings markdown. Returns overall verdict."""
    # Pick best combo by Sharpe
    best = max(results, key=lambda r: r["sleeve_metrics"]["sharpe"])
    overall_verdict = best["verdict"]

    rows = ""
    for r in results:
        m  = r["sleeve_metrics"]
        ci = r["bootstrap_ci"]
        rows += (
            f"| {r['hold_days']:3d} | {r['top_n']:2d} | "
            f"{m['sharpe']:+.3f} | {m['cagr']:+.3f} | {m['max_drawdown']:+.3f} | "
            f"{m['win_rate']:.2f} | {m['n_trades']:3d} | "
            f"[{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}] | "
            f"{r['verdict']} |\n"
        )

    if overall_verdict == "SHIP":
        recommend = "Live paper-trade for 60d before sizing further; keep `enable_form4_sleeve=False` until paper confirms."
    elif overall_verdict == "PARK":
        recommend = "Signal exists but does not beat SPY on this universe. Re-test with broader universe (200+ tickers) where Form 4 cluster effects have more statistical power."
    else:
        recommend = "Abandon. Form 4 sleeve does not produce sufficient Sharpe to warrant further development at this universe size."

    md = f"""# Form 4 Sleeve Experiment — Findings
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*

## Goal

Test whether a separate sleeve with a fixed N-day hold horizon captures the
Form 4 insider-buy alpha (30d IC=0.0816, t=6.25, top-quintile 90d return 7.2%
per form4_findings.md). Production strategy_backtest holds tend to be shorter
than the 12wk+ insider-alpha cycle, so the prior ranking-helper integration
was zero-delta.

## Setup

- **Window:** {best['sleeve_metrics']['n_days']} trading days ({W6_START} -> {W6_END}, W6)
- **Universe:** {len(DEFAULT_UNIVERSE)} mega-cap + speculative names (matches exp_form4_signal.BT_UNIVERSE)
- **Entry cadence:** Monthly (first trading day of each month)
- **Score:** PIT-safe sum(role_weight * dollar_value) over rolling lookback
- **Per-position size:** sleeve_pct of current portfolio value at entry
- **Sweep:** hold_days x top_n = {len(set(r['hold_days'] for r in results))} x {len(set(r['top_n'] for r in results))} = {len(results)} combos
- **Bootstrap:** 1000 paired-day resamples for Sharpe_sleeve - Sharpe_SPY 95% CI

## SPY Benchmark (same window)

- Sharpe: {spy_m['sharpe']:+.3f}
- CAGR:   {spy_m['cagr']:+.3f}
- MDD:    {spy_m['max_drawdown']:+.3f}
- TotRet: {spy_m['total_return']:+.3f}

## Full Grid

| hold | N  | Sharpe | CAGR   | MDD    | win  | trades | Bootstrap CI (vs SPY) | Verdict   |
|------|----|--------|--------|--------|------|--------|------------------------|-----------|
{rows}

## Best Combo

- hold_days = {best['hold_days']}
- top_n     = {best['top_n']}
- Sharpe    = {best['sleeve_metrics']['sharpe']:+.3f} (SPY {spy_m['sharpe']:+.3f})
- CAGR      = {best['sleeve_metrics']['cagr']:+.3f} (SPY {spy_m['cagr']:+.3f})
- MDD       = {best['sleeve_metrics']['max_drawdown']:+.3f} (SPY {spy_m['max_drawdown']:+.3f})
- Win rate  = {best['sleeve_metrics']['win_rate']:.2f}
- Trades    = {best['sleeve_metrics']['n_trades']}
- Bootstrap CI on Sharpe lift: [{best['bootstrap_ci']['ci_low']:+.3f}, {best['bootstrap_ci']['ci_high']:+.3f}] (excludes 0: {best['bootstrap_ci']['excludes_zero']})

## Verdict

**{overall_verdict}**

{recommend}

## Caveats

- Universe limited to ~40 tickers; legacy Form 4 cache covers 2018-2025 for
  mega-caps and 2021-2025 for mid-caps. Signal-bearing months are sparse.
- Sleeve cannibalizes cash without a deposit model — long holds with overlap
  mean realized exposure can exceed nominal sleeve_pct x top_n.
- No PIT correction for survivorship: universe uses today's tickers.
- Transaction cost flat at 5 bps; insider names are often less liquid than this implies.
- Form 4 cache freshness: legacy file mtimes >90d, so signal at recent entry dates may decay.
"""
    out_path.write_text(md, encoding="utf-8")
    return overall_verdict


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Form 4 Sleeve Experiment — 12-combo sweep")
    print("=" * 70)
    holds  = [30, 60, 90, 120]
    top_ns = [5, 8, 12]
    results = run_sweep(
        holds=holds, top_ns=top_ns, sleeve_pct=0.05,
        start_date=W6_START, end_date=W6_END,
        universe=DEFAULT_UNIVERSE,
        n_boot=1000,
    )
    spy = load_spy(W6_START, W6_END)
    spy_m = spy_metrics(spy, W6_START, W6_END)

    overall = write_findings(results, spy_m, OUTPUT / "form4_sleeve_findings.md")
    print(f"\nOverall verdict: {overall}")
    print(f"Findings: {OUTPUT / 'form4_sleeve_findings.md'}")
    return overall


if __name__ == "__main__":
    main()
