"""
exp110: Equity (inst_score gate picks) + Bond (TLT/BND) hybrid blend.

Classic 60/40 redone with active equity. Compares static and dynamic
allocation rules to see whether long-only bond diversification can
approach exp96 V4 (short-SPY hedge, Sharpe 3.07) for retail accounts
that won't short.

Variants
--------
V1  Static 60/40         (60% inst_score equity, 40% BND)
V2  Static 70/30         (70% / 30%)
V3  Dynamic crash_proxy  equity = 100% * (1 - crash_proxy/100), bonds = remainder
V4  VIX-conditional      VIX<18 -> 80/20; 18-25 -> 60/40; >25 -> 40/60
V5  Yield-curve cond.    T10Y3M > +1pp -> 70/30; inverted -> 30/70; mid -> 50/50

Bond sleeve: BND (total bond) primary; TLT comparison reported separately.
Rebalance: monthly. Window: W6 holdout 2022-04-01 -> 2025-04-01.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp110")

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
POS_SIZE_PCT = 0.08

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]


# ── Data loading ───────────────────────────────────────────────────────────

def load_prices(tickers: list[str]) -> pd.DataFrame:
    log.info("Loading prices for %d tickers", len(tickers))
    panel = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=DATA_START, end="2025-04-30",
                                      auto_adjust=True)
            if df is not None and not df.empty:
                panel[t] = df["Close"]
        except Exception as e:
            log.debug("price load failed %s: %s", t, e)
    df = pd.DataFrame(panel)
    df.index = df.index.tz_localize(None)
    return df.ffill()


def load_vix() -> pd.Series:
    df = yf.Ticker("^VIX").history(start=DATA_START, end="2025-04-30",
                                   auto_adjust=True)
    s = df["Close"].copy()
    s.index = s.index.tz_localize(None).normalize()
    return s


def _fetch_fred(series_id: str) -> pd.Series:
    cache = OUT / f"exp110_fred_{series_id}.parquet"
    if cache.exists() and (time.time() - cache.stat().st_mtime) / 3600 < 24:
        try:
            df = pd.read_parquet(cache)
            s = df.iloc[:, 0]
            s.index = pd.to_datetime(s.index).normalize()
            return s
        except Exception:
            pass
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
        date_col = next(c for c in raw.columns if "date" in c.lower())
        raw[date_col] = pd.to_datetime(raw[date_col])
        df = raw.set_index(date_col)
        df = df.replace(".", np.nan).apply(pd.to_numeric, errors="coerce").dropna()
        s = df.iloc[:, 0].sort_index()
        s.index = pd.to_datetime(s.index).normalize()
        s.to_frame().to_parquet(cache)
        return s
    except Exception as e:
        log.warning("FRED %s fetch failed: %s", series_id, e)
        return pd.Series(dtype=float)


def load_inst_lookup(tickers: list[str]) -> dict:
    from inst_score_lookup import compute_inst_score_history
    return compute_inst_score_history(
        tickers=tickers,
        start_date=DATA_START,
        end_date="2025-04-30",
    )


# ── Allocation rules ───────────────────────────────────────────────────────

@dataclass
class AllocRule:
    name: str
    kind: str        # "static" | "crash" | "vix" | "yc"
    eq_static: float = 0.6     # used for "static"


VARIANTS = [
    AllocRule("V1_static_60_40", kind="static", eq_static=0.60),
    AllocRule("V2_static_70_30", kind="static", eq_static=0.70),
    AllocRule("V3_crash_proxy",  kind="crash"),
    AllocRule("V4_vix_cond",     kind="vix"),
    AllocRule("V5_yc_cond",      kind="yc"),
]


def crash_proxy(vix: float, t10y3m: float) -> float:
    """Simple proxy for the production crash_score (0-100).

    Captures VIX stress and yield-curve inversion — the two macro
    signals carrying most of the weight in market_health.py.
    """
    v = max(0.0, vix - 15.0) * 2.5      # VIX 15->0; 25->25; 35->50
    y = max(0.0, -t10y3m) * 30.0        # 0 normal; -1pp -> 30
    return float(np.clip(v + y, 0.0, 100.0))


def equity_weight(rule: AllocRule, *, vix: float, t10y3m: float) -> float:
    if rule.kind == "static":
        return rule.eq_static
    if rule.kind == "crash":
        cs = crash_proxy(vix, t10y3m)
        return float(np.clip(1.0 - cs / 100.0, 0.20, 0.95))
    if rule.kind == "vix":
        if vix < 18:
            return 0.80
        if vix <= 25:
            return 0.60
        return 0.40
    if rule.kind == "yc":
        if t10y3m > 1.0:
            return 0.70
        if t10y3m < 0.0:
            return 0.30
        return 0.50
    return 0.60


# ── Backtest engine ────────────────────────────────────────────────────────

@dataclass
class BTResult:
    name: str
    equity: pd.Series
    metrics: dict
    n_trades: int
    eq_weight_path: pd.Series
    equity_sleeve: pd.Series
    bond_sleeve: pd.Series


def _safe_px(prices: pd.DataFrame, tk: str, d) -> float:
    try:
        return float(prices[tk].iloc[prices.index.get_loc(d)])
    except (KeyError, IndexError):
        return float("nan")


def run_backtest(prices: pd.DataFrame, vix_s: pd.Series, t10y3m_s: pd.Series,
                 inst_lookup: dict, rule: AllocRule, bond_ticker: str) -> BTResult:
    universe = [t for t in UNIVERSE if t in prices.columns]
    dates = prices.loc[TEST_START:TEST_END].index
    if len(dates) < 50:
        raise RuntimeError("Insufficient dates")

    cash_eq = INITIAL_CAPITAL * 0.6   # placeholder; rebalanced first day
    cash_bd = INITIAL_CAPITAL * 0.4
    cash_eq = INITIAL_CAPITAL
    cash_bd = 0.0
    positions: dict[str, float] = {}
    bond_shares = 0.0
    entry_dates: dict[str, str] = {}
    eq_curve: list[tuple[pd.Timestamp, float]] = []
    eq_path: list[tuple[pd.Timestamp, float]] = []
    eq_sleeve_path: list[tuple[pd.Timestamp, float]] = []
    bd_sleeve_path: list[tuple[pd.Timestamp, float]] = []
    n_trades = 0

    # monthly rebalance: first trading day of each (year, month)
    rebal_idx: set[int] = set()
    last_key = None
    for i, d in enumerate(dates):
        key = (d.year, d.month)
        if key != last_key:
            rebal_idx.add(i)
            last_key = key

    vix_aligned = vix_s.reindex(dates).ffill()
    yc_aligned = t10y3m_s.reindex(dates).ffill()

    slip = SLIP_BPS / 10_000
    spread = SPREAD_BPS / 10_000

    for i, d in enumerate(dates):
        # mark-to-market sleeves
        eq_sleeve_val = cash_eq
        for tk, sh in positions.items():
            px = _safe_px(prices, tk, d)
            if not np.isnan(px):
                eq_sleeve_val += sh * px
        bd_px = _safe_px(prices, bond_ticker, d)
        bd_sleeve_val = cash_bd + bond_shares * (bd_px if not np.isnan(bd_px) else 0.0)
        nav = eq_sleeve_val + bd_sleeve_val
        eq_curve.append((d, nav))
        eq_sleeve_path.append((d, eq_sleeve_val))
        bd_sleeve_path.append((d, bd_sleeve_val))

        if i not in rebal_idx:
            continue

        # 1) Compute target sleeve weights
        vix_t = float(vix_aligned.iloc[i]) if not np.isnan(vix_aligned.iloc[i]) else 18.0
        yc_t = float(yc_aligned.iloc[i]) if not np.isnan(yc_aligned.iloc[i]) else 1.0
        w_eq = equity_weight(rule, vix=vix_t, t10y3m=yc_t)
        eq_path.append((d, w_eq))

        target_eq = nav * w_eq
        target_bd = nav * (1.0 - w_eq)

        # 2) Rebalance BOND sleeve to target_bd
        if not np.isnan(bd_px) and bd_px > 0:
            current_bd_val = cash_bd + bond_shares * bd_px
            delta = target_bd - current_bd_val
            if abs(delta) > 50:
                if delta > 0:
                    # BUY bonds — funded by moving cash from eq sleeve
                    fill = bd_px * (1 + slip)
                    sh_buy = (delta) / (fill * (1 + spread))
                    cost = sh_buy * fill * (1 + spread)
                    if cost > cash_eq + cash_bd:  # rebalance internal
                        cost = min(cost, cash_eq + cash_bd)
                        sh_buy = cost / (fill * (1 + spread))
                    # Move cash from eq->bd first if needed
                    if cost > cash_bd:
                        need = cost - cash_bd
                        # if cash_eq insufficient, sell equity proportionally
                        if need > cash_eq:
                            sell_need = need - cash_eq
                            _sell_eq_to_raise(positions, prices, d, slip, spread,
                                              sell_need, state := {"cash": 0.0})
                            cash_eq += state["cash"]
                        cash_eq -= need
                        cash_bd += need
                    cash_bd -= cost
                    bond_shares += sh_buy
                    n_trades += 1
                else:
                    # SELL bonds — proceeds to eq sleeve cash
                    fill = bd_px * (1 - slip)
                    sh_sell = min(bond_shares, (-delta) / (fill * (1 - spread)))
                    proceeds = sh_sell * fill * (1 - spread)
                    bond_shares -= sh_sell
                    cash_bd += proceeds
                    # transfer excess bond-sleeve cash to eq sleeve
                    excess = max(0.0, (cash_bd + bond_shares * bd_px) - target_bd)
                    if excess > 0:
                        move = min(excess, cash_bd)
                        cash_bd -= move
                        cash_eq += move
                    n_trades += 1

        # 3) Equity sleeve: inst_score gate picks within target_eq budget
        date_iso = d.date().isoformat()
        candidates = []
        for tk in universe:
            if tk in positions:
                continue
            score = inst_lookup.get((tk, date_iso), 0.0)
            if score > INST_THRESHOLD:
                px = _safe_px(prices, tk, d)
                if not np.isnan(px) and px > 0:
                    candidates.append({"ticker": tk, "score": score, "price": px})
        candidates.sort(key=lambda c: -c["score"])

        # Exits: dropped below threshold or held > 90d
        for tk in list(positions.keys()):
            score = inst_lookup.get((tk, date_iso), 0.0)
            entry = entry_dates.get(tk)
            held = (d.date() - pd.Timestamp(entry).date()).days if entry else 0
            px = _safe_px(prices, tk, d)
            if np.isnan(px):
                continue
            if score <= INST_THRESHOLD or held > 90:
                sh = positions.pop(tk)
                fill = px * (1 - slip)
                proceeds = sh * fill * (1 - spread)
                cash_eq += proceeds
                entry_dates.pop(tk, None)
                n_trades += 1

        # Determine per-position dollar size constrained by target_eq
        # We size each at min(POS_SIZE_PCT*nav, target_eq/MAX_POS).
        per_pos = min(POS_SIZE_PCT * nav, target_eq / max(MAX_POS, 1))
        if per_pos < 100:
            per_pos = 0

        slots = MAX_POS - len(positions)
        # Ensure we don't over-allocate the equity sleeve
        current_eq_val = cash_eq + sum(positions[t] * _safe_px(prices, t, d)
                                       for t in positions
                                       if not np.isnan(_safe_px(prices, t, d)))
        room = max(0.0, target_eq - (current_eq_val - cash_eq))

        for c in candidates[:slots]:
            if per_pos <= 0:
                break
            target_alloc = min(per_pos, room)
            if target_alloc < 100 or target_alloc > cash_eq * 0.98:
                target_alloc = min(target_alloc, cash_eq * 0.98)
            if target_alloc < 100:
                continue
            fill = c["price"] * (1 + slip)
            shares = target_alloc / (fill * (1 + spread))
            cost = shares * fill * (1 + spread)
            if cost > cash_eq:
                continue
            cash_eq -= cost
            positions[c["ticker"]] = positions.get(c["ticker"], 0) + shares
            entry_dates[c["ticker"]] = date_iso
            room -= cost
            n_trades += 1

    eq = pd.Series({d: v for d, v in eq_curve}).sort_index()
    eq_path_s = pd.Series({d: v for d, v in eq_path}).sort_index()
    eq_sleeve_s = pd.Series({d: v for d, v in eq_sleeve_path}).sort_index()
    bd_sleeve_s = pd.Series({d: v for d, v in bd_sleeve_path}).sort_index()

    return BTResult(
        name=rule.name,
        equity=eq,
        metrics=compute_metrics(eq),
        n_trades=n_trades,
        eq_weight_path=eq_path_s,
        equity_sleeve=eq_sleeve_s,
        bond_sleeve=bd_sleeve_s,
    )


def _sell_eq_to_raise(positions, prices, d, slip, spread, amount, state):
    """Sell smallest-weight positions until `amount` cash raised. Updates state['cash']."""
    raised = 0.0
    items = []
    for tk, sh in list(positions.items()):
        px = _safe_px(prices, tk, d)
        if not np.isnan(px):
            items.append((tk, sh, px, sh * px))
    items.sort(key=lambda x: x[3])
    for tk, sh, px, val in items:
        if raised >= amount:
            break
        fill = px * (1 - slip)
        proceeds = sh * fill * (1 - spread)
        positions.pop(tk, None)
        raised += proceeds
    state["cash"] = raised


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


def yearly_returns(eq: pd.Series) -> dict:
    out = {}
    for year, grp in eq.groupby(eq.index.year):
        if len(grp) < 2:
            continue
        ret = float(grp.iloc[-1] / grp.iloc[0] - 1) * 100
        out[int(year)] = round(ret, 2)
    return out


def sleeve_corr(eq_sleeve: pd.Series, bd_sleeve: pd.Series) -> float:
    a = eq_sleeve.pct_change().dropna()
    b = bd_sleeve.pct_change().dropna()
    common = a.index.intersection(b.index)
    if len(common) < 30:
        return float("nan")
    return float(a.loc[common].corr(b.loc[common]))


# ── Benchmarks ─────────────────────────────────────────────────────────────

def benchmark_buyhold(prices: pd.DataFrame, ticker: str) -> dict:
    s = prices[ticker].loc[TEST_START:TEST_END].dropna()
    if s.empty:
        return {"metrics": {"error": "no_data"}}
    eq = (s / float(s.iloc[0])) * INITIAL_CAPITAL
    return {"metrics": compute_metrics(eq), "yearly": yearly_returns(eq)}


def benchmark_static_60_40(prices: pd.DataFrame, bond: str) -> dict:
    """Pure SPY/BND 60/40, monthly rebalance — passive baseline."""
    spy = prices["SPY"].loc[TEST_START:TEST_END].ffill()
    bnd = prices[bond].loc[TEST_START:TEST_END].ffill()
    common = spy.index.intersection(bnd.index)
    spy = spy.loc[common]
    bnd = bnd.loc[common]
    cash_e, cash_b = 0.0, 0.0
    sh_s, sh_b = 0.0, 0.0
    nav_path = []
    last_key = None
    slip = SLIP_BPS / 10_000
    spread = SPREAD_BPS / 10_000
    init = False
    for d in spy.index:
        ps = float(spy.loc[d]); pb = float(bnd.loc[d])
        nav = cash_e + cash_b + sh_s * ps + sh_b * pb
        if not init:
            nav = INITIAL_CAPITAL
            target_s = nav * 0.6
            target_b = nav * 0.4
            fs = ps * (1 + slip); fb = pb * (1 + slip)
            sh_s = target_s / (fs * (1 + spread))
            sh_b = target_b / (fb * (1 + spread))
            init = True
            nav_path.append((d, INITIAL_CAPITAL))
            last_key = (d.year, d.month)
            continue
        nav_path.append((d, nav))
        key = (d.year, d.month)
        if key != last_key:
            last_key = key
            tgt_s = nav * 0.6
            tgt_b = nav * 0.4
            cur_s = sh_s * ps
            cur_b = sh_b * pb
            ds = tgt_s - cur_s; db = tgt_b - cur_b
            # SPY adjust
            if abs(ds) > 50:
                if ds > 0:
                    fs = ps * (1 + slip)
                    add = ds / (fs * (1 + spread))
                    sh_s += add
                else:
                    fs = ps * (1 - slip)
                    rem = (-ds) / (fs * (1 - spread))
                    sh_s = max(0, sh_s - rem)
            if abs(db) > 50:
                if db > 0:
                    fb = pb * (1 + slip)
                    add = db / (fb * (1 + spread))
                    sh_b += add
                else:
                    fb = pb * (1 - slip)
                    rem = (-db) / (fb * (1 - spread))
                    sh_b = max(0, sh_b - rem)
    eq = pd.Series({d: v for d, v in nav_path}).sort_index()
    return {"metrics": compute_metrics(eq), "yearly": yearly_returns(eq)}


# ── Driver ─────────────────────────────────────────────────────────────────

def run_all(bond_ticker: str = "BND") -> dict:
    needed = UNIVERSE + ["SPY", "BND", "TLT"]
    prices = load_prices(needed)
    if "SPY" not in prices.columns or bond_ticker not in prices.columns:
        raise RuntimeError(f"Required ticker missing (SPY/{bond_ticker})")
    vix = load_vix()
    log.info("Loading FRED T10Y3M")
    yc = _fetch_fred("T10Y3M")
    log.info("Loading historical inst_score lookup")
    inst_lookup = load_inst_lookup(UNIVERSE)
    log.info("inst_lookup entries: %d", len(inst_lookup))

    results = {}
    for rule in VARIANTS:
        log.info("Running %s (bond=%s)", rule.name, bond_ticker)
        r = run_backtest(prices, vix, yc, inst_lookup, rule, bond_ticker)
        eq_w_mean = float(r.eq_weight_path.mean()) if not r.eq_weight_path.empty else float("nan")
        eq_w_std = float(r.eq_weight_path.std()) if len(r.eq_weight_path) > 1 else 0.0
        results[rule.name] = {
            "metrics": r.metrics,
            "n_trades": r.n_trades,
            "eq_weight_mean": round(eq_w_mean, 3),
            "eq_weight_std": round(eq_w_std, 3),
            "yearly": yearly_returns(r.equity),
            "sleeve_corr": round(sleeve_corr(r.equity_sleeve, r.bond_sleeve), 3),
        }

    # Benchmarks
    results["SPY_buyhold"] = benchmark_buyhold(prices, "SPY")
    results["BND_buyhold"] = benchmark_buyhold(prices, "BND")
    results["TLT_buyhold"] = benchmark_buyhold(prices, "TLT")
    results["passive_60_40_SPY_BND"] = benchmark_static_60_40(prices, "BND")
    return results


def verdict_for(results: dict) -> dict:
    """Verdict vs key references."""
    inst_alone_sharpe = 1.67   # production W6 baseline
    exp96_v4_sharpe = 3.07
    out = {}
    for name, r in results.items():
        if name not in (v.name for v in VARIANTS):
            continue
        m = r["metrics"]
        sh = m.get("sharpe", 0)
        if sh > exp96_v4_sharpe:
            v = f"SHIP (Sharpe {sh:.2f} > exp96 V4 {exp96_v4_sharpe})"
        elif sh > 2.0:
            v = f"SHIP-LONGONLY (Sharpe {sh:.2f} > 2.0; below exp96 V4)"
        elif sh > inst_alone_sharpe:
            v = f"MAYBE (Sharpe {sh:.2f} > inst-alone {inst_alone_sharpe}; close to exp96 V4 dominance)"
        else:
            v = f"NO-SHIP (Sharpe {sh:.2f} <= inst-alone {inst_alone_sharpe})"
        out[name] = v
    return out


def write_findings(results: dict, verdicts: dict, bond_ticker: str) -> Path:
    path = OUT / "exp110_findings.md"
    lines = [
        "# exp110: Equity (inst_score) + Bond hybrid blend",
        "",
        f"Window: {TEST_START.date()} -> {TEST_END.date()} (W6 holdout — includes 2022 bond crash).",
        f"Bond sleeve: {bond_ticker}. Rebalance: monthly. "
        f"Costs: {SLIP_BPS}bps/side slippage + {SPREAD_BPS}bps spread.",
        "",
        "## Reference benchmarks",
        "- inst_score gate alone (production W6): Sharpe **1.67** / CAGR 23.6% / MaxDD -13.7%",
        "- exp96 V4 SHORT-SPY hedge (production stack): Sharpe **3.07**",
        "",
        "## Variant results",
        "",
        "| Variant | CAGR% | Sharpe | MaxDD% | Calmar | Vol% | Trades | Eq w mean | Eq w std | Sleeve corr | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for v in VARIANTS:
        name = v.name
        r = results[name]
        m = r["metrics"]
        lines.append(
            f"| {name} | {m.get('cagr_pct',0):.2f} | {m.get('sharpe',0):.2f} | "
            f"{m.get('max_dd_pct',0):.2f} | {m.get('calmar',0):.2f} | "
            f"{m.get('vol_ann_pct',0):.2f} | {r.get('n_trades','-')} | "
            f"{r.get('eq_weight_mean','-')} | {r.get('eq_weight_std','-')} | "
            f"{r.get('sleeve_corr','-')} | {verdicts.get(name,'-')} |"
        )

    lines += ["", "## Passive benchmarks"]
    for k in ("SPY_buyhold", "BND_buyhold", "TLT_buyhold", "passive_60_40_SPY_BND"):
        m = results[k]["metrics"]
        lines.append(
            f"- **{k}**: CAGR {m.get('cagr_pct',0):.2f}% / Sharpe {m.get('sharpe',0):.2f} / "
            f"MaxDD {m.get('max_dd_pct',0):.2f}% / Calmar {m.get('calmar',0):.2f}"
        )

    lines += ["", "## Yearly returns (bond crash year 2022 highlighted)", ""]
    lines.append("| Strategy | 2022 | 2023 | 2024 | 2025 (YTD) |")
    lines.append("|---|---:|---:|---:|---:|")
    keys = [v.name for v in VARIANTS] + ["SPY_buyhold", "BND_buyhold", "TLT_buyhold", "passive_60_40_SPY_BND"]
    for k in keys:
        y = results[k].get("yearly", {})
        row = f"| {k} | {y.get(2022,'-')} | {y.get(2023,'-')} | {y.get(2024,'-')} | {y.get(2025,'-')} |"
        lines.append(row)

    lines += [
        "",
        "## Decision rules",
        "- Sharpe > exp96 V4 (3.07) -> SHIP",
        "- Sharpe > 2.0 but below exp96 V4 -> SHIP-LONGONLY (retail accounts that won't short)",
        "- Sharpe > inst-alone (1.67) but <= 2.0 -> MAYBE",
        "- Else -> NO-SHIP",
        "",
        "## Notes on crash_proxy (V3)",
        "Production crash_score is expensive to backfill daily; V3 uses a proxy",
        "based on VIX + T10Y3M (the two highest-weighted live indicators). "
        "`crash_proxy = clip(2.5*max(0,VIX-15) + 30*max(0,-T10Y3M), 0, 100)`.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    bond = "BND"
    results = run_all(bond)
    verdicts = verdict_for(results)
    json_path = OUT / "exp110_results.json"
    payload = {
        "window": [str(TEST_START.date()), str(TEST_END.date())],
        "bond_ticker": bond,
        "references": {
            "inst_score_alone_sharpe": 1.67,
            "exp96_v4_short_spy_sharpe": 3.07,
        },
        "results": results,
        "verdicts": verdicts,
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_path = write_findings(results, verdicts, bond)
    log.info("Wrote %s + %s", json_path.name, md_path.name)
    print("\n=== exp110 summary (bond=%s) ===" % bond)
    for v in VARIANTS:
        name = v.name
        r = results[name]
        m = r["metrics"]
        print(f"{name:22s} CAGR {m.get('cagr_pct',0):>6.2f}%  "
              f"Sharpe {m.get('sharpe',0):>5.2f}  "
              f"MaxDD {m.get('max_dd_pct',0):>7.2f}%  "
              f"Calmar {m.get('calmar',0):>5.2f}  "
              f"=> {verdicts.get(name,'-')}")
    print("\nBenchmarks:")
    for k in ("SPY_buyhold", "BND_buyhold", "TLT_buyhold", "passive_60_40_SPY_BND"):
        m = results[k]["metrics"]
        print(f"  {k:24s} CAGR {m.get('cagr_pct',0):>6.2f}%  "
              f"Sharpe {m.get('sharpe',0):>5.2f}  "
              f"MaxDD {m.get('max_dd_pct',0):>7.2f}%")


if __name__ == "__main__":
    main()
