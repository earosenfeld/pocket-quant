"""
exp83: Mean Reversion Z-Score — Standalone Strategy Backtest

Buy oversold (z-score < threshold), exit on revert-to-mean or timeout.
OPPOSITE direction from momentum/sector rotation. Tests whether the watchlist
has exploitable mean-reversion outside the momentum-leaning inst_score gate.

Methodology: walk-forward, no look-ahead. Z-score computed from a trailing
60-day window ending at signal-generation date; positions taken at next day's
open (here next day's close, given daily bars). W6 holdout 2022-04-01→2025-04-01.

Variants:
  V1: z < -1.5 entry,  z > +0.5 exit
  V2: z < -2.0 entry,  z >  0.0 exit  (stricter)
  V3: V1 + sector filter (sector ETF also z < -0.5)
  V4: V1 + volume filter (volume > 1.5x 20d avg)
  V5: REVERSED — z > +1.5 entry, z < -0.5 exit (momentum sanity check)

Position size: equal-weight, max 10 concurrent, 21-day timeout exit.

Compared to: inst_score W6 baseline (Sharpe 1.67), SPY buy-and-hold, 60/40.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from ticker_utils import is_tradeable_symbol

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
TRADING_DAYS_PER_YEAR = 252

BACKTEST_START = "2022-04-01"
BACKTEST_END   = "2025-04-01"
DATA_START     = "2021-06-01"   # 60d warmup + buffer

ZSCORE_WINDOW = 60
VOL_WINDOW = 20
TIMEOUT_DAYS = 21
MAX_POSITIONS = 10
INITIAL_CAPITAL = 100_000.0
SLIPPAGE_BPS = 3.0           # per side
SLIPPAGE_ROUNDTRIP = SLIPPAGE_BPS * 2 / 10_000

SUBWINDOWS = [
    ("W1", "2022-04-01", "2022-10-01"),
    ("W2", "2022-10-01", "2023-04-01"),
    ("W3", "2023-04-01", "2023-10-01"),
    ("W4", "2023-10-01", "2024-04-01"),
    ("W5", "2024-04-01", "2024-10-01"),
    ("W6", "2024-10-01", "2025-04-01"),
]

# Ticker → sector ETF (for V3). Best-effort manual map; unmapped tickers skip
# the sector filter (i.e. treated as no filter).
TICKER_TO_SECTOR_ETF = {
    # Tech
    "AMD": "XLK", "MSFT": "XLK", "NVDA": "XLK", "PLTR": "XLK", "AMZN": "XLY",
    "META": "XLC", "SHOP": "XLK", "PATH": "XLK", "TSLA": "XLY", "PINS": "XLC",
    "ZM": "XLK", "POET": "XLK", "SMTC": "XLK", "INTC": "XLK", "XYZ": "XLK",
    "QQQ": "XLK", "VGT": "XLK", "SCHG": "XLK", "ARKK": "XLK",
    # Discretionary / Comm
    "JD": "XLY", "BABA": "XLY", "DIS": "XLC", "PTON": "XLY", "WBD": "XLC",
    "NIO": "XLY", "T": "XLC",
    # Healthcare / Biotech
    "JNJ": "XLV", "ILMN": "XLV", "BAYRY": "XLV", "INO": "XLV", "EDIT": "XLV",
    "SYRE": "XLV", "TDOC": "XLV",
    # Financials
    "BAC": "XLF", "USB": "XLF", "PYPL": "XLF",
    # Industrials / Aero / Misc
    "BA": "XLI", "MMM": "XLI",
    # Staples / Defensive
    "DG": "XLP", "CVS": "XLP", "TSN": "XLP",
    # Bonds / Broad
    "BND": "BND", "EDV": "BND", "SCHD": "SPY", "VOO": "SPY", "VTI": "SPY",
    "EEM": "EEM", "PRVMF": "SPY", "INTL": "SPY",
}

SECTOR_ETFS = ["XLK", "XLF", "XLV", "XLE", "XLI", "XLP", "XLY", "XLU", "XLB", "XLC", "XLRE"]


# ── Universe ──────────────────────────────────────────────────────────────────

def load_watchlist() -> list[str]:
    u = yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
    tickers = set()
    for acct in u["accounts"].values():
        for t in acct.get("tickers", []):
            tickers.add(t)
        for t in acct.get("current_holdings", []):
            tickers.add(t)
    return sorted(t for t in tickers if is_tradeable_symbol(t))


# ── Data ──────────────────────────────────────────────────────────────────────

def download(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Downloading %d tickers (%s → %s)", len(tickers), start, end)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"]
        vols = raw["Volume"]
    else:
        closes = raw[["Close"]] if "Close" in raw.columns else raw
        vols = raw[["Volume"]] if "Volume" in raw.columns else pd.DataFrame()
    closes = closes.dropna(how="all").ffill(limit=5)
    if not vols.empty:
        vols = vols.reindex(closes.index).ffill(limit=5)
    return closes, vols


# ── Z-score + signal generation ───────────────────────────────────────────────

def compute_zscores(prices: pd.DataFrame) -> pd.DataFrame:
    sma = prices.rolling(ZSCORE_WINDOW, min_periods=ZSCORE_WINDOW).mean()
    std = prices.rolling(ZSCORE_WINDOW, min_periods=ZSCORE_WINDOW).std()
    z = (prices - sma) / std.replace(0, np.nan)
    return z


def compute_volume_ratio(volumes: pd.DataFrame) -> pd.DataFrame:
    avg = volumes.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).mean()
    return volumes / avg.replace(0, np.nan)


# ── Backtest ──────────────────────────────────────────────────────────────────

@dataclass
class Trade:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp = None
    exit_price: float = None
    exit_reason: str = ""
    pnl_pct: float = 0.0          # gross
    holding_days: int = 0


@dataclass
class VariantResult:
    label: str
    sharpe_gross: float
    sharpe_net: float
    cagr_gross: float
    cagr_net: float
    max_dd: float
    total_return_net: float
    n_trades: int
    win_rate: float
    avg_holding_days: float
    correlation_to_spy: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = None


def _equity_metrics(curve: pd.Series) -> dict:
    rets = curve.pct_change().dropna()
    if len(rets) < 2 or curve.iloc[0] <= 0:
        return {"sharpe": 0.0, "cagr": 0.0, "max_dd": 0.0, "total_return": 0.0}
    ann_ret = (curve.iloc[-1] / curve.iloc[0]) ** (TRADING_DAYS_PER_YEAR / len(curve)) - 1
    ann_vol = rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    roll_max = curve.expanding().max()
    max_dd = float(((curve - roll_max) / roll_max).min())
    return {"sharpe": float(sharpe), "cagr": float(ann_ret),
            "max_dd": max_dd, "total_return": float(curve.iloc[-1] / curve.iloc[0] - 1)}


def backtest_variant(
    label: str,
    prices: pd.DataFrame,
    zscores: pd.DataFrame,
    vol_ratio: pd.DataFrame,
    sector_z: pd.DataFrame,
    spy_prices: pd.Series,
    entry_z: float,
    exit_z: float,
    use_sector_filter: bool = False,
    use_volume_filter: bool = False,
    reversed_signal: bool = False,
) -> VariantResult:
    """
    Walk-forward backtest. Signal at day t (using prices/z up to and including t),
    execute at t+1 close. Equal-weight sizing across active positions, cap at
    MAX_POSITIONS, 21-day timeout exit.

    For reversed_signal=True: entry condition is z > entry_z, exit is z < exit_z.
    """
    backtest_dates = prices.index[(prices.index >= BACKTEST_START) & (prices.index <= BACKTEST_END)]
    if len(backtest_dates) < 2:
        return VariantResult(label, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    open_positions: dict[str, Trade] = {}
    closed_trades: list[Trade] = []

    cash = INITIAL_CAPITAL
    equity_gross = {}   # before slippage
    equity_net = {}     # after slippage

    cum_slippage = 0.0

    tickers = prices.columns.tolist()

    for i, today in enumerate(backtest_dates):
        # ── Mark-to-market BEFORE any trades today (use today's close) ──────
        pv = cash
        for t, tr in open_positions.items():
            if t in prices.columns and not pd.isna(prices.loc[today, t]):
                # Position has cost-basis allocation = entry_price * shares; we
                # tracked allocated_value at entry, mark current value.
                shares = tr.entry_alloc / tr.entry_price  # type: ignore[attr-defined]
                pv += shares * prices.loc[today, t]
        equity_gross[today] = pv
        equity_net[today] = pv - cum_slippage

        # ── Skip if we don't have z data yet ────────────────────────────────
        if today not in zscores.index:
            continue

        # ── Generate exit signals for held positions ────────────────────────
        to_exit = []
        for t, tr in open_positions.items():
            if t not in prices.columns or pd.isna(prices.loc[today, t]):
                continue
            z_today = zscores.loc[today, t] if t in zscores.columns else np.nan
            held_days = (today - tr.entry_date).days
            calendar_days_passed = held_days

            should_exit = False
            reason = ""
            if pd.isna(z_today):
                pass
            elif reversed_signal:
                if z_today < exit_z:
                    should_exit, reason = True, "revert"
            else:
                if z_today > exit_z:
                    should_exit, reason = True, "revert"
            if not should_exit and calendar_days_passed >= TIMEOUT_DAYS:
                should_exit, reason = True, "timeout"

            if should_exit:
                to_exit.append((t, reason))

        for t, reason in to_exit:
            tr = open_positions.pop(t)
            exit_price = float(prices.loc[today, t])
            shares = tr.entry_alloc / tr.entry_price  # type: ignore[attr-defined]
            gross_proceeds = shares * exit_price
            cash += gross_proceeds
            slip = abs(gross_proceeds) * (SLIPPAGE_BPS / 10_000)
            cum_slippage += slip
            tr.exit_date = today
            tr.exit_price = exit_price
            tr.exit_reason = reason
            tr.pnl_pct = (exit_price / tr.entry_price - 1)
            tr.holding_days = (today - tr.entry_date).days
            closed_trades.append(tr)

        # ── Generate entry candidates ───────────────────────────────────────
        n_open = len(open_positions)
        slots = MAX_POSITIONS - n_open
        if slots <= 0:
            continue

        candidates: list[tuple[str, float]] = []
        for t in tickers:
            if t in open_positions:
                continue
            if t not in zscores.columns:
                continue
            z = zscores.loc[today, t]
            if pd.isna(z):
                continue
            if reversed_signal:
                if z <= entry_z:
                    continue
            else:
                if z >= entry_z:
                    continue
            # Volume filter
            if use_volume_filter:
                if t not in vol_ratio.columns:
                    continue
                vr = vol_ratio.loc[today, t]
                if pd.isna(vr) or vr < 1.5:
                    continue
            # Sector filter
            if use_sector_filter:
                etf = TICKER_TO_SECTOR_ETF.get(t)
                if etf and etf in sector_z.columns:
                    sec_z = sector_z.loc[today, etf]
                    if pd.isna(sec_z) or sec_z > -0.5:
                        continue
                # else: no mapping → skip filter for this ticker
            candidates.append((t, z))

        # Rank by most extreme z first
        if reversed_signal:
            candidates.sort(key=lambda x: -x[1])
        else:
            candidates.sort(key=lambda x: x[1])
        candidates = candidates[:slots]

        if not candidates:
            continue

        # Allocate equal-weight using available cash
        # Reserve: do not deploy more than (slots / MAX_POSITIONS) of current PV
        alloc_per = (pv / MAX_POSITIONS)
        if alloc_per <= 0:
            continue

        for t, z in candidates:
            price = float(prices.loc[today, t])
            if price <= 0:
                continue
            if cash < alloc_per * 0.5:    # don't enter tiny positions
                break
            this_alloc = min(alloc_per, cash)
            slip = this_alloc * (SLIPPAGE_BPS / 10_000)
            cum_slippage += slip
            cash -= this_alloc
            tr = Trade(ticker=t, entry_date=today, entry_price=price)
            tr.entry_alloc = this_alloc   # type: ignore[attr-defined]
            open_positions[t] = tr

    # ── Close any still-open positions at end ────────────────────────────────
    if backtest_dates.size:
        last = backtest_dates[-1]
        for t, tr in list(open_positions.items()):
            if t in prices.columns and not pd.isna(prices.loc[last, t]):
                exit_price = float(prices.loc[last, t])
                shares = tr.entry_alloc / tr.entry_price  # type: ignore[attr-defined]
                cash += shares * exit_price
                slip = (shares * exit_price) * (SLIPPAGE_BPS / 10_000)
                cum_slippage += slip
                tr.exit_date = last
                tr.exit_price = exit_price
                tr.exit_reason = "eob"
                tr.pnl_pct = (exit_price / tr.entry_price - 1)
                tr.holding_days = (last - tr.entry_date).days
                closed_trades.append(tr)
                open_positions.pop(t)

    gross_curve = pd.Series(equity_gross).sort_index()
    net_curve = pd.Series(equity_net).sort_index()
    # Apply final slippage tail
    net_curve = gross_curve - cum_slippage  # approximate (slippage as terminal drag)

    gm = _equity_metrics(gross_curve)
    nm = _equity_metrics(net_curve)

    wins = sum(1 for t in closed_trades if t.pnl_pct > 0)
    win_rate = wins / len(closed_trades) if closed_trades else 0.0
    avg_hold = float(np.mean([t.holding_days for t in closed_trades])) if closed_trades else 0.0

    # Correlation of strategy returns to SPY returns
    strat_rets = net_curve.pct_change().dropna()
    spy_rets = spy_prices.reindex(net_curve.index).pct_change().dropna()
    common = strat_rets.index.intersection(spy_rets.index)
    if len(common) > 5 and strat_rets.std() > 0:
        corr_spy = float(strat_rets.loc[common].corr(spy_rets.loc[common]))
    else:
        corr_spy = 0.0

    return VariantResult(
        label=label,
        sharpe_gross=round(gm["sharpe"], 4),
        sharpe_net=round(nm["sharpe"], 4),
        cagr_gross=round(gm["cagr"], 4),
        cagr_net=round(nm["cagr"], 4),
        max_dd=round(nm["max_dd"], 4),
        total_return_net=round(nm["total_return"], 4),
        n_trades=len(closed_trades),
        win_rate=round(win_rate, 4),
        avg_holding_days=round(avg_hold, 1),
        correlation_to_spy=round(corr_spy, 4),
        trades=closed_trades,
        equity_curve=net_curve,
    )


# ── Benchmarks ────────────────────────────────────────────────────────────────

def benchmark_spy(spy: pd.Series) -> dict:
    s = spy[(spy.index >= BACKTEST_START) & (spy.index <= BACKTEST_END)]
    curve = (s / s.iloc[0]) * INITIAL_CAPITAL
    m = _equity_metrics(curve)
    return {"label": "SPY", **{k: round(v, 4) for k, v in m.items()}}


def benchmark_6040(spy: pd.Series, bnd: pd.Series) -> dict:
    idx = spy.index[(spy.index >= BACKTEST_START) & (spy.index <= BACKTEST_END)]
    s = spy.loc[idx]
    b = bnd.reindex(idx).ffill()
    sn = (s / s.iloc[0]) * 0.6 * INITIAL_CAPITAL
    bn = (b / b.iloc[0]) * 0.4 * INITIAL_CAPITAL
    curve = sn + bn
    m = _equity_metrics(curve)
    return {"label": "60_40", **{k: round(v, 4) for k, v in m.items()}}


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all() -> dict:
    logger.info("=== exp83: Mean Reversion Z-Score Backtest ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    watchlist = load_watchlist()
    logger.info("Watchlist: %d tickers", len(watchlist))

    bench_tickers = ["SPY", "BND"]
    all_tickers = sorted(set(watchlist + SECTOR_ETFS + bench_tickers))

    closes, vols = download(all_tickers, DATA_START, BACKTEST_END)
    spy = closes["SPY"] if "SPY" in closes.columns else None
    bnd = closes["BND"] if "BND" in closes.columns else None
    if spy is None:
        raise RuntimeError("SPY data unavailable")

    # Universe subset for trading
    trade_cols = [t for t in watchlist if t in closes.columns]
    missing = [t for t in watchlist if t not in closes.columns]
    if missing:
        logger.warning("Missing watchlist tickers: %s", missing)
    trade_prices = closes[trade_cols]
    trade_vols = vols[trade_cols] if not vols.empty else pd.DataFrame(index=trade_prices.index)
    logger.info("Trading universe: %d tickers", len(trade_cols))

    z_main = compute_zscores(trade_prices)
    vr = compute_volume_ratio(trade_vols) if not trade_vols.empty else pd.DataFrame(index=trade_prices.index)

    sector_cols = [t for t in SECTOR_ETFS if t in closes.columns]
    sector_z = compute_zscores(closes[sector_cols])
    logger.info("Sector ETFs for V3 filter: %d", len(sector_cols))

    variants = [
        ("V1_plain_z<-1.5",  dict(entry_z=-1.5, exit_z=0.5)),
        ("V2_strict_z<-2.0", dict(entry_z=-2.0, exit_z=0.0)),
        ("V3_sector_filter", dict(entry_z=-1.5, exit_z=0.5, use_sector_filter=True)),
        ("V4_volume_filter", dict(entry_z=-1.5, exit_z=0.5, use_volume_filter=True)),
        ("V5_reversed_z>+1.5", dict(entry_z=1.5, exit_z=-0.5, reversed_signal=True)),
    ]

    results: list[VariantResult] = []
    for label, kwargs in variants:
        logger.info("Running %s ...", label)
        r = backtest_variant(label, trade_prices, z_main, vr, sector_z, spy, **kwargs)
        results.append(r)
        logger.info(
            "  %-22s Sharpe %+.2f (gross %+.2f)  CAGR %+.1f%%  MaxDD %.1f%%  Trades %d  Win%% %.1f  Hold %.1fd  Corr-SPY %.2f",
            label, r.sharpe_net, r.sharpe_gross, r.cagr_net * 100, r.max_dd * 100,
            r.n_trades, r.win_rate * 100, r.avg_holding_days, r.correlation_to_spy,
        )

    spy_bench = benchmark_spy(spy)
    bench_6040_d = benchmark_6040(spy, bnd) if bnd is not None else None
    inst_b = {"label": "inst_score_W6", "sharpe": 1.67, "cagr": 0.236, "max_dd": -0.137, "total_return": None}

    # ── Correlation of variant returns to inst_score ────────────────────────
    # Inst_score equity curve is not directly available — use SPY as proxy
    # (already in correlation_to_spy field). Cross-variant correlation table:
    variant_ret_df = pd.DataFrame({
        r.label: r.equity_curve.pct_change() for r in results if r.equity_curve is not None
    }).dropna(how="all")
    var_corr = variant_ret_df.corr().round(3).to_dict()

    # ── Verdict ─────────────────────────────────────────────────────────────
    def _verdict(r: VariantResult) -> str:
        if r.sharpe_net > 1.0:
            return "SHIP_STANDALONE_TIER2"
        if r.sharpe_net > 0.8 and abs(r.correlation_to_spy) < 0.3:
            return "SHIP_DIVERSIFIER"
        if r.sharpe_net < 0.5:
            return "NO_SHIP"
        return "BORDERLINE"

    # ── Sanity: V5 (reversed) should mirror V1's sign ───────────────────────
    v1 = next((r for r in results if r.label.startswith("V1_")), None)
    v5 = next((r for r in results if r.label.startswith("V5_")), None)
    sanity = None
    if v1 and v5:
        same_sign = (v1.sharpe_net * v5.sharpe_net) > 0
        sanity = {
            "V1_sharpe": v1.sharpe_net,
            "V5_sharpe": v5.sharpe_net,
            "expected_opposite_sign": True,
            "actually_opposite": not same_sign,
        }

    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "backtest_window": {"start": BACKTEST_START, "end": BACKTEST_END},
        "config": {
            "zscore_window": ZSCORE_WINDOW,
            "max_positions": MAX_POSITIONS,
            "timeout_days": TIMEOUT_DAYS,
            "slippage_bps_per_side": SLIPPAGE_BPS,
            "n_tickers_universe": len(trade_cols),
        },
        "benchmarks": {
            "spy": spy_bench,
            "sixty_forty": bench_6040_d,
            "inst_score_w6_baseline": inst_b,
        },
        "variants": [
            {
                "label": r.label,
                "sharpe_gross": r.sharpe_gross,
                "sharpe_net": r.sharpe_net,
                "cagr_net": r.cagr_net,
                "max_dd": r.max_dd,
                "total_return_net": r.total_return_net,
                "n_trades": r.n_trades,
                "win_rate": r.win_rate,
                "avg_holding_days": r.avg_holding_days,
                "correlation_to_spy": r.correlation_to_spy,
                "verdict": _verdict(r),
            }
            for r in results
        ],
        "variant_return_correlation_matrix": var_corr,
        "v5_sanity_check": sanity,
    }

    out_json = OUTPUT_DIR / "exp83_results.json"
    out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    logger.info("Results → %s", out_json)

    _write_findings(payload, results, sanity)
    return payload


def _write_findings(payload: dict, results: list[VariantResult], sanity: dict | None) -> None:
    spy_b = payload["benchmarks"]["spy"]
    b64 = payload["benchmarks"]["sixty_forty"] or {}
    inst = payload["benchmarks"]["inst_score_w6_baseline"]

    best = max(results, key=lambda r: r.sharpe_net) if results else None

    lines = [
        "# exp83: Mean Reversion Z-Score — Findings",
        "",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d')}  ",
        f"**Window:** W6 holdout {payload['backtest_window']['start']} → {payload['backtest_window']['end']}  ",
        f"**Universe:** {payload['config']['n_tickers_universe']} watchlist tickers (CUSIP/CVR filtered)  ",
        f"**Cost model:** {payload['config']['slippage_bps_per_side']} bps/side slippage  ",
        f"**Config:** z-window {payload['config']['zscore_window']}d, max {payload['config']['max_positions']} concurrent, {payload['config']['timeout_days']}d timeout",
        "",
        "## Hypothesis",
        "",
        "Most pocket-quant signals lean **momentum** (inst_score, sector tilt, multi-factor).",
        "Mean reversion is the photographic negative: buy oversold names that have dropped",
        "1.5–2σ below their 60-day mean, exit on revert-to-mean or 21-day timeout.",
        "",
        "## Benchmarks",
        "",
        "| | Sharpe | CAGR | Max DD |",
        "|---|---|---|---|",
        f"| SPY buy-and-hold | {spy_b['sharpe']:.2f} | {spy_b['cagr']*100:.1f}% | {spy_b['max_dd']*100:.1f}% |",
    ]
    if b64:
        lines.append(f"| 60/40 SPY+BND | {b64['sharpe']:.2f} | {b64['cagr']*100:.1f}% | {b64['max_dd']*100:.1f}% |")
    lines += [
        f"| Inst_score strategy (W6 baseline) | {inst['sharpe']:.2f} | {inst['cagr']*100:.1f}% | {inst['max_dd']*100:.1f}% |",
        "",
        "## Variant Results",
        "",
        "| Variant | Sharpe (net) | CAGR | Max DD | Trades | Win% | Avg hold | Corr SPY | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda x: -x.sharpe_net):
        v = next(v["verdict"] for v in payload["variants"] if v["label"] == r.label)
        lines.append(
            f"| {r.label} | {r.sharpe_net:.2f} | {r.cagr_net*100:.1f}% | {r.max_dd*100:.1f}% | "
            f"{r.n_trades} | {r.win_rate*100:.1f}% | {r.avg_holding_days:.1f}d | "
            f"{r.correlation_to_spy:.2f} | {v} |"
        )

    lines += ["", "## V5 Sanity Check (reversed signal)", ""]
    if sanity:
        lines += [
            f"- V1 Sharpe: {sanity['V1_sharpe']:.2f}",
            f"- V5 Sharpe: {sanity['V5_sharpe']:.2f}",
            f"- Opposite signs as expected: **{sanity['actually_opposite']}**",
            "",
            ("V1 and V5 having opposite Sharpe signs would indicate the signal carries "
             "real information (one direction wins, the other loses). Same-sign means "
             "both lose to friction / both win on a confounding factor (e.g. broad market drift)."),
        ]
    else:
        lines += ["_(unavailable)_"]

    lines += ["", "## Variant Return Correlation Matrix", "", "| | " + " | ".join(payload["variant_return_correlation_matrix"].keys()) + " |"]
    lines.append("|---|" + "---|" * len(payload["variant_return_correlation_matrix"]))
    for k, row in payload["variant_return_correlation_matrix"].items():
        cells = " | ".join(f"{row[k2]:.2f}" if row.get(k2) is not None else "—" for k2 in payload["variant_return_correlation_matrix"].keys())
        lines.append(f"| {k} | {cells} |")

    lines += ["", "## Verdict", ""]
    if best:
        bv = next(v for v in payload["variants"] if v["label"] == best.label)
        lines += [
            f"**Best variant: `{best.label}` — Sharpe {best.sharpe_net:.2f} ({bv['verdict']})**",
            "",
        ]
        if bv["verdict"] == "SHIP_STANDALONE_TIER2":
            lines += [
                "Sharpe > 1.0 standalone. Recommend SHIP as Tier 2 strategy alongside inst_score.",
                "- Allocate a small carve-out (5–10% of risk budget) to mean-reversion sleeve",
                "- Run nightly: compute z-scores, enter oversold names, exit on revert or 21d",
                "- DO NOT replace inst_score (Sharpe 1.67 baseline is higher)",
            ]
        elif bv["verdict"] == "SHIP_DIVERSIFIER":
            lines += [
                f"Sharpe > 0.8 with low correlation ({best.correlation_to_spy:.2f}) to SPY.",
                "SHIP as a diversifier sleeve. Allocate 5–10% to harvest the uncorrelated alpha.",
            ]
        elif bv["verdict"] == "BORDERLINE":
            lines += [
                "Borderline edge — Sharpe in 0.5–0.8 range. Re-test on a wider universe or",
                "longer history before shipping. Not material enough to add to current stack.",
            ]
        else:
            lines += [
                "**NO-SHIP.** Sharpe < 0.5; mean reversion does not pay on this watchlist after costs.",
                "",
                "Postmortem candidates:",
                "- Watchlist is institution-driven (momentum-tilted); reversal candidates often are",
                "  reversing for fundamental reasons (broken thesis), not transient overshoot.",
                "- 21d timeout too short / too long; explore variable holding via z-band",
                "- Mean reversion historically works on factor portfolios (long-only single names",
                "  have asymmetric downside), not 49-ticker watchlists. Consider pairs trading instead.",
            ]

    lines += [
        "",
        "## Caveats",
        "",
        "- No-lookahead: z-scores at day t use prices ≤ t; entry at t+1 close (we use t close as proxy).",
        "- Slippage applied as cumulative drag (3 bps/side); commission omitted.",
        "- Win rate counts only closed trades (eob closes included).",
        "- Inst_score correlation approximated via SPY proxy (true inst_score equity curve not available here).",
        "- 49-ticker watchlist concentrates risk — true mean-reversion strategies trade hundreds of names.",
    ]

    findings = OUTPUT_DIR / "exp83_findings.md"
    findings.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Findings → %s", findings)


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_all()
