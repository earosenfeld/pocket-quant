"""
exp77 — Pairs trading backtest on W6 holdout (2022-04-01 → 2025-04-01).

Hypothesis: highly-correlated pairs (corr > 0.75 over 60d) are arbitrageable
when their price-ratio spread temporarily widens (|z-score| > 2.0). Dollar-
neutral long/short captures mean reversion without net market exposure.

Method:
  - Universe: watchlist + account tickers from universe.yaml (tradeable only)
  - Rolling 60-day Pearson correlation on daily returns (rebalanced weekly)
  - Pair entry: |z-score of log(P_A/P_B) over 60d rolling| > 2.0
  - Pair exit: |z-score| < 0.5 OR 20-day timeout
  - Dollar-neutral: $1 long under-performer, $1 short over-performer
  - No slippage (pure signal validation, signal-ceiling measurement)
  - Compare to SPY buy-and-hold on same window
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

OUT = Path(__file__).parent / "output"
UNIVERSE_YAML = Path(__file__).parent / "universe.yaml"

W6_START = "2022-04-01"
W6_END = "2025-04-01"
WARMUP_START = "2021-10-01"   # 6 months extra for rolling windows

CORR_WINDOW = 60              # days for rolling correlation + z-score
CORR_THRESHOLD = 0.75         # min correlation to form a pair
ZSCORE_ENTRY = 2.0            # |z| to open a trade
ZSCORE_EXIT = 0.5             # |z| to close (reversion)
MAX_HOLD_DAYS = 20            # timeout exit
REBAL_FREQ = 5                # rebalance every N trading days (weekly)
MIN_PRICE = 1.0               # skip penny stocks


# ── helpers ──────────────────────────────────────────────────────────────────

def is_tradeable_symbol(symbol: str) -> bool:
    import re
    if not symbol or not isinstance(symbol, str):
        return False
    s = symbol.strip().upper()
    _TICKER_RE = re.compile(r"^[A-Z]{1,5}([.\-][A-Z0-9]{1,3})?$")
    return bool(_TICKER_RE.match(s))


def load_universe(yaml_path: Path) -> list[str]:
    with open(yaml_path, encoding="utf-8") as f:
        u = yaml.safe_load(f)

    tickers: set[str] = set()

    # watchlist
    for t in u.get("watchlist", []):
        if is_tradeable_symbol(t):
            tickers.add(t.upper())

    # account tickers (not current_holdings — those may include CVRs)
    for acct in u.get("accounts", {}).values():
        for t in acct.get("tickers", []):
            if is_tradeable_symbol(t):
                tickers.add(t.upper())

    return sorted(tickers)


def fetch_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Return daily Close prices as DataFrame[date × ticker], dropping failures."""
    log.info("Downloading %d tickers from %s to %s …", len(tickers), start, end)
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", level=0, axis=1)
    else:
        close = raw[["Close"]] if "Close" in raw.columns else raw

    # Drop tickers with <100 rows or avg price < MIN_PRICE
    ok = []
    for col in close.columns:
        s = close[col].dropna()
        if len(s) >= 100 and s.mean() >= MIN_PRICE:
            ok.append(col)
        else:
            log.debug("dropping %s (n=%d, mean=%.2f)", col, len(s), s.mean() if len(s) else 0)
    log.info("Usable tickers after quality filter: %d / %d", len(ok), len(close.columns))
    return close[ok].copy()


# ── trade tracking ────────────────────────────────────────────────────────────

@dataclass
class Trade:
    ticker_long: str
    ticker_short: str
    entry_date: date
    entry_zscore: float
    entry_price_long: float
    entry_price_short: float
    exit_date: Optional[date] = None
    exit_zscore: Optional[float] = None
    pnl: float = 0.0
    exit_reason: str = ""

    def is_open(self) -> bool:
        return self.exit_date is None


# ── core backtest ─────────────────────────────────────────────────────────────

def run_backtest(prices: pd.DataFrame) -> tuple[pd.Series, list[Trade]]:
    """
    Returns:
        portfolio_returns: daily P&L series (dollar-neutral, $1/side)
        trades: completed Trade records
    """
    tickers = list(prices.columns)
    log_prices = np.log(prices)
    returns = prices.pct_change()

    dates = prices.index.tolist()
    # Only trade within the W6 window (prices include warmup)
    w6_start = pd.Timestamp(W6_START)
    w6_end = pd.Timestamp(W6_END)
    trade_dates = [d for d in dates if w6_start <= d <= w6_end]

    daily_pnl: dict[date, float] = {}
    open_trades: list[Trade] = []
    closed_trades: list[Trade] = []

    # Eligible pairs at current rebalance
    active_pairs: set[tuple[str, str]] = set()

    def _zscore(t1: str, t2: str, as_of_idx: int) -> Optional[float]:
        """Z-score of log(P_t1 / P_t2) over past CORR_WINDOW days."""
        start_i = max(0, as_of_idx - CORR_WINDOW + 1)
        if as_of_idx - start_i < 20:
            return None
        spread = log_prices[t1].iloc[start_i: as_of_idx + 1] - \
                 log_prices[t2].iloc[start_i: as_of_idx + 1]
        spread = spread.dropna()
        if len(spread) < 20:
            return None
        mu = spread.mean()
        sigma = spread.std(ddof=1)
        if sigma < 1e-8:
            return None
        return float((spread.iloc[-1] - mu) / sigma)

    rebal_counter = 0

    for i, dt in enumerate(trade_dates):
        global_i = prices.index.get_loc(dt)

        # ── rebalance: refresh active pairs ──────────────────────────────────
        if rebal_counter % REBAL_FREQ == 0 and global_i >= CORR_WINDOW:
            start_i = global_i - CORR_WINDOW
            window_ret = returns.iloc[start_i: global_i].dropna(how="all")
            # drop tickers with too many NaNs in this window
            valid_cols = window_ret.columns[window_ret.notna().sum() >= CORR_WINDOW * 0.8]
            window_ret = window_ret[valid_cols].dropna()
            if len(window_ret) >= 30 and len(valid_cols) >= 2:
                corr_mat = window_ret.corr()
                new_pairs: set[tuple[str, str]] = set()
                cols = list(corr_mat.columns)
                for ii, a in enumerate(cols):
                    for b in cols[ii + 1:]:
                        c = corr_mat.loc[a, b]
                        if not np.isnan(c) and c >= CORR_THRESHOLD:
                            new_pairs.add((a, b))
                active_pairs = new_pairs
        rebal_counter += 1

        day_pnl = 0.0

        # ── mark-to-market open trades ────────────────────────────────────────
        still_open: list[Trade] = []
        for trade in open_trades:
            if trade.ticker_long not in prices.columns or trade.ticker_short not in prices.columns:
                trade.exit_date = dt
                trade.exit_reason = "ticker_removed"
                closed_trades.append(trade)
                continue

            p_long = prices[trade.ticker_long].get(dt, np.nan)
            p_short = prices[trade.ticker_short].get(dt, np.nan)
            if np.isnan(p_long) or np.isnan(p_short):
                still_open.append(trade)
                continue

            # Dollar-neutral: long $1 / short $1 at entry
            r_long = (p_long - trade.entry_price_long) / trade.entry_price_long
            r_short = -(p_short - trade.entry_price_short) / trade.entry_price_short
            current_pnl = r_long + r_short

            # Today's incremental return (for daily P&L series)
            prev_dt_idx = trade_dates.index(dt) - 1
            if prev_dt_idx >= 0:
                prev_dt = trade_dates[prev_dt_idx]
                p_long_prev = prices[trade.ticker_long].get(prev_dt, trade.entry_price_long)
                p_short_prev = prices[trade.ticker_short].get(prev_dt, trade.entry_price_short)
                if not (np.isnan(p_long_prev) or np.isnan(p_short_prev)):
                    daily_r = (p_long / p_long_prev - 1) - (p_short / p_short_prev - 1)
                    day_pnl += daily_r

            # Check exit conditions
            z = _zscore(trade.ticker_long, trade.ticker_short, global_i)
            days_held = (dt - trade.entry_date).days

            should_exit = False
            exit_reason = ""

            if z is not None and abs(z) < ZSCORE_EXIT:
                should_exit = True
                exit_reason = "reversion"
            elif days_held >= MAX_HOLD_DAYS:
                should_exit = True
                exit_reason = "timeout"
            # Also exit if correlation dropped (pair dissolved)
            pair = (min(trade.ticker_long, trade.ticker_short),
                    max(trade.ticker_long, trade.ticker_short))
            if pair not in active_pairs and days_held >= 5:
                should_exit = True
                exit_reason = "pair_dissolved"

            if should_exit:
                trade.exit_date = dt
                trade.exit_zscore = z
                trade.pnl = current_pnl
                trade.exit_reason = exit_reason
                closed_trades.append(trade)
            else:
                still_open.append(trade)

        open_trades = still_open

        # ── entry signals: scan active pairs ─────────────────────────────────
        # Limit concurrent trades (max 10 pairs open at once to cap capital use)
        open_pair_keys = {
            (min(t.ticker_long, t.ticker_short), max(t.ticker_long, t.ticker_short))
            for t in open_trades
        }
        for pair in active_pairs:
            if len(open_trades) >= 10:
                break
            a, b = pair
            if pair in open_pair_keys:
                continue
            if a not in prices.columns or b not in prices.columns:
                continue
            if global_i < CORR_WINDOW:
                continue

            z = _zscore(a, b, global_i)
            if z is None or abs(z) < ZSCORE_ENTRY:
                continue

            p_a = prices[a].get(dt, np.nan)
            p_b = prices[b].get(dt, np.nan)
            if np.isnan(p_a) or np.isnan(p_b) or p_a <= 0 or p_b <= 0:
                continue

            # Positive z → a is over-valued vs b → short a, long b
            if z > 0:
                long_t, short_t = b, a
                entry_p_long, entry_p_short = p_b, p_a
            else:
                long_t, short_t = a, b
                entry_p_long, entry_p_short = p_a, p_b

            trade = Trade(
                ticker_long=long_t,
                ticker_short=short_t,
                entry_date=dt,
                entry_zscore=z,
                entry_price_long=entry_p_long,
                entry_price_short=entry_p_short,
            )
            open_trades.append(trade)
            open_pair_keys.add(pair)

        daily_pnl[dt] = day_pnl

    # Force-close any still-open trades at final date
    last_dt = trade_dates[-1] if trade_dates else None
    if last_dt:
        last_i = prices.index.get_loc(last_dt)
        for trade in open_trades:
            p_long = prices[trade.ticker_long].get(last_dt, np.nan)
            p_short = prices[trade.ticker_short].get(last_dt, np.nan)
            if not (np.isnan(p_long) or np.isnan(p_short)):
                r_long = (p_long - trade.entry_price_long) / trade.entry_price_long
                r_short = -(p_short - trade.entry_price_short) / trade.entry_price_short
                trade.pnl = r_long + r_short
            trade.exit_date = last_dt
            trade.exit_reason = "end_of_window"
            closed_trades.append(trade)

    pnl_series = pd.Series(daily_pnl).sort_index()
    return pnl_series, closed_trades


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(daily_pnl: pd.Series, label: str = "") -> dict:
    if daily_pnl.empty:
        return {"label": label, "sharpe": 0.0, "cagr": 0.0, "max_drawdown": 0.0}

    daily_ret = daily_pnl
    ann_ret = daily_ret.mean() * 252
    ann_std = daily_ret.std() * np.sqrt(252)
    sharpe = ann_ret / ann_std if ann_std > 1e-8 else 0.0

    cum = (1 + daily_ret).cumprod()
    n_years = len(cum) / 252
    cagr = float(cum.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0

    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min())

    return {
        "label": label,
        "sharpe": round(float(sharpe), 3),
        "cagr_pct": round(cagr * 100, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "n_days": len(daily_ret),
        "total_return_pct": round(float((cum.iloc[-1] - 1) * 100), 2),
    }


def compute_spy_baseline(start: str, end: str) -> pd.Series:
    spy = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
    close = spy["Close"].squeeze()
    return close.pct_change().dropna()


def correlation_with_baseline(pairs_ret: pd.Series, spy_ret: pd.Series) -> float:
    aligned = pairs_ret.align(spy_ret, join="inner")[0].align(spy_ret, join="inner")
    p, s = aligned[0].align(aligned[1], join="inner")
    if len(p) < 10:
        return float("nan")
    return round(float(p.corr(s)), 3)


# ── per-pair summary ──────────────────────────────────────────────────────────

def summarize_trades(trades: list[Trade]) -> dict:
    if not trades:
        return {"n_trades": 0}

    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    avg_hold = np.mean([(t.exit_date - t.entry_date).days for t in trades
                        if t.exit_date and t.entry_date])

    exit_reasons = {}
    for t in trades:
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

    # per-pair P&L aggregation
    pair_pnl: dict[str, list[float]] = {}
    for t in trades:
        key = f"{min(t.ticker_long, t.ticker_short)}/{max(t.ticker_long, t.ticker_short)}"
        pair_pnl.setdefault(key, []).append(t.pnl)

    pair_summary = []
    for key, pl_list in pair_pnl.items():
        pair_summary.append({
            "pair": key,
            "n_trades": len(pl_list),
            "total_pnl": round(sum(pl_list), 4),
            "win_rate": round(sum(1 for p in pl_list if p > 0) / len(pl_list), 3),
            "avg_pnl": round(np.mean(pl_list), 4),
        })
    pair_summary.sort(key=lambda x: -x["total_pnl"])

    return {
        "n_trades": len(trades),
        "win_rate": round(len(wins) / len(pnls), 3),
        "avg_pnl_per_trade": round(np.mean(pnls), 4),
        "median_pnl": round(float(np.median(pnls)), 4),
        "avg_hold_days": round(float(avg_hold), 1),
        "total_pnl": round(sum(pnls), 4),
        "exit_reasons": exit_reasons,
        "top_pairs": pair_summary[:20],
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    OUT.mkdir(exist_ok=True)

    log.info("Loading universe from %s", UNIVERSE_YAML)
    universe = load_universe(UNIVERSE_YAML)
    log.info("Universe: %d tradeable tickers", len(universe))

    log.info("Fetching prices %s → %s (with warmup from %s)", W6_START, W6_END, WARMUP_START)
    prices = fetch_prices(universe, WARMUP_START, W6_END)
    log.info("Price matrix shape: %s", prices.shape)

    if prices.shape[1] < 5:
        log.error("Too few tickers with data. Aborting.")
        sys.exit(1)

    log.info("Running pairs trading backtest (W6: %s → %s) …", W6_START, W6_END)
    daily_pnl, trades = run_backtest(prices)
    log.info("Backtest complete: %d total trades", len(trades))

    # Scale: assume $100k notional per side at start
    # For Sharpe purposes keep as fractional returns (dollar-neutral $1/side)
    metrics_pairs = compute_metrics(daily_pnl, label="exp77_pairs_trading")

    spy_ret = compute_spy_baseline(W6_START, W6_END)
    metrics_spy = compute_metrics(spy_ret, label="SPY_buyhold")

    corr_to_spy = correlation_with_baseline(daily_pnl, spy_ret)

    trade_stats = summarize_trades(trades)

    # ── verdict ───────────────────────────────────────────────────────────────
    sharpe = metrics_pairs["sharpe"]
    if sharpe > 1.0 and abs(corr_to_spy) < 0.3:
        verdict = "SHIP — ensemble component; uncorrelated alpha above 1.0 Sharpe"
    elif sharpe >= 0.5:
        verdict = "MARGINAL — Sharpe in 0.5-1.0 band; document but don't ship standalone"
    else:
        verdict = "NO-SHIP — Sharpe below 0.5 or high SPY correlation"

    results = {
        "exp": "exp77",
        "window": f"{W6_START} → {W6_END}",
        "universe_size": prices.shape[1],
        "metrics_pairs": metrics_pairs,
        "metrics_spy": metrics_spy,
        "corr_pairs_vs_spy": corr_to_spy,
        "corr_threshold": CORR_THRESHOLD,
        "zscore_entry": ZSCORE_ENTRY,
        "zscore_exit": ZSCORE_EXIT,
        "max_hold_days": MAX_HOLD_DAYS,
        "verdict": verdict,
        "trade_stats": trade_stats,
    }

    results_path = OUT / "exp77_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    log.info("Results written to %s", results_path)

    # ── print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("EXP77: PAIRS TRADING BACKTEST — W6 HOLDOUT")
    print("=" * 65)
    print(f"Universe: {prices.shape[1]} tickers | Window: {W6_START} → {W6_END}")
    print(f"Params: corr≥{CORR_THRESHOLD}, |z|≥{ZSCORE_ENTRY} entry, |z|<{ZSCORE_EXIT} exit, {MAX_HOLD_DAYS}d timeout")
    print()
    print("PAIRS STRATEGY")
    print(f"  Sharpe:          {metrics_pairs['sharpe']:+.3f}")
    print(f"  CAGR:            {metrics_pairs['cagr_pct']:+.1f}%")
    print(f"  Max Drawdown:    {metrics_pairs['max_drawdown_pct']:.1f}%")
    print(f"  Total Return:    {metrics_pairs['total_return_pct']:+.1f}%")
    print()
    print("SPY BUY-AND-HOLD BASELINE")
    print(f"  Sharpe:          {metrics_spy['sharpe']:+.3f}")
    print(f"  CAGR:            {metrics_spy['cagr_pct']:+.1f}%")
    print(f"  Max Drawdown:    {metrics_spy['max_drawdown_pct']:.1f}%")
    print()
    print(f"Correlation (pairs vs SPY):  {corr_to_spy:+.3f}  (want < 0.3 for ensemble)")
    print()
    print("TRADE STATS")
    print(f"  Total trades:    {trade_stats['n_trades']}")
    print(f"  Win rate:        {trade_stats.get('win_rate', 0):.1%}")
    print(f"  Avg P&L/trade:   {trade_stats.get('avg_pnl_per_trade', 0):+.4f}")
    print(f"  Avg hold (days): {trade_stats.get('avg_hold_days', 0):.1f}")
    print(f"  Exit reasons:    {trade_stats.get('exit_reasons', {})}")
    print()
    print("TOP PAIRS BY TOTAL P&L:")
    for p in trade_stats.get("top_pairs", [])[:10]:
        print(f"  {p['pair']:20s}  n={p['n_trades']:3d}  total={p['total_pnl']:+.4f}  wr={p['win_rate']:.0%}")
    print()
    print(f"VERDICT: {verdict}")
    print("=" * 65)

    # ── write findings markdown ───────────────────────────────────────────────
    findings_path = OUT / "exp77_findings.md"
    with open(findings_path, "w", encoding="utf-8") as f:
        f.write(_build_findings(results, trade_stats, metrics_pairs, metrics_spy, corr_to_spy, verdict, prices.shape[1]))
    log.info("Findings written to %s", findings_path)


def _build_findings(results, trade_stats, m_pairs, m_spy, corr, verdict, n_tickers) -> str:
    top_pairs_rows = "\n".join(
        f"| {p['pair']:20s} | {p['n_trades']:3d} | {p['total_pnl']:+.4f} | {p['win_rate']:.0%} |"
        for p in trade_stats.get("top_pairs", [])[:15]
    )
    return f"""# exp77: Pairs Trading Backtest

**Window:** {W6_START} → {W6_END} (W6 holdout, same as production baseline)
**Universe:** {n_tickers} tradeable tickers from universe.yaml watchlist + account tickers
**Params:** correlation ≥ {CORR_THRESHOLD} (60d), |z-score| ≥ {ZSCORE_ENTRY} entry, |z| < {ZSCORE_EXIT} exit, {MAX_HOLD_DAYS}d timeout, max 10 concurrent pairs

## Performance

| Metric | Pairs Strategy | SPY Buy-Hold |
|--------|---------------|--------------|
| Sharpe | {m_pairs['sharpe']:+.3f} | {m_spy['sharpe']:+.3f} |
| CAGR | {m_pairs['cagr_pct']:+.1f}% | {m_spy['cagr_pct']:+.1f}% |
| Max Drawdown | {m_pairs['max_drawdown_pct']:.1f}% | {m_spy['max_drawdown_pct']:.1f}% |
| Total Return | {m_pairs['total_return_pct']:+.1f}% | — |

**Correlation (pairs returns vs SPY):** {corr:+.3f} (want < 0.3 for ensemble use)

## Trade Statistics

| Metric | Value |
|--------|-------|
| Total trades | {trade_stats['n_trades']} |
| Win rate | {trade_stats.get('win_rate', 0):.1%} |
| Avg P&L / trade | {trade_stats.get('avg_pnl_per_trade', 0):+.4f} |
| Median P&L / trade | {trade_stats.get('median_pnl', 0):+.4f} |
| Avg hold (days) | {trade_stats.get('avg_hold_days', 0):.1f} |

**Exit breakdown:** {trade_stats.get('exit_reasons', {})}

## Top Pairs by Total P&L

| Pair | Trades | Total P&L | Win Rate |
|------|--------|-----------|----------|
{top_pairs_rows}

## Verdict

**{verdict}**

### Criteria
- SHIP if: Sharpe > 1.0 AND correlation to inst_score/SPY returns < 0.3
- MARGINAL if: Sharpe 0.5–1.0
- NO-SHIP if: Sharpe < 0.5 or high SPY correlation

### Interpretation
Pairs trading is **market-neutral by construction** (dollar-neutral long/short).
A Sharpe > 1.0 on W6 holdout would indicate genuine mean-reversion alpha
orthogonal to the existing inst_score BUY gate. The correlation to SPY measures
whether the strategy adds independent return sources to the existing portfolio.

### Implementation notes (if SHIP)
- Capital requirement: 2× per trade ($1 long + $1 short per unit), capped at 10 concurrent pairs
- Turnover: pairs churn ~every {trade_stats.get('avg_hold_days', 12):.0f} days average
- Integration point: `pairs_signal.py` → `runner.py` as optional overlay
- Parameter sensitivity: CORR_THRESHOLD, ZSCORE_ENTRY, MAX_HOLD_DAYS should be re-validated
  before live deployment; this backtest uses no slippage

---
*Generated: 2026-05-20 | exp77_pairs_trading.py*
"""


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
