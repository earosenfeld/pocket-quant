"""
Exp73 — Edge-tier-aware SELL urgency backtest.

Compares two SELL threshold regimes on W6 holdout (2022-04-01 → 2025-04-01):
  Baseline   : composite_sell_threshold=40 for all tickers
  Tier-Aware : per-ticker threshold from TIER_SELL_CONFIG (tier_aware_sell.py)

Why this matters: TIER_S tickers (NVDA, META) show +2.32% avg return vs SPY
when the inst_score gate fires — holding them longer (threshold=35) keeps more
of the uptrend. TIER_D tickers (GOOGL, PYPL) averaged -3% — exiting sooner
(threshold=50) avoids more of the decline.

Usage:
    .venv/Scripts/python.exe exp73_tier_aware_sell.py
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"

# ── W6 holdout window (same as exp69/exp70) ──────────────────────────────────
W6_START = "2022-04-01"
W6_END   = "2025-04-01"

# 10 large-cap tickers spanning all tiers (from output/ticker_edge_tiers.json)
TICKERS = ["NVDA", "META", "MSFT", "AMD", "AAPL", "AMZN", "TSLA", "GOOGL", "INTC", "PYPL"]

# SELL threshold configs
BASELINE_THRESHOLD    = 40.0     # uniform threshold for all tickers
INST_BUY_THRESHOLD    = 0.03     # minimum inst_score to open a position
COMPOSITE_BUY_MIN     = 50.0     # minimum composite to open a position
MAX_HOLD_DAYS         = 90       # time-based exit

INITIAL_CAPITAL       = 100_000.0
POSITION_SIZE_PCT     = 0.08     # 8% per position (matching production)
MAX_POSITIONS         = 10

# Price fetch padded for composite proxy computation
FETCH_START = "2021-01-01"

SELL_RESULTS_PATH = OUTPUT_DIR / "exp73_results.json"


def _fetch_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download close prices for tickers."""
    print(f"Fetching prices for {len(tickers)} tickers ({start} → {end})...")
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"]
    else:
        close = df[["Close"]] if "Close" in df.columns else df
    close = close.dropna(how="all")
    close.index = pd.to_datetime(close.index)
    return close


def _composite_proxy(prices: pd.Series, idx: int) -> float:
    """Price-only composite proxy at point-in-time (from strategy_backtest logic).

    Uses MA/momentum/volatility/drawdown blend — same approach as
    _trailing_composite_proxy in strategy_backtest.py.
    Returns 0.0 on insufficient data.
    """
    window = prices.iloc[max(0, idx - 252) : idx + 1]
    if len(window) < 22:
        return 0.0

    current = float(window.iloc[-1])
    if current <= 0:
        return 0.0

    sma200 = float(window.tail(200).mean()) if len(window) >= 200 else float(window.mean())
    sma50  = float(window.tail(50).mean())  if len(window) >= 50  else float(window.mean())
    sma21  = float(window.tail(21).mean())  if len(window) >= 21  else float(window.mean())

    ma_score = 0.0
    if current > sma200: ma_score += 40.0
    if current > sma50:  ma_score += 30.0
    if current > sma21:  ma_score += 30.0

    ret21  = (current / float(window.iloc[-21]) - 1) * 100 if len(window) >= 21 else 0.0
    ret63  = (current / float(window.iloc[-63]) - 1) * 100 if len(window) >= 63 else 0.0
    mom_score = min(100, max(0, 50 + ret21 * 2 + ret63 * 1))

    daily_rets = window.pct_change().dropna().tail(21)
    if len(daily_rets) >= 5:
        vol21 = float(daily_rets.std()) * 100
        vol_score = max(0, 100 - vol21 * 10)
    else:
        vol_score = 50.0

    peak90 = float(window.tail(90).max()) if len(window) >= 90 else float(window.max())
    dd90 = (current - peak90) / peak90 * 100 if peak90 > 0 else 0.0
    dd_score = max(0, min(100, 100 + dd90 * 3))

    composite = ma_score * 0.30 + mom_score * 0.30 + vol_score * 0.20 + dd_score * 0.20
    return round(min(100, max(0, composite)), 1)


def _load_inst_scores_from_cache() -> dict:
    """Load pre-computed inst_score lookup from cache.

    Falls back to a simple proxy (0.06 above-gate stub for all dates) if
    the full cache is not available — this ensures the experiment runs even
    without a full EDGAR refetch.
    """
    cache_path = OUTPUT_DIR / "inst_score_raw_cache.json"
    if not cache_path.exists():
        logger.warning("inst_score_raw_cache.json not found — using stub inst_scores")
        return {}
    try:
        from inst_score_lookup import compute_inst_score_history
        result = compute_inst_score_history(
            tickers=TICKERS,
            start_date=W6_START,
            end_date=W6_END,
            cache_path=cache_path,
            refresh=False,
        )
        print(f"Loaded inst_score lookup: {len(result)} entries")
        return result
    except Exception as e:
        logger.warning("inst_score_history failed: %s — using stub", e)
        return {}


def _build_inst_stub(dates: pd.DatetimeIndex, tickers: list[str]) -> dict:
    """Return a uniform above-gate stub so positions can enter."""
    stub = {}
    # Use quarterly visibility dates (first date of Feb, May, Aug, Nov)
    quarter_months = {2, 5, 8, 11}
    for d in dates:
        if d.month in quarter_months and d.day <= 7:
            for tk in tickers:
                stub[(tk, d.date().isoformat())] = 0.06
    return stub


def _simulate_portfolio(
    prices: pd.DataFrame,
    inst_scores: dict,
    ticker_thresholds: dict[str, float],
    label: str,
) -> tuple[pd.Series, dict]:
    """Simulate a portfolio with per-ticker SELL thresholds.

    Entry: inst_score > INST_BUY_THRESHOLD AND composite > COMPOSITE_BUY_MIN
    Exit:  composite < ticker_thresholds[ticker] OR held > MAX_HOLD_DAYS

    Returns:
        equity_curve: daily portfolio value as pd.Series
        stats: dict with trade summary
    """
    w6_start = pd.Timestamp(W6_START)
    w6_end   = pd.Timestamp(W6_END)

    # Filter prices to W6 window — keep full history available for composite proxy
    full_prices = prices.copy()
    w6_dates = prices.index[(prices.index >= w6_start) & (prices.index <= w6_end)]

    cash = INITIAL_CAPITAL
    positions: dict[str, float] = {}   # ticker → shares
    entry_dates: dict[str, datetime] = {}
    equity_list = []

    sell_triggers: dict[str, list[str]] = {tk: [] for tk in TICKERS}  # ticker → list of exit reasons
    trade_returns: list[float] = []  # per-trade return

    # Weekly rebalance dates
    weekly_dates = w6_dates[w6_dates.to_series().dt.dayofweek == 0]  # Monday
    if len(weekly_dates) == 0:
        weekly_dates = w6_dates

    prev_rebal_idx = {tk: 0 for tk in TICKERS}

    for d in w6_dates:
        # Mark equity daily
        port_value = cash
        for tk, shares in positions.items():
            if tk in full_prices.columns:
                price_row = full_prices.loc[d, tk]
                if not pd.isna(price_row):
                    port_value += shares * float(price_row)
        equity_list.append((d, port_value))

        # Only rebalance on Mondays
        if d.dayofweek != 0:
            continue

        date_str = d.date().isoformat()
        idx = full_prices.index.get_loc(d)

        # ── SELL: exit held positions that breach threshold ────────────────
        for tk in list(positions.keys()):
            if tk not in full_prices.columns:
                continue
            price_val = full_prices.loc[d, tk]
            if pd.isna(price_val):
                continue

            composite = _composite_proxy(full_prices[tk], idx)
            threshold = ticker_thresholds.get(tk, BASELINE_THRESHOLD)
            days_held = (d - entry_dates.get(tk, d)).days

            should_exit = False
            exit_reason = ""
            if composite < threshold:
                should_exit = True
                exit_reason = f"composite_{composite:.0f}_below_{threshold:.0f}"
            elif days_held > MAX_HOLD_DAYS:
                should_exit = True
                exit_reason = "time_exit_90d"

            if should_exit:
                shares = positions.pop(tk)
                sell_price = float(price_val)
                proceeds = shares * sell_price
                # Record per-trade return
                entry_p = (cash + sum(
                    positions.get(t, 0) * float(full_prices.loc[d, t])
                    for t in positions if t in full_prices.columns
                    and not pd.isna(full_prices.loc[d, t])
                ))
                # Simpler: just track entry price
                if tk in entry_dates:
                    entry_d = entry_dates.pop(tk)
                    entry_idx = full_prices.index.get_loc(entry_d) if entry_d in full_prices.index else max(0, idx - days_held)
                    try:
                        entry_price = float(full_prices[tk].iloc[entry_idx])
                        if entry_price > 0:
                            trade_returns.append((sell_price - entry_price) / entry_price)
                    except Exception:
                        pass
                cash += proceeds * 0.99950  # approx 5bps round-trip
                sell_triggers[tk].append(f"{date_str}:{exit_reason}")

        # ── BUY: enter new positions ───────────────────────────────────────
        if len(positions) < MAX_POSITIONS:
            for tk in TICKERS:
                if tk in positions:
                    continue
                if tk not in full_prices.columns:
                    continue
                price_val = full_prices.loc[d, tk]
                if pd.isna(price_val):
                    continue

                inst = inst_scores.get((tk, date_str), 0.0)
                if inst <= INST_BUY_THRESHOLD:
                    continue

                composite = _composite_proxy(full_prices[tk], idx)
                if composite < COMPOSITE_BUY_MIN:
                    continue

                if len(positions) >= MAX_POSITIONS:
                    break

                alloc = min(cash * POSITION_SIZE_PCT, cash * 0.15)
                if alloc < 100:
                    continue

                buy_price = float(price_val)
                if buy_price <= 0:
                    continue
                shares = alloc / buy_price
                positions[tk] = shares
                entry_dates[tk] = d
                cash -= alloc * 1.00005  # approx slippage

    # Close all remaining positions at end
    last_day = w6_dates[-1]
    for tk, shares in positions.items():
        if tk in full_prices.columns:
            price_val = full_prices.loc[last_day, tk]
            if not pd.isna(price_val):
                cash += shares * float(price_val) * 0.99950

    equity = pd.Series(dict(equity_list), dtype=float)
    equity.index = pd.DatetimeIndex(equity.index)

    # ── Metrics ──────────────────────────────────────────────────────────────
    returns = equity.pct_change().dropna()
    total_return = (equity.iloc[-1] / equity.iloc[0] - 1) if len(equity) > 1 else 0.0
    annual_factor = 252 / max(len(returns), 1)
    ann_return = (1 + total_return) ** (252 / max(len(equity), 1)) - 1
    sharpe = (returns.mean() / returns.std() * (252 ** 0.5)) if returns.std() > 0 else 0.0

    # Max drawdown
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max
    max_dd = float(drawdown.min())

    n_sells = sum(len(v) for v in sell_triggers.values())
    per_tier_sells = {}
    for tk, exits in sell_triggers.items():
        tier = _get_tier_for_ticker(tk)
        per_tier_sells.setdefault(tier, 0)
        per_tier_sells[tier] += len(exits)

    stats = {
        "label": label,
        "total_return": round(total_return * 100, 2),
        "ann_return_pct": round(ann_return * 100, 2),
        "sharpe": round(float(sharpe), 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "final_equity": round(float(equity.iloc[-1]), 2),
        "n_sell_triggers": n_sells,
        "per_tier_sell_count": per_tier_sells,
        "avg_trade_return_pct": round(float(np.mean(trade_returns)) * 100, 2) if trade_returns else 0.0,
        "n_trades": len(trade_returns),
    }
    print(f"\n{label}: return={total_return*100:.1f}% ann={ann_return*100:.1f}% sharpe={sharpe:.2f} MDD={max_dd*100:.1f}% sells={n_sells}")
    return equity, stats


# ── Tier lookup helper ────────────────────────────────────────────────────────
_TIER_MAP: dict[str, str] = {}

def _get_tier_for_ticker(ticker: str) -> str:
    global _TIER_MAP
    if not _TIER_MAP:
        from tier_aware_sell import _load_tier_cache
        _TIER_MAP = _load_tier_cache()
    from tier_aware_sell import CONVICTION_HOLDS
    if ticker in CONVICTION_HOLDS:
        return "TIER_B"
    return _TIER_MAP.get(ticker, "TIER_B")


def run_exp73() -> dict:
    """Run baseline vs tier-aware SELL comparison."""
    from tier_aware_sell import tier_for_ticker, tier_sell_multipliers

    # ── 1. Fetch prices ───────────────────────────────────────────────────────
    prices = _fetch_prices(TICKERS, FETCH_START, W6_END)
    available = [t for t in TICKERS if t in prices.columns]
    print(f"Tickers available: {available}")
    prices = prices[available]

    # ── 2. Load inst_scores ───────────────────────────────────────────────────
    print("Loading inst_scores...")
    inst_scores = _load_inst_scores_from_cache()
    if not inst_scores:
        # Use stub: fire on quarterly dates for all tickers
        w6_idx = prices.index[(prices.index >= pd.Timestamp(W6_START)) & (prices.index <= pd.Timestamp(W6_END))]
        inst_scores = _build_inst_stub(w6_idx, available)
        print(f"Using stub inst_scores: {len(inst_scores)} entries")
    else:
        # Filter to only available tickers
        inst_scores = {k: v for k, v in inst_scores.items() if k[0] in available}

    # ── 3. Build per-ticker thresholds ────────────────────────────────────────
    baseline_thresholds = {tk: BASELINE_THRESHOLD for tk in available}

    tier_aware_thresholds = {}
    for tk in available:
        tier = tier_for_ticker(tk)
        cfg  = tier_sell_multipliers(tier)
        tier_aware_thresholds[tk] = cfg["composite_sell_threshold"]

    print("\nTier-aware thresholds per ticker:")
    for tk in available:
        tier = tier_for_ticker(tk)
        print(f"  {tk}: {tier} → threshold={tier_aware_thresholds[tk]}")

    # ── 4. Simulate both configs ──────────────────────────────────────────────
    eq_baseline, stats_baseline = _simulate_portfolio(prices, inst_scores, baseline_thresholds, "Baseline (threshold=40)")
    eq_tier,     stats_tier     = _simulate_portfolio(prices, inst_scores, tier_aware_thresholds, "Tier-Aware")

    # ── 5. Compute deltas ─────────────────────────────────────────────────────
    sharpe_delta = stats_tier["sharpe"] - stats_baseline["sharpe"]
    return_delta = stats_tier["total_return"] - stats_baseline["total_return"]
    mdd_delta    = stats_tier["max_drawdown_pct"] - stats_baseline["max_drawdown_pct"]

    # ── 6. Verdict ────────────────────────────────────────────────────────────
    if sharpe_delta > 0.05 and return_delta > 1.0:
        verdict = "SHIP"
    elif sharpe_delta < -0.05 or return_delta < -1.0:
        verdict = "NO-SHIP"
    else:
        verdict = "PARK"

    results = {
        "holdout_window": f"{W6_START} → {W6_END}",
        "tickers": available,
        "baseline": stats_baseline,
        "tier_aware": stats_tier,
        "deltas": {
            "sharpe_delta": round(sharpe_delta, 3),
            "total_return_delta_pp": round(return_delta, 2),
            "max_drawdown_delta_pp": round(mdd_delta, 2),
        },
        "verdict": verdict,
        "tier_assignments": {tk: tier_for_ticker(tk) for tk in available},
        "tier_thresholds": tier_aware_thresholds,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SELL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {SELL_RESULTS_PATH}")

    print(f"\n{'='*60}")
    print(f"VERDICT: {verdict}")
    print(f"Sharpe delta:        {sharpe_delta:+.3f}")
    print(f"Total return delta:  {return_delta:+.2f}pp")
    print(f"Max DD delta:        {mdd_delta:+.2f}pp")
    print(f"{'='*60}")

    return results


if __name__ == "__main__":
    run_exp73()
