"""
exp178 — Re-tune trailing-stop width for the V4 graduated cash-buffer strategy.

WHY THIS IS A STANDALONE HARNESS (not an engine edit)
-----------------------------------------------------
Two facts drove the design:

1. The BACKTEST engine (strategy_backtest.py) has NEVER modeled trailing stops.
   V2/V3/V4 headline Sharpes were all produced with signal-flip + 90d time-exit
   only. trailing_stops.py is a live DASHBOARD aid, not part of the backtested
   strategy. So "re-tuning stops for V4" really asks: does ADDING a trailing-stop
   exit to the V4 backtest help, and at what width?  ==> V_DISABLE is the TRUE V4
   baseline (no stops); the other variants add stops of varying width.

2. strategy_backtest.py was being actively edited by a concurrent worker
   (exp183 velocity-exit) while this experiment ran. Editing the same source file
   risks clobbering that work, so this harness re-implements the walk-forward loop
   here, importing the engine's stable helpers, and adds a daily trailing-stop
   exit. A PARITY CHECK (V_DISABLE vs the real run_strategy_backtest) validates the
   replication: if V_DISABLE Sharpe != engine Sharpe, the harness is wrong.

VARIANTS (all on W6 2022-04-01..2025-04-01, graduated cash buffer, regime costs)
  V_DISABLE      : no trailing stops  (== current V4 engine; TRUE baseline)
  V_BASELINE     : current VIX-conditional vol-tier stops (width_mult=1.0, vix_widen=True)
  V_WIDER        : 1.20x all widths   (let winners run; cash-buffer handles tails)
  V_TIGHTER      : 0.85x all widths
  V_ATR          : ATR-based width (opt-in alternative, never validated on V4)
  V_NO_VIX_WIDEN : vol-tier stops WITHOUT the VIX>22 widening (avoid double-count)

DECISION: a stop variant SURVIVES vs V_BASELINE if Sharpe >= V_BASELINE + 0.10
AND MaxDD not worse. The interesting hypothesis: V_NO_VIX_WIDEN may win by removing
the double-count (graduated cash-buffer already de-risks at high VIX). If any
variant clearly beats V_DISABLE, flag W3 OOS as exp178a.

Outputs: output/exp178_findings.md, output/exp178_results.json
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from strategy_backtest import (
    BacktestConfig,
    TradeRecord,
    run_strategy_backtest,
    _load_price_panel,
    _replay_buy_decision,
    _apply_cash_buffer_overlay,
    _effective_costs,
    _rebalance_indices,
    _trailing_composite_proxy,
    _trailing_crash_proxy,
    _trailing_ml_proxy,
    compute_metrics,
)
from trailing_stops import (
    _trail_for_volatility,
    compute_vix_regime,
    compute_atr,
    ATR_DEFAULT_MULTIPLIER,
    ATR_MIN_WIDTH_PCT,
    ATR_MAX_WIDTH_PCT,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp178")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

WINDOW_W6 = ("2022-04-01", "2025-04-01")
WINDOW_W3 = ("2019-04-01", "2022-04-01")  # exp178a OOS if W6 positive

# Same universe as exp155/exp158 (matches the V4 promotion runs).
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

DEPLOY_DELTA = 0.10
WIDTH_CAP = 0.50  # mirrors engine cap on active vol-tier width


@dataclass
class StopParams:
    enabled: bool = False
    width_mult: float = 1.0
    use_vix_widen: bool = True
    method: str = "vol_tier"  # "vol_tier" | "atr"


# Variant table: (label, StopParams)
VARIANTS = [
    ("V_DISABLE",      StopParams(enabled=False)),
    ("V_BASELINE",     StopParams(enabled=True, width_mult=1.00, use_vix_widen=True,  method="vol_tier")),
    ("V_WIDER",        StopParams(enabled=True, width_mult=1.20, use_vix_widen=True,  method="vol_tier")),
    ("V_TIGHTER",      StopParams(enabled=True, width_mult=0.85, use_vix_widen=True,  method="vol_tier")),
    ("V_ATR",          StopParams(enabled=True, width_mult=1.00, use_vix_widen=True,  method="atr")),
    ("V_NO_VIX_WIDEN", StopParams(enabled=True, width_mult=1.00, use_vix_widen=False, method="vol_tier")),
]


# ── Data loading (once, shared across variants) ─────────────────────────────

def _retry_fetch_history(ticker: str, start: str, end: str, retries: int = 3):
    import yfinance as yf
    for attempt in range(retries):
        try:
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            log.debug("fetch %s attempt %d failed: %s", ticker, attempt + 1, e)
        time.sleep(1.0 * (attempt + 1))
    return None


def _load_vix(start: str, end: str, ref_index: pd.DatetimeIndex) -> Optional[pd.Series]:
    df = _retry_fetch_history("^VIX", start, end)
    if df is None:
        return None
    vix_close = df["Close"]
    ref_dates = ref_index.normalize().tz_localize(None)
    vix_dates = vix_close.index.normalize().tz_localize(None)
    vix_tz_free = pd.Series(vix_close.values, index=vix_dates)
    vix_aligned = vix_tz_free.reindex(ref_dates).ffill()
    return pd.Series(vix_aligned.values, index=ref_index)


def _build_atr_width_lookup(tickers: list[str], start: str, end: str,
                            ref_index: pd.DatetimeIndex) -> dict:
    """Precompute raw ATR-based stop-width fraction per (ticker, iso_date).

    Raw = clip(ATR_MULT * ATR14 / close, [5%,25%]) — NO VIX widening (the harness
    applies vix_mult + width_mult uniformly on top, so V_ATR is comparable to the
    vol-tier variants). Pull OHLC with a 60d warmup before `start` so ATR is valid
    from day one of the window.
    """
    lookup: dict = {}
    warmup_start = (datetime.fromisoformat(start) - timedelta(days=90)).strftime("%Y-%m-%d")
    ref_dates = ref_index.normalize().tz_localize(None)
    for tk in tickers:
        df = _retry_fetch_history(tk, warmup_start, end)
        if df is None or len(df) < ATR_DEFAULT_PERIOD_PLUS:
            continue
        df = df.copy()
        df.index = pd.DatetimeIndex(df.index).tz_localize(None)
        closes = df["Close"]
        # Rolling ATR width fraction at each date in the OHLC series
        for j in range(ATR_DEFAULT_PERIOD_PLUS, len(df)):
            window = df.iloc[: j + 1]
            atr = compute_atr(window)
            if atr is None:
                continue
            price = float(closes.iloc[j])
            if price <= 0:
                continue
            raw_pct = (ATR_DEFAULT_MULTIPLIER * atr) / price * 100.0
            frac = max(ATR_MIN_WIDTH_PCT, min(ATR_MAX_WIDTH_PCT, raw_pct)) / 100.0
            lookup[(tk, df.index[j].date().isoformat())] = frac
    return lookup


ATR_DEFAULT_PERIOD_PLUS = 16  # 14 + 1 prev_close + buffer


# ── Trailing-stop width ─────────────────────────────────────────────────────

def _vol_tier_base(prices_tk: pd.Series, i: int) -> float:
    rets = prices_tk.iloc[max(0, i - 30): i + 1].pct_change().dropna()
    dv = float(rets.std() * 100) if len(rets) >= 5 else 2.5
    return _trail_for_volatility(dv)


def _stop_width_frac(prices_tk: pd.Series, i: int, vix_val: float,
                     sp: StopParams, atr_lookup: dict, tk: str, date_iso: str) -> float:
    base = None
    if sp.method == "atr" and atr_lookup:
        base = atr_lookup.get((tk, date_iso))
    if base is None:
        base = _vol_tier_base(prices_tk, i)
    mult = 1.0
    if sp.use_vix_widen and vix_val is not None and not pd.isna(vix_val):
        _, mult = compute_vix_regime(float(vix_val))
    width = base * mult * sp.width_mult
    return min(width, WIDTH_CAP)


# ── Walk-forward with optional trailing-stop exit ───────────────────────────

def run_with_stops(config: BacktestConfig, sp: StopParams,
                   prices: pd.DataFrame, vix: Optional[pd.Series],
                   inst_score_lookup: dict, atr_lookup: dict) -> dict:
    """Re-implements run_strategy_backtest's loop (default-ON paths only:
    recovery, real inst_score, crash/earnings/etf gates, regime costs, cash
    buffer overlay) and adds a DAILY trailing-stop exit when sp.enabled.

    Returns {equity, trades, metrics, n_stops, stop_pnls}.
    """
    spy = prices["SPY"]
    universe_prices = prices[[t for t in config.universe if t in prices.columns]]

    dates = prices.index
    cash = config.initial_capital
    positions: dict[str, float] = {}
    entry_dates: dict[str, str] = {}
    entry_fill_price: dict[str, float] = {}      # for loss-when-stopped
    peak_since_entry: dict[str, float] = {}      # trailing-stop peak
    equity_curve = []
    trades: list[TradeRecord] = []
    recovery_end_date: Optional[datetime] = None

    stop_pnls: list[float] = []  # realized return on each stop exit

    rebalance_days = _rebalance_indices(dates, config.rebalance_frequency)

    def _sell(tk: str, px: float, d, reason: str):
        nonlocal cash
        shares = positions.pop(tk)
        _sl, _sp_, _comm = _effective_costs(config, d)
        sell_fill = px * (1 - _sl / 10_000)
        gross = shares * sell_fill
        net = gross * (1 - _sp_ / 10000) - _comm
        cash += max(0.0, net)
        trades.append(TradeRecord(
            date=d.date().isoformat(), ticker=tk, action="SELL",
            shares=shares, price=sell_fill, dollars=gross, reason=reason,
        ))
        return sell_fill

    def _cleanup(tk: str):
        entry_dates.pop(tk, None)
        entry_fill_price.pop(tk, None)
        peak_since_entry.pop(tk, None)

    for i, d in enumerate(dates):
        # Mark to market
        portfolio_value = cash
        for tk, sh in list(positions.items()):
            if tk in prices.columns and not pd.isna(prices[tk].iloc[i]):
                portfolio_value += sh * float(prices[tk].iloc[i])
        equity_curve.append((d, portfolio_value))

        # ── DAILY trailing-stop check (exp178) — runs every day, not just rebalance
        if sp.enabled and i >= 30:
            vix_val = float(vix.iloc[i]) if (vix is not None and not pd.isna(vix.iloc[i])) else None
            for tk in list(positions.keys()):
                if tk not in prices.columns or pd.isna(prices[tk].iloc[i]):
                    continue
                px = float(prices[tk].iloc[i])
                pk = max(peak_since_entry.get(tk, px), px)
                peak_since_entry[tk] = pk
                width = _stop_width_frac(prices[tk], i, vix_val, sp, atr_lookup,
                                         tk, d.date().isoformat())
                stop = pk * (1 - width)
                if px <= stop:
                    entry_px = entry_fill_price.get(tk, px)
                    sell_fill = _sell(tk, px, d, "trailing_stop")
                    if entry_px > 0:
                        stop_pnls.append((sell_fill - entry_px) / entry_px)
                    _cleanup(tk)

        if i not in rebalance_days:
            continue
        if i < 200:
            continue

        # Recovery-mode state machine
        in_recovery = False
        if config.enable_recovery_mode and vix is not None:
            if i >= 90:
                spy_window = spy.iloc[max(0, i - 90): i + 1]
                spy_peak = float(spy_window.max())
                spy_now = float(spy.iloc[i])
                spy_dd = (spy_now - spy_peak) / spy_peak
                vix_now = float(vix.iloc[i]) if not pd.isna(vix.iloc[i]) else 0.0
                vix_5d_ago = float(vix.iloc[i - 5]) if (i >= 5 and not pd.isna(vix.iloc[i - 5])) else vix_now
                vix_delta = vix_now - vix_5d_ago
                triggered = (
                    spy_dd <= config.recovery_trigger_spy_dd
                    and vix_delta >= config.recovery_trigger_vix_delta_5d
                )
                if triggered and recovery_end_date is None:
                    recovery_end_date = d.to_pydatetime() + timedelta(days=config.recovery_duration_days)
            if recovery_end_date is not None:
                if d.to_pydatetime() <= recovery_end_date:
                    in_recovery = True
                else:
                    recovery_end_date = None

        # Score universe
        scored = []
        crash_score = _trailing_crash_proxy(spy, i)
        for tk in universe_prices.columns:
            if tk not in prices.columns:
                continue
            tk_prices = prices[tk]
            if pd.isna(tk_prices.iloc[i]):
                continue
            composite = _trailing_composite_proxy(tk_prices, i)
            ml_prob = _trailing_ml_proxy(tk_prices, i)
            if config.enable_real_inst_score:
                inst_score = inst_score_lookup.get((tk, d.date().isoformat()), 0.0)
            else:
                inst_score = 0.0
            effective_inst_threshold = (
                config.recovery_inst_threshold if in_recovery else None
            )
            sig, reason = _replay_buy_decision(
                ticker=tk,
                price_features={"price": float(tk_prices.iloc[i])},
                composite_score=composite,
                inst_score=inst_score,
                crash_score=crash_score,
                days_to_earnings=None,
                ml_prob=ml_prob,
                config=config,
                effective_inst_threshold=effective_inst_threshold,
                bypass_crash_filter=(in_recovery and config.recovery_bypass_crash_filter),
                pead_supports_buy_flag=None,
            )
            scored.append({
                "ticker": tk, "signal": sig, "reason": reason,
                "composite": composite, "ml_prob": ml_prob,
                "inst_score": float(inst_score),
                "price": float(tk_prices.iloc[i]),
            })

        # SELL exits (signal-flip or 90d time exit)
        for tk in list(positions.keys()):
            held_signal = next((s for s in scored if s["ticker"] == tk), None)
            should_exit = False
            exit_reason = ""
            if held_signal and held_signal["signal"] != "BUY":
                should_exit = True
                exit_reason = held_signal["reason"]
            else:
                entry = entry_dates.get(tk)
                if entry:
                    days_held = (d.date() - datetime.fromisoformat(entry).date()).days
                    if days_held > 90:
                        should_exit = True
                        exit_reason = "time_exit_90d"
            if should_exit and held_signal:
                _sell(tk, held_signal["price"], d, exit_reason)
                _cleanup(tk)

        # BUY new positions
        candidates = [s for s in scored if s["signal"] == "BUY" and s["ticker"] not in positions]
        candidates.sort(key=lambda x: -x["composite"])
        slots_open = config.max_positions - len(positions)
        effective_position_size = (
            config.recovery_position_size_pct if in_recovery else config.position_size_pct
        )
        picked = candidates[:slots_open]
        for c in picked:
            size_pct = effective_position_size
            target_dollars = portfolio_value * size_pct
            if target_dollars > cash * 0.95:
                target_dollars = cash * 0.95
            if target_dollars < 100:
                continue
            _sl, _sp_, _comm = _effective_costs(config, d)
            buy_fill = c["price"] * (1 + _sl / 10_000)
            shares = target_dollars / buy_fill
            cost = shares * buy_fill * (1 + _sp_ / 10000) + _comm
            if cost > cash:
                continue
            cash -= cost
            positions[c["ticker"]] = positions.get(c["ticker"], 0) + shares
            entry_dates[c["ticker"]] = d.date().isoformat()
            entry_fill_price[c["ticker"]] = buy_fill
            peak_since_entry[c["ticker"]] = buy_fill
            trades.append(TradeRecord(
                date=d.date().isoformat(), ticker=c["ticker"], action="BUY",
                shares=shares, price=buy_fill, dollars=cost, reason=c["reason"],
            ))

    equity_series = pd.Series({d: v for d, v in equity_curve}).sort_index()

    # Cash-buffer overlay (applied post-loop, mirrors engine V3/V4 stacking)
    if config.cash_buffer_enabled:
        equity_series = _apply_cash_buffer_overlay(
            equity_series=equity_series, spy_prices=spy, vix=vix, config=config,
        )

    metrics = compute_metrics(equity_series, trades, config.initial_capital)
    return {
        "equity": equity_series,
        "trades": trades,
        "metrics": metrics,
        "n_stops": len(stop_pnls),
        "stop_pnls": stop_pnls,
    }


# ── SPY-beat years (mirror exp158) ──────────────────────────────────────────

def _spy_beat_years(eq: pd.Series, spy_prices: pd.Series) -> tuple[int, int]:
    years = sorted({d.year for d in eq.index})
    beats = compared = 0
    for y in years:
        yr_eq = eq[eq.index.year == y]
        yr_spy = spy_prices[spy_prices.index.year == y]
        if len(yr_eq) < 2 or len(yr_spy) < 2:
            continue
        strat_ret = float(yr_eq.iloc[-1] / yr_eq.iloc[0] - 1)
        spy_ret = float(yr_spy.iloc[-1] / yr_spy.iloc[0] - 1)
        compared += 1
        if strat_ret > spy_ret:
            beats += 1
    return beats, compared


def _make_config(window: tuple[str, str], label: str) -> BacktestConfig:
    start, end = window
    return BacktestConfig(
        start_date=start, end_date=end, universe=UNIVERSE,
        initial_capital=100_000.0, rebalance_frequency="weekly",
        cash_buffer_enabled=True, vix_threshold=18.0, cash_buffer_mode="graduated",
        enable_composite_gate=False, enable_ml_confirm=False,
        enable_real_inst_score=True, inst_supports_buy_threshold=0.03,
        enable_recovery_mode=True, cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0, transaction_cost_bps=5.0, commission_per_trade=0.0,
        label=label,
    )


def _git_commit(msg: str) -> None:
    try:
        subprocess.run(["git", "add", "exp178_stop_retune.py",
                        "output/exp178_results.json", "output/exp178_findings.md"],
                       check=False, cwd=ROOT)
        subprocess.run(["git", "commit", "-m", msg], check=False, cwd=ROOT)
    except Exception as e:
        log.warning("git commit failed: %s", e)


def main() -> int:
    start, end = WINDOW_W6
    log.info("=== exp178: loading shared data for W6 %s->%s ===", start, end)

    # Load shared price panel via the engine's own loader (parity-faithful)
    benchmark_tickers = ["SPY", "VTI", "BND"]
    all_tickers = sorted(set(UNIVERSE + benchmark_tickers))
    prices = _load_price_panel(all_tickers, start, end)
    if prices.empty or "SPY" not in prices.columns:
        log.error("price panel load failed")
        return 1
    spy = prices["SPY"]

    vix = _load_vix(start, end, prices.index)
    log.info("VIX loaded: %s", "yes" if vix is not None else "NO")

    from inst_score_lookup import compute_inst_score_history
    inst_score_lookup = compute_inst_score_history(
        tickers=list(UNIVERSE), start_date=start, end_date=end,
    )
    log.info("inst_score lookup entries: %d", len(inst_score_lookup))

    log.info("Building ATR width lookup (OHLC fetch, may take a minute)...")
    atr_lookup = _build_atr_width_lookup(UNIVERSE, start, end, prices.index)
    log.info("ATR lookup entries: %d", len(atr_lookup))

    summary = {
        "experiment": "exp178",
        "generated": datetime.now().isoformat(),
        "window": "W6", "window_dates": list(WINDOW_W6),
        "universe": UNIVERSE, "universe_size": len(UNIVERSE),
        "config": "graduated cash buffer + regime_conditioned costs + recovery",
        "deploy_delta": DEPLOY_DELTA,
        "results": {},
        "parity": {},
    }

    # ── Parity check: V_DISABLE harness vs real engine ──
    log.info("=== PARITY: real run_strategy_backtest vs harness V_DISABLE ===")
    cfg = _make_config(WINDOW_W6, "exp178_parity")
    try:
        real = run_strategy_backtest(cfg)
        real_sharpe = float(real.metrics.get("sharpe", float("nan")))
        real_final = float(real.equity_curve.iloc[-1])
    except Exception as e:
        log.error("real engine run failed: %s\n%s", e, traceback.format_exc())
        real_sharpe, real_final = float("nan"), float("nan")

    harness_disable = run_with_stops(
        _make_config(WINDOW_W6, "exp178_V_DISABLE_parity"),
        StopParams(enabled=False), prices, vix, inst_score_lookup, atr_lookup,
    )
    h_sharpe = float(harness_disable["metrics"].get("sharpe", float("nan")))
    h_final = float(harness_disable["equity"].iloc[-1])
    sharpe_gap = abs(real_sharpe - h_sharpe)
    final_gap_pct = abs(real_final - h_final) / real_final * 100 if real_final else float("nan")
    summary["parity"] = {
        "real_sharpe": round(real_sharpe, 4), "harness_sharpe": round(h_sharpe, 4),
        "sharpe_abs_gap": round(sharpe_gap, 4),
        "real_final_equity": round(real_final, 2), "harness_final_equity": round(h_final, 2),
        "final_equity_gap_pct": round(final_gap_pct, 4),
        "pass": bool(sharpe_gap < 0.05 and (final_gap_pct < 1.0 if final_gap_pct == final_gap_pct else False)),
    }
    log.info("PARITY: real Sharpe=%.4f harness=%.4f gap=%.4f | final gap=%.3f%% | pass=%s",
             real_sharpe, h_sharpe, sharpe_gap, final_gap_pct, summary["parity"]["pass"])

    # ── Run all variants ──
    for label, sp in VARIANTS:
        log.info("=== variant %s (enabled=%s mult=%.2f vix_widen=%s method=%s) ===",
                 label, sp.enabled, sp.width_mult, sp.use_vix_widen, sp.method)
        t0 = time.time()
        try:
            res = run_with_stops(
                _make_config(WINDOW_W6, f"exp178_{label}"),
                sp, prices, vix, inst_score_lookup, atr_lookup,
            )
            m = dict(res["metrics"])
            beats, compared = _spy_beat_years(res["equity"], spy)
            pnls = res["stop_pnls"]
            losses = [p for p in pnls if p < 0]
            row = {
                "sharpe": round(float(m.get("sharpe", 0)), 4),
                "cagr": round(float(m.get("cagr", 0)), 4),
                "max_drawdown": round(float(m.get("max_drawdown", 0)), 4),
                "total_return": round(float(m.get("total_return", 0)), 4),
                "n_stops_triggered": res["n_stops"],
                "avg_pnl_when_stopped": round(sum(pnls) / len(pnls), 4) if pnls else None,
                "avg_loss_when_stopped": round(sum(losses) / len(losses), 4) if losses else None,
                "n_trades": len(res["trades"]),
                "spy_beat_years": beats, "total_years_compared": compared,
                "elapsed_sec": round(time.time() - t0, 1),
                "params": {"enabled": sp.enabled, "width_mult": sp.width_mult,
                           "use_vix_widen": sp.use_vix_widen, "method": sp.method},
            }
            summary["results"][label] = row
            log.info("%s: Sharpe=%.3f CAGR=%.2f%% MaxDD=%.2f%% stops=%d (%.0fs)",
                     label, row["sharpe"], row["cagr"] * 100, row["max_drawdown"] * 100,
                     row["n_stops_triggered"], row["elapsed_sec"])
        except Exception as e:
            log.error("%s FAILED: %s\n%s", label, e, traceback.format_exc())
            summary["results"][label] = {"status": "error", "error": str(e)}
        # Checkpoint-commit per variant
        (OUT / "exp178_results.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8")
        _git_commit(f"exp178 checkpoint: variant {label} done")

    _write_findings(summary)
    (OUT / "exp178_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return 0


def _verdict(summary: dict) -> dict:
    """Decide winner. Two comparisons:
      A) Does ANY stop variant beat V_DISABLE (does adding stops help at all)?
      B) Among stop variants, does any beat V_BASELINE by >= 0.10 Sharpe w/o worse DD?
    """
    r = summary["results"]

    def g(label, key):
        v = r.get(label, {})
        return v.get(key) if isinstance(v, dict) else None

    disable_sharpe = g("V_DISABLE", "sharpe")
    baseline_sharpe = g("V_BASELINE", "sharpe")
    disable_dd = g("V_DISABLE", "max_drawdown")
    baseline_dd = g("V_BASELINE", "max_drawdown")

    # Best stop variant by Sharpe
    stop_labels = [l for l, _ in VARIANTS if l != "V_DISABLE"]
    best_stop = None
    best_sharpe = -1e9
    for l in stop_labels:
        s = g(l, "sharpe")
        if s is not None and s > best_sharpe:
            best_sharpe = s
            best_stop = l

    survives_vs_baseline = []
    for l in stop_labels:
        s = g(l, "sharpe")
        dd = g(l, "max_drawdown")
        if s is None or baseline_sharpe is None or dd is None or baseline_dd is None:
            continue
        # MaxDD is negative; "not worse" => dd >= baseline_dd (closer to 0 or equal)
        if s >= baseline_sharpe + DEPLOY_DELTA and dd >= baseline_dd - 1e-9:
            survives_vs_baseline.append(l)

    # Does adding stops help vs no-stops baseline at all?
    adding_stops_helps = (
        best_stop is not None and disable_sharpe is not None
        and best_sharpe >= disable_sharpe + DEPLOY_DELTA
    )

    return {
        "disable_sharpe": disable_sharpe,
        "baseline_sharpe": baseline_sharpe,
        "best_stop_variant": best_stop,
        "best_stop_sharpe": round(best_sharpe, 4) if best_stop else None,
        "survives_vs_baseline": survives_vs_baseline,
        "adding_stops_helps_vs_disable": adding_stops_helps,
        "flag_exp178a_w3_oos": adding_stops_helps,
    }


def _write_findings(summary: dict) -> None:
    v = _verdict(summary)
    summary["verdict"] = v
    r = summary["results"]
    p = summary["parity"]

    lines = [
        "# exp178 — V4 trailing-stop width retune",
        "",
        f"**Generated**: {summary['generated']}",
        f"**Window**: W6 {summary['window_dates'][0]} → {summary['window_dates'][1]}",
        f"**Universe** ({summary['universe_size']}): {', '.join(summary['universe'])}",
        f"**Config**: {summary['config']}",
        "",
        "## Premise (important)",
        "",
        "The backtest engine has **never** modeled trailing stops — V2/V3/V4 headline",
        "Sharpes were produced with signal-flip + 90d time-exit only. `trailing_stops.py`",
        "is a live dashboard aid, not part of the backtested strategy. So this experiment",
        "asks: **does adding a trailing-stop exit to the V4 backtest help, and at what",
        "width?** `V_DISABLE` is therefore the TRUE current-V4 baseline (no stops); every",
        "other variant adds a daily trailing-stop exit.",
        "",
        "This ran as a standalone harness (not an engine edit) because strategy_backtest.py",
        "was being concurrently edited by another worker (exp183 velocity-exit). A parity",
        "check validates the harness against the real engine.",
        "",
        "## Parity check (harness V_DISABLE vs real run_strategy_backtest)",
        "",
        f"- real engine Sharpe: **{p.get('real_sharpe')}**, harness V_DISABLE Sharpe: **{p.get('harness_sharpe')}**",
        f"- |Sharpe gap| = {p.get('sharpe_abs_gap')}, final-equity gap = {p.get('final_equity_gap_pct')}%",
        f"- **PARITY {'PASS' if p.get('pass') else 'FAIL — interpret with caution'}**",
        "",
        "## Results",
        "",
        "| Variant | Sharpe | CAGR | MaxDD | #Stops | AvgLoss@Stop | #Trades | SPY beats |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, _ in VARIANTS:
        row = r.get(label, {})
        if not isinstance(row, dict) or "sharpe" not in row:
            lines.append(f"| {label} | ERROR | | | | | | |")
            continue
        avg_loss = row.get("avg_loss_when_stopped")
        lines.append(
            f"| {label} | {row['sharpe']:.3f} | {row['cagr']*100:.2f}% | "
            f"{row['max_drawdown']*100:.2f}% | {row['n_stops_triggered']} | "
            f"{(avg_loss*100):.2f}% | {row['n_trades']} | "
            f"{row.get('spy_beat_years')}/{row.get('total_years_compared')} |"
            if avg_loss is not None else
            f"| {label} | {row['sharpe']:.3f} | {row['cagr']*100:.2f}% | "
            f"{row['max_drawdown']*100:.2f}% | {row['n_stops_triggered']} | n/a | "
            f"{row['n_trades']} | {row.get('spy_beat_years')}/{row.get('total_years_compared')} |"
        )

    lines += [
        "",
        "## Double-counting analysis",
        "",
        "Hypothesis: the V4 graduated cash-buffer already reduces equity exposure as VIX",
        "rises, so the trailing-stop's VIX>22 *widening* (1.25x) may be redundant — or even",
        "harmful, since wider stops in high-VIX regimes give back more before exiting while",
        "the cash-buffer is simultaneously de-risking. `V_NO_VIX_WIDEN` removes the VIX",
        "widening to test this directly.",
        "",
    ]
    bw = r.get("V_BASELINE", {})
    nv = r.get("V_NO_VIX_WIDEN", {})
    if isinstance(bw, dict) and isinstance(nv, dict) and "sharpe" in bw and "sharpe" in nv:
        delta = nv["sharpe"] - bw["sharpe"]
        verdict_dc = "CONFIRMED" if delta >= DEPLOY_DELTA else ("refuted" if delta <= 0 else "inconclusive")
        lines += [
            f"- V_NO_VIX_WIDEN Sharpe {nv['sharpe']:.3f} vs V_BASELINE {bw['sharpe']:.3f} "
            f"(Δ {delta:+.3f})",
            f"- Double-counting verdict: **{verdict_dc}** "
            f"(CONFIRMED if removing VIX-widen lifts Sharpe by ≥ {DEPLOY_DELTA}).",
            "",
        ]
    else:
        verdict_dc = "n/a"

    lines += [
        "## Verdict",
        "",
        f"- V_DISABLE (no stops) Sharpe: **{v['disable_sharpe']}**",
        f"- V_BASELINE (current stops) Sharpe: **{v['baseline_sharpe']}**",
        f"- Best stop variant: **{v['best_stop_variant']}** (Sharpe {v['best_stop_sharpe']})",
        f"- Stop variants beating V_BASELINE by ≥{DEPLOY_DELTA} w/o worse DD: "
        f"**{v['survives_vs_baseline'] or 'none'}**",
        f"- Does adding stops beat the no-stop V4 baseline by ≥{DEPLOY_DELTA}? "
        f"**{'YES' if v['adding_stops_helps_vs_disable'] else 'NO'}**",
        "",
    ]
    if v["adding_stops_helps_vs_disable"]:
        lines += [
            "### **POSITIVE — flag W3 OOS as exp178a**",
            "",
            f"The winner ({v['best_stop_variant']}) beats the no-stop V4 baseline. Per the",
            "reliability-first standard, this in-sample (W6) result MUST be OOS-validated on",
            "W3 (2019-04→2022-04) before any promotion. Do NOT wire trailing stops into the",
            "engine until exp178a confirms.",
        ]
    else:
        lines += [
            "### **NO-SHIP — adding trailing stops does not help V4**",
            "",
            "No stop variant beats the no-stop V4 baseline by the required margin. The",
            "graduated cash-buffer alone provides sufficient downside management on W6;",
            "layering a trailing-stop exit on top adds turnover/whipsaw cost without a",
            "Sharpe benefit. Keep the backtested strategy stop-free. (Dashboard trailing",
            "stops remain a useful operational aid; this only concerns the backtested logic.)",
        ]

    lines += [
        "",
        "## Caveats",
        "- Standalone harness re-implements the engine loop; trust only if parity PASSED.",
        "- yfinance-only universe (survivorship bias).",
        "- Stops checked daily at close (no intraday fills); realistic for EOD execution.",
        "- ATR widths use close-adjusted OHLC; corporate-action gaps may inflate early ATR.",
    ]

    (OUT / "exp178_findings.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("findings written; verdict adding_stops_helps=%s best=%s",
             v["adding_stops_helps_vs_disable"], v["best_stop_variant"])


if __name__ == "__main__":
    raise SystemExit(main())
