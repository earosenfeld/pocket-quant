"""exp93: Donchian channel breakout trend-following.

Classic Turtle Trader rule: BUY when close > prior-N-day high. EXIT when close
falls below a trailing stop (or shorter Donchian low). Pure time-series signal
(per-ticker), no cross-sectional ranking, no fundamentals.

Variants:
  V1: N_in=20, N_out=10 (classic Turtle System 1, simplified to 5% trailing stop)
  V2: N_in=55, N_out=20 (slower Turtle System 2)
  V3: N_in=10, N_out=5  (faster)
  V4: V1 + volume confirmation (entry-day vol > 1.5x 20d avg)
  V5: V1 with vol-targeted sizing (target 15% annualized per name)

Window: 2022-04-01 -> 2025-04-01 (W6 holdout). Universe: account tickers
(equities only, ETFs excluded from ranking but used as benchmarks).
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from ticker_utils import is_tradeable_symbol

OUT_DIR = Path("output")
START = "2020-06-01"  # buffer for 200d SMA / 55d Donchian + 20d vol
END = "2025-04-01"
HOLDOUT_START = "2022-04-01"
SLIPPAGE_BPS = 3.0
RF_ANNUAL = 0.03
TRADING_DAYS = 252
MAX_CONCURRENT = 10
STOP_PCT = 0.05  # 5% trailing stop from highest-high-since-entry


def load_universe() -> list[str]:
    with open("universe.yaml") as f:
        u = yaml.safe_load(f)
    tickers: set[str] = set()
    for acc in (u.get("accounts") or {}).values():
        for t in (acc.get("tickers") or []):
            tickers.add(t)
        for t in (acc.get("current_holdings") or []):
            tickers.add(t)
    out = [t for t in tickers if is_tradeable_symbol(t)]
    etf_skip = {"SPY", "QQQ", "VOO", "VTI", "VGT", "SCHD", "SCHG", "BND", "EDV", "ARKK", "EEM"}
    out = [t for t in out if t not in etf_skip]
    return sorted(out)


def fetch_data(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    syms = list(set(tickers + ["SPY", "BND"]))
    print(f"Fetching {len(syms)} tickers (close + high + volume)...")
    df = yf.download(syms, start=START, end=END, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"].copy()
        high = df["High"].copy()
        vol = df["Volume"].copy()
    else:
        close = df[["Close"]].copy(); close.columns = syms
        high = df[["High"]].copy(); high.columns = syms
        vol = df[["Volume"]].copy(); vol.columns = syms
    close = close.dropna(how="all")
    holdout = close.loc[HOLDOUT_START:]
    coverage = holdout.notna().mean()
    keep = coverage[coverage >= 0.80].index.tolist()
    print(f"  kept {len(keep)} / {len(syms)} with >=80% coverage")
    return close[keep], high[keep], vol[keep]


def perf_metrics(returns: pd.Series, name: str) -> dict:
    r = returns.dropna()
    if len(r) < 2:
        return {"name": name, "sharpe": float("nan"), "cagr": float("nan"), "max_dd": float("nan"), "n_days": len(r)}
    ann_ret = r.mean() * TRADING_DAYS
    ann_vol = r.std() * math.sqrt(TRADING_DAYS)
    sharpe = (ann_ret - RF_ANNUAL) / ann_vol if ann_vol > 0 else float("nan")
    cum = (1 + r).cumprod()
    n_years = len(r) / TRADING_DAYS
    cagr = cum.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else float("nan")
    peak = cum.cummax()
    dd = (cum / peak - 1).min()
    return {
        "name": name,
        "sharpe": round(float(sharpe), 3),
        "cagr": round(float(cagr), 4),
        "vol": round(float(ann_vol), 4),
        "max_dd": round(float(dd), 4),
        "n_days": int(len(r)),
    }


def backtest_donchian(
    close: pd.DataFrame,
    high: pd.DataFrame,
    vol: pd.DataFrame,
    n_in: int,
    n_out: int,
    stop_pct: float = STOP_PCT,
    require_volume: bool = False,
    vol_target: bool = False,
    slippage_bps: float = SLIPPAGE_BPS,
) -> tuple[pd.Series, dict]:
    """Run breakout strategy. Returns daily portfolio returns + stats.

    Logic per day t (no lookahead):
      - prior_high = high[t-n_in : t-1].max() (i.e. excludes today)
      - if not in position and close[t] > prior_high AND
        (open slot) AND (volume confirmed if required) -> ENTER at close[t]
      - if in position:
          trailing_peak = max(high[entry..t])
          if close[t] < trailing_peak * (1 - stop_pct) -> EXIT at close[t]
          OR if close[t] < low_n_out[t-1] -> EXIT (Donchian exit channel)
      Position size: equal-weight 1/MAX_CONCURRENT (or vol-targeted)
    """
    holdout_idx = close.loc[HOLDOUT_START:].index
    tickers = close.columns.tolist()

    # Pre-compute: prior-N-day rolling high (shifted by 1 to exclude today)
    prior_high_in = high.rolling(n_in, min_periods=n_in).max().shift(1)
    prior_low_out = close.rolling(n_out, min_periods=n_out).min().shift(1)
    vol_avg = vol.rolling(20, min_periods=10).mean()
    # 20d annualized vol per ticker (for vol-target sizing)
    daily_ret = close.pct_change()
    vol_20d_ann = daily_ret.rolling(20).std() * math.sqrt(TRADING_DAYS)

    # State per ticker
    in_pos: dict[str, dict] = {}  # ticker -> {entry_idx, entry_px, peak, weight}
    trades: list[dict] = []

    portfolio_returns = pd.Series(0.0, index=holdout_idx)

    for t_idx, t in enumerate(holdout_idx):
        # 1) compute today's return on positions held at start of day
        day_ret = 0.0
        for tk, st in list(in_pos.items()):
            if tk not in close.columns:
                continue
            prev_t = holdout_idx[t_idx - 1] if t_idx > 0 else t
            try:
                px_t = close.at[t, tk]
                px_prev = close.at[prev_t, tk]
                if pd.notna(px_t) and pd.notna(px_prev) and px_prev > 0:
                    r = (px_t / px_prev) - 1.0
                    day_ret += st["weight"] * r
                # update peak using today's high
                hi_t = high.at[t, tk] if tk in high.columns else px_t
                if pd.notna(hi_t):
                    st["peak"] = max(st["peak"], float(hi_t))
            except KeyError:
                pass

        # 2) check exits at close
        exits_today = []
        for tk, st in list(in_pos.items()):
            try:
                px_t = float(close.at[t, tk])
            except (KeyError, ValueError, TypeError):
                continue
            if pd.isna(px_t):
                continue
            trail_stop = st["peak"] * (1 - stop_pct)
            donchian_low = prior_low_out.at[t, tk] if tk in prior_low_out.columns else float("nan")
            do_exit = False
            reason = ""
            if px_t < trail_stop:
                do_exit = True; reason = "trail_stop"
            elif pd.notna(donchian_low) and px_t < float(donchian_low):
                do_exit = True; reason = "donchian_exit"
            if do_exit:
                # slippage on exit
                day_ret -= st["weight"] * (slippage_bps / 10000)
                trades.append({
                    "ticker": tk,
                    "entry_date": str(st["entry_date"].date()),
                    "exit_date": str(t.date()),
                    "entry_px": st["entry_px"],
                    "exit_px": px_t,
                    "ret": (px_t / st["entry_px"]) - 1.0,
                    "hold_days": (t - st["entry_date"]).days,
                    "reason": reason,
                })
                exits_today.append(tk)
        for tk in exits_today:
            del in_pos[tk]

        # 3) check entries at close
        n_open = MAX_CONCURRENT - len(in_pos)
        if n_open > 0:
            candidates = []
            for tk in tickers:
                if tk in in_pos:
                    continue
                try:
                    px_t = float(close.at[t, tk])
                    ph = prior_high_in.at[t, tk]
                except (KeyError, ValueError, TypeError):
                    continue
                if pd.isna(px_t) or pd.isna(ph):
                    continue
                if px_t <= float(ph):
                    continue
                if require_volume:
                    try:
                        v_t = float(vol.at[t, tk])
                        v_avg = float(vol_avg.at[t, tk])
                        if pd.isna(v_t) or pd.isna(v_avg) or v_t < 1.5 * v_avg:
                            continue
                    except (KeyError, ValueError, TypeError):
                        continue
                # strength: % above prior_high
                strength = (px_t / float(ph)) - 1.0
                candidates.append((tk, px_t, strength))
            # take strongest breakouts up to n_open
            candidates.sort(key=lambda x: -x[2])
            for tk, px_t, _ in candidates[:n_open]:
                # sizing
                if vol_target:
                    sigma = vol_20d_ann.at[t, tk] if tk in vol_20d_ann.columns else float("nan")
                    if pd.isna(sigma) or sigma <= 0:
                        weight = 1.0 / MAX_CONCURRENT
                    else:
                        weight = min(1.0 / MAX_CONCURRENT, 0.15 / float(sigma) / MAX_CONCURRENT)
                else:
                    weight = 1.0 / MAX_CONCURRENT
                # slippage on entry
                day_ret -= weight * (slippage_bps / 10000)
                in_pos[tk] = {
                    "entry_date": t,
                    "entry_px": px_t,
                    "peak": px_t,
                    "weight": weight,
                }

        portfolio_returns.at[t] = day_ret

    # Stats
    n_trades = len(trades)
    n_winners = sum(1 for tr in trades if tr["ret"] > 0)
    avg_hold = float(np.mean([tr["hold_days"] for tr in trades])) if trades else 0.0
    # win-rate excluding immediate stop-outs (held < 3 days)
    longer_trades = [tr for tr in trades if tr["hold_days"] >= 3]
    longer_wins = sum(1 for tr in longer_trades if tr["ret"] > 0)
    extras = {
        "n_trades": n_trades,
        "win_rate_all": round(n_winners / n_trades, 3) if n_trades else 0.0,
        "win_rate_held_3d": round(longer_wins / len(longer_trades), 3) if longer_trades else 0.0,
        "avg_hold_days": round(avg_hold, 1),
        "n_immediate_stops": n_trades - len(longer_trades),
    }
    return portfolio_returns, extras


def backtest_buy_hold(close: pd.DataFrame, ticker: str) -> pd.Series:
    if ticker not in close.columns:
        return pd.Series(dtype=float)
    px = close.loc[HOLDOUT_START:, ticker].dropna()
    return px.pct_change().fillna(0)


def backtest_60_40(close: pd.DataFrame) -> pd.Series:
    if "SPY" not in close.columns or "BND" not in close.columns:
        return pd.Series(dtype=float)
    r_spy = close.loc[HOLDOUT_START:, "SPY"].pct_change().fillna(0)
    r_bnd = close.loc[HOLDOUT_START:, "BND"].pct_change().fillna(0)
    return 0.6 * r_spy + 0.4 * r_bnd


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tickers = load_universe()
    close, high, vol = fetch_data(tickers)
    # Drop SPY/BND from breakout universe but keep for benchmarks
    benchmark_close = close[["SPY", "BND"]] if "BND" in close.columns else close[["SPY"]]
    bt_universe = [c for c in close.columns if c not in ("SPY", "BND")]
    close_bt = close[bt_universe]
    high_bt = high[bt_universe]
    vol_bt = vol[bt_universe]
    print(f"Backtest universe: {len(bt_universe)} tickers")

    variants_cfg = [
        ("V1_donchian_20_10", 20, 10, False, False),
        ("V2_donchian_55_20", 55, 20, False, False),
        ("V3_donchian_10_5", 10, 5, False, False),
        ("V4_donchian_20_10_vol_confirm", 20, 10, True, False),
        ("V5_donchian_20_10_vol_target", 20, 10, False, True),
    ]
    variant_results = []
    variant_returns = {}
    for name, n_in, n_out, req_vol, vt in variants_cfg:
        print(f"\nRunning {name} (n_in={n_in}, n_out={n_out}, req_vol={req_vol}, vol_target={vt})...")
        rets, stats = backtest_donchian(close_bt, high_bt, vol_bt, n_in, n_out, STOP_PCT, req_vol, vt)
        m = perf_metrics(rets, name)
        m.update(stats)
        # net of 3bps (slippage already embedded); compute gross by adding back est cost
        m["sharpe_net_3bps"] = m["sharpe"]  # already net
        variant_results.append(m)
        variant_returns[name] = rets
        print(f"  Sharpe(net)={m['sharpe']}, CAGR={m['cagr']:.2%}, MaxDD={m['max_dd']:.2%}, trades={m['n_trades']}, win%={m['win_rate_held_3d']}")

    # Benchmarks
    spy_rets = backtest_buy_hold(benchmark_close, "SPY")
    bench_60_40 = backtest_60_40(benchmark_close)
    spy_m = perf_metrics(spy_rets, "SPY_buy_hold")
    sixty_m = perf_metrics(bench_60_40, "60_40_SPY_BND")
    print(f"\nSPY buy-hold:  Sharpe={spy_m['sharpe']}, CAGR={spy_m['cagr']:.2%}")
    print(f"60/40 SPY/BND: Sharpe={sixty_m['sharpe']}, CAGR={sixty_m['cagr']:.2%}")

    # Correlation: V1 returns to SPY
    best = sorted(variant_results, key=lambda d: d["sharpe"] if not math.isnan(d["sharpe"]) else -99, reverse=True)[0]
    best_name = best["name"]
    best_rets = variant_returns[best_name]
    common = best_rets.index.intersection(spy_rets.index)
    if len(common) > 30:
        corr_spy = float(best_rets.loc[common].corr(spy_rets.loc[common]))
    else:
        corr_spy = float("nan")

    # Inst_score baseline (W6 quoted): Sharpe 1.67, CAGR 21.6%, MaxDD -13.7%
    inst_baseline = {"sharpe": 1.67, "cagr": 0.216, "max_dd": -0.137, "source": "exp8/exp11 W6 quoted"}

    # Verdict
    standalone_ok = best["sharpe"] >= 1.2
    additive_ok = best["sharpe"] >= 1.0 and abs(corr_spy) < 0.5
    if standalone_ok:
        verdict = "SHIP_STANDALONE"
    elif additive_ok:
        verdict = "SHIP_ADDITIVE"
    elif best["sharpe"] < 0.5:
        verdict = "NO_SHIP"
    else:
        verdict = "NO_SHIP_MARGINAL"

    results = {
        "experiment": "exp93_donchian_breakouts",
        "date": datetime.utcnow().isoformat(),
        "window": {"start": HOLDOUT_START, "end": END},
        "universe_size": len(bt_universe),
        "universe": bt_universe,
        "slippage_bps_per_side": SLIPPAGE_BPS,
        "stop_pct": STOP_PCT,
        "max_concurrent": MAX_CONCURRENT,
        "variants": variant_results,
        "benchmarks": {
            "spy_buy_hold": spy_m,
            "60_40": sixty_m,
            "inst_score_w6_quoted": inst_baseline,
        },
        "best_variant": best_name,
        "best_sharpe": best["sharpe"],
        "best_corr_to_spy": round(corr_spy, 3) if not math.isnan(corr_spy) else None,
        "verdict": verdict,
    }
    with open(OUT_DIR / "exp93_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nWrote {OUT_DIR / 'exp93_results.json'}")

    # Findings markdown
    lines = []
    lines.append("# exp93: Donchian Channel Breakouts — Findings\n")
    lines.append(f"**Date:** {datetime.utcnow().date()}")
    lines.append(f"**Window:** {HOLDOUT_START} -> {END} (W6 holdout)")
    lines.append(f"**Universe:** {len(bt_universe)} account tickers (ETFs excluded)")
    lines.append(f"**Costs:** {SLIPPAGE_BPS} bps slippage/side, $0 commission")
    lines.append(f"**Stop:** {STOP_PCT*100:.0f}% trailing + Donchian exit channel")
    lines.append(f"**Max concurrent:** {MAX_CONCURRENT}\n")
    lines.append("## Variants\n")
    lines.append("| Variant | Sharpe (net) | CAGR | MaxDD | Trades | Win% (held >=3d) | Avg Hold (d) | Immediate Stops |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in variant_results:
        lines.append(
            f"| {m['name']} | {m['sharpe']} | {m['cagr']:.2%} | {m['max_dd']:.2%} | "
            f"{m['n_trades']} | {m['win_rate_held_3d']} | {m['avg_hold_days']} | {m['n_immediate_stops']} |"
        )
    lines.append("\n## Benchmarks\n")
    lines.append("| Strategy | Sharpe | CAGR | MaxDD |")
    lines.append("|---|---|---|---|")
    lines.append(f"| SPY buy-and-hold | {spy_m['sharpe']} | {spy_m['cagr']:.2%} | {spy_m['max_dd']:.2%} |")
    lines.append(f"| 60/40 SPY+BND | {sixty_m['sharpe']} | {sixty_m['cagr']:.2%} | {sixty_m['max_dd']:.2%} |")
    lines.append(f"| Inst_score W6 (quoted) | {inst_baseline['sharpe']} | {inst_baseline['cagr']:.1%} | {inst_baseline['max_dd']:.1%} |")
    lines.append(f"\nBest variant: **{best_name}** (Sharpe {best['sharpe']})")
    lines.append(f"Best-variant daily-return correlation to SPY: **{corr_spy:.3f}**\n")
    lines.append(f"## Verdict: **{verdict}**\n")
    lines.append("- Standalone (Sharpe >= 1.2): " + ("YES" if standalone_ok else "NO"))
    lines.append(f"- Additive (Sharpe >= 1.0 AND |corr| < 0.5): " + ("YES" if additive_ok else "NO"))
    lines.append(f"- Inst_score W6 baseline Sharpe: 1.67 (production gate)\n")
    lines.append("## Caveats\n")
    lines.append("- Single window (W6); no robustness across regimes.")
    lines.append("- ~40 single-name universe; classic Turtle ran on 20+ futures markets with much more diversification.")
    lines.append("- No ATR-based stops (used fixed % + Donchian channel exit).")
    lines.append("- 3 bps/side slippage; small-cap names (POET/SYRE/INO) likely undermodeled.")
    lines.append("- Equal-weight 1/10 position sizing; no leverage; cash drag when <10 positions open.")
    with open(OUT_DIR / "exp93_findings.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {OUT_DIR / 'exp93_findings.md'}")
    print(f"\nVerdict: {verdict} (best Sharpe {best['sharpe']})")


if __name__ == "__main__":
    main()
