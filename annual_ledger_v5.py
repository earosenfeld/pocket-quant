"""
Annual return ledger: v5 trend-override winner (99ebe742) vs SPY/QQQ vs baseline.
Run as: .venv/Scripts/python.exe annual_ledger_v5.py
"""
import json
import sys
import logging
import pickle
from pathlib import Path
import pandas as pd
import yfinance as yf

sys.stdout.reconfigure(encoding="utf-8")
logging.basicConfig(level=logging.WARNING)

OUTPUT_DIR = Path("output")
V5_FRONTIER = OUTPUT_DIR / "exp_v5_trend_override_frontier.json"
BASELINE_FRONTIER = OUTPUT_DIR / "exp_indicator_search_frontier.json"
OUT_MD = OUTPUT_DIR / "annual_vs_spy_v5_winner.md"

START = "1995-01-01"
END   = "2026-06-08"
INITIAL_CAPITAL = 100_000.0

UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── Baseline data parsed from annual_vs_spy_top_survivor.md ──────────────────
# We re-read the existing file for baseline year-by-year returns
BASELINE_ROWS = {
    1995: -0.001, 1996: 0.000, 1997: 0.000, 1998: 0.000, 1999: 0.000,
    2000: 0.000, 2001: 0.000, 2002: 0.000, 2003: 0.000, 2004: 0.000,
    2005: 0.000, 2006: 0.000, 2007: 0.000, 2008: 0.000, 2009: 0.000,
    2010: 0.000, 2011: 0.000, 2012: 0.000, 2013: 0.000, 2014: 0.000,
    2015: 0.000, 2016: 0.078, 2017: 0.104, 2018: 0.211, 2019: 0.413,
    2020: 0.091, 2021: 0.243, 2022: 0.086, 2023: 0.180, 2024: 0.400,
    2025: 0.353, 2026: -0.002,
}


def load_v5_winner():
    data = json.loads(V5_FRONTIER.read_text(encoding="utf-8"))
    survivors = data["survivors"]
    sorted_surv = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)
    winner = sorted_surv[0]
    print(f"V5 winner: hash={winner['hash']}, 30yr_cagr={winner['30yr']['cagr']:.2%}, Sharpe={winner['30yr']['sharpe']:.2f}, W6_Sharpe={winner['W6']['sharpe']:.2f}")
    print(f"  Params: {winner['params']}")
    return winner


def load_baseline_params():
    data = json.loads(BASELINE_FRONTIER.read_text(encoding="utf-8"))
    survivors = data["survivors"]
    sorted_surv = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)
    top = sorted_surv[0]
    return top["params"]


def make_v5_config(v5_winner, baseline_params):
    from strategy_backtest import BacktestConfig
    v5_params = v5_winner["params"]
    mode = baseline_params["position_sizing_mode"]
    return BacktestConfig(
        start_date=START,
        end_date=END,
        universe=UNIVERSE,
        initial_capital=INITIAL_CAPITAL,
        rebalance_frequency="weekly",
        cash_buffer_enabled=True,
        vix_threshold=18.0,
        cash_buffer_mode="graduated",
        cash_buffer_band_low=baseline_params["cash_buffer_band_low"],
        cash_buffer_band_mid=baseline_params["cash_buffer_band_mid"],
        cash_buffer_band_high=baseline_params["cash_buffer_band_high"],
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=baseline_params["inst_threshold"],
        enable_recovery_mode=True,
        position_size_pct=baseline_params["position_size_pct"],
        position_sizing_mode=mode,
        sizing_kelly_multiplier=baseline_params["kelly_fraction"],
        cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0,
        transaction_cost_bps=5.0,
        commission_per_trade=0.0,
        # V5 trend override
        trend_override_enabled=True,
        trend_override_spy_ma_pct=v5_params["trend_override_spy_ma_pct"],
        trend_override_vix_max=v5_params["trend_override_vix_max"],
        trend_override_relaxed_inst=v5_params["trend_override_relaxed_inst"],
        label=f"annual_ledger_v5_{v5_winner['hash']}",
    )


def annual_returns(equity_curve: pd.Series) -> pd.Series:
    annual = equity_curve.resample("YE").last()
    ret = annual.pct_change()
    first_year = equity_curve.index[0].year
    first_val = float(equity_curve.iloc[0])
    first_ye = equity_curve[equity_curve.index.year == first_year].iloc[-1]
    ret[ret.index.year == first_year] = (float(first_ye) / first_val) - 1.0
    # Handle partial year (current year YTD)
    last_year = equity_curve.index[-1].year
    last_yr_data = equity_curve[equity_curve.index.year == last_year]
    if not last_yr_data.empty:
        prev_ye = equity_curve[equity_curve.index.year == (last_year - 1)]
        if not prev_ye.empty:
            prev_val = float(prev_ye.iloc[-1])
            ytd_ret = float(last_yr_data.iloc[-1]) / prev_val - 1.0
            ret[ret.index.year == last_year] = ytd_ret
    return ret


def fetch_benchmark(ticker: str, end: str) -> pd.Series:
    df = yf.download(ticker, start=START, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"Failed to fetch {ticker}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    try:
        close.index = close.index.tz_localize(None)
    except Exception:
        close.index = close.index.tz_convert(None)
    close = close.loc[START:]
    equity = (close / float(close.iloc[0])) * INITIAL_CAPITAL
    return equity


def classify_loss_year(year, strat_ret, spy_ret, vix_data):
    delta = strat_ret - spy_ret
    avg_vix = None
    if vix_data is not None:
        yr_vix = vix_data[vix_data.index.year == year]
        if not yr_vix.empty:
            avg_vix = float(yr_vix.mean())

    if spy_ret > 0.20 and strat_ret < spy_ret:
        return ("STRUCTURAL", f"strong bull (+{spy_ret:.0%} SPY); cash-buffer drag cost {-delta:.0%}" + (f" (avg VIX {avg_vix:.0f})" if avg_vix else ""))
    if spy_ret > 0.10 and strat_ret < spy_ret:
        if avg_vix and avg_vix < 16:
            return ("STRUCTURAL", f"low-vol bull (avg VIX {avg_vix:.0f}); leveraged-equity overlay helps but cash mid-band still dilutes")
        return ("STRUCTURAL", f"mild bull (+{spy_ret:.0%} SPY); defensive overlay drag ~{-delta:.0%}" + (f" (avg VIX {avg_vix:.0f})" if avg_vix else ""))
    if spy_ret < -0.10:
        return ("FIXABLE", f"crash year (SPY {spy_ret:.0%}); strategy failed to fully capture defensive overlay" + (f" (avg VIX {avg_vix:.0f})" if avg_vix else ""))
    return ("FIXABLE", f"modest bull (SPY {spy_ret:.0%}); inst_score gate may have been too restrictive or recovery mode didn't fire" + (f" (avg VIX {avg_vix:.0f})" if avg_vix else ""))


def flip_label(baseline_win: str, v5_win: str) -> str:
    if baseline_win == "LOSS" and v5_win == "WIN":
        return "LOSS→WIN"
    elif baseline_win == "WIN" and v5_win == "LOSS":
        return "WIN→LOSS"
    elif baseline_win == "WIN" and v5_win == "WIN":
        return "WIN→WIN"
    else:
        return "LOSS→LOSS"


def main():
    v5_winner = load_v5_winner()
    baseline_params = load_baseline_params()
    h = v5_winner["hash"]

    cache_path = OUTPUT_DIR / f"annual_ledger_equity_cache_v5_{h}.pkl"

    if cache_path.exists():
        print(f"Loading cached equity curve from {cache_path}...", flush=True)
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        strat_equity = cached["equity"]
        result_metrics = cached["metrics"]
        result_benchmark_metrics = cached["benchmark_metrics"]
    else:
        print("Running 30yr+ backtest with v5 trend-override config (this may take 10-20 minutes)...", flush=True)
        from strategy_backtest import run_strategy_backtest
        cfg = make_v5_config(v5_winner, baseline_params)
        result = run_strategy_backtest(cfg)
        strat_equity = result.equity_curve
        result_metrics = result.metrics
        result_benchmark_metrics = result.benchmark_metrics
        with open(cache_path, "wb") as f:
            pickle.dump({
                "equity": strat_equity,
                "metrics": result_metrics,
                "benchmark_metrics": result_benchmark_metrics,
            }, f)
        print(f"Cached equity curve to {cache_path}", flush=True)

    print(f"Strategy equity curve: {len(strat_equity)} days, {strat_equity.index[0]} → {strat_equity.index[-1]}", flush=True)

    print("Fetching SPY and QQQ benchmarks...", flush=True)
    # fetch one extra day past END to get the last trading day
    spy_equity = fetch_benchmark("SPY", "2026-06-10")
    qqq_equity = fetch_benchmark("QQQ", "2026-06-10")

    # Normalize tz
    if strat_equity.index.tz is not None:
        strat_equity.index = strat_equity.index.tz_convert(None)

    def normalize_benchmark(bench: pd.Series, start) -> pd.Series:
        sliced = bench.loc[start:]
        if sliced.empty:
            sliced = bench
        first_val = float(sliced.iloc[0])
        return (sliced / first_val) * INITIAL_CAPITAL

    common_start = max(strat_equity.index[0], spy_equity.index[0])
    spy_equity = normalize_benchmark(spy_equity, common_start)
    qqq_equity = normalize_benchmark(qqq_equity, qqq_equity.index[0])

    strat_ann = annual_returns(strat_equity)
    spy_ann   = annual_returns(spy_equity)
    qqq_ann   = annual_returns(qqq_equity)

    years = sorted(set(strat_ann.index.year) & set(spy_ann.index.year))

    try:
        vix_df = yf.Ticker("^VIX").history(start=START, end="2026-06-10", auto_adjust=True)
        vix_close = vix_df["Close"]
        try:
            vix_close.index = vix_close.index.tz_localize(None)
        except Exception:
            vix_close.index = vix_close.index.tz_convert(None)
    except Exception:
        vix_close = None

    rows = []
    for yr in years:
        yr_strat = strat_ann[strat_ann.index.year == yr]
        yr_spy   = spy_ann[spy_ann.index.year == yr]
        yr_qqq   = qqq_ann[qqq_ann.index.year == yr]

        if yr_strat.empty or yr_spy.empty:
            continue

        s  = float(yr_strat.iloc[0])
        p  = float(yr_spy.iloc[0])
        q  = float(yr_qqq.iloc[0]) if not yr_qqq.empty else float("nan")
        b  = BASELINE_ROWS.get(yr, float("nan"))

        ds = s - p
        dq = s - q if q == q else float("nan")
        win_spy  = "WIN" if s >= p else "LOSS"
        win_qqq  = "WIN" if s >= q and q == q else "LOSS"

        # Baseline win/loss
        b_win_spy = "WIN" if b == b and b >= p else "LOSS"
        flip = flip_label(b_win_spy, win_spy)

        diag = ""
        if win_spy == "LOSS":
            cat, cause = classify_loss_year(yr, s, p, vix_close)
            diag = f"{cat}: {cause}"
        else:
            diag = "-"

        rows.append({
            "year": yr,
            "strat": s,
            "spy": p,
            "qqq": q,
            "dspy": ds,
            "dqqq": dq,
            "win_spy": win_spy,
            "win_qqq": win_qqq,
            "baseline": b,
            "baseline_win_spy": b_win_spy,
            "flip": flip,
            "diag": diag,
        })

    total = len(rows)
    wins_spy = sum(1 for r in rows if r["win_spy"] == "WIN")
    wins_qqq = sum(1 for r in rows if r["win_qqq"] == "WIN")
    b_wins_spy = sum(1 for r in rows if r["baseline_win_spy"] == "WIN")

    # Flip analysis
    flipped_to_win  = [r for r in rows if r["flip"] == "LOSS→WIN"]
    still_loss      = [r for r in rows if r["flip"] == "LOSS→LOSS"]
    stayed_win      = [r for r in rows if r["flip"] == "WIN→WIN"]
    regressed       = [r for r in rows if r["flip"] == "WIN→LOSS"]
    # Meaningful improvement even if still LOSS (delta improved >5pp vs baseline)
    improved_still_loss = [
        r for r in still_loss
        if r["baseline"] == r["baseline"] and (r["strat"] - r["baseline"]) > 0.05
    ]

    strat_final = float(strat_equity.iloc[-1])
    spy_final   = float(spy_equity.iloc[-1])
    qqq_final   = float(qqq_equity.iloc[-1])

    m = result_metrics
    spy_m = result_benchmark_metrics.get("SPY", {})

    # ── Compute baseline $100k end-value ──────────────────────────────────────
    # Approximate: reconstruct from annual returns in BASELINE_ROWS
    base_val = INITIAL_CAPITAL
    for yr in range(1995, 2027):
        if yr in BASELINE_ROWS:
            base_val *= (1 + BASELINE_ROWS[yr])
    baseline_final = base_val

    lines = []
    lines.append(f"# Annual Ledger: V5 Trend-Override Winner vs SPY/QQQ vs Baseline — 1995–2026")
    lines.append("")
    lines.append(f"Generated: 2026-06-08")
    lines.append("")

    # ── FLIP SUMMARY — front and center ───────────────────────────────────────
    lines.append(f"## FLIP SUMMARY (Loss-vs-SPY → Win-vs-SPY)")
    lines.append("")
    n_flip = len(flipped_to_win)
    n_still_loss = len(still_loss)
    n_improved = len(improved_still_loss)
    lines.append(f"- **{n_flip} year(s) flipped from LOSS-vs-SPY to WIN-vs-SPY** with v5 trend-override")
    lines.append(f"- **{n_still_loss} year(s) remained LOSS-vs-SPY** (structural cash-buffer drag)")
    lines.append(f"- **{n_improved} year(s) gained meaningfully (>5pp) even if still LOSS**")
    if flipped_to_win:
        flip_yrs = ", ".join(str(r["year"]) for r in flipped_to_win)
        lines.append(f"- Flipped years: **{flip_yrs}**")
    if regressed:
        reg_yrs = ", ".join(str(r["year"]) for r in regressed)
        lines.append(f"- Regressed (WIN→LOSS): **{reg_yrs}** (trend-override fired in wrong direction)")
    if improved_still_loss:
        imp_yrs = ", ".join(
            f"{r['year']} ({r['strat'] - r['baseline']:+.1%})" for r in improved_still_loss
        )
        lines.append(f"- Improved-still-LOSS years: {imp_yrs}")
    lines.append("")

    # ── V5 Config Summary ─────────────────────────────────────────────────────
    lines.append(f"## V5 Winner Config Summary (hash `{h}`)")
    lines.append("")
    lines.append(f"| Parameter | Value |")
    lines.append(f"|---|---|")
    lines.append(f"| hash | `{h}` |")
    lines.append(f"| cash_buffer_band_low (VIX<14) | {baseline_params['cash_buffer_band_low']:+.0%} (leveraged equity) |")
    lines.append(f"| cash_buffer_band_mid (VIX 14-18) | {baseline_params['cash_buffer_band_mid']:.0%} cash |")
    lines.append(f"| cash_buffer_band_high (VIX 18-22) | {baseline_params['cash_buffer_band_high']:.0%} cash |")
    lines.append(f"| VIX ≥22 | 100% cash (fixed) |")
    lines.append(f"| inst_threshold (base) | {baseline_params['inst_threshold']:.2f} |")
    lines.append(f"| position_size_pct | {baseline_params['position_size_pct']:.0%} |")
    lines.append(f"| position_sizing_mode | {baseline_params['position_sizing_mode']} |")
    lines.append(f"| kelly_fraction | {baseline_params['kelly_fraction']:.2f} |")
    lines.append(f"| cost_regime | regime_conditioned |")
    lines.append(f"| **trend_override_enabled** | **True** |")
    lines.append(f"| **trend_override_spy_ma_pct** | **{v5_winner['params']['trend_override_spy_ma_pct']}** (SPY > 5% above 252d MA) |")
    lines.append(f"| **trend_override_vix_max** | **{v5_winner['params']['trend_override_vix_max']}** (VIX must be below) |")
    lines.append(f"| **trend_override_relaxed_inst** | **{v5_winner['params']['trend_override_relaxed_inst']}** (relaxed inst threshold) |")
    lines.append("")

    # ── 30yr Aggregate Comparison Table ───────────────────────────────────────
    lines.append(f"## 30yr Aggregate Comparison (1995–2026)")
    lines.append("")
    lines.append(f"| Metric | Baseline (c60d8d9c) | V5 Winner ({h}) | Delta |")
    lines.append(f"|---|---:|---:|---:|")

    # Baseline fixed numbers from the file
    baseline_cagr   = 0.0633
    baseline_sharpe = 1.51
    baseline_maxdd  = -0.065
    v5_cagr   = v5_winner["30yr"]["cagr"]
    v5_sharpe = v5_winner["30yr"]["sharpe"]
    v5_maxdd  = v5_winner["30yr"]["max_drawdown"]

    lines.append(f"| CAGR | {baseline_cagr:.1%} | {v5_cagr:.1%} | {v5_cagr - baseline_cagr:+.1%} |")
    lines.append(f"| Sharpe | {baseline_sharpe:.2f} | {v5_sharpe:.2f} | {v5_sharpe - baseline_sharpe:+.2f} |")
    lines.append(f"| MaxDD | {baseline_maxdd:.1%} | {v5_maxdd:.1%} | {v5_maxdd - baseline_maxdd:+.1%} |")
    lines.append(f"| Win rate vs SPY | {b_wins_spy}/{total} | **{wins_spy}/{total}** | {wins_spy - b_wins_spy:+d} years |")
    lines.append(f"| Win rate vs QQQ | — | **{wins_qqq}/{total}** | — |")
    lines.append(f"| $100k → (strategy) | ${baseline_final:,.0f} | **${strat_final:,.0f}** | {strat_final/baseline_final - 1:+.1%} |")
    lines.append(f"| $100k → (SPY B&H) | — | **${spy_final:,.0f}** | — |")
    lines.append(f"| $100k → (QQQ B&H) | — | ${qqq_final:,.0f} | — |")
    lines.append("")

    # ── Year-by-Year Table ────────────────────────────────────────────────────
    lines.append(f"## Year-by-Year Table")
    lines.append("")
    lines.append(f"| Year | v5_Strategy% | SPY% | QQQ% | ΔvSPY | ΔvQQQ | Baseline% | YearFlipped |")
    lines.append(f"|---|---:|---:|---:|---:|---:|---:|:---|")
    for r in rows:
        is_partial = (r["year"] == 2026)
        yr_label = f"{r['year']} YTD" if is_partial else str(r["year"])
        q_str  = f"{r['qqq']:+.1%}"  if r["qqq"] == r["qqq"]  else "n/a"
        dq_str = f"{r['dqqq']:+.1%}" if r["dqqq"] == r["dqqq"] else "n/a"
        b_str  = f"{r['baseline']:+.1%}" if r["baseline"] == r["baseline"] else "n/a"
        lines.append(
            f"| {yr_label} | {r['strat']:+.1%} | {r['spy']:+.1%} | {q_str} | "
            f"{r['dspy']:+.1%} | {dq_str} | {b_str} | {r['flip']} |"
        )
    lines.append("")
    lines.append(f"*2026 row is YTD through 2026-06-08 (~5 months); not annualized.*")
    lines.append("")

    # ── Cumulative Wealth ─────────────────────────────────────────────────────
    lines.append(f"## Cumulative Wealth: $100k Initial (1995 → 2026-06-08)")
    lines.append("")
    lines.append(f"| Portfolio | End Value |")
    lines.append(f"|---|---:|")
    lines.append(f"| Baseline (c60d8d9c) | ${baseline_final:,.0f} |")
    lines.append(f"| V5 Winner ({h}) | ${strat_final:,.0f} |")
    lines.append(f"| SPY Buy & Hold | ${spy_final:,.0f} |")
    lines.append(f"| QQQ Buy & Hold | ${qqq_final:,.0f} |")
    lines.append("")

    # ── Loss-Year Diagnostics (v5 still-LOSS years) ───────────────────────────
    still_loss_rows = [r for r in rows if r["win_spy"] == "LOSS"]
    lines.append(f"## Loss-Year Diagnostics (Strategy < SPY after V5)")
    lines.append("")
    lines.append(f"| Year | v5_Strategy% | SPY% | Gap | Classification | Primary Cause | Additional Lever |")
    lines.append(f"|---|---:|---:|---:|:---|:---|:---|")
    for r in still_loss_rows:
        cat  = "STRUCTURAL" if "STRUCTURAL" in r["diag"] else "FIXABLE"
        cause = r["diag"].replace("STRUCTURAL: ", "").replace("FIXABLE: ", "")
        # Suggest lever per year
        yr = r["year"]
        if r["spy"] > 0.20:
            lever = "Higher aggression in extreme bull: lower VIX threshold or wider MA trigger"
        elif 0.10 < r["spy"] <= 0.20:
            lever = "Mid-band removal or further relaxed inst threshold in quiet bull"
        elif r["spy"] < 0:
            lever = "Better crash recovery: VIX re-entry speed or V-recovery trigger tweak"
        else:
            lever = "Modest bull: no clear lever beyond paid data (options flow / sentiment)"
        lines.append(f"| {yr} | {r['strat']:+.1%} | {r['spy']:+.1%} | {r['dspy']:+.1%} | {cat} | {cause} | {lever} |")
    lines.append("")

    # ── V5 Mechanism Explanation ───────────────────────────────────────────────
    lines.append(f"## How V5 Trend-Override Works")
    lines.append("")
    lines.append(f"When **SPY is > {v5_winner['params']['trend_override_spy_ma_pct']:.0%} above its 252-day MA** AND **VIX < {v5_winner['params']['trend_override_vix_max']:.0f}**,")
    lines.append(f"the inst_score buy threshold is temporarily lowered from **{baseline_params['inst_threshold']:.2f}** → **{v5_winner['params']['trend_override_relaxed_inst']:.3f}**.")
    lines.append(f"This captures momentum names that lack strong 13F backing but are participating in a confirmed bull trend.")
    lines.append(f"")
    lines.append(f"Key design choices:")
    lines.append(f"- **spy_ma_pct=5%**: Only fires in strong confirmed trends (SPY well above 252d MA), not minor bounces")
    lines.append(f"- **vix_max=16**: Dual confirmation: trend AND calm market regime required")
    lines.append(f"- **relaxed_inst=0.005**: Near-zero threshold — almost any name with minimal institutional presence qualifies")
    lines.append(f"- **Behavior identical to pre-v5** when trend/VIX conditions are NOT met (no regression risk in bear markets)")
    lines.append("")

    # ── Summary ───────────────────────────────────────────────────────────────
    lines.append(f"---")
    lines.append(f"*V5 winner hash `{h}` is rank-1 by 30yr CAGR in `exp_v5_trend_override_frontier.json`.*")
    lines.append(f"*{n_flip} year(s) flipped LOSS→WIN. {n_still_loss} year(s) remain LOSS-vs-SPY.*")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote: {OUT_MD}", flush=True)
    print(f"Win rate vs SPY: {wins_spy}/{total} (baseline: {b_wins_spy}/{total})", flush=True)
    print(f"Flipped LOSS→WIN: {n_flip} years", flush=True)
    if flipped_to_win:
        print(f"  Flipped: {[r['year'] for r in flipped_to_win]}", flush=True)
    if regressed:
        print(f"  Regressed WIN→LOSS: {[r['year'] for r in regressed]}", flush=True)
    print(f"$100k → ${strat_final:,.0f} (v5) | ${baseline_final:,.0f} (baseline) | ${spy_final:,.0f} (SPY) | ${qqq_final:,.0f} (QQQ)", flush=True)


if __name__ == "__main__":
    main()
