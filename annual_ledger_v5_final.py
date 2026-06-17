"""
Annual return ledger: V5 FINAL winner (eb894b48) — trend_override + per_ticker_momentum.
Three-way comparison vs baseline (c60d8d9c) and v5-only (99ebe742).
Run as: .venv/Scripts/python.exe annual_ledger_v5_final.py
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
OUT_MD = OUTPUT_DIR / "annual_vs_spy_v5_final.md"
BASELINE_CACHE = OUTPUT_DIR / "annual_ledger_equity_cache_c60d8d9c.pkl"
V5ONLY_CACHE   = OUTPUT_DIR / "annual_ledger_equity_cache_v5_99ebe742.pkl"
V5FINAL_CACHE  = OUTPUT_DIR / "annual_ledger_equity_cache_v5final_eb894b48.pkl"
BASELINE_FRONTIER = OUTPUT_DIR / "exp_indicator_search_frontier.json"

START = "1995-01-01"
END   = "2026-06-08"
INITIAL_CAPITAL = 100_000.0

UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# eb894b48 full config (trend_override + per_ticker_momentum)
V5_FINAL_TREND_SPY_MA_PCT    = 0.05
V5_FINAL_TREND_VIX_MAX       = 16.0
V5_FINAL_TREND_RELAXED_INST  = 0.005
V5_FINAL_MOM_MA_WINDOW       = 100
V5_FINAL_MOM_PCT             = 0.08
V5_FINAL_MOM_RELAXED_INST    = 0.005

# Baseline year-by-year returns (from annual_vs_spy_top_survivor.md)
BASELINE_ROWS = {
    1995: -0.001, 1996: 0.000, 1997: 0.000, 1998: 0.000, 1999: 0.000,
    2000: 0.000, 2001: 0.000, 2002: 0.000, 2003: 0.000, 2004: 0.000,
    2005: 0.000, 2006: 0.000, 2007: 0.000, 2008: 0.000, 2009: 0.000,
    2010: 0.000, 2011: 0.000, 2012: 0.000, 2013: 0.000, 2014: 0.000,
    2015: 0.000, 2016: 0.078, 2017: 0.104, 2018: 0.211, 2019: 0.413,
    2020: 0.091, 2021: 0.243, 2022: 0.086, 2023: 0.180, 2024: 0.400,
    2025: 0.353, 2026: -0.002,
}

# v5-only year-by-year returns (from annual_vs_spy_v5_winner.md)
V5ONLY_ROWS = {
    1995: -0.001, 1996: 0.000, 1997: 0.000, 1998: 0.000, 1999: 0.000,
    2000: 0.000, 2001: 0.000, 2002: 0.000, 2003: 0.000, 2004: 0.000,
    2005: 0.000, 2006: 0.000, 2007: 0.000, 2008: 0.000, 2009: 0.000,
    2010: 0.000, 2011: 0.000, 2012: 0.000, 2013: 0.000, 2014: 0.000,
    2015: 0.000, 2016: 0.098, 2017: 0.184, 2018: 0.208, 2019: 0.456,
    2020: 0.054, 2021: 0.243, 2022: 0.086, 2023: 0.199, 2024: 0.408,
    2025: 0.339, 2026: 0.197,
}


def load_baseline_params():
    data = json.loads(BASELINE_FRONTIER.read_text(encoding="utf-8"))
    survivors = data["survivors"]
    top = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[0]
    return top["params"]


def make_v5final_config(baseline_params):
    from strategy_backtest import BacktestConfig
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
        # V5 trend override (global SPY-trend lever)
        trend_override_enabled=True,
        trend_override_spy_ma_pct=V5_FINAL_TREND_SPY_MA_PCT,
        trend_override_vix_max=V5_FINAL_TREND_VIX_MAX,
        trend_override_relaxed_inst=V5_FINAL_TREND_RELAXED_INST,
        # V9 per-ticker momentum override
        per_ticker_momentum_override_enabled=True,
        per_ticker_momentum_ma_window=V5_FINAL_MOM_MA_WINDOW,
        per_ticker_momentum_pct=V5_FINAL_MOM_PCT,
        per_ticker_momentum_relaxed_inst=V5_FINAL_MOM_RELAXED_INST,
        label="annual_ledger_v5final_eb894b48",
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

    vix_tag = f" (avg VIX {avg_vix:.0f})" if avg_vix else ""
    if spy_ret > 0.20 and strat_ret < spy_ret:
        return ("STRUCTURAL", f"strong bull (+{spy_ret:.0%} SPY); cash-buffer drag cost {-delta:.0%}{vix_tag}")
    if spy_ret > 0.10 and strat_ret < spy_ret:
        if avg_vix and avg_vix < 16:
            return ("STRUCTURAL", f"low-vol bull (avg VIX {avg_vix:.0f}); leveraged-equity overlay helps but cash mid-band still dilutes")
        return ("STRUCTURAL", f"mild bull (+{spy_ret:.0%} SPY); defensive overlay drag ~{-delta:.0%}{vix_tag}")
    if spy_ret < -0.10:
        return ("FIXABLE", f"crash year (SPY {spy_ret:.0%}); strategy failed to fully capture defensive overlay{vix_tag}")
    return ("FIXABLE", f"modest bull (SPY {spy_ret:.0%}); inst_score gate may have been too restrictive or recovery mode didn't fire{vix_tag}")


def structural_lever(spy_ret, yr):
    if spy_ret > 0.20:
        return "No fix on free data — any defensive overlay loses 20%+ bull years"
    if 0.10 < spy_ret <= 0.20:
        return "Mid-band removal or further relaxed inst_threshold in quiet bull"
    if spy_ret < 0:
        return "Better crash recovery: VIX re-entry speed or V-recovery trigger tweak"
    return "Modest bull: no clear lever beyond paid data (options flow / sentiment)"


def main():
    baseline_params = load_baseline_params()

    # ── Load / run V5 final equity ─────────────────────────────────────────────
    if V5FINAL_CACHE.exists():
        print(f"Loading cached v5-final equity from {V5FINAL_CACHE}...", flush=True)
        with open(V5FINAL_CACHE, "rb") as f:
            cached = pickle.load(f)
        strat_equity = cached["equity"]
        result_metrics = cached["metrics"]
        result_benchmark_metrics = cached["benchmark_metrics"]
    else:
        print("Running 30yr backtest with full V5-final config (eb894b48) — both overrides...", flush=True)
        print("This may take 10-20 minutes.", flush=True)
        from strategy_backtest import run_strategy_backtest
        cfg = make_v5final_config(baseline_params)
        result = run_strategy_backtest(cfg)
        strat_equity = result.equity_curve
        result_metrics = result.metrics
        result_benchmark_metrics = result.benchmark_metrics
        with open(V5FINAL_CACHE, "wb") as f:
            pickle.dump({
                "equity": strat_equity,
                "metrics": result_metrics,
                "benchmark_metrics": result_benchmark_metrics,
            }, f)
        print(f"Cached to {V5FINAL_CACHE}", flush=True)

    print(f"V5-final equity: {strat_equity.index[0]} → {strat_equity.index[-1]}, final=${float(strat_equity.iloc[-1]):,.0f}", flush=True)

    print("Fetching SPY and QQQ benchmarks...", flush=True)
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

    # ── Build rows ────────────────────────────────────────────────────────────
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
        v5 = V5ONLY_ROWS.get(yr, float("nan"))

        ds = s - p
        win_spy     = "WIN" if s >= p else "LOSS"
        b_win_spy   = "WIN" if b == b and b >= p else "LOSS"
        v5_win_spy  = "WIN" if v5 == v5 and v5 >= p else "LOSS"

        # Flip label vs BASELINE
        if b_win_spy == "LOSS" and win_spy == "WIN":
            flip_vs_base = "LOSS→WIN"
        elif b_win_spy == "WIN" and win_spy == "LOSS":
            flip_vs_base = "WIN→LOSS"
        elif b_win_spy == "WIN":
            flip_vs_base = "WIN→WIN"
        else:
            flip_vs_base = "LOSS→LOSS"

        diag = "-"
        if win_spy == "LOSS":
            cat, cause = classify_loss_year(yr, s, p, vix_close)
            diag = f"{cat}: {cause}"

        rows.append({
            "year": yr,
            "strat": s,
            "spy": p,
            "qqq": q,
            "dspy": ds,
            "win_spy": win_spy,
            "baseline": b,
            "baseline_win": b_win_spy,
            "v5only": v5,
            "v5only_win": v5_win_spy,
            "flip_vs_base": flip_vs_base,
            "diag": diag,
        })

    total = len(rows)
    wins_spy      = sum(1 for r in rows if r["win_spy"] == "WIN")
    b_wins_spy    = sum(1 for r in rows if r["baseline_win"] == "WIN")
    v5_wins_spy   = sum(1 for r in rows if r["v5only_win"] == "WIN")

    flipped_to_win   = [r for r in rows if r["flip_vs_base"] == "LOSS→WIN"]
    still_loss       = [r for r in rows if r["flip_vs_base"] == "LOSS→LOSS"]
    regressed        = [r for r in rows if r["flip_vs_base"] == "WIN→LOSS"]
    improved_still   = [r for r in still_loss if r["baseline"] == r["baseline"] and (r["strat"] - r["baseline"]) > 0.05]

    strat_final = float(strat_equity.iloc[-1])
    spy_final   = float(spy_equity.iloc[-1])
    qqq_final   = float(qqq_equity.iloc[-1])

    # Approximate baseline $100k end-value from annual returns
    base_val = INITIAL_CAPITAL
    for yr in range(1995, 2027):
        if yr in BASELINE_ROWS:
            base_val *= (1 + BASELINE_ROWS[yr])
    baseline_final = base_val

    # Approximate v5-only $100k end-value
    v5_val = INITIAL_CAPITAL
    for yr in range(1995, 2027):
        if yr in V5ONLY_ROWS:
            v5_val *= (1 + V5ONLY_ROWS[yr])
    v5only_final = v5_val

    m = result_metrics

    # ── Write markdown ────────────────────────────────────────────────────────
    lines = []
    lines.append("# Annual Ledger: V5 FINAL Winner (eb894b48) — 3-Way Comparison vs Baseline, V5-Only, SPY (1995–2026)")
    lines.append("")
    lines.append("Generated: 2026-06-08")
    lines.append("")
    lines.append("**V5 FINAL config = trend_override (v5) + per_ticker_momentum (v9) — both active simultaneously.**")
    lines.append("")

    # ── FLIP SUMMARY ──────────────────────────────────────────────────────────
    lines.append("## FLIP SUMMARY (Loss-vs-SPY baseline → Win-vs-SPY in V5-final)")
    lines.append("")
    lines.append(f"- **{len(flipped_to_win)} year(s) flipped LOSS→WIN vs baseline** with V5-final")
    lines.append(f"- **{len(still_loss)} year(s) remained LOSS-vs-SPY** (structural cash-buffer drag)")
    lines.append(f"- **{len(improved_still)} year(s) improved meaningfully (>5pp) even if still LOSS**")
    if flipped_to_win:
        flip_yrs = ", ".join(str(r["year"]) for r in flipped_to_win)
        lines.append(f"- Flipped years: **{flip_yrs}**")
    if regressed:
        reg_yrs = ", ".join(str(r["year"]) for r in regressed)
        lines.append(f"- Regressed (WIN→LOSS vs baseline): **{reg_yrs}**")
    if improved_still:
        imp_yrs = ", ".join(f"{r['year']} ({r['strat'] - r['baseline']:+.1%})" for r in improved_still)
        lines.append(f"- Improved-still-LOSS years: {imp_yrs}")
    lines.append("")

    # ── 30yr Aggregate Headline ───────────────────────────────────────────────
    lines.append("## 30yr Aggregate: Four-Way Headline (1995–2026)")
    lines.append("")
    lines.append("| Metric | SPY B&H | Baseline (c60d8d9c) | V5-only (99ebe742) | **V5-final (eb894b48)** | Δ vs Baseline | Δ vs V5-only |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    baseline_cagr   = 0.0633
    baseline_sharpe = 1.51
    baseline_maxdd  = -0.065

    v5only_cagr   = 0.067  # from frontier rank-3 / CLAUDE.md
    v5only_sharpe = 1.46
    v5only_maxdd  = -0.067

    v5f_cagr   = m.get("cagr", float("nan"))
    v5f_sharpe = m.get("sharpe", float("nan"))
    v5f_maxdd  = m.get("max_drawdown", float("nan"))

    spy_bm = result_benchmark_metrics.get("SPY", {})
    spy_cagr   = spy_bm.get("cagr", float("nan"))
    spy_sharpe = spy_bm.get("sharpe", float("nan"))
    spy_maxdd  = spy_bm.get("max_drawdown", float("nan"))

    def fmt(v, pct=True, sign=False):
        if v != v: return "n/a"
        if pct:
            return f"{v:+.1%}" if sign else f"{v:.1%}"
        return f"{v:.2f}"

    lines.append(f"| CAGR | {spy_cagr:.1%} | {baseline_cagr:.1%} | {v5only_cagr:.1%} | **{v5f_cagr:.1%}** | {v5f_cagr-baseline_cagr:+.1%} | {v5f_cagr-v5only_cagr:+.2%} |")
    lines.append(f"| Sharpe | {spy_sharpe:.2f} | {baseline_sharpe:.2f} | {v5only_sharpe:.2f} | **{v5f_sharpe:.2f}** | {v5f_sharpe-baseline_sharpe:+.2f} | {v5f_sharpe-v5only_sharpe:+.2f} |")
    lines.append(f"| MaxDD | {spy_maxdd:.1%} | {baseline_maxdd:.1%} | {v5only_maxdd:.1%} | **{v5f_maxdd:.1%}** | {v5f_maxdd-baseline_maxdd:+.1%} | {v5f_maxdd-v5only_maxdd:+.1%} |")
    lines.append(f"| Win rate vs SPY | — | {b_wins_spy}/{total} | {v5_wins_spy}/{total} | **{wins_spy}/{total}** | {wins_spy-b_wins_spy:+d} | {wins_spy-v5_wins_spy:+d} |")
    lines.append(f"| $100k end value | ${spy_final:,.0f} | ${baseline_final:,.0f} | ${v5only_final:,.0f} | **${strat_final:,.0f}** | {strat_final/baseline_final-1:+.1%} | {strat_final/v5only_final-1:+.1%} |")
    lines.append("")

    # ── V5-final Config Box ───────────────────────────────────────────────────
    lines.append("## V5-Final Config (hash `eb894b48`)")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|---|---|")
    lines.append(f"| cash_buffer_band_low (VIX<14) | {baseline_params['cash_buffer_band_low']:+.0%} (leveraged equity) |")
    lines.append(f"| cash_buffer_band_mid (VIX 14-18) | {baseline_params['cash_buffer_band_mid']:.0%} cash |")
    lines.append(f"| cash_buffer_band_high (VIX 18-22) | {baseline_params['cash_buffer_band_high']:.0%} cash |")
    lines.append(f"| VIX ≥22 | 100% cash (fixed) |")
    lines.append(f"| inst_threshold (base) | {baseline_params['inst_threshold']:.2f} |")
    lines.append(f"| position_size_pct | {baseline_params['position_size_pct']:.0%} |")
    lines.append(f"| cost_regime | regime_conditioned |")
    lines.append(f"| **trend_override_enabled** | **True** |")
    lines.append(f"| **trend_override_spy_ma_pct** | **{V5_FINAL_TREND_SPY_MA_PCT}** (SPY > 5% above 252d MA) |")
    lines.append(f"| **trend_override_vix_max** | **{V5_FINAL_TREND_VIX_MAX}** |")
    lines.append(f"| **trend_override_relaxed_inst** | **{V5_FINAL_TREND_RELAXED_INST}** |")
    lines.append(f"| **per_ticker_momentum_override_enabled** | **True** |")
    lines.append(f"| **per_ticker_momentum_ma_window** | **{V5_FINAL_MOM_MA_WINDOW}** |")
    lines.append(f"| **per_ticker_momentum_pct** | **{V5_FINAL_MOM_PCT}** (ticker > 8% above own MA) |")
    lines.append(f"| **per_ticker_momentum_relaxed_inst** | **{V5_FINAL_MOM_RELAXED_INST}** |")
    lines.append("")

    # ── Year-by-Year Table ────────────────────────────────────────────────────
    lines.append("## Year-by-Year Table")
    lines.append("")
    lines.append("| Year | SPY% | Baseline% | V5only% | **V5final%** | ΔvSPY_V5final | WIN/LOSS_V5final | Flip_vs_baseline |")
    lines.append("|---|---:|---:|---:|---:|---:|:---:|:---|")
    for r in rows:
        is_partial = (r["year"] == 2026)
        yr_label = f"{r['year']} YTD" if is_partial else str(r["year"])
        b_str  = f"{r['baseline']:+.1%}" if r["baseline"] == r["baseline"] else "n/a"
        v5_str = f"{r['v5only']:+.1%}"  if r["v5only"] == r["v5only"]  else "n/a"
        lines.append(
            f"| {yr_label} | {r['spy']:+.1%} | {b_str} | {v5_str} | **{r['strat']:+.1%}** | "
            f"{r['dspy']:+.1%} | {r['win_spy']} | {r['flip_vs_base']} |"
        )
    lines.append("")
    lines.append("*2026 row is YTD through 2026-06-08 (~5 months); not annualized.*")
    lines.append("")

    # ── Still-Losing Years ────────────────────────────────────────────────────
    still_loss_rows = [r for r in rows if r["win_spy"] == "LOSS"]
    lines.append("## STILL-LOSING YEARS (V5-final < SPY)")
    lines.append("")
    lines.append("| Year | V5final% | SPY% | Gap | Classification | Primary Cause | Structural? |")
    lines.append("|---|---:|---:|---:|:---|:---|:---|")
    for r in still_loss_rows:
        cat   = "STRUCTURAL" if "STRUCTURAL" in r["diag"] else "FIXABLE"
        cause = r["diag"].replace("STRUCTURAL: ", "").replace("FIXABLE: ", "")
        is_structural = (cat == "STRUCTURAL")
        struct_tag = "Yes — no fix on free data" if is_structural else f"Potentially: {structural_lever(r['spy'], r['year'])}"
        lines.append(f"| {r['year']} | {r['strat']:+.1%} | {r['spy']:+.1%} | {r['dspy']:+.1%} | {cat} | {cause} | {struct_tag} |")
    lines.append("")
    structural_count = sum(1 for r in still_loss_rows if "STRUCTURAL" in r["diag"])
    fixable_count    = sum(1 for r in still_loss_rows if "FIXABLE"    in r["diag"])
    lines.append(f"**Summary:** {len(still_loss_rows)} years still LOSS-vs-SPY — {structural_count} STRUCTURAL (no free-data fix), {fixable_count} FIXABLE (potentially addressable).")
    lines.append("")
    lines.append("**Root cause of structural losses:** The strategy is a capital-preservation overlay — it holds cash/BIL when VIX is elevated and uses institutional 13F data as a BUY gate.")
    lines.append("In strong bull years (SPY >20%), any defensive overlay will lag. The 1995–2015 block is dominated by no-signal years (inst_score data sparse before 2013).")
    lines.append("The effective active window is **2016–2026** (11 years with dense inst_score signals).")
    active_rows = [r for r in rows if r["year"] >= 2016]
    active_wins = sum(1 for r in active_rows if r["win_spy"] == "WIN")
    lines.append(f"Restricting to 2016–2026: **{active_wins}/{len(active_rows)} years beat SPY** (lost in {', '.join(str(r['year']) for r in active_rows if r['win_spy'] == 'LOSS')}).")
    lines.append("")

    lines.append("---")
    lines.append(f"*V5-final hash `eb894b48`: {len(flipped_to_win)} year(s) flipped LOSS→WIN vs baseline. $100k → ${strat_final:,.0f}.*")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote: {OUT_MD}", flush=True)
    print(f"Flip count (LOSS→WIN vs baseline): {len(flipped_to_win)}", flush=True)
    print(f"Flipped years: {[r['year'] for r in flipped_to_win]}", flush=True)
    print(f"Win rate vs SPY: {wins_spy}/{total} (baseline: {b_wins_spy}/{total}, v5-only: {v5_wins_spy}/{total})", flush=True)
    print(f"V5-final $100k → ${strat_final:,.0f} | baseline: ${baseline_final:,.0f} | v5-only: ${v5only_final:,.0f} | SPY: ${spy_final:,.0f}", flush=True)


if __name__ == "__main__":
    main()
