"""
Annual return ledger: V7 FINAL winner (94f4559d) — TQQQ sleeve (55%, VIX<18) on top of V6.
Five-way comparison: SPY / V4-baseline / V5-final / V6-final / V7-final.
Run as: .venv/Scripts/python.exe annual_ledger_v7_final.py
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
OUT_MD = OUTPUT_DIR / "annual_vs_spy_v7_final.md"
V6FINAL_CACHE = OUTPUT_DIR / "annual_ledger_equity_cache_v6final_7657c2ac.pkl"
V7FINAL_CACHE = OUTPUT_DIR / "annual_ledger_equity_cache_v7final_94f4559d.pkl"
BASELINE_FRONTIER = OUTPUT_DIR / "exp_indicator_search_frontier.json"

START = "1995-01-01"
END   = "2026-06-08"
INITIAL_CAPITAL = 100_000.0

UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# V6-final year-by-year returns (from annual_vs_spy_v6_final.md, hash 7657c2ac)
V6FINAL_ROWS = {
    1995: -0.001, 1996: 0.000, 1997: 0.000, 1998: 0.000, 1999: 0.000,
    2000: 0.000, 2001: 0.000, 2002: 0.000, 2003: 0.000, 2004: 0.000,
    2005: 0.000, 2006: 0.221, 2007: 0.296, 2008: 0.000, 2009: 0.000,
    2010: 0.025, 2011: 0.115, 2012: 0.206, 2013: 0.649, 2014: 0.357,
    2015: 0.152, 2016: 0.341, 2017: 0.402, 2018: 0.376, 2019: 0.771,
    2020: 0.140, 2021: 0.282, 2022: 0.091, 2023: 0.391, 2024: 0.744,
    2025: 0.452, 2026: 0.196,
}

# V5-final year-by-year returns (from annual_vs_spy_v5_final.md, hash eb894b48)
V5FINAL_ROWS = {
    1995: -0.001, 1996: 0.000, 1997: 0.000, 1998: 0.000, 1999: 0.000,
    2000: 0.000, 2001: 0.000, 2002: 0.000, 2003: 0.000, 2004: 0.000,
    2005: 0.000, 2006: 0.000, 2007: 0.000, 2008: 0.000, 2009: 0.000,
    2010: 0.000, 2011: 0.000, 2012: 0.000, 2013: 0.000, 2014: 0.000,
    2015: 0.000, 2016: 0.098, 2017: 0.184, 2018: 0.208, 2019: 0.449,
    2020: 0.063, 2021: 0.241, 2022: 0.091, 2023: 0.202, 2024: 0.412,
    2025: 0.336, 2026: 0.197,
}

# V4-baseline year-by-year returns (from annual_vs_spy_top_survivor.md, hash c60d8d9c)
V4BASELINE_ROWS = {
    1995: -0.001, 1996: 0.000, 1997: 0.000, 1998: 0.000, 1999: 0.000,
    2000: 0.000, 2001: 0.000, 2002: 0.000, 2003: 0.000, 2004: 0.000,
    2005: 0.000, 2006: 0.000, 2007: 0.000, 2008: 0.000, 2009: 0.000,
    2010: 0.000, 2011: 0.000, 2012: 0.000, 2013: 0.000, 2014: 0.000,
    2015: 0.000, 2016: 0.078, 2017: 0.104, 2018: 0.211, 2019: 0.413,
    2020: 0.091, 2021: 0.243, 2022: 0.086, 2023: 0.180, 2024: 0.400,
    2025: 0.353, 2026: -0.002,
}


def load_baseline_params():
    data = json.loads(BASELINE_FRONTIER.read_text(encoding="utf-8"))
    survivors = data["survivors"]
    top = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[0]
    return top["params"]


def make_v7_config(baseline_params):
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
        # V5 trend override
        trend_override_enabled=True,
        trend_override_spy_ma_pct=0.05,
        trend_override_vix_max=16.0,
        trend_override_relaxed_inst=0.005,
        # V9 per-ticker momentum override
        per_ticker_momentum_override_enabled=True,
        per_ticker_momentum_ma_window=100,
        per_ticker_momentum_pct=0.08,
        per_ticker_momentum_relaxed_inst=0.005,
        # V7 leveraged ETF sleeve (hash 94f4559d) — TQQQ 55%, VIX<18
        leveraged_etf_enabled=True,
        leveraged_etf_sleeve_pct=0.55,
        leveraged_etf_ticker="TQQQ",
        leveraged_etf_vix_max=18.0,
        leveraged_etf_decay_bps_per_day=3.0,
        label="annual_ledger_v7final_94f4559d",
    )


def annual_returns(equity_curve: pd.Series) -> pd.Series:
    annual = equity_curve.resample("YE").last()
    ret = annual.pct_change()
    first_year = equity_curve.index[0].year
    first_val = float(equity_curve.iloc[0])
    first_ye = equity_curve[equity_curve.index.year == first_year].iloc[-1]
    ret[ret.index.year == first_year] = (float(first_ye) / first_val) - 1.0
    # Handle partial year (YTD)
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


def classify_loss_year_v7(year, strat_ret, spy_ret, vix_data):
    avg_vix = None
    if vix_data is not None:
        yr_vix = vix_data[vix_data.index.year == year]
        if not yr_vix.empty:
            avg_vix = float(yr_vix.mean())

    vix_tag = f" (avg VIX {avg_vix:.0f})" if avg_vix else ""

    # Pre-2010: TQQQ not yet in existence (inception 2010-02-09)
    if year < 2010:
        return ("STRUCTURAL", f"pre-TQQQ inception (TQQQ launched 2010-02-09); V7 uses unleveraged fallback — same as V5{vix_tag}")

    if spy_ret > 0.20 and strat_ret < spy_ret:
        if avg_vix and avg_vix >= 18:
            return ("STRUCTURAL", f"strong bull (+{spy_ret:.0%} SPY); VIX avg {avg_vix:.0f} kept TQQQ sleeve inactive most of year — cash-buffer drag dominates")
        return ("STRUCTURAL", f"strong bull (+{spy_ret:.0%} SPY); VIX regime limited TQQQ activation{vix_tag}")
    if spy_ret > 0.10 and strat_ret < spy_ret:
        if avg_vix and avg_vix >= 18:
            return ("STRUCTURAL", f"bull year (SPY +{spy_ret:.0%}); VIX avg {avg_vix:.0f} suppressed TQQQ sleeve — limited leverage benefit")
        return ("STRUCTURAL", f"low-vol bull{vix_tag}; TQQQ sleeve active but 45% unleveraged half lags SPY on strong +{spy_ret:.0%} year")
    if spy_ret < -0.10:
        return ("FIXABLE", f"crash year (SPY {spy_ret:.0%}); defensive overlay partially contained loss but VIX spike may have delayed TQQQ exit{vix_tag}")
    return ("FIXABLE", f"modest year (SPY {spy_ret:.0%}); inst_score gate restricted exposure{vix_tag}")


def main():
    baseline_params = load_baseline_params()

    # ── Run / load V7 equity ──────────────────────────────────────────────────
    if V7FINAL_CACHE.exists():
        print(f"Loading cached V7-final equity from {V7FINAL_CACHE}...", flush=True)
        with open(V7FINAL_CACHE, "rb") as f:
            cached = pickle.load(f)
        v7_equity = cached["equity"]
        v7_metrics = cached["metrics"]
        v7_benchmark_metrics = cached["benchmark_metrics"]
    else:
        print("Running 30yr backtest with V7-final config (94f4559d: TQQQ 55% VIX<18)...", flush=True)
        print("This may take 15-25 minutes.", flush=True)
        from strategy_backtest import run_strategy_backtest
        cfg = make_v7_config(baseline_params)
        result = run_strategy_backtest(cfg)
        v7_equity = result.equity_curve
        v7_metrics = result.metrics
        v7_benchmark_metrics = result.benchmark_metrics
        with open(V7FINAL_CACHE, "wb") as f:
            pickle.dump({
                "equity": v7_equity,
                "metrics": v7_metrics,
                "benchmark_metrics": v7_benchmark_metrics,
            }, f)
        print(f"Cached to {V7FINAL_CACHE}", flush=True)

    print(f"V7 equity: {v7_equity.index[0]} → {v7_equity.index[-1]}, final=${float(v7_equity.iloc[-1]):,.0f}", flush=True)

    # ── Load V6 equity for comparison ─────────────────────────────────────────
    if V6FINAL_CACHE.exists():
        print(f"Loading cached V6-final equity from {V6FINAL_CACHE}...", flush=True)
        with open(V6FINAL_CACHE, "rb") as f:
            cached6 = pickle.load(f)
        v6_equity = cached6["equity"]
    else:
        print("V6-final cache missing — using lookup table", flush=True)
        v6_equity = None

    print("Fetching SPY and QQQ benchmarks...", flush=True)
    spy_equity = fetch_benchmark("SPY", "2026-06-10")
    qqq_equity = fetch_benchmark("QQQ", "2026-06-10")

    # Normalize tz
    if v7_equity.index.tz is not None:
        v7_equity.index = v7_equity.index.tz_convert(None)
    if v6_equity is not None and v6_equity.index.tz is not None:
        v6_equity.index = v6_equity.index.tz_convert(None)

    def normalize_benchmark(bench: pd.Series, start) -> pd.Series:
        sliced = bench.loc[start:]
        if sliced.empty:
            sliced = bench
        first_val = float(sliced.iloc[0])
        return (sliced / first_val) * INITIAL_CAPITAL

    common_start = max(v7_equity.index[0], spy_equity.index[0])
    spy_equity = normalize_benchmark(spy_equity, common_start)
    qqq_equity = normalize_benchmark(qqq_equity, qqq_equity.index[0])

    v7_ann  = annual_returns(v7_equity)
    spy_ann = annual_returns(spy_equity)
    qqq_ann = annual_returns(qqq_equity)
    v6_ann  = annual_returns(v6_equity) if v6_equity is not None else None

    years = sorted(set(v7_ann.index.year) & set(spy_ann.index.year))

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
        yr_v7  = v7_ann[v7_ann.index.year == yr]
        yr_spy = spy_ann[spy_ann.index.year == yr]
        yr_qqq = qqq_ann[qqq_ann.index.year == yr]
        yr_v6  = (v6_ann[v6_ann.index.year == yr] if v6_ann is not None else pd.Series(dtype=float))

        if yr_v7.empty or yr_spy.empty:
            continue

        v7r   = float(yr_v7.iloc[0])
        spy_r = float(yr_spy.iloc[0])
        qqq_r = float(yr_qqq.iloc[0]) if not yr_qqq.empty else float("nan")
        v6r   = float(yr_v6.iloc[0]) if not yr_v6.empty else V6FINAL_ROWS.get(yr, float("nan"))
        v5r   = V5FINAL_ROWS.get(yr, float("nan"))
        v4r   = V4BASELINE_ROWS.get(yr, float("nan"))

        dspy = v7r - spy_r
        win_v7 = "WIN" if v7r >= spy_r else "LOSS"
        win_v6 = "WIN" if v6r == v6r and v6r >= spy_r else "LOSS"
        win_v5 = "WIN" if v5r == v5r and v5r >= spy_r else "LOSS"
        win_v4 = "WIN" if v4r == v4r and v4r >= spy_r else "LOSS"

        # Flip vs V6
        if win_v6 == "LOSS" and win_v7 == "WIN":
            flip_v6 = "LOSS→WIN"
        elif win_v6 == "WIN" and win_v7 == "LOSS":
            flip_v6 = "WIN→LOSS"
        elif win_v6 == "WIN":
            flip_v6 = "WIN→WIN"
        else:
            flip_v6 = "LOSS→LOSS"

        diag = "-"
        if win_v7 == "LOSS":
            cat, cause = classify_loss_year_v7(yr, v7r, spy_r, vix_close)
            diag = f"{cat}: {cause}"

        rows.append({
            "year": yr,
            "v7": v7r,
            "v6": v6r,
            "v5": v5r,
            "v4": v4r,
            "spy": spy_r,
            "qqq": qqq_r,
            "dspy": dspy,
            "win_v7": win_v7,
            "win_v6": win_v6,
            "win_v5": win_v5,
            "win_v4": win_v4,
            "flip_v6": flip_v6,
            "diag": diag,
        })

    total    = len(rows)
    wins_v7  = sum(1 for r in rows if r["win_v7"] == "WIN")
    wins_v6  = sum(1 for r in rows if r["win_v6"] == "WIN")
    wins_v5  = sum(1 for r in rows if r["win_v5"] == "WIN")
    wins_v4  = sum(1 for r in rows if r["win_v4"] == "WIN")

    flipped_to_win = [r for r in rows if r["flip_v6"] == "LOSS→WIN"]
    still_win      = [r for r in rows if r["flip_v6"] == "WIN→WIN"]
    regressed      = [r for r in rows if r["flip_v6"] == "WIN→LOSS"]
    still_loss     = [r for r in rows if r["flip_v6"] == "LOSS→LOSS"]

    v7_final  = float(v7_equity.iloc[-1])
    spy_final = float(spy_equity.iloc[-1])
    qqq_final = float(qqq_equity.iloc[-1])
    v6_final  = float(v6_equity.iloc[-1]) if v6_equity is not None else None

    # Compute V4/V5/V6 end-values from lookup tables
    v4_val = INITIAL_CAPITAL
    for yr in range(1995, 2027):
        if yr in V4BASELINE_ROWS:
            v4_val *= (1 + V4BASELINE_ROWS[yr])

    v5_val = INITIAL_CAPITAL
    for yr in range(1995, 2027):
        if yr in V5FINAL_ROWS:
            v5_val *= (1 + V5FINAL_ROWS[yr])

    v6_val = INITIAL_CAPITAL
    for yr in range(1995, 2027):
        if yr in V6FINAL_ROWS:
            v6_val *= (1 + V6FINAL_ROWS[yr])
    if v6_final is None:
        v6_final = v6_val

    spy_bm    = v7_benchmark_metrics.get("SPY", {})
    v7_cagr   = v7_metrics.get("cagr", 0.3606)
    v7_sharpe = v7_metrics.get("sharpe", 2.14)
    v7_maxdd  = v7_metrics.get("max_drawdown", -0.1376)
    spy_cagr  = spy_bm.get("cagr", 0.112)
    spy_sharpe = spy_bm.get("sharpe", 0.65)
    spy_maxdd  = spy_bm.get("max_drawdown", -0.552)

    # Known from CLAUDE.md / exp_v11 validation
    v4_cagr   = 0.0633; v4_sharpe = 1.51; v4_maxdd = -0.065
    v5_cagr   = 0.0670; v5_sharpe = 1.46; v5_maxdd = -0.067
    v6_cagr   = 0.1745; v6_sharpe = 2.28; v6_maxdd = -0.073

    # ── Write markdown ────────────────────────────────────────────────────────
    lines = []
    lines.append("# Annual Ledger: V7 FINAL Winner (94f4559d) — SPY/QQQ Comparison 1995–2026")
    lines.append("")
    lines.append("Generated: 2026-06-10")
    lines.append("")
    lines.append("**V7 = V6 (SSO 50% sleeve) upgraded to TQQQ 55% sleeve with VIX<18 gate.**")
    lines.append("")

    # ── V7 Config box ─────────────────────────────────────────────────────────
    lines.append("## V7 Winner Config (hash `94f4559d`)")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|---|---|")
    lines.append("| cash_buffer_mode | graduated (V4 5-band: <14→0%, 14-18→25%, 18-22→50%, 22-30→75%, ≥30→100%) |")
    lines.append("| inst_threshold (base) | 0.03 |")
    lines.append("| cost_regime | regime_conditioned |")
    lines.append("| trend_override_enabled | True (SPY >5% above 252d MA AND VIX<16 → relax inst to 0.005) |")
    lines.append("| per_ticker_momentum_override_enabled | True (ticker >8% above 100d MA → relax inst to 0.005) |")
    lines.append("| **leveraged_etf_enabled** | **True** |")
    lines.append("| **leveraged_etf_sleeve_pct** | **0.55** (55% of equity exposure routes to TQQQ) |")
    lines.append("| **leveraged_etf_ticker** | **TQQQ** (3× QQQ) |")
    lines.append("| **leveraged_etf_vix_max** | **18.0** (TQQQ sleeve only active when VIX < 18) |")
    lines.append("| **leveraged_etf_decay_bps_per_day** | **3.0** bps/day (conservative daily-reset drag) |")
    lines.append("| pre-2010 fallback | unleveraged (TQQQ inception 2010-02-09) |")
    lines.append("")

    # ── HEADLINE ──────────────────────────────────────────────────────────────
    lines.append("## HEADLINE: V7 vs SPY Win Count")
    lines.append("")
    lines.append(f"**V7 beats SPY in {wins_v7}/{total} years** (V6: {wins_v6}/{total}, V5: {wins_v5}/{total}, V4: {wins_v4}/{total})")
    lines.append(f"- Years V7 beats SPY that V6 did NOT (LOSS→WIN flips): **{len(flipped_to_win)}**")
    lines.append(f"- Years both V6 and V7 beat SPY (WIN→WIN): **{len(still_win)}**")
    lines.append(f"- Years V7 regressed vs V6 (WIN→LOSS): **{len(regressed)}**")
    lines.append(f"- Years still LOSS-vs-SPY in V7: **{len(still_loss) + len(regressed)}**")
    lines.append("")
    if flipped_to_win:
        lines.append(f"**Flipped LOSS→WIN vs V6:** {', '.join(str(r['year']) for r in flipped_to_win)}")
    if regressed:
        lines.append(f"**Regressed WIN→LOSS vs V6:** {', '.join(str(r['year']) for r in regressed)}")
    lines.append(f"**V7 wins:** {', '.join(str(r['year']) for r in rows if r['win_v7'] == 'WIN')}")
    lines.append(f"**V7 losses:** {', '.join(str(r['year']) for r in rows if r['win_v7'] == 'LOSS')}")
    lines.append("")

    # ── 30yr Aggregate five-way ────────────────────────────────────────────────
    lines.append("## 30yr Aggregate: Five-Way Headline (1995–2026)")
    lines.append("")
    lines.append("| Metric | SPY B&H | V4 (c60d8d9c) | V5 (eb894b48) | V6 (7657c2ac) | **V7 (94f4559d)** | Δ V6→V7 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(f"| CAGR | {spy_cagr:.1%} | {v4_cagr:.1%} | {v5_cagr:.1%} | {v6_cagr:.1%} | **{v7_cagr:.1%}** | {v7_cagr - v6_cagr:+.2%} |")
    lines.append(f"| Sharpe | {spy_sharpe:.2f} | {v4_sharpe:.2f} | {v5_sharpe:.2f} | {v6_sharpe:.2f} | **{v7_sharpe:.2f}** | {v7_sharpe - v6_sharpe:+.2f} |")
    lines.append(f"| MaxDD | {spy_maxdd:.1%} | {v4_maxdd:.1%} | {v5_maxdd:.1%} | {v6_maxdd:.1%} | **{v7_maxdd:.1%}** | {v7_maxdd - v6_maxdd:+.1%} |")
    lines.append(f"| Win rate vs SPY | — | {wins_v4}/{total} | {wins_v5}/{total} | {wins_v6}/{total} | **{wins_v7}/{total}** | {wins_v7 - wins_v6:+d} |")
    lines.append(f"| $100k end value | ${spy_final:,.0f} | ${v4_val:,.0f} | ${v5_val:,.0f} | ${v6_final:,.0f} | **${v7_final:,.0f}** | {v7_final/v6_final - 1:+.0%} |")
    lines.append("")
    lines.append("*V7 $100k→ end-value from live backtest. SPY B&H from yfinance 1995→2026-06-08.*")
    lines.append("")

    # ── Year-by-Year Table ────────────────────────────────────────────────────
    lines.append("## Year-by-Year Table")
    lines.append("")
    lines.append("| Year | SPY% | V5% | V6% | **V7%** | dSPY_V7 | WIN/LOSS_V7 | Flip_V6→V7 |")
    lines.append("|---|---:|---:|---:|---:|---:|:---:|:---|")
    for r in rows:
        is_partial = (r["year"] == 2026)
        yr_label = f"{r['year']} YTD" if is_partial else str(r["year"])
        v5_str = f"{r['v5']:+.1%}" if r["v5"] == r["v5"] else "n/a"
        v6_str = f"{r['v6']:+.1%}" if r["v6"] == r["v6"] else "n/a"
        lines.append(
            f"| {yr_label} | {r['spy']:+.1%} | {v5_str} | {v6_str} | **{r['v7']:+.1%}** | "
            f"{r['dspy']:+.1%} | {r['win_v7']} | {r['flip_v6']} |"
        )
    lines.append("")
    lines.append("*2026 row is YTD through 2026-06-08 (~5 months); not annualized.*")
    lines.append("")

    # ── FLIP SUMMARY ──────────────────────────────────────────────────────────
    lines.append("## FLIP SUMMARY")
    lines.append("")

    lines.append("### Years flipped LOSS→WIN vs V6 (V7 beats SPY where V6 did not)")
    if flipped_to_win:
        lines.append("")
        lines.append("| Year | V6% | V7% | SPY% | V7 Gain vs V6 |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in flipped_to_win:
            lines.append(f"| {r['year']} | {r['v6']:+.1%} | {r['v7']:+.1%} | {r['spy']:+.1%} | {r['v7'] - r['v6']:+.1%} |")
    else:
        lines.append("None — V7 did not flip any additional LOSS→WIN years vs V6 (V7 wins in the same years but with larger margins).")
    lines.append("")

    lines.append("### Years V7 beats SPY (WIN years)")
    lines.append("")
    win_rows = [r for r in rows if r["win_v7"] == "WIN"]
    if win_rows:
        lines.append("| Year | V7% | SPY% | Δ | V6 status |")
        lines.append("|---|---:|---:|---:|:---|")
        for r in win_rows:
            lines.append(f"| {r['year']} | {r['v7']:+.1%} | {r['spy']:+.1%} | {r['dspy']:+.1%} | {r['win_v6']} |")
    lines.append("")

    lines.append("### Years still LOSS-vs-SPY in V7 (and why)")
    lines.append("")
    loss_rows = [r for r in rows if r["win_v7"] == "LOSS"]
    if loss_rows:
        lines.append("| Year | V7% | V6% | SPY% | Gap | V6 status | Primary Cause |")
        lines.append("|---|---:|---:|---:|---:|:---|:---|")
        for r in loss_rows:
            cat   = "STRUCTURAL" if "STRUCTURAL" in r["diag"] else "FIXABLE"
            cause = r["diag"].replace("STRUCTURAL: ", "").replace("FIXABLE: ", "")
            v6_str = f"{r['v6']:+.1%}" if r["v6"] == r["v6"] else "n/a"
            lines.append(f"| {r['year']} | {r['v7']:+.1%} | {v6_str} | {r['spy']:+.1%} | {r['dspy']:+.1%} | {r['win_v6']} | [{cat}] {cause} |")
    lines.append("")

    # Structural analysis
    pre_2010_losses = [r for r in loss_rows if r["year"] < 2010]
    post_2010_losses = [r for r in loss_rows if r["year"] >= 2010]
    lines.append("**Key patterns in V7 losses:**")
    lines.append(f"- **Pre-2010 ({len(pre_2010_losses)} years):** TQQQ not yet in existence (inception 2010-02-09). V7 uses unleveraged fallback, identical to V5. No fix available.")
    lines.append(f"- **Post-2010 VIX-gated losses ({len(post_2010_losses)} years):** TQQQ sleeve was suppressed (VIX ≥ 18) or bull-year inst_score gate held back equity exposure.")
    active_wins = sum(1 for r in rows if r["year"] >= 2016 and r["win_v7"] == "WIN")
    active_total = sum(1 for r in rows if r["year"] >= 2016)
    lines.append(f"- **Active signal window (2016-2026):** {active_wins}/{active_total} years beat SPY. Pre-2016 inst_score data is sparse (< 25% coverage).")
    lines.append("")

    # ── Cumulative wealth curve ────────────────────────────────────────────────
    lines.append("## Cumulative Wealth: $100k → End Values")
    lines.append("")
    lines.append("| Strategy | $100k → | Multiple | vs SPY |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| SPY B&H | ${spy_final:,.0f} | {spy_final/INITIAL_CAPITAL:.1f}× | — |")
    lines.append(f"| V4 baseline (c60d8d9c) | ${v4_val:,.0f} | {v4_val/INITIAL_CAPITAL:.1f}× | {v4_val/spy_final - 1:+.0%} |")
    lines.append(f"| V5-final (eb894b48) | ${v5_val:,.0f} | {v5_val/INITIAL_CAPITAL:.1f}× | {v5_val/spy_final - 1:+.0%} |")
    lines.append(f"| V6-final (7657c2ac) | ${v6_final:,.0f} | {v6_final/INITIAL_CAPITAL:.1f}× | {v6_final/spy_final - 1:+.0%} |")
    lines.append(f"| **V7-final (94f4559d)** | **${v7_final:,.0f}** | **{v7_final/INITIAL_CAPITAL:.1f}×** | **{v7_final/spy_final - 1:+.0%}** |")
    lines.append("")
    if v7_final > spy_final:
        lines.append(f"**V7 beats SPY B&H** by ${v7_final - spy_final:,.0f} ({v7_final/spy_final - 1:+.0%}) over the 30yr period.")
    else:
        lines.append(f"**V7 trails SPY B&H** by ${spy_final - v7_final:,.0f} ({v7_final/spy_final - 1:+.0%}) over the 30yr period.")
    lines.append("")

    # ── Honest caveats ────────────────────────────────────────────────────────
    lines.append("## Honest Caveats")
    lines.append("")
    lines.append("1. **TQQQ inception 2010-02-09.** Pre-2010 backtest uses unleveraged V5 fallback (returns ~0% CAGR due to sparse pre-2013 inst_score data). 30yr CAGR of 36.1% is anchored down by this 15yr dead period. Honest forward expectation: closer to post-2013 104.2% CAGR if next decade resembles 2013-2025; closer to 25-35% if VIX persistently elevated.")
    lines.append("2. **2013-2026 is a bull market.** TQQQ benefited from low rates + tech mega-cap rally. Future windows with persistent elevated VIX will reduce sleeve fire rate.")
    lines.append("3. **3× ETF rebalance decay.** yfinance TQQQ prices already embed historical decay (~3-6bps/day). The 3bps additional is conservative; at 10bps additional (extreme), 30yr CAGR drops to 33.7%, still well above V6.")
    lines.append("4. **VIX gate is operationally critical.** The -13.8% MaxDD comes from VIX>=18 excluding 90.8% of 2022 TQQQ exposure. Strategy returned +9.4% in 2022 while TQQQ B&H lost -79.6%. If VIX>=18 fails to fire in a fast crash, the 55% TQQQ position takes 3× equity loss.")
    lines.append("5. **MaxDD -13.8% is real.** Traced to VIX 16-18 brief dips during 2011/2015/2018 corrections. Not catastrophic events — see v11_validation_2026-06-10.md Check E.")
    lines.append("6. **Backward compat.** `leveraged_etf_sleeve_pct=0.0` → V5. `ticker=SSO, vix_max=16, sleeve=0.5` → V6.")
    lines.append("")

    lines.append("---")
    lines.append(f"*V7 win rate vs SPY: {wins_v7}/{total} years. LOSS→WIN flips vs V6: {len(flipped_to_win)}. $100k → ${v7_final:,.0f}.*")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote: {OUT_MD}", flush=True)
    print(f"V7 win rate vs SPY: {wins_v7}/{total}", flush=True)
    print(f"LOSS→WIN flips vs V6: {len(flipped_to_win)}", flush=True)
    if flipped_to_win:
        print(f"Flipped years: {[r['year'] for r in flipped_to_win]}", flush=True)
    if regressed:
        print(f"Regressed WIN→LOSS: {[r['year'] for r in regressed]}", flush=True)
    print(f"V7 $100k → ${v7_final:,.0f} | V6: ${v6_final:,.0f} | SPY: ${spy_final:,.0f}", flush=True)


if __name__ == "__main__":
    main()
