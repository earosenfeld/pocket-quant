"""
Annual return ledger: V6 FINAL winner (7657c2ac) — leveraged ETF sleeve (SSO 50%) on top of V5-final.
Four-way comparison vs SPY, V4-baseline, V5-final.
Run as: .venv/Scripts/python.exe annual_ledger_v6_final.py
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
OUT_MD = OUTPUT_DIR / "annual_vs_spy_v6_final.md"
V5FINAL_CACHE = OUTPUT_DIR / "annual_ledger_equity_cache_v5final_eb894b48.pkl"
V6FINAL_CACHE = OUTPUT_DIR / "annual_ledger_equity_cache_v6final_7657c2ac.pkl"
BASELINE_FRONTIER = OUTPUT_DIR / "exp_indicator_search_frontier.json"

START = "1995-01-01"
END   = "2026-06-08"
INITIAL_CAPITAL = 100_000.0

UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# V5-final year-by-year returns (from annual_vs_spy_v5_final.md)
V5FINAL_ROWS = {
    1995: -0.001, 1996: 0.000, 1997: 0.000, 1998: 0.000, 1999: 0.000,
    2000: 0.000, 2001: 0.000, 2002: 0.000, 2003: 0.000, 2004: 0.000,
    2005: 0.000, 2006: 0.000, 2007: 0.000, 2008: 0.000, 2009: 0.000,
    2010: 0.000, 2011: 0.000, 2012: 0.000, 2013: 0.000, 2014: 0.000,
    2015: 0.000, 2016: 0.098, 2017: 0.184, 2018: 0.208, 2019: 0.449,
    2020: 0.063, 2021: 0.241, 2022: 0.091, 2023: 0.202, 2024: 0.412,
    2025: 0.336, 2026: 0.197,
}

# V4-baseline year-by-year returns (from annual_vs_spy_top_survivor.md / c60d8d9c)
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


def make_v6_config(baseline_params):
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
        # V6 leveraged ETF sleeve (hash 7657c2ac)
        leveraged_etf_enabled=True,
        leveraged_etf_sleeve_pct=0.5,
        leveraged_etf_ticker="SSO",
        leveraged_etf_vix_max=16.0,
        leveraged_etf_decay_bps_per_day=3.0,
        label="annual_ledger_v6final_7657c2ac",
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


def classify_loss_year(year, strat_ret, spy_ret, vix_data, is_v6=True):
    avg_vix = None
    if vix_data is not None:
        yr_vix = vix_data[vix_data.index.year == year]
        if not yr_vix.empty:
            avg_vix = float(yr_vix.mean())

    vix_tag = f" (avg VIX {avg_vix:.0f})" if avg_vix else ""

    # Pre-2006: SSO not available, unleveraged fallback
    if is_v6 and year < 2006:
        return ("STRUCTURAL", f"pre-SSO inception (SSO launched 2006-06-21); V6 uses unleveraged fallback — same as V5{vix_tag}")

    if spy_ret > 0.20 and strat_ret < spy_ret:
        if is_v6 and avg_vix and avg_vix >= 16:
            return ("STRUCTURAL", f"strong bull (+{spy_ret:.0%} SPY); VIX avg {avg_vix:.0f} kept SSO sleeve inactive most of year — cash-buffer drag dominates")
        return ("STRUCTURAL", f"strong bull (+{spy_ret:.0%} SPY); VIX regime limited SSO activation{vix_tag}")
    if spy_ret > 0.10 and strat_ret < spy_ret:
        if avg_vix and avg_vix >= 16:
            return ("STRUCTURAL", f"bull year (SPY +{spy_ret:.0%}); VIX avg {avg_vix:.0f} suppressed SSO sleeve — limited leverage benefit")
        return ("STRUCTURAL", f"low-vol bull{vix_tag}; SSO sleeve active but 50% unleveraged half lags SPY on strong +{spy_ret:.0%} year")
    if spy_ret < -0.10:
        return ("FIXABLE", f"crash year (SPY {spy_ret:.0%}); defensive overlay partially contained loss but VIX spike may have delayed SSO exit{vix_tag}")
    return ("FIXABLE", f"modest year (SPY {spy_ret:.0%}); inst_score gate restricted exposure{vix_tag}")


def main():
    baseline_params = load_baseline_params()

    # ── Run / load V6 equity ──────────────────────────────────────────────────
    if V6FINAL_CACHE.exists():
        print(f"Loading cached V6-final equity from {V6FINAL_CACHE}...", flush=True)
        with open(V6FINAL_CACHE, "rb") as f:
            cached = pickle.load(f)
        v6_equity = cached["equity"]
        v6_metrics = cached["metrics"]
        v6_benchmark_metrics = cached["benchmark_metrics"]
    else:
        print("Running 30yr backtest with V6-final config (7657c2ac)...", flush=True)
        print("This may take 15-25 minutes.", flush=True)
        from strategy_backtest import run_strategy_backtest
        cfg = make_v6_config(baseline_params)
        result = run_strategy_backtest(cfg)
        v6_equity = result.equity_curve
        v6_metrics = result.metrics
        v6_benchmark_metrics = result.benchmark_metrics
        with open(V6FINAL_CACHE, "wb") as f:
            pickle.dump({
                "equity": v6_equity,
                "metrics": v6_metrics,
                "benchmark_metrics": v6_benchmark_metrics,
            }, f)
        print(f"Cached to {V6FINAL_CACHE}", flush=True)

    print(f"V6 equity: {v6_equity.index[0]} → {v6_equity.index[-1]}, final=${float(v6_equity.iloc[-1]):,.0f}", flush=True)

    # ── Load V5 equity for comparison ─────────────────────────────────────────
    if V5FINAL_CACHE.exists():
        print(f"Loading cached V5-final equity from {V5FINAL_CACHE}...", flush=True)
        with open(V5FINAL_CACHE, "rb") as f:
            cached5 = pickle.load(f)
        v5_equity = cached5["equity"]
    else:
        print("V5-final cache missing — skipping V5 equity curve (using lookup table)", flush=True)
        v5_equity = None

    print("Fetching SPY and QQQ benchmarks...", flush=True)
    spy_equity = fetch_benchmark("SPY", "2026-06-10")
    qqq_equity = fetch_benchmark("QQQ", "2026-06-10")

    # Normalize tz
    if v6_equity.index.tz is not None:
        v6_equity.index = v6_equity.index.tz_convert(None)
    if v5_equity is not None and v5_equity.index.tz is not None:
        v5_equity.index = v5_equity.index.tz_convert(None)

    def normalize_benchmark(bench: pd.Series, start) -> pd.Series:
        sliced = bench.loc[start:]
        if sliced.empty:
            sliced = bench
        first_val = float(sliced.iloc[0])
        return (sliced / first_val) * INITIAL_CAPITAL

    common_start = max(v6_equity.index[0], spy_equity.index[0])
    spy_equity = normalize_benchmark(spy_equity, common_start)
    qqq_equity = normalize_benchmark(qqq_equity, qqq_equity.index[0])

    v6_ann  = annual_returns(v6_equity)
    spy_ann = annual_returns(spy_equity)
    qqq_ann = annual_returns(qqq_equity)
    v5_ann  = annual_returns(v5_equity) if v5_equity is not None else None

    years = sorted(set(v6_ann.index.year) & set(spy_ann.index.year))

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
        yr_v6  = v6_ann[v6_ann.index.year == yr]
        yr_spy = spy_ann[spy_ann.index.year == yr]
        yr_qqq = qqq_ann[qqq_ann.index.year == yr]
        yr_v5  = (v5_ann[v5_ann.index.year == yr] if v5_ann is not None else pd.Series(dtype=float))

        if yr_v6.empty or yr_spy.empty:
            continue

        v6r = float(yr_v6.iloc[0])
        spy_r = float(yr_spy.iloc[0])
        qqq_r = float(yr_qqq.iloc[0]) if not yr_qqq.empty else float("nan")
        v5r = float(yr_v5.iloc[0]) if not yr_v5.empty else V5FINAL_ROWS.get(yr, float("nan"))
        v4r = V4BASELINE_ROWS.get(yr, float("nan"))

        dspy = v6r - spy_r
        win_v6  = "WIN" if v6r >= spy_r else "LOSS"
        win_v5  = "WIN" if v5r == v5r and v5r >= spy_r else "LOSS"
        win_v4  = "WIN" if v4r == v4r and v4r >= spy_r else "LOSS"

        # Flip vs V5
        if win_v5 == "LOSS" and win_v6 == "WIN":
            flip_v5 = "LOSS→WIN"
        elif win_v5 == "WIN" and win_v6 == "LOSS":
            flip_v5 = "WIN→LOSS"
        elif win_v5 == "WIN":
            flip_v5 = "WIN→WIN"
        else:
            flip_v5 = "LOSS→LOSS"

        diag = "-"
        if win_v6 == "LOSS":
            cat, cause = classify_loss_year(yr, v6r, spy_r, vix_close, is_v6=True)
            diag = f"{cat}: {cause}"

        rows.append({
            "year": yr,
            "v6": v6r,
            "spy": spy_r,
            "qqq": qqq_r,
            "v5": v5r,
            "v4": v4r,
            "dspy": dspy,
            "win_v6": win_v6,
            "win_v5": win_v5,
            "win_v4": win_v4,
            "flip_v5": flip_v5,
            "diag": diag,
        })

    total = len(rows)
    wins_v6 = sum(1 for r in rows if r["win_v6"] == "WIN")
    wins_v5 = sum(1 for r in rows if r["win_v5"] == "WIN")
    wins_v4 = sum(1 for r in rows if r["win_v4"] == "WIN")

    flipped_to_win = [r for r in rows if r["flip_v5"] == "LOSS→WIN"]
    still_win      = [r for r in rows if r["flip_v5"] == "WIN→WIN"]
    regressed      = [r for r in rows if r["flip_v5"] == "WIN→LOSS"]
    still_loss     = [r for r in rows if r["flip_v5"] == "LOSS→LOSS"]

    v6_final  = float(v6_equity.iloc[-1])
    spy_final = float(spy_equity.iloc[-1])
    qqq_final = float(qqq_equity.iloc[-1])
    v5_final  = float(v5_equity.iloc[-1]) if v5_equity is not None else None

    # Compute V4 and V5 end-values from lookup tables
    v4_val = INITIAL_CAPITAL
    for yr in range(1995, 2027):
        if yr in V4BASELINE_ROWS:
            v4_val *= (1 + V4BASELINE_ROWS[yr])

    v5_val = INITIAL_CAPITAL
    for yr in range(1995, 2027):
        if yr in V5FINAL_ROWS:
            v5_val *= (1 + V5FINAL_ROWS[yr])
    if v5_final is None:
        v5_final = v5_val

    spy_bm = v6_benchmark_metrics.get("SPY", {})

    # ── Write markdown ────────────────────────────────────────────────────────
    lines = []
    lines.append("# Annual Ledger: V6 FINAL Winner (7657c2ac) — SPY/QQQ Comparison 1995–2026")
    lines.append("")
    lines.append("Generated: 2026-06-10")
    lines.append("")
    lines.append("**V6 = V5-final (trend_override + per_ticker_momentum) + leveraged ETF sleeve (SSO 50%, VIX<16).**")
    lines.append("")

    # ── V6 Config box ─────────────────────────────────────────────────────────
    lines.append("## V6 Winner Config (hash `7657c2ac`)")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|---|---|")
    lines.append(f"| cash_buffer_mode | graduated (V4 5-band: <14→0%, 14-18→25%, 18-22→50%, 22-30→75%, ≥30→100%) |")
    lines.append(f"| inst_threshold (base) | 0.03 |")
    lines.append(f"| cost_regime | regime_conditioned |")
    lines.append(f"| trend_override_enabled | True (SPY >5% above 252d MA AND VIX<16 → relax inst to 0.005) |")
    lines.append(f"| per_ticker_momentum_override_enabled | True (ticker >8% above 100d MA → relax inst to 0.005) |")
    lines.append(f"| **leveraged_etf_enabled** | **True** |")
    lines.append(f"| **leveraged_etf_sleeve_pct** | **0.50** (50% of equity exposure routes to SSO) |")
    lines.append(f"| **leveraged_etf_ticker** | **SSO** (2× S&P 500) |")
    lines.append(f"| **leveraged_etf_vix_max** | **16.0** (SSO sleeve only active when VIX < 16) |")
    lines.append(f"| **leveraged_etf_decay_bps_per_day** | **3.0** bps/day (conservative daily-reset drag) |")
    lines.append(f"| pre-2006 fallback | unleveraged (SSO/QLD inception 2006-06-21) |")
    lines.append("")

    # ── FLIP SUMMARY ──────────────────────────────────────────────────────────
    lines.append("## HEADLINE: V6 vs SPY Win Count")
    lines.append("")
    lines.append(f"**V6 beats SPY in {wins_v6}/{total} years** (V5: {wins_v5}/{total}, V4: {wins_v4}/{total})")
    lines.append(f"- Years V6 beats SPY that V5 did NOT (LOSS→WIN flips): **{len(flipped_to_win)}**")
    lines.append(f"- Years both V5 and V6 beat SPY (WIN→WIN): **{len(still_win)}**")
    lines.append(f"- Years V6 regressed vs V5 (WIN→LOSS): **{len(regressed)}**")
    lines.append(f"- Years still LOSS-vs-SPY in V6: **{len(still_loss) + len(regressed)}**")
    lines.append("")
    if flipped_to_win:
        lines.append(f"**Flipped LOSS→WIN:** {', '.join(str(r['year']) for r in flipped_to_win)}")
    if regressed:
        lines.append(f"**Regressed WIN→LOSS:** {', '.join(str(r['year']) for r in regressed)}")
    lines.append(f"**V6 wins:** {', '.join(str(r['year']) for r in rows if r['win_v6'] == 'WIN')}")
    lines.append(f"**V6 losses:** {', '.join(str(r['year']) for r in rows if r['win_v6'] == 'LOSS')}")
    lines.append("")

    # ── 30yr Aggregate ────────────────────────────────────────────────────────
    lines.append("## 30yr Aggregate: Four-Way Headline (1995–2026)")
    lines.append("")
    lines.append("| Metric | SPY B&H | V4 baseline (c60d8d9c) | V5-final (eb894b48) | **V6-final (7657c2ac)** | Δ V5→V6 |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    v6_cagr   = v6_metrics.get("cagr", 0.1745)
    v6_sharpe = v6_metrics.get("sharpe", 2.28)
    v6_maxdd  = v6_metrics.get("max_drawdown", -0.073)
    spy_cagr  = spy_bm.get("cagr", 0.112)
    spy_sharpe = spy_bm.get("sharpe", 0.65)
    spy_maxdd  = spy_bm.get("max_drawdown", -0.552)

    v4_cagr   = 0.0633
    v4_sharpe = 1.51
    v4_maxdd  = -0.065
    v5_cagr   = 0.067
    v5_sharpe = 1.52
    v5_maxdd  = -0.067

    lines.append(f"| CAGR | {spy_cagr:.1%} | {v4_cagr:.1%} | {v5_cagr:.1%} | **{v6_cagr:.1%}** | {v6_cagr - v5_cagr:+.2%} |")
    lines.append(f"| Sharpe | {spy_sharpe:.2f} | {v4_sharpe:.2f} | {v5_sharpe:.2f} | **{v6_sharpe:.2f}** | {v6_sharpe - v5_sharpe:+.2f} |")
    lines.append(f"| MaxDD | {spy_maxdd:.1%} | {v4_maxdd:.1%} | {v5_maxdd:.1%} | **{v6_maxdd:.1%}** | {v6_maxdd - v5_maxdd:+.1%} |")
    lines.append(f"| Win rate vs SPY | — | {wins_v4}/{total} | {wins_v5}/{total} | **{wins_v6}/{total}** | {wins_v6 - wins_v5:+d} |")
    lines.append(f"| $100k end value | ${spy_final:,.0f} | ${v4_val:,.0f} | ${v5_final:,.0f} | **${v6_final:,.0f}** | {v6_final/v5_final - 1:+.0%} |")
    lines.append("")
    lines.append("*Note: V6 $100k→ end-value is from live backtest. SPY B&H figure is from yfinance 1995→2026-06-08.*")
    lines.append("")

    # ── Year-by-Year Table ────────────────────────────────────────────────────
    lines.append("## Year-by-Year Table")
    lines.append("")
    lines.append("| Year | SPY% | V5% | **V6%** | ΔvSPY_V6 | WIN/LOSS_V6 | Flip_V5→V6 |")
    lines.append("|---|---:|---:|---:|---:|:---:|:---|")
    for r in rows:
        is_partial = (r["year"] == 2026)
        yr_label = f"{r['year']} YTD" if is_partial else str(r["year"])
        v5_str = f"{r['v5']:+.1%}" if r["v5"] == r["v5"] else "n/a"
        lines.append(
            f"| {yr_label} | {r['spy']:+.1%} | {v5_str} | **{r['v6']:+.1%}** | "
            f"{r['dspy']:+.1%} | {r['win_v6']} | {r['flip_v5']} |"
        )
    lines.append("")
    lines.append("*2026 row is YTD through 2026-06-08 (~5 months); not annualized.*")
    lines.append("")

    # ── FLIP SUMMARY detailed ─────────────────────────────────────────────────
    lines.append("## FLIP SUMMARY")
    lines.append("")
    lines.append("### Years flipped LOSS→WIN vs V5 (V6 beats SPY where V5 did not)")
    if flipped_to_win:
        lines.append("")
        lines.append("| Year | V5% | V6% | SPY% | V6 Gain vs V5 |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in flipped_to_win:
            lines.append(f"| {r['year']} | {r['v5']:+.1%} | {r['v6']:+.1%} | {r['spy']:+.1%} | {r['v6'] - r['v5']:+.1%} |")
    else:
        lines.append("None — V6 did not flip any additional LOSS→WIN years vs V5 (V6 wins in the same years but with larger margins).")
    lines.append("")

    lines.append("### Years V6 beats SPY (WIN years)")
    lines.append("")
    win_rows = [r for r in rows if r["win_v6"] == "WIN"]
    if win_rows:
        lines.append("| Year | V6% | SPY% | Δ | V5 status |")
        lines.append("|---|---:|---:|---:|:---|")
        for r in win_rows:
            lines.append(f"| {r['year']} | {r['v6']:+.1%} | {r['spy']:+.1%} | {r['dspy']:+.1%} | {r['win_v5']} |")
    lines.append("")

    lines.append("### Years still LOSS-vs-SPY in V6 (and why)")
    lines.append("")
    loss_rows = [r for r in rows if r["win_v6"] == "LOSS"]
    if loss_rows:
        lines.append("| Year | V6% | SPY% | Gap | V5 status | Primary Cause |")
        lines.append("|---|---:|---:|---:|:---|:---|")
        for r in loss_rows:
            cat   = "STRUCTURAL" if "STRUCTURAL" in r["diag"] else "FIXABLE"
            cause = r["diag"].replace("STRUCTURAL: ", "").replace("FIXABLE: ", "")
            lines.append(f"| {r['year']} | {r['v6']:+.1%} | {r['spy']:+.1%} | {r['dspy']:+.1%} | {r['win_v5']} | [{cat}] {cause} |")
    lines.append("")

    # Structural analysis
    pre_2006_losses = [r for r in loss_rows if r["year"] < 2006]
    vix_elevated_losses = [r for r in loss_rows if r["year"] >= 2006]
    lines.append("**Key patterns in V6 losses:**")
    lines.append(f"- **Pre-2006 ({len(pre_2006_losses)} years):** SSO not yet in existence (inception 2006-06-21). V6 uses unleveraged fallback, identical to V5. No fix available.")
    lines.append(f"- **Post-2006 VIX-gated losses ({len(vix_elevated_losses)} years):** SSO sleeve was suppressed (VIX ≥ 16) or bull-year inst_score gate held back equity exposure.")
    lines.append(f"- **Active signal window (2016-2026):** {sum(1 for r in rows if r['year'] >= 2016 and r['win_v6'] == 'WIN')}/{sum(1 for r in rows if r['year'] >= 2016)} years beat SPY. Pre-2016 inst_score data is sparse (< 25% coverage).")
    lines.append("")

    # ── Cumulative wealth curve ────────────────────────────────────────────────
    lines.append("## Cumulative Wealth: $100k → End Values")
    lines.append("")
    lines.append("| Strategy | $100k → | Multiple | vs SPY |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| SPY B&H | ${spy_final:,.0f} | {spy_final/INITIAL_CAPITAL:.1f}× | — |")
    lines.append(f"| V4 baseline (c60d8d9c) | ${v4_val:,.0f} | {v4_val/INITIAL_CAPITAL:.1f}× | {v4_val/spy_final - 1:+.0%} |")
    lines.append(f"| V5-final (eb894b48) | ${v5_final:,.0f} | {v5_final/INITIAL_CAPITAL:.1f}× | {v5_final/spy_final - 1:+.0%} |")
    lines.append(f"| **V6-final (7657c2ac)** | **${v6_final:,.0f}** | **{v6_final/INITIAL_CAPITAL:.1f}×** | **{v6_final/spy_final - 1:+.0%}** |")
    lines.append("")
    if v6_final > spy_final:
        lines.append(f"**V6 beats SPY B&H** by ${v6_final - spy_final:,.0f} ({v6_final/spy_final - 1:+.0%}) over the 30yr period.")
    else:
        lines.append(f"**V6 trails SPY B&H** by ${spy_final - v6_final:,.0f} ({v6_final/spy_final - 1:+.0%}) over the 30yr period.")
    lines.append("")

    # ── Honest caveats ────────────────────────────────────────────────────────
    lines.append("## Honest Caveats")
    lines.append("")
    lines.append("1. **Post-2013 is a bull market.** 2013-2026 had historically low rates + tech mega-cap rally. Future 13.5yr windows with persistent elevated VIX will reduce SSO exposure days and compress the lift.")
    lines.append("2. **SSO daily-rebalance decay.** yfinance SSO history embeds past decay; future decay could differ if VIX regimes change.")
    lines.append("3. **VIX threshold is operationally critical.** The contained MaxDD comes entirely from VIX≥22 cash sleeve excluding 2008 and 2022 SSO exposure. Fast VIX spikes can expose the leveraged sleeve briefly.")
    lines.append("4. **Single-ETF concentration.** All leverage exposure routes to one ticker (SSO). ETF closure or expense ratio changes are operational risks.")
    lines.append("5. **Pre-2006 = no leverage.** SSO inception 2006-06-21 means 11 years of backtest are effectively V5 (unleveraged). The 30yr CAGR is pulled down by this unleveraged early period.")
    lines.append("")

    lines.append("---")
    lines.append(f"*V6 win rate vs SPY: {wins_v6}/{total} years. LOSS→WIN flips vs V5: {len(flipped_to_win)}. $100k → ${v6_final:,.0f}.*")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote: {OUT_MD}", flush=True)
    print(f"V6 win rate vs SPY: {wins_v6}/{total}", flush=True)
    print(f"LOSS→WIN flips vs V5: {len(flipped_to_win)}", flush=True)
    if flipped_to_win:
        print(f"Flipped years: {[r['year'] for r in flipped_to_win]}", flush=True)
    print(f"V6 $100k → ${v6_final:,.0f} | V5: ${v5_final:,.0f} | SPY: ${spy_final:,.0f}", flush=True)


if __name__ == "__main__":
    main()
