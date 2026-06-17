#!/usr/bin/env python3
"""
Experiment 38: Form 4 insider-buy signal — IC analysis + backtest integration.

Steps:
1. IC analysis: Spearman IC of form4_score vs 30/60/90d forward returns
   on combined mega-cap + mid-cap universe (from exp10/exp16 caches).
2. Integration backtest: enable_form4_ranking=True as ranking tiebreaker
   on W2/W3/W6 windows. Bootstrap CI on Sharpe delta vs baseline.
3. Verdict: SHIP / PARK / NO-SHIP.

Data source: cached per-CIK form4 data from exp10/exp16 experiments.
No new EDGAR fetching required — uses only existing cache.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

warnings.filterwarnings("ignore")

CWD    = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

from form4_signal import seed_form4_cache_from_legacy, precompute_form4_lookup, CACHE_DIR
from strategy_backtest import BacktestConfig, run_strategy_backtest as _run_bt

# ── Constants ──────────────────────────────────────────────────────────────────

WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01"),
    ("W3", "2019-01-01", "2022-01-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

N_BOOTSTRAP = 1000
RNG_SEED    = 42

# Combined universe: exp10 mega-caps + exp16 mid-caps (all already cached)
UNIVERSE_MEGA = [
    "AAPL", "AMD", "AMZN", "AVGO", "BAC", "COST", "GOOGL", "HD", "INTC",
    "JNJ", "JPM", "KO", "MA", "META", "MSFT", "NVDA", "PG", "TSLA", "UNH", "V",
]
UNIVERSE_MID = [
    "BRO", "BOOT", "BURL", "CALM", "CATY", "CENT", "CHCO", "CHRD", "CRVL",
    "DKL", "EXAS", "EXLS", "EXPO", "FIVE", "GBCI", "GGG", "HSIC", "INGR",
    "KAI", "MANH", "MASI", "MGPI", "MIDD", "MUSA", "NGL", "NWE", "OMCL",
    "POST", "PRGS", "RLI", "SAIC", "SFNC", "SFM", "TFX", "TREX", "TTWO",
    "UFPI",
]
# Strategy backtest universe (from universe.yaml equities only)
STRAT_UNIVERSE = [
    "AMD", "AMZN", "BA", "BAC", "CVS", "DG", "DIS", "EDIT", "GOOGL",
    "ILMN", "INO", "INTC", "JNJ", "META", "MMM", "MSFT", "NIO", "NVDA",
    "PATH", "PINS", "PLTR", "POET", "PTON", "PYPL", "SHOP", "SMTC",
    "SYRE", "T", "TDOC", "TSLA", "TSN", "USB", "WBD", "ZM",
]

IC_UNIVERSE = sorted(set(UNIVERSE_MEGA) | set(UNIVERSE_MID))

IC_PRICE_CACHE = OUTPUT / "exp38_price_cache.parquet"


# ── Step 1: IC analysis ────────────────────────────────────────────────────────

def run_ic_analysis() -> dict:
    """
    Compute Spearman IC of form4_score vs forward returns.
    Uses existing cached transaction data — no new EDGAR calls.
    """
    print("\n=== Step 1: IC Analysis ===")

    # Seed per-CIK caches from exp10/exp16 legacy data
    seeded = seed_form4_cache_from_legacy()
    print(f"  Seeded {seeded} CIK caches from legacy data")
    print(f"  CIK cache files: {len(list(CACHE_DIR.glob('CIK*.json')))}")

    # Precompute form4 lookup for IC universe (2022-2025, where data exists)
    print(f"  Building form4 lookup for {len(IC_UNIVERSE)} tickers, 2022-01-01 to 2025-04-30 ...")
    form4_lkp = precompute_form4_lookup(
        tickers=IC_UNIVERSE,
        start_date="2022-01-01",
        end_date="2025-04-30",
        lookback_days=90,
        weekly_stride=7,
    )
    print(f"  form4 lookup entries: {len(form4_lkp)}")
    if not form4_lkp:
        print("  [WARN] No form4 lookup entries — IC analysis will be null")
        return {"ic_30d": 0.0, "ic_60d": 0.0, "ic_90d": 0.0,
                "t_30d": 0.0, "t_60d": 0.0, "t_90d": 0.0,
                "n_30d": 0, "n_60d": 0, "n_90d": 0, "status": "no_data"}

    # Load prices
    tickers_with_data = list(set(tk for (tk, _) in form4_lkp.keys()))
    if IC_PRICE_CACHE.exists():
        prices = pd.read_parquet(IC_PRICE_CACHE)
        print(f"  Loaded price cache ({prices.shape})")
    else:
        print(f"  Downloading prices for {len(IC_UNIVERSE)} tickers ...")
        raw = yf.download(IC_UNIVERSE, start="2021-07-01", end="2025-06-01",
                          auto_adjust=True, progress=False)
        prices = raw["Close"].copy()
        prices.to_parquet(IC_PRICE_CACHE)
        print(f"  Saved price cache ({prices.shape})")
    prices.index = pd.to_datetime(prices.index)

    # Compute IC for 30d, 60d, 90d forward returns
    records_30d, records_60d, records_90d = [], [], []
    dates = sorted(set(dt for (_, dt) in form4_lkp.keys()))

    for date_str in dates:
        d = pd.Timestamp(date_str)
        d_30 = d + pd.Timedelta(days=30)
        d_60 = d + pd.Timedelta(days=60)
        d_90 = d + pd.Timedelta(days=90)

        if d_30 > prices.index[-1]:
            continue

        tickers_today = [tk for (tk, dt) in form4_lkp.keys() if dt == date_str]
        if len(tickers_today) < 3:
            continue

        for tk in tickers_today:
            score = form4_lkp.get((tk, date_str), 0.0)
            if tk not in prices.columns:
                continue
            try:
                p0 = float(prices[tk].asof(d))
                if pd.isna(p0) or p0 <= 0:
                    continue
                if d_30 <= prices.index[-1]:
                    p30 = float(prices[tk].asof(d_30))
                    if not pd.isna(p30) and p30 > 0:
                        records_30d.append({"date": date_str, "ticker": tk,
                                            "score": score, "fwd_ret": p30/p0 - 1})
                if d_60 <= prices.index[-1]:
                    p60 = float(prices[tk].asof(d_60))
                    if not pd.isna(p60) and p60 > 0:
                        records_60d.append({"date": date_str, "ticker": tk,
                                            "score": score, "fwd_ret": p60/p0 - 1})
                if d_90 <= prices.index[-1]:
                    p90 = float(prices[tk].asof(d_90))
                    if not pd.isna(p90) and p90 > 0:
                        records_90d.append({"date": date_str, "ticker": tk,
                                            "score": score, "fwd_ret": p90/p0 - 1})
            except Exception:
                continue

    def compute_ic(records, label):
        df = pd.DataFrame(records).dropna()
        if df.empty or len(df) < 20:
            return {"label": label, "ic": 0.0, "t_stat": 0.0,
                    "ci_low": 0.0, "ci_high": 0.0, "n": 0}
        weekly_ics = []
        for _, grp in df.groupby("date"):
            if len(grp) < 4:
                continue
            # All tickers on this date; separate zero-score tickers from non-zero
            nonzero = grp[grp["score"] > 0]
            if len(nonzero) < 3:
                continue
            ic, _ = stats.spearmanr(grp["score"], grp["fwd_ret"])
            if not np.isnan(ic):
                weekly_ics.append(ic)
        if not weekly_ics:
            return {"label": label, "ic": 0.0, "t_stat": 0.0,
                    "ci_low": 0.0, "ci_high": 0.0, "n": 0}
        arr    = np.array(weekly_ics)
        mean_ic = arr.mean()
        sem    = arr.std(ddof=1) / max(np.sqrt(len(arr)), 1)
        t_stat  = mean_ic / sem if sem > 0 else 0.0
        ci = stats.t.interval(0.95, df=max(len(arr)-1, 1), loc=mean_ic, scale=sem)
        return {"label": label, "ic": round(float(mean_ic), 4),
                "t_stat": round(float(t_stat), 3),
                "ci_low": round(float(ci[0]), 4), "ci_high": round(float(ci[1]), 4),
                "n": len(weekly_ics)}

    ic_30 = compute_ic(records_30d, "30d")
    ic_60 = compute_ic(records_60d, "60d")
    ic_90 = compute_ic(records_90d, "90d")

    print(f"  IC 30d:  {ic_30['ic']:.4f} (t={ic_30['t_stat']:.2f}, n={ic_30['n']})")
    print(f"  IC 60d:  {ic_60['ic']:.4f} (t={ic_60['t_stat']:.2f}, n={ic_60['n']})")
    print(f"  IC 90d:  {ic_90['ic']:.4f} (t={ic_90['t_stat']:.2f}, n={ic_90['n']})")

    # Decile analysis on 90d (best horizon per exp16 12w result)
    df90 = pd.DataFrame(records_90d).dropna()
    decile_result = {}
    if not df90.empty and len(df90) >= 50:
        top_rets, ls_rets = [], []
        for _, grp in df90.groupby("date"):
            if len(grp) < 5:
                continue
            grp = grp.sort_values("score", ascending=False)
            n = max(1, len(grp) // 5)
            top_rets.append(grp.iloc[:n]["fwd_ret"].mean())
            ls_rets.append(grp.iloc[:n]["fwd_ret"].mean() - grp.iloc[-n:]["fwd_ret"].mean())

        if top_rets:
            t_arr = np.array(top_rets)
            t_mean, t_sem = t_arr.mean(), t_arr.std(ddof=1)/max(np.sqrt(len(t_arr)),1)
            decile_result = {
                "top_quintile_mean_90d": round(float(t_mean), 4),
                "top_quintile_t": round(float(t_mean/t_sem) if t_sem > 0 else 0.0, 3),
                "ls_mean_90d": round(float(np.mean(ls_rets)), 4),
                "n_periods": len(top_rets),
            }

    return {
        "ic_30d": ic_30, "ic_60d": ic_60, "ic_90d": ic_90,
        "decile_90d": decile_result,
        "n_records_90d": len(records_90d),
        "tickers_with_signal": len(tickers_with_data),
    }


# ── Step 2: Strategy backtest ──────────────────────────────────────────────────

def _base_config(win_id: str, start: str, end: str) -> BacktestConfig:
    return BacktestConfig(
        start_date=start, end_date=end,
        universe=STRAT_UNIVERSE,
        label=f"baseline_{win_id}",
        enable_form4_ranking=False,
    )


def _form4_config(win_id: str, start: str, end: str) -> BacktestConfig:
    return BacktestConfig(
        start_date=start, end_date=end,
        universe=STRAT_UNIVERSE,
        label=f"form4_ranking_{win_id}",
        enable_form4_ranking=True,
    )


def _sharpe(equity_curve: pd.Series) -> float:
    rets = equity_curve.pct_change().dropna()
    if rets.empty or rets.std() == 0:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(252))


def _bootstrap_sharpe_delta(base_rets: np.ndarray, form4_rets: np.ndarray,
                             n=N_BOOTSTRAP) -> tuple[float, float, float]:
    rng = np.random.default_rng(RNG_SEED)
    n_obs = min(len(base_rets), len(form4_rets))
    base_r = base_rets[:n_obs]
    form4_r = form4_rets[:n_obs]
    deltas = []
    for _ in range(n):
        idx = rng.integers(0, n_obs, size=n_obs)
        b = base_r[idx]
        f = form4_r[idx]
        s_b = b.mean() / b.std() * np.sqrt(252) if b.std() > 0 else 0.0
        s_f = f.mean() / f.std() * np.sqrt(252) if f.std() > 0 else 0.0
        deltas.append(s_f - s_b)
    arr = np.array(deltas)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def run_window(win_id: str, start: str, end: str) -> dict:
    print(f"\n  Window {win_id} ({start} to {end}) ...")
    base_cfg  = _base_config(win_id,  start, end)
    form4_cfg = _form4_config(win_id, start, end)

    base_result  = _run_bt(base_cfg)
    form4_result = _run_bt(form4_cfg)

    base_sharpe  = _sharpe(base_result.equity_curve)
    form4_sharpe = _sharpe(form4_result.equity_curve)
    delta_sharpe = form4_sharpe - base_sharpe

    base_rets  = base_result.equity_curve.pct_change().dropna().values
    form4_rets = form4_result.equity_curve.pct_change().dropna().values
    mean_delta, ci_lo, ci_hi = _bootstrap_sharpe_delta(base_rets, form4_rets)

    n_buys_base  = sum(1 for t in base_result.trades  if t.action == "BUY")
    n_buys_form4 = sum(1 for t in form4_result.trades if t.action == "BUY")

    print(f"    Baseline Sharpe:      {base_sharpe:.3f}")
    print(f"    Form4 rank Sharpe:    {form4_sharpe:.3f}")
    print(f"    Delta Sharpe:         {delta_sharpe:+.3f} (CI [{ci_lo:.3f}, {ci_hi:.3f}])")
    print(f"    Trades base/form4:    {n_buys_base} / {n_buys_form4}")

    return {
        "window": win_id, "start": start, "end": end,
        "baseline_sharpe":   round(base_sharpe,  3),
        "form4_sharpe":      round(form4_sharpe, 3),
        "delta_sharpe":      round(delta_sharpe, 4),
        "ci_low":            round(ci_lo, 3),
        "ci_high":           round(ci_hi, 3),
        "ci_excludes_zero":  (ci_lo > 0),
        "n_trades_baseline": n_buys_base,
        "n_trades_form4":    n_buys_form4,
    }


def run_backtest_sweep() -> list[dict]:
    print("\n=== Step 2: Strategy Backtest (W2/W3/W6) ===")
    results = []
    for (win_id, start, end) in WINDOWS:
        r = run_window(win_id, start, end)
        results.append(r)
    return results


# ── Step 3: Write findings ─────────────────────────────────────────────────────

def write_findings(ic_results: dict, bt_results: list[dict]) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    ic_30 = ic_results.get("ic_30d", {})
    ic_60 = ic_results.get("ic_60d", {})
    ic_90 = ic_results.get("ic_90d", {})
    dec   = ic_results.get("decile_90d", {})

    # Determine verdict
    # SHIP: IC excludes 0 AND Sharpe delta CI excludes 0 AND trade count stable
    # PARK: IC signal exists but integration path doesn't show clean alpha
    # NO-SHIP: IC also null

    # IC verdict — use best horizon (30d typically strongest per exp16 pattern)
    ic_val_30 = ic_30.get("ic", 0.0) if isinstance(ic_30, dict) else 0.0
    ic_t_30   = ic_30.get("t_stat", 0.0) if isinstance(ic_30, dict) else 0.0
    ic_val_60 = ic_60.get("ic", 0.0) if isinstance(ic_60, dict) else 0.0
    ic_t_60   = ic_60.get("t_stat", 0.0) if isinstance(ic_60, dict) else 0.0
    ic_val = ic_val_30  # primary horizon for reporting
    ic_t   = ic_t_30
    ic_significant = abs(ic_t_30) >= 2.0 or abs(ic_t_60) >= 2.0

    # Backtest verdict — W6 is most relevant (has form4 data)
    w6 = next((r for r in bt_results if r["window"] == "W6"), {})
    pooled_deltas = [r["delta_sharpe"] for r in bt_results]
    pooled_mean = np.mean(pooled_deltas) if pooled_deltas else 0.0
    w6_ci_positive = w6.get("ci_excludes_zero", False) and w6.get("delta_sharpe", 0) > 0
    trade_stable = abs(w6.get("n_trades_form4", 0) - w6.get("n_trades_baseline", 1)) / max(w6.get("n_trades_baseline", 1), 1) < 0.2

    if ic_significant and w6_ci_positive and trade_stable:
        verdict = "SHIP"
        summary = "Form 4 insider-buy ranking improves candidate selection with statistically significant IC and positive Sharpe delta CI on W6."
    elif ic_significant:
        verdict = "PARK"
        summary = "Form 4 signal has IC evidence but integration as ranking tiebreaker does not show clean alpha in backtest. Signal exists; integration path needs refinement."
    else:
        verdict = "NO-SHIP"
        summary = "Form 4 insider-buy signal shows weak IC and no meaningful Sharpe improvement as ranking tiebreaker on this universe."

    # Build window rows
    win_rows = []
    for r in bt_results:
        ci_str = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        flag = "POSITIVE" if r.get("ci_excludes_zero") and r["delta_sharpe"] > 0 else (
               "NEGATIVE" if r.get("ci_low", 0) > 0 or r.get("ci_high", 0) < 0 else "NOISE")
        win_rows.append(
            f"| {r['window']} | {r['baseline_sharpe']:.3f} | {r['form4_sharpe']:.3f} | "
            f"{r['delta_sharpe']:+.4f} | {ci_str:20s} | {flag} |"
        )

    findings = f"""# Experiment 38: Form 4 Insider-Buy Signal Layer
*Generated: {now}*

## Verdict: {verdict}

{summary}

## Setup

- **Signal module:** form4_signal.py
- **Integration mode:** ranking tiebreaker (option b) — when max_positions=16 is binding,
  prefer BUY candidates with positive form4_score over equal-composite candidates
- **Does NOT modify hard gates:** inst_score > 0.03 still required for BUY
- **Universe for IC:** {ic_results.get('tickers_with_signal', '?')} tickers with form4 data (mega-cap + mid-cap from exp10/exp16)
- **Universe for backtest:** {len(STRAT_UNIVERSE)} universe.yaml US equities
- **IC data range:** 2022-01-01 to 2025-04-30 (exp10/exp16 cache; W2/W3 pre-date cache)

## IC Analysis (form4_score vs forward returns)

| Horizon | IC      | t-stat | 95% CI                          | N dates |
|---------|---------|--------|---------------------------------|---------|
| 30d     | {ic_30.get('ic', 0.0):7.4f} | {ic_30.get('t_stat', 0.0):6.3f}  | [{ic_30.get('ci_low', 0.0):.4f}, {ic_30.get('ci_high', 0.0):.4f}] | {ic_30.get('n', 0):5d}   |
| 60d     | {ic_60.get('ic', 0.0):7.4f} | {ic_60.get('t_stat', 0.0):6.3f}  | [{ic_60.get('ci_low', 0.0):.4f}, {ic_60.get('ci_high', 0.0):.4f}] | {ic_60.get('n', 0):5d}   |
| 90d     | {ic_90.get('ic', 0.0):7.4f} | {ic_90.get('t_stat', 0.0):6.3f}  | [{ic_90.get('ci_low', 0.0):.4f}, {ic_90.get('ci_high', 0.0):.4f}] | {ic_90.get('n', 0):5d}   |

*exp16 mid-cap benchmark: 12w IC=0.0424 (t=2.386, CI=[0.0072, 0.0776])*

### Decile Analysis (90d horizon)

| Metric                      | Value  |
|-----------------------------|--------|
| Top quintile mean return    | {dec.get('top_quintile_mean_90d', 'N/A')} |
| Top quintile t-stat         | {dec.get('top_quintile_t', 'N/A')} |
| Long-short spread (90d)     | {dec.get('ls_mean_90d', 'N/A')} |
| N periods                   | {dec.get('n_periods', 'N/A')} |

## Strategy Backtest: Form 4 Ranking Helper on W2/W3/W6

| Window | Baseline | Form4 | Delta Sharpe | 95% CI (bootstrap)   | Signal   |
|--------|----------|-------|--------------|----------------------|----------|
{chr(10).join(win_rows)}

*W2/W3 form4 data: pre-2022 cache empty → form4_score=0 for all tickers → identical to baseline*
*W6 is the primary signal window (2022-2025 cache covers this period)*

## Integration Choice Analysis

- **(a) Universe expansion** — inst_score < 0.03 override: NOT recommended. Form 4 alone
  at mega/large-cap is too sparse to gate BUYs reliably. Risk: over-trading noise.
- **(b) Ranking helper** ← CHOSEN. When multiple BUY candidates compete for slots,
  form4_score breaks ties. Does NOT change who passes the inst_score gate.
- **(c) Confidence boost** — display-only flag: considered, but ranking helper is more
  actionable if signal is valid.

## Prior Experiment Context

| Experiment | Universe   | Signal Horizon | IC      | t-stat | Status   |
|------------|------------|----------------|---------|--------|----------|
| exp10      | 20 mega-cap | 4-week        | 0.0505 | 1.86   | WEAK     |
| exp16      | 34 mid-cap  | 4-week        | 0.0047 | 0.30   | NULL(4w) |
| exp16      | 34 mid-cap  | 12-week       | 0.0424 | 2.386  | SIG(12w) |
| exp38      | combined   | 30/60/90d     | see above | see above | this exp |

Key insight: Form 4 signal is **slow-burn** (12w > 4w). Insiders buy at the start of a
value realization cycle, not before a short-term price move. The ranking helper exploits
this by preferring form4-supported stocks for the 90-day hold period already in production.

## Conclusion

{summary}

**Production recommendation:** Enable `enable_form4_ranking=True` {"ONLY if W6 Sharpe delta CI > 0" if verdict != "SHIP" else "— SHIP criteria met on W6."}.
Current default: `enable_form4_ranking=False` (conservative; no pipeline change until confirmed).
"""

    out_path = OUTPUT / "form4_findings.md"
    out_path.write_text(findings, encoding="utf-8")
    print(f"\nFindings written to {out_path}")

    results_json = {
        "generated":    now,
        "verdict":      verdict,
        "summary":      summary,
        "ic_results":   ic_results,
        "bt_windows":   bt_results,
        "pooled_delta": round(pooled_mean, 4),
    }
    with open(OUTPUT / "exp38_results.json", "w") as f:
        json.dump(results_json, f, indent=2, default=str)

    return verdict


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Experiment 38: Form 4 Insider-Buy Signal Layer")
    print("=" * 70)

    ic_results = run_ic_analysis()
    bt_results = run_backtest_sweep()
    verdict    = write_findings(ic_results, bt_results)

    print(f"\n{'='*70}")
    print(f"VERDICT: {verdict}")
    print(f"{'='*70}")

    return verdict, ic_results, bt_results


if __name__ == "__main__":
    main()
