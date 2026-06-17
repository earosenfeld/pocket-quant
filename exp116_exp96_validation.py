"""
exp116: sub-window robustness validation of exp96 V4 (VIX-conditional beta hedge).

exp96 reported V4 Sharpe = 3.07 on W6 (2022-04 → 2025-04). Question: does this
hold across W1–W5 walk-forward windows, or is it W6-specific?

Method
------
Re-uses exp96 long-sleeve construction + V4 hedge logic, parameterized by window.
For each window compute:
  - Sharpe / CAGR / MaxDD with V4 hedge ON
  - Sharpe / CAGR / MaxDD with hedge OFF (unhedged baseline)
  - days_hedged_pct (fraction of days where VIX>22)
  - delta_sharpe = hedged_sharpe - unhedged_sharpe

Verdict
-------
- 4+/6 windows hedge_improves_sharpe -> ROBUST; CONFIRM exp96 V4 ship
- 2-3/6 -> REGIME-DEPENDENT; ship with VIX-regime gating
- 0-1/6 -> OVERFIT to W6; UNSHIP

Constraints
- standalone (re-implements V4 inline; reuses exp96 helper functions)
- uses VIX from t-1 to avoid lookahead (handled by .shift(1))
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# Re-use exp96's data + sleeve construction (read-only import, no mutation)
import exp96_beta_neutral as e96

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp116")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60
VIX_THRESHOLD = 22.0

WINDOWS = [
    ("W1", "2015-04-01", "2018-04-01"),
    ("W2", "2016-04-01", "2019-04-01"),
    ("W3", "2017-04-01", "2020-04-01"),
    ("W4", "2018-04-01", "2021-04-01"),
    ("W5", "2019-04-01", "2022-04-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]


def build_long_sleeve_for_window(prices: pd.DataFrame, holdings: dict,
                                 start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, list[dict]]:
    """Same logic as exp96.build_long_sleeve_returns but parameterized by window."""
    universe = [t for t in e96.UNIVERSE if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[start:end]
    rebal = test_rets.resample("MS").first().dropna(how="all").index
    rebal = [test_rets.index[test_rets.index.searchsorted(d)] for d in rebal
             if d <= test_rets.index[-1]]
    rebal = sorted(set(rebal))

    weight_history: list[dict] = []
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []

    for i, rb in enumerate(rebal):
        tickers = e96.buy_signals_for_rebalance(holdings, rb)
        tickers = [t for t in tickers if t in universe]
        if not tickers:
            tickers = universe  # fallback: equal-weight all universe
        w = {t: 1.0 / len(tickers) for t in tickers}
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in set(list(w) + list(prev_w)))
        weight_history.append({"date": rb.strftime("%Y-%m-%d"), "n": len(tickers),
                               "tickers": tickers, "turnover": float(turnover)})
        end_idx = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end_idx]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tickers].fillna(0)
        port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, weight_history


def apply_v4_hedge(port: pd.Series, spy: pd.Series, vix: pd.Series) -> tuple[pd.Series, dict]:
    """V4: hedge_ratio = 1.0 when VIX(t-1) > 22 else 0.5.

    VIX is lagged 1 day to avoid lookahead — the decision at day t uses
    yesterday's close VIX, which is the realistic signal.
    """
    beta = e96.rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)

    vix_lag = vix.reindex(port.index).ffill().shift(1)  # t-1 VIX
    above = vix_lag > VIX_THRESHOLD
    h = pd.Series(np.where(above.fillna(False), 1.0, 0.5), index=port.index)

    hedge_ret = -h * monthly_beta * spy.reindex(port.index).fillna(0)
    hedged = port + hedge_ret

    days_hedged_pct = float(above.fillna(False).mean() * 100)
    return hedged, {
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "days_hedged_pct": days_hedged_pct,
        "n_days_high_vix": int(above.fillna(False).sum()),
    }


def metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) < 30:
        return {"label": label, "n_days": int(len(s)), "sharpe": float("nan"),
                "cagr": float("nan"), "max_dd": float("nan")}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    return {"label": label, "n_days": int(len(s)), "sharpe": sharpe, "cagr": cagr,
            "max_dd": max_dd, "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS))}


def fetch_prices_long() -> pd.DataFrame:
    """Fetch enough history to cover W1 start (2015-04-01) with beta-window leadtime."""
    tickers = e96.UNIVERSE + ["SPY", "^VIX"]
    log.info("Fetching prices: %d tickers (2014-06-01 → 2025-04-15)", len(tickers))
    df = yf.download(tickers, start="2014-06-01", end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


def main() -> int:
    log.info("=== exp116 exp96-V4 sub-window robustness ===")
    cache = e96.load_filings_cache()
    holdings = e96.institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices_long()
    log.info("Price coverage: %d rows x %d cols", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    window_results = []
    n_improvements = 0
    sharpes_hedged = []
    sharpes_unhedged = []

    for name, s_str, e_str in WINDOWS:
        start = pd.Timestamp(s_str)
        end = pd.Timestamp(e_str)
        log.info("--- %s: %s -> %s ---", name, s_str, e_str)
        port, weight_hist = build_long_sleeve_for_window(prices, holdings, start, end)
        if len(port) < 60:
            log.warning("%s: too few obs (%d), skipping", name, len(port))
            continue
        avg_n = float(np.mean([w["n"] for w in weight_hist])) if weight_hist else 0.0
        log.info("%s: %d daily obs, %d rebalances, avg n_holdings=%.1f",
                 name, len(port), len(weight_hist), avg_n)

        hedged, diag = apply_v4_hedge(port, spy_ret, vix)

        m_un = metrics(port, f"{name}_unhedged")
        m_h = metrics(hedged, f"{name}_hedged_v4")
        delta_sharpe = m_h["sharpe"] - m_un["sharpe"]
        improved = delta_sharpe > 0
        if improved:
            n_improvements += 1
        sharpes_hedged.append(m_h["sharpe"])
        sharpes_unhedged.append(m_un["sharpe"])

        log.info("%s: unhedged Sharpe=%.2f, hedged V4 Sharpe=%.2f (Δ=%+.2f) days_hedged=%.1f%% improved=%s",
                 name, m_un["sharpe"], m_h["sharpe"], delta_sharpe,
                 diag["days_hedged_pct"], improved)

        window_results.append({
            "window": name,
            "start": s_str,
            "end": e_str,
            "n_rebalances": len(weight_hist),
            "avg_n_holdings": avg_n,
            "unhedged": m_un,
            "hedged_v4": m_h,
            "delta_sharpe": delta_sharpe,
            "improved": improved,
            "diagnostics": diag,
        })

    # Aggregate
    mean_hedged = float(np.mean(sharpes_hedged)) if sharpes_hedged else float("nan")
    mean_unhedged = float(np.mean(sharpes_unhedged)) if sharpes_unhedged else float("nan")
    std_hedged = float(np.std(sharpes_hedged)) if len(sharpes_hedged) > 1 else float("nan")
    std_unhedged = float(np.std(sharpes_unhedged)) if len(sharpes_unhedged) > 1 else float("nan")

    n_windows = len(window_results)
    if n_improvements >= 4:
        verdict = "CONFIRM_SHIP"
        verdict_long = f"ROBUST: {n_improvements}/{n_windows} windows show V4 hedge improves Sharpe — confirm exp96 V4 ship"
    elif n_improvements >= 2:
        verdict = "CONDITIONAL_SHIP"
        verdict_long = f"REGIME-DEPENDENT: {n_improvements}/{n_windows} windows improved — ship with VIX/regime gating"
    else:
        verdict = "UNSHIP"
        verdict_long = f"OVERFIT to W6: only {n_improvements}/{n_windows} windows improved — unship and flag"

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "vix_threshold": VIX_THRESHOLD,
            "hedge_ratio_high_vix": 1.0,
            "hedge_ratio_low_vix": 0.5,
            "vix_lag_days": 1,
            "slippage_bps_per_side_long": SLIPPAGE_BPS,
            "beta_window_days": BETA_WINDOW,
        },
        "windows": window_results,
        "summary": {
            "n_windows": n_windows,
            "n_improvements": n_improvements,
            "mean_sharpe_hedged_v4": mean_hedged,
            "mean_sharpe_unhedged": mean_unhedged,
            "std_sharpe_hedged_v4": std_hedged,
            "std_sharpe_unhedged": std_unhedged,
            "w6_quoted_sharpe": 3.07,
        },
        "verdict": verdict,
        "verdict_long": verdict_long,
    }

    (OUT / "exp116_results.json").write_text(json.dumps(out_blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp116_results.json")

    # Findings markdown
    rows = []
    for w in window_results:
        un = w["unhedged"]
        h = w["hedged_v4"]
        d = w["diagnostics"]
        mark = "✅" if w["improved"] else "❌"
        rows.append(f"| {w['window']} | {w['start']}→{w['end']} | "
                    f"{un['sharpe']:.2f} | {h['sharpe']:.2f} | {w['delta_sharpe']:+.2f} {mark} | "
                    f"{h['cagr']*100:.1f}% | {h['max_dd']*100:.1f}% | "
                    f"{d['days_hedged_pct']:.1f}% |")

    fdoc = f"""# exp116 — exp96 V4 sub-window robustness validation

**Generated**: {out_blob['generated']}
**Verdict**: **{verdict}**
**{verdict_long}**

## The question

exp96 reported V4 (VIX>22 -> hedge SPY 1.0x portfolio beta; else 0.5x) at
Sharpe 3.07 on W6 (2022-04 -> 2025-04). Does that hedge improve Sharpe across
W1-W5 too, or was it W6-specific?

## Per-window results

| Window | Period | Unhedged Sharpe | V4 Hedged Sharpe | Δ Sharpe | Hedged CAGR | Hedged MaxDD | Days hedged |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Aggregates
- Mean Sharpe (V4 hedged): **{mean_hedged:.2f}** (std {std_hedged:.2f})
- Mean Sharpe (unhedged baseline): {mean_unhedged:.2f} (std {std_unhedged:.2f})
- Windows where V4 hedge improved Sharpe: **{n_improvements}/{n_windows}**

## Methodology
- Long sleeve: same as exp96 — equal-weight tickers w/ >=1 institution INCREASING
  in most-recent 13F filing visible by rebalance - 45d. Falls back to equal-weight
  universe when no signals (relevant for W1 early months — filings cache starts
  2015-Q4 vs W1 start 2015-04-01).
- V4 hedge: hedge_ratio = 1.0 when VIX(t-1) > {VIX_THRESHOLD} else 0.5; multiplied by
  rolling 60d portfolio beta; applied as SPY-return overlay.
- VIX lagged 1 day to avoid lookahead.
- Slippage: 3 bps/side on long-sleeve turnover.

## Verdict logic
- 4+/6 windows improved -> CONFIRM_SHIP (robust)
- 2-3/6 -> CONDITIONAL_SHIP (regime-dependent; gate with VIX/regime)
- 0-1/6 -> UNSHIP (overfit)

Observed: **{n_improvements}/{n_windows}** -> **{verdict}**

## Caveats
- 13F filings cache starts 2015-12-31; W1 (start 2015-04-01) has ~8 months of
  fallback equal-weight before signals kick in. This degrades W1's long-sleeve
  but does not bias the hedge-vs-no-hedge comparison.
- Long sleeve here is a local reconstruction of the inst_score>0 gate, not the
  production inst_score>0.03 path. Sharpe levels won't match production exactly.
- W6 here may differ slightly from exp96's published 3.07 due to numerical
  details; the hedge-direction signal is what matters.
"""
    (OUT / "exp116_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp116_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(verdict_long)
    print(f"Mean Sharpe hedged: {mean_hedged:.2f} | unhedged: {mean_unhedged:.2f}")
    for w in window_results:
        print(f"  {w['window']}: unhedged {w['unhedged']['sharpe']:.2f} | "
              f"V4 hedged {w['hedged_v4']['sharpe']:.2f} | Δ {w['delta_sharpe']:+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
