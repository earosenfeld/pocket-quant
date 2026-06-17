"""
exp119: Cost sensitivity on exp96 V4 — breakeven SPY short-borrow rate.

V4 = time-varying SPY hedge: hedge_ratio = 1.0 when VIX>22 else 0.5.
exp96 assumed ~5 bps/yr borrow drag. Real retail rates are 0.5%–5%/yr.
This sweeps the borrow rate and reports Sharpe per rate, identifying
the breakeven against:
  - V4 ship threshold (Sharpe < 2.0)  -> not worth complexity
  - inst_score baseline (1.67)         -> hedged version is destructive

Re-implements V4 inline (no exp96 import) to keep the experiment standalone.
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

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp119")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60
VIX_THRESHOLD = 22.0

# Inst_score baseline Sharpe from CLAUDE.md/exp8/exp11 (W6 net)
INST_BASELINE_SHARPE = 1.67
# Threshold for "worth the complexity" — V4 needs to clearly beat baseline
WORTH_IT_SHARPE = 2.0

BORROW_RATES = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]  # 0%, 0.5%, ... 5%

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]

NAME_TO_TICKER = {
    "NVIDIA": "NVDA", "MICROSOFT": "MSFT", "APPLE": "AAPL", "ALPHABET": "GOOGL",
    "GOOGLE": "GOOGL", "META PLATFORMS": "META", "AMAZON": "AMZN",
    "ADVANCED MICRO": "AMD", "BROADCOM": "AVGO", "TESLA": "TSLA", "NETFLIX": "NFLX",
    "JPMORGAN": "JPM", "BANK OF AMERICA": "BAC", "GOLDMAN SACHS": "GS",
    "MASTERCARD": "MA", "VISA INC": "V",
    "JOHNSON & JOHNSON": "JNJ", "UNITEDHEALTH": "UNH", "PFIZER": "PFE",
    "MERCK": "MRK", "ELI LILLY": "LLY", "LILLY ELI": "LLY",
    "WALMART": "WMT", "HOME DEPOT": "HD", "COSTCO": "COST",
    "COCA-COLA": "KO", "COCA COLA": "KO", "PEPSICO": "PEP", "MCDONALD": "MCD",
    "EXXON": "XOM", "CHEVRON": "CVX",
    "BOEING": "BA", "WALT DISNEY": "DIS", "DISNEY": "DIS",
}


def load_holdings() -> dict:
    cache = json.loads((OUT / "exp69_filings_cache.json").read_text())
    out: dict = {}
    for inst_name, blob in cache.items():
        if not blob.get("filings"):
            continue
        per: dict = {}
        for f in blob["filings"]:
            agg: dict = {}
            for h in f.get("holdings", []):
                name = h.get("nameOfIssuer", "").upper()
                tk = None
                for frag, t in NAME_TO_TICKER.items():
                    if frag in name:
                        tk = t
                        break
                if tk and tk in UNIVERSE:
                    agg[tk] = agg.get(tk, 0) + int(h.get("shares", 0))
            per[f["period"]] = agg
        out[inst_name] = per
    return out


def buy_signals(holdings: dict, rb: pd.Timestamp) -> list[str]:
    cutoff = rb - pd.Timedelta(days=45)
    inc = set()
    for periods in holdings.values():
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr = periods[visible[-1]]
        prev = periods[visible[-2]]
        for tk in UNIVERSE:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                inc.add(tk)
    return sorted(inc)


def build_long_sleeve(prices: pd.DataFrame, holdings: dict) -> pd.Series:
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets = prices[universe].pct_change().loc[TEST_START:TEST_END]
    rebal_raw = rets.resample("MS").first().dropna(how="all").index
    rebal = sorted(set(rets.index[rets.index.searchsorted(d)]
                       for d in rebal_raw if d <= rets.index[-1]))
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []
    for i, rb in enumerate(rebal):
        tks = [t for t in buy_signals(holdings, rb) if t in universe] or universe
        w = {t: 1.0 / len(tks) for t in tks}
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))
        end = rebal[i + 1] if i + 1 < len(rebal) else rets.index[-1]
        period = rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tks].fillna(0)
        port = (sub.values * np.array([w[t] for t in tks])).sum(axis=1)
        if turnover > 0 and len(port) > 0:
            port = port.copy()
            port[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period.index, port):
            out.append((d, float(r)))
        prev_w = w
    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    return s[~s.index.duplicated(keep="last")]


def rolling_beta(port: pd.Series, spy: pd.Series) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    return (df["p"].rolling(BETA_WINDOW).cov(df["s"])
            / df["s"].rolling(BETA_WINDOW).var())


def v4_hedged_returns(port: pd.Series, spy: pd.Series, vix: pd.Series,
                      borrow_rate_annual: float) -> tuple[pd.Series, dict]:
    """V4 returns net of hedge cost.

    hedge_ratio h = 1.0 if VIX>22 else 0.5
    daily hedge return  = -h * beta * spy_return
    daily borrow drag   = h * |beta| * borrow_rate_annual / 252
    """
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    vix_a = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_a > VIX_THRESHOLD, 1.0, 0.5), index=port.index)
    spy_a = spy.reindex(port.index).fillna(0)
    hedge_ret = -h * monthly_beta * spy_a
    borrow_drag = h * monthly_beta.abs() * borrow_rate_annual / TRADING_DAYS
    hedged = port + hedge_ret - borrow_drag
    diag = {
        "avg_h": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "avg_h_times_abs_beta": float((h * monthly_beta.abs()).mean()),
        "frac_days_high_vix": float((vix_a > VIX_THRESHOLD).mean()),
        "annualized_borrow_drag_pct": float(
            (h * monthly_beta.abs() * borrow_rate_annual).mean() * 100
        ),
    }
    return hedged, diag


def metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n_days": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    return {
        "label": label,
        "n_days": int(len(s)),
        "sharpe": sharpe,
        "cagr": cagr,
        "max_dd": max_dd,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


def main() -> int:
    log.info("=== exp119 V4 cost sensitivity ===")
    holdings = load_holdings()
    log.info("Loaded %d institutions", len(holdings))

    tickers = UNIVERSE + ["SPY", "^VIX"]
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    log.info("Price coverage: %d × %d", *df.shape)

    spy_ret = df["SPY"].pct_change()
    vix = df["^VIX"] if "^VIX" in df.columns else pd.Series(20.0, index=df.index)

    port = build_long_sleeve(df, holdings)
    unhedged = metrics(port, "unhedged_long_sleeve")
    log.info("Unhedged long sleeve: Sharpe=%.2f CAGR=%.1f%% DD=%.1f%%",
             unhedged["sharpe"], unhedged["cagr"]*100, unhedged["max_dd"]*100)

    sweep_rows = []
    for r in BORROW_RATES:
        hedged, diag = v4_hedged_returns(port, spy_ret, vix, r)
        m = metrics(hedged, f"V4_borrow_{r*100:.1f}pct")
        m["borrow_rate_annual"] = r
        m["diagnostics"] = diag
        sweep_rows.append(m)
        log.info("borrow=%.1f%%  Sharpe=%.2f  CAGR=%.1f%%  DD=%.1f%%  drag=%.2f%%/yr",
                 r*100, m["sharpe"], m["cagr"]*100, m["max_dd"]*100,
                 diag["annualized_borrow_drag_pct"])

    # Breakeven analysis: interpolate at thresholds
    rates = np.array([r["borrow_rate_annual"] for r in sweep_rows])
    sharpes = np.array([r["sharpe"] for r in sweep_rows])

    def breakeven(threshold: float) -> float | None:
        # find first rate where sharpe drops below threshold
        for i in range(len(rates) - 1):
            if sharpes[i] >= threshold and sharpes[i + 1] < threshold:
                # linear interp
                frac = (sharpes[i] - threshold) / (sharpes[i] - sharpes[i + 1])
                return float(rates[i] + frac * (rates[i + 1] - rates[i]))
        if sharpes[0] < threshold:
            return 0.0
        return None  # never crosses

    be_worth = breakeven(WORTH_IT_SHARPE)
    be_baseline = breakeven(INST_BASELINE_SHARPE)

    # Verdict
    sh_at_2pct = next((r["sharpe"] for r in sweep_rows if r["borrow_rate_annual"] == 0.02), None)
    sh_at_1pct = next((r["sharpe"] for r in sweep_rows if r["borrow_rate_annual"] == 0.01), None)

    if sh_at_2pct is not None and sh_at_2pct >= WORTH_IT_SHARPE:
        verdict = "SHIP (robust to >=2% borrow -- works at any retail broker)"
    elif sh_at_1pct is not None and sh_at_1pct >= WORTH_IT_SHARPE:
        verdict = "CONDITIONAL_SHIP (need <2% borrow — IB/Schwab Premium only)"
    elif sh_at_1pct is not None and sh_at_1pct >= INST_BASELINE_SHARPE:
        verdict = "UNSHIP (beats baseline only at <1% borrow — marginal vs complexity)"
    else:
        verdict = "UNSHIP (needs institutional-grade borrow to beat baseline)"

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "vix_threshold": VIX_THRESHOLD,
            "v4_low_hedge": 0.5,
            "v4_high_hedge": 1.0,
            "borrow_rates_swept_pct": [r * 100 for r in BORROW_RATES],
            "inst_baseline_sharpe": INST_BASELINE_SHARPE,
            "worth_it_sharpe": WORTH_IT_SHARPE,
        },
        "unhedged_baseline": unhedged,
        "sweep": sweep_rows,
        "breakeven_below_worth_it_2_0": be_worth,
        "breakeven_below_baseline_1_67": be_baseline,
        "verdict": verdict,
    }
    (OUT / "exp119_results.json").write_text(
        json.dumps(out_blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp119_results.json")

    # Findings markdown
    lines = ["# exp119 — exp96 V4 cost sensitivity (SPY short-borrow rate)\n",
             f"**Generated**: {out_blob['generated']}\n",
             f"**Verdict**: **{verdict}**\n",
             "## The curve\n",
             "| Borrow rate | Sharpe | CAGR | MaxDD | Hedge drag (ann.) |",
             "|---:|---:|---:|---:|---:|"]
    for r in sweep_rows:
        lines.append(
            f"| {r['borrow_rate_annual']*100:.1f}% "
            f"| {r['sharpe']:.2f} "
            f"| {r['cagr']*100:.1f}% "
            f"| {r['max_dd']*100:.1f}% "
            f"| {r['diagnostics']['annualized_borrow_drag_pct']:.2f}% |"
        )
    lines += [
        "",
        "## Breakeven analysis",
        f"- V4 Sharpe drops below {WORTH_IT_SHARPE} (worth-it threshold) at borrow ≈ "
        f"**{'never' if be_worth is None else f'{be_worth*100:.2f}%/yr'}**.",
        f"- V4 Sharpe drops below inst_score baseline {INST_BASELINE_SHARPE} at borrow ≈ "
        f"**{'never' if be_baseline is None else f'{be_baseline*100:.2f}%/yr'}**.",
        "",
        "## Reference points",
        f"- Unhedged long sleeve Sharpe: {unhedged['sharpe']:.2f}",
        f"- inst_score baseline (CLAUDE.md, exp8/exp11 net): {INST_BASELINE_SHARPE:.2f}",
        "",
        "## V4 logic",
        f"- hedge_ratio = 1.0 when VIX > {VIX_THRESHOLD} else 0.5",
        f"- daily borrow drag = h × |β| × borrow_rate / {TRADING_DAYS}",
        f"- fraction of days at high hedge: {sweep_rows[0]['diagnostics']['frac_days_high_vix']*100:.1f}%",
        f"- avg(h × |β|): {sweep_rows[0]['diagnostics']['avg_h_times_abs_beta']:.2f}",
        "",
        "## Interpretation",
        "Retail SPY short borrow is typically 0.25%–1% at IB/Schwab, 2%–5% elsewhere.",
        "Above the breakeven rate, V4 destroys alpha; the hedge becomes a tax on the",
        "long sleeve. Below it, the lower drawdowns are real and worth keeping.",
        "",
    ]
    (OUT / "exp119_findings.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp119_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Breakeven (drop below 2.0): "
          f"{'never' if be_worth is None else f'{be_worth*100:.2f}%/yr'}")
    print(f"Breakeven (drop below baseline 1.67): "
          f"{'never' if be_baseline is None else f'{be_baseline*100:.2f}%/yr'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
