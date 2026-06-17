"""
exp122: Execution realism on exp96 V4 — does Sharpe 3.07 survive real-world
fills, slippage on the hedge, and per-trade commissions?

V4 = time-varying SPY hedge: hedge_ratio = 1.0 when VIX>22 else 0.5.

This forks exp119 and adds:
  - T+1 hedge fills (hedge weight effective the day AFTER the signal)
  - Per-side slippage on hedge turnover (not just borrow drag)
  - $X commission per trade, charged against NAV
  - Equity rebalance daily-capacity limit (already 1×/month — no change)

Variants:
  V1 production-realistic — 5 bps hedge slippage, T+1, $1 commission/trade
  V2 worst-case retail    — 10 bps hedge slippage, T+1, $1 commission/trade
  V3 institutional        —  1 bp  hedge slippage, T+0, $0 commission

Borrow held fixed at 1%/yr (Schwab Premium / IB realistic), per exp119
showing the curve is flat through that range.

NAV anchor: $100k. Commission per trade = $1 -> 1 bp on a $10k position;
modeled as commission_per_trade / nav per equity trade.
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
log = logging.getLogger("exp122")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
EQUITY_SLIPPAGE_BPS = 3.0           # already in production assumption
BETA_WINDOW = 60
VIX_THRESHOLD = 22.0
BORROW_RATE_ANNUAL = 0.01           # 1%/yr — Schwab Premium / IB realistic
NAV_ANCHOR = 100_000.0              # $ NAV for commission scaling

V4_IDEAL_SHARPE = 3.07              # exp96 backtest baseline
INST_BASELINE_SHARPE = 1.67         # CLAUDE.md / exp8/exp11 net
WORTH_IT_SHARPE = 2.5               # task ship threshold for V1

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


def build_long_sleeve(prices: pd.DataFrame, holdings: dict,
                      commission_per_trade: float
                      ) -> tuple[pd.Series, int]:
    """Returns (daily_returns_net_of_eq_slip_and_commission, equity_trade_count)."""
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets = prices[universe].pct_change().loc[TEST_START:TEST_END]
    rebal_raw = rets.resample("MS").first().dropna(how="all").index
    rebal = sorted(set(rets.index[rets.index.searchsorted(d)]
                       for d in rebal_raw if d <= rets.index[-1]))
    prev_w: dict = {}
    eq_trade_count = 0
    out: list[tuple[pd.Timestamp, float]] = []
    for i, rb in enumerate(rebal):
        tks = [t for t in buy_signals(holdings, rb) if t in universe] or universe
        w = {t: 1.0 / len(tks) for t in tks}
        # count number of names traded (entries+exits+resizes)
        names_traded = sum(
            1 for t in set(list(w) + list(prev_w))
            if abs(w.get(t, 0) - prev_w.get(t, 0)) > 1e-9
        )
        eq_trade_count += names_traded
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))
        end = rebal[i + 1] if i + 1 < len(rebal) else rets.index[-1]
        period = rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tks].fillna(0)
        port = (sub.values * np.array([w[t] for t in tks])).sum(axis=1)
        # equity slippage on turnover (bps of NAV)
        slip = turnover * EQUITY_SLIPPAGE_BPS / 10000.0
        # commission on trades ($/trade  /  NAV)
        commission = names_traded * commission_per_trade / NAV_ANCHOR
        if len(port) > 0 and (slip + commission) > 0:
            port = port.copy()
            port[0] -= (slip + commission)
        for d, r in zip(period.index, port):
            out.append((d, float(r)))
        prev_w = w
    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    return s[~s.index.duplicated(keep="last")], eq_trade_count


def rolling_beta(port: pd.Series, spy: pd.Series) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    return (df["p"].rolling(BETA_WINDOW).cov(df["s"])
            / df["s"].rolling(BETA_WINDOW).var())


def v4_realistic_returns(
    port: pd.Series, spy: pd.Series, vix: pd.Series,
    hedge_slippage_bps: float, t_plus_1: bool,
    commission_per_trade: float, borrow_rate_annual: float,
) -> tuple[pd.Series, dict]:
    """V4 returns with realistic hedge execution.

    Idealized: hedge_ret_t = -h_t * beta_t * spy_ret_t  (uses today's signal,
                                                          today's return)
    Realistic (T+1): hedge_ret_t = -h_{t-1} * beta_{t-1} * spy_ret_t
                     (signal acts next day; slippage on |Δ(h*β)| crossing)
    Hedge slippage: charged daily on |Δ position| * bps/10000.
    Commission: $1 per hedge rebalance day (when h*β changes materially).
    Borrow drag: h * |β| * borrow_rate / 252.
    """
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    vix_a = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_a > VIX_THRESHOLD, 1.0, 0.5), index=port.index)
    spy_a = spy.reindex(port.index).fillna(0)

    # position = h * beta (signed exposure to SPY for the hedge leg, negative side)
    position = h * monthly_beta
    if t_plus_1:
        # signal at close t -> filled at open t+1 -> earns SPY return from t+1
        effective_position = position.shift(1).fillna(0)
    else:
        effective_position = position

    # turnover of hedge in |Δposition| terms (per day)
    hedge_turnover = effective_position.diff().abs().fillna(effective_position.abs())
    # slippage charge on day of position change
    hedge_slip_daily = hedge_turnover * hedge_slippage_bps / 10000.0

    # commission: count one hedge trade per day with material turnover
    material = hedge_turnover > 1e-6
    hedge_trade_count = int(material.sum())
    commission_daily = material.astype(float) * commission_per_trade / NAV_ANCHOR

    hedge_ret = -effective_position * spy_a
    borrow_drag = effective_position.abs() * borrow_rate_annual / TRADING_DAYS

    realistic = port + hedge_ret - borrow_drag - hedge_slip_daily - commission_daily

    diag = {
        "avg_h": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "avg_position": float(effective_position.mean()),
        "frac_days_high_vix": float((vix_a > VIX_THRESHOLD).mean()),
        "hedge_trade_count": hedge_trade_count,
        "hedge_slip_annual_pct": float(hedge_slip_daily.sum() / max(
            (port.index[-1] - port.index[0]).days / 365.25, 1) * 100),
        "commission_annual_pct": float(commission_daily.sum() / max(
            (port.index[-1] - port.index[0]).days / 365.25, 1) * 100),
        "borrow_annual_pct": float(borrow_drag.sum() / max(
            (port.index[-1] - port.index[0]).days / 365.25, 1) * 100),
        "t_plus_1": bool(t_plus_1),
    }
    return realistic, diag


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
        "n_years": float(n_years),
        "sharpe": sharpe,
        "cagr": cagr,
        "max_dd": max_dd,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


VARIANTS = [
    # (label, hedge_slip_bps, t_plus_1, commission_per_trade)
    ("V1_production_realistic", 5.0, True, 1.0),
    ("V2_worst_case_retail",    10.0, True, 1.0),
    ("V3_institutional",        1.0,  False, 0.0),
]


def main() -> int:
    log.info("=== exp122 execution realism on exp96 V4 ===")
    holdings = load_holdings()
    log.info("Loaded %d institutions", len(holdings))

    tickers = UNIVERSE + ["SPY", "^VIX"]
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    log.info("Price coverage: %d × %d", *df.shape)

    spy_ret = df["SPY"].pct_change()
    vix = df["^VIX"] if "^VIX" in df.columns else pd.Series(20.0, index=df.index)

    variant_results = []
    for label, slip_bps, t1, comm in VARIANTS:
        port, eq_trades = build_long_sleeve(df, holdings, comm)
        hedged, diag = v4_realistic_returns(
            port, spy_ret, vix,
            hedge_slippage_bps=slip_bps, t_plus_1=t1,
            commission_per_trade=comm, borrow_rate_annual=BORROW_RATE_ANNUAL,
        )
        m = metrics(hedged, label)
        m["config"] = {
            "hedge_slippage_bps": slip_bps,
            "t_plus_1": t1,
            "commission_per_trade_usd": comm,
            "borrow_rate_annual": BORROW_RATE_ANNUAL,
            "nav_anchor_usd": NAV_ANCHOR,
        }
        m["equity_trade_count"] = eq_trades
        m["hedge_trade_count"] = diag["hedge_trade_count"]
        m["total_trades_per_year"] = float(
            (eq_trades + diag["hedge_trade_count"]) / m["n_years"]
        ) if m["n_years"] > 0 else 0.0
        m["total_cost_pct_per_year"] = float(
            diag["hedge_slip_annual_pct"] + diag["commission_annual_pct"]
            + diag["borrow_annual_pct"]
        )
        m["diagnostics"] = diag
        variant_results.append(m)
        log.info("%s: Sharpe=%.2f CAGR=%.1f%% DD=%.1f%% "
                 "trades/yr=%.0f cost/yr=%.2f%%",
                 label, m["sharpe"], m["cagr"]*100, m["max_dd"]*100,
                 m["total_trades_per_year"], m["total_cost_pct_per_year"])

    v1 = next(v for v in variant_results if v["label"] == "V1_production_realistic")
    sh1 = v1["sharpe"]
    if sh1 >= WORTH_IT_SHARPE:
        verdict = (f"SHIP — V1 Sharpe {sh1:.2f} >= {WORTH_IT_SHARPE} "
                   f"(robust to realistic frictions)")
    elif sh1 >= 2.0:
        verdict = (f"CONDITIONAL_SHIP — V1 Sharpe {sh1:.2f} in [2.0, "
                   f"{WORTH_IT_SHARPE}); ship for low-cost brokers only")
    else:
        verdict = (f"UNSHIP — V1 Sharpe {sh1:.2f} < 2.0; execution costs "
                   "eat the alpha")

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "vix_threshold": VIX_THRESHOLD,
            "v4_low_hedge": 0.5,
            "v4_high_hedge": 1.0,
            "borrow_rate_annual": BORROW_RATE_ANNUAL,
            "equity_slippage_bps": EQUITY_SLIPPAGE_BPS,
            "nav_anchor_usd": NAV_ANCHOR,
        },
        "reference": {
            "v4_ideal_sharpe": V4_IDEAL_SHARPE,
            "inst_baseline_sharpe": INST_BASELINE_SHARPE,
            "worth_it_sharpe": WORTH_IT_SHARPE,
        },
        "variants": variant_results,
        "verdict": verdict,
    }
    (OUT / "exp122_results.json").write_text(
        json.dumps(out_blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp122_results.json")

    lines = [
        "# exp122 — exp96 V4 execution realism\n",
        f"**Generated**: {out_blob['generated']}\n",
        f"**Verdict**: **{verdict}**\n",
        "## Variants\n",
        "| Variant | Hedge slip | T+1 | Commission | Sharpe | CAGR | MaxDD | "
        "Trades/yr | Cost%/yr |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in variant_results:
        c = v["config"]
        lines.append(
            f"| {v['label']} "
            f"| {c['hedge_slippage_bps']:.0f} bps "
            f"| {'Y' if c['t_plus_1'] else 'N'} "
            f"| ${c['commission_per_trade_usd']:.0f}/trade "
            f"| {v['sharpe']:.2f} "
            f"| {v['cagr']*100:.1f}% "
            f"| {v['max_dd']*100:.1f}% "
            f"| {v['total_trades_per_year']:.0f} "
            f"| {v['total_cost_pct_per_year']:.2f}% |"
        )
    lines += [
        "",
        "## Reference points",
        f"- exp96 V4 idealized (no exec friction):  Sharpe **{V4_IDEAL_SHARPE:.2f}**",
        f"- inst_score baseline (W6 net):           Sharpe **{INST_BASELINE_SHARPE:.2f}**",
        f"- SHIP threshold (per task):              Sharpe **{WORTH_IT_SHARPE:.2f}**",
        "",
        "## Cost breakdown (V1 production-realistic)",
    ]
    v1d = v1["diagnostics"]
    lines += [
        f"- Hedge slippage:  {v1d['hedge_slip_annual_pct']:.2f}%/yr",
        f"- Commissions:     {v1d['commission_annual_pct']:.2f}%/yr",
        f"- Borrow drag:     {v1d['borrow_annual_pct']:.2f}%/yr",
        f"- Equity trades:   {v1['equity_trade_count']} over {v1['n_years']:.1f}y",
        f"- Hedge trades:    {v1['hedge_trade_count']} over {v1['n_years']:.1f}y",
        "",
        "## Execution model",
        "- T+1: hedge weight effective the day AFTER signal (close-to-open lag).",
        "- Hedge slippage: |Δ(h × β)| × bps charged daily.",
        "- Commission: $X per hedge trade day, scaled by NAV anchor ($100k).",
        "- Equity slippage 3 bps/side on monthly long-sleeve turnover (unchanged).",
        "- Borrow rate fixed at 1%/yr (exp119 confirmed flat across 0-5%).",
        "",
        "## Interpretation",
        ("V4's edge comes from the VIX-conditional hedge: most of the time it sits "
         "at h=0.5; in crisis days it widens to h=1.0. T+1 fills mean the hedge "
         "lags one day in those crisis transitions, which is exactly when the "
         "lag hurts most. Slippage on hedge turnover compounds with the "
         "transition count."),
        "",
    ]
    (OUT / "exp122_findings.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp122_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    for v in variant_results:
        print(f"  {v['label']:30s}  Sharpe={v['sharpe']:.2f}  "
              f"CAGR={v['cagr']*100:.1f}%  trades/yr={v['total_trades_per_year']:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
