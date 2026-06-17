"""exp194 - Cash-buffer MECHANIC test on a SPY buy-and-hold proxy.

exp190 / exp139b could not test the cash-buffer in dot-com (2000-2002) or GFC
(2008) because inst_score signals don't exist pre-2013 -> the strategy held
~100% cash -> the overlay ran on a flat baseline (engineering noise).

The cash-buffer mechanic itself (VIX band -> cash sleeve %) does NOT need
inst_score. It is a pure overlay on whatever long sleeve exists. So here the
long sleeve = SPY buy-and-hold, and we apply the V4 graduated overlay directly.
This finally lets us see dot-com + GFC behavior - the evidence exp190 lacked.

NOTE: this is the cash-buffer MECHANIC test (SPY-proxy long sleeve), NOT the
full pocket-quant strategy (which uses inst_score-gated equal-weight sleeves).
Conclusions apply to the overlay's risk-management behavior, not to strategy
return generation.

Overlay logic replicated exactly from strategy_backtest.py:
  graduated cash_w by VIX band: <14->0%, 14-18->25%, 18-22->50%, 22-30->75%, >=30->100%
  new_ret = (1-cash_w)*spy_ret + cash_w*bil_ret
  transition slippage = 3 bps/side * |trigger.diff()| * beta (beta=1 for SPY-proxy)
  BIL fetched from yfinance (exists from 2007); pre-2007 falls back to flat 2% annual.
"""
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS = 252
START = "1995-01-01"
END = "2025-04-01"
SLIPPAGE_BPS_PER_SIDE = 3.0

CRISES = {
    "dotcom_2000_2002": ("2000-01-01", "2002-12-31"),
    "gfc_2008": ("2007-10-01", "2009-03-31"),
    "euro_2011": ("2011-07-01", "2011-12-31"),
    "vol_2018q4": ("2018-10-01", "2018-12-31"),
    "covid_2020": ("2020-02-01", "2020-06-30"),
    "rates_2022": ("2022-01-01", "2022-12-31"),
}


def fetch_retry(ticker, start, end, retries=3):
    """yfinance fetch with 30/60/120s backoff."""
    delays = [0, 30, 60, 120]
    for i in range(retries + 1):
        if delays[i]:
            time.sleep(delays[i])
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if df is not None and not df.empty:
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close = close.dropna()
                try:
                    close.index = close.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
                return close
        except Exception as e:
            print(f"  {ticker} attempt {i} failed: {e}")
    return None


def graduated_cash_w(vix: pd.Series) -> pd.Series:
    """V4 graduated bands - replicated from strategy_backtest._compute_cash_buffer_weights."""
    v = vix.fillna(0.0)
    cw = pd.Series(0.0, index=v.index)
    cw = cw.mask((v >= 14) & (v < 18), 0.25)
    cw = cw.mask((v >= 18) & (v < 22), 0.50)
    cw = cw.mask((v >= 22) & (v < 30), 0.75)
    cw = cw.mask(v >= 30, 1.00)
    return cw.clip(0.0, 1.0)


def annualized_sharpe(daily_ret: pd.Series) -> float:
    r = daily_ret.dropna()
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(TRADING_DAYS))


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    dd = (equity / peak - 1.0)
    return float(dd.min())


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        return 0.0
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def main():
    print("Fetching SPY, ^VIX, BIL (1995-2025)...")
    spy = fetch_retry("SPY", START, END)
    vix = fetch_retry("^VIX", START, END)
    if spy is None or vix is None:
        raise RuntimeError("SPY or ^VIX fetch failed")
    bil = fetch_retry("BIL", "2007-01-01", END)  # BIL inception 2007-05

    spy = spy.sort_index()
    idx = spy.index
    spy_ret = spy.pct_change().fillna(0.0)

    vix_aligned = vix.reindex(idx).ffill()
    cash_w = graduated_cash_w(vix_aligned)
    trigger = (cash_w > 0).astype(int)

    # Lagged variant: VIX(t) close is only known at t's close, so weighting
    # t's intraday return by it is mild look-ahead (production overlay does the
    # same). A realistic implementation acts on the PRIOR close -> shift(1).
    # We report both to bound the mechanic's true robustness.
    cash_w_lag = cash_w.shift(1).fillna(0.0)
    trigger_lag = (cash_w_lag > 0).astype(int)

    # BIL daily return; pre-2007 (and gaps) fall back to flat 2% annual proxy.
    daily_2pct = 0.02 / TRADING_DAYS
    if bil is not None and not bil.empty:
        bil_ret = bil.pct_change().reindex(idx)
        bil_ret = bil_ret.fillna(daily_2pct)
        print(f"BIL coverage: {bil.index[0].date()} -> {bil.index[-1].date()} "
              f"(pre-{bil.index[0].date()} uses 2% flat proxy)")
    else:
        bil_ret = pd.Series(daily_2pct, index=idx)
        print("BIL unavailable - flat 2% annual proxy for full sample")

    # SPY-proxy long sleeve = beta 1.0 vs SPY by construction.
    beta = pd.Series(1.0, index=idx)
    equity_w = 1.0 - cash_w
    new_ret = equity_w * spy_ret + cash_w * bil_ret
    slip = SLIPPAGE_BPS_PER_SIDE / 10000.0
    transitions = trigger.diff().abs().fillna(0)
    new_ret = new_ret - transitions * slip * beta.clip(lower=0.0)

    # Lagged (realistic, no look-ahead) buffered return
    new_ret_lag = (1.0 - cash_w_lag) * spy_ret + cash_w_lag * bil_ret
    transitions_lag = trigger_lag.diff().abs().fillna(0)
    new_ret_lag = new_ret_lag - transitions_lag * slip * beta.clip(lower=0.0)

    buyhold_eq = (1.0 + spy_ret).cumprod() * 100000.0
    buffered_eq = (1.0 + new_ret).cumprod() * 100000.0
    buyhold_eq.iloc[0] = 100000.0
    buffered_eq.iloc[0] = 100000.0

    # ---- Per-crisis ----
    results = {}
    print("\nPer-crisis (SPY buy-and-hold vs SPY + graduated cash-buffer):")
    for name, (s, e) in CRISES.items():
        mask = (idx >= pd.Timestamp(s)) & (idx <= pd.Timestamp(e))
        if mask.sum() < 5:
            results[name] = {"note": "insufficient data"}
            continue
        bh_r = spy_ret[mask]
        bf_r = new_ret[mask]
        bf_r_lag = new_ret_lag[mask]
        # equity curves re-based to window start
        bh_e = (1.0 + bh_r).cumprod()
        bf_e = (1.0 + bf_r).cumprod()
        bf_e_lag = (1.0 + bf_r_lag).cumprod()

        bh_sharpe = annualized_sharpe(bh_r)
        bf_sharpe = annualized_sharpe(bf_r)
        bf_sharpe_lag = annualized_sharpe(bf_r_lag)
        bh_dd = max_drawdown(bh_e)
        bf_dd = max_drawdown(bf_e)
        bf_dd_lag = max_drawdown(bf_e_lag)
        bh_tot = float(bh_e.iloc[-1] - 1.0)
        bf_tot = float(bf_e.iloc[-1] - 1.0)
        avg_cash = float(cash_w[mask].mean())
        pct_engaged = float((trigger[mask] > 0).mean())
        dd_reduction = bh_dd - bf_dd  # positive = buffer reduced (made less negative) the DD

        helped = (bf_sharpe - bh_sharpe) > 0.02 or (dd_reduction > 0.02 and bf_tot >= bh_tot - 0.05)
        results[name] = {
            "window": [s, e],
            "n_days": int(mask.sum()),
            "buyhold_sharpe": round(bh_sharpe, 3),
            "buffered_sharpe": round(bf_sharpe, 3),
            "delta_sharpe": round(bf_sharpe - bh_sharpe, 3),
            "buyhold_maxdd": round(bh_dd, 4),
            "buffered_maxdd": round(bf_dd, 4),
            "dd_reduction_pp": round(dd_reduction * 100, 2),
            "buffered_sharpe_lag1d": round(bf_sharpe_lag, 3),
            "buffered_maxdd_lag1d": round(bf_dd_lag, 4),
            "dd_reduction_pp_lag1d": round((bh_dd - bf_dd_lag) * 100, 2),
            "buyhold_total_ret": round(bh_tot, 4),
            "buffered_total_ret": round(bf_tot, 4),
            "ret_cost_pp": round((bf_tot - bh_tot) * 100, 2),
            "avg_cash_w": round(avg_cash, 3),
            "pct_days_engaged": round(pct_engaged, 3),
            "helped": bool(helped),
        }
        print(f"  {name:20s} Sharpe {bh_sharpe:+.2f}->{bf_sharpe:+.2f}  "
              f"MaxDD {bh_dd*100:+.1f}%->{bf_dd*100:+.1f}% (lag1d {bf_dd_lag*100:+.1f}%)  "
              f"DDredux {dd_reduction*100:+.1f}pp  retCost {(bf_tot-bh_tot)*100:+.1f}pp  "
              f"cash {avg_cash*100:.0f}%  {'HELP' if helped else '-'}")

    # ---- Full-sample ----
    buffered_eq_lag = (1.0 + new_ret_lag).cumprod() * 100000.0
    buffered_eq_lag.iloc[0] = 100000.0
    full = {
        "buyhold_sharpe": round(annualized_sharpe(spy_ret), 3),
        "buffered_sharpe": round(annualized_sharpe(new_ret), 3),
        "buffered_sharpe_lag1d": round(annualized_sharpe(new_ret_lag), 3),
        "buyhold_cagr": round(cagr(buyhold_eq), 4),
        "buffered_cagr": round(cagr(buffered_eq), 4),
        "buffered_cagr_lag1d": round(cagr(buffered_eq_lag), 4),
        "buyhold_maxdd": round(max_drawdown(buyhold_eq), 4),
        "buffered_maxdd": round(max_drawdown(buffered_eq), 4),
        "buffered_maxdd_lag1d": round(max_drawdown(buffered_eq_lag), 4),
    }
    print(f"\nFull 1995-2025: Sharpe {full['buyhold_sharpe']}->{full['buffered_sharpe']}  "
          f"CAGR {full['buyhold_cagr']*100:.1f}%->{full['buffered_cagr']*100:.1f}%  "
          f"MaxDD {full['buyhold_maxdd']*100:.1f}%->{full['buffered_maxdd']*100:.1f}%")

    # ---- Verdict ----
    crisis_helped = [k for k, v in results.items() if v.get("helped")]
    n_helped = len(crisis_helped)
    dotcom_help = results["dotcom_2000_2002"].get("helped", False)
    gfc_help = results["gfc_2008"].get("helped", False)
    big_crash_help = dotcom_help or gfc_help

    if n_helped >= 4 and big_crash_help:
        verdict = "ROBUST"
    elif n_helped >= 3:
        verdict = "LIMITED"
    else:
        verdict = "FRAGILE"

    out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "method": "SPY buy-and-hold long sleeve + V4 graduated cash-buffer overlay",
        "note": "cash-buffer MECHANIC test (SPY-proxy), NOT full inst_score strategy",
        "slippage_bps_per_side": SLIPPAGE_BPS_PER_SIDE,
        "crises": results,
        "full_sample": full,
        "n_crises_helped": n_helped,
        "crises_helped": crisis_helped,
        "dotcom_helped": dotcom_help,
        "gfc_helped": gfc_help,
        "verdict": verdict,
    }
    with open("output/exp194_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nVERDICT: {verdict}  ({n_helped}/6 crises helped; dot-com={dotcom_help}, GFC={gfc_help})")
    return out


if __name__ == "__main__":
    main()
