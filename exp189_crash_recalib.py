"""
exp189 — Long-window recalibration check of the macro crash-score.

exp188 found the crash-score "too hot + non-monotonic" over 2010-2025. But that
window is a near-secular QE-era bull — exactly the regime where valuation/momentum
crash signals are KNOWN to underperform, and the period had ~zero qualifying
drawdowns. ANY crash detector looks "too hot" in a calm stretch (high readings +
no crash = false positives by construction).

This experiment reproduces the SAME reconstruction over a LONGER window that
INCLUDES real crashes (dot-com 2000-02, GFC 2007-09, 2018-Q4, COVID, 2022 bear)
and asks:
  1. Does the "too hot" verdict survive when real crashes are in-sample?
  2. Is the score monotonic (higher band -> higher fwd drawdown prob) over the
     full window?
  3. Is it appropriately cautious (correctly elevated BEFORE the real crashes)?

Verdict: RECALIBRATE (with OOS-validated proposal) | NO-CHANGE (calm-period
artifact) | INSUFFICIENT_DATA.

Reuses exp188 machinery (production _score_* funcs + production weights). No
production change — proposal only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import market_health as mh
from weight_optimizer import fetch_fred_full, fetch_yf_close

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

PROD_WEIGHTS = {
    "buffett_indicator":  0.17,
    "margin_debt":        0.16,
    "spy_12m_momentum":   0.15,
    "yield_curve":        0.13,
    "cpi_yoy":            0.12,
    "sahm_rule":          0.07,
    "hy_credit_spread":   0.05,
    "credit_growth_yoy":  0.05,
    "geopolitical_risk":  0.04,
    "jobless_claims":     0.04,
    "spy_acceleration":   0.02,
}
assert abs(sum(PROD_WEIGHTS.values()) - 1.0) < 1e-9, sum(PROD_WEIGHTS.values())

# Push back to capture dot-com (2000-02) + GFC (2007-09). Earlier than 1998 is
# limited by USEPUINDXM (1985+) and W5000; both exist, but the first 12mo of any
# YoY/momentum feature is NaN, so effective start ~1996.
RECON_START = "1996-01-01"


def _retry_fred(series_id: str, retries: int = 3) -> pd.Series:
    delays = [30, 60, 120]
    for attempt in range(retries):
        s = fetch_fred_full(series_id)
        if not s.empty:
            return s
        if attempt < retries - 1:
            print(f"  retry FRED {series_id} in {delays[attempt]}s...")
            time.sleep(delays[attempt])
    return pd.Series(dtype=float)


def _retry_yf(ticker: str, start: str, retries: int = 3) -> pd.Series:
    delays = [30, 60, 120]
    for attempt in range(retries):
        s = fetch_yf_close(ticker, start=start)
        if not s.empty:
            return s
        if attempt < retries - 1:
            print(f"  retry yf {ticker} in {delays[attempt]}s...")
            time.sleep(delays[attempt])
    return pd.Series(dtype=float)


def _m(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    return s.resample("ME").last().ffill()


def build_monthly_scores():
    print("Fetching raw indicator series (long history)...")
    gdp     = _retry_fred("GDP")
    epu     = _retry_fred("USEPUINDXM")
    t10y3m  = _retry_fred("T10Y3M")
    margin  = _retry_fred("BOGZ1FL663067003Q")
    jobless = _retry_fred("ICSA")
    sahm    = _retry_fred("SAHMREALTIME")
    cpi     = _retry_fred("CPIAUCSL")
    totll   = _retry_fred("TOTLL")
    hy      = _retry_fred("BAMLH0A0HYM2")

    will5000 = _retry_yf("^W5000", start="1985-01-01")
    spy      = _retry_yf("SPY", start="1990-01-01")
    gspc     = _retry_yf("^GSPC", start="1985-01-01")
    spy_long = spy.combine_first(gspc).sort_index()

    # log coverage for transparency
    coverage = {}
    for name, s in [("GDP", gdp), ("EPU", epu), ("T10Y3M", t10y3m), ("margin", margin),
                    ("jobless", jobless), ("sahm", sahm), ("cpi", cpi), ("totll", totll),
                    ("hy", hy), ("W5000", will5000), ("spy_long", spy_long)]:
        if s.empty:
            coverage[name] = "EMPTY"
        else:
            coverage[name] = f"{s.index.min().date()} -> {s.index.max().date()} (n={len(s)})"
    print("Coverage:", json.dumps(coverage, indent=2))

    gdp_m   = _m(gdp)
    w5000_m = _m(will5000)
    epu_m   = _m(epu)
    t10y3m_m = _m(t10y3m)
    margin_m = _m(margin)
    jobless_m = _m(jobless)
    sahm_m  = _m(sahm)
    hy_m    = _m(hy)
    cpi_m   = cpi.resample("ME").last()
    totll_m = totll.resample("ME").last()
    spy_m   = spy_long.resample("ME").last()

    cpi_yoy = cpi_m.pct_change(12) * 100.0
    credit_growth_yoy = totll_m.pct_change(12) * 100.0
    spy_12m_mom = spy_m.pct_change(12)
    spy_3m_mom = spy_m.pct_change(3)
    spy_accel = (spy_3m_mom * 4.0) - spy_12m_mom

    idx = pd.date_range(start=RECON_START, end=spy_m.index.max(), freq="ME")

    rows = []
    for dt in idx:
        def at(s):
            sub = s[s.index <= dt]
            return float(sub.iloc[-1]) if len(sub) else None

        w = at(w5000_m); g = at(gdp_m)
        _, buf_score, _ = mh._score_buffett(w, g)

        msub = margin_m[margin_m.index <= dt]
        m_raw = float(msub.iloc[-1]) if len(msub) else None
        _, mar_score, _ = mh._score_margin_debt(m_raw, margin_series=msub if len(msub) else None)

        mom = spy_12m_mom[spy_12m_mom.index <= dt]
        mom_v = float(mom.iloc[-1]) if len(mom) and not np.isnan(mom.iloc[-1]) else None
        _, mom_score, _ = mh._score_spy_momentum(mom_v)
        acc = spy_accel[spy_accel.index <= dt]
        acc_v = float(acc.iloc[-1]) if len(acc) and not np.isnan(acc.iloc[-1]) else None
        _, acc_score, _ = mh._score_spy_acceleration(acc_v)

        yc_v = at(t10y3m_m)
        _, yc_score, _ = mh._score_yield_curve(yc_v)

        cy = cpi_yoy[cpi_yoy.index <= dt]
        cy_v = float(cy.iloc[-1]) if len(cy) and not np.isnan(cy.iloc[-1]) else None
        _, cpi_score, _ = mh._score_cpi_yoy(cy_v)

        _, sahm_score, _ = mh._score_sahm_rule(at(sahm_m))
        _, hy_score, _ = mh._score_hy_spread(at(hy_m))

        cg = credit_growth_yoy[credit_growth_yoy.index <= dt]
        cg_v = float(cg.iloc[-1]) if len(cg) and not np.isnan(cg.iloc[-1]) else None
        _, cg_score, _ = mh._score_credit_growth(cg_v)

        _, epu_score, _ = mh._score_gprc(at(epu_m))
        _, job_score, _ = mh._score_jobless_claims(at(jobless_m))

        scores = {
            "buffett_indicator":  buf_score,
            "margin_debt":        mar_score,
            "spy_12m_momentum":   mom_score,
            "yield_curve":        yc_score,
            "cpi_yoy":            cpi_score,
            "sahm_rule":          sahm_score,
            "hy_credit_spread":   hy_score,
            "credit_growth_yoy":  cg_score,
            "geopolitical_risk":  epu_score,
            "jobless_claims":     job_score,
            "spy_acceleration":   acc_score,
        }
        crash = sum(scores[k] * PROD_WEIGHTS[k] for k in PROD_WEIGHTS)
        crash = round(min(100.0, max(0.0, crash)), 1)
        rows.append({"date": dt, "crash_score": crash, "spy": at(spy_m), **scores})

    df = pd.DataFrame(rows).set_index("date")
    return df, spy_m, coverage


def add_forward(df: pd.DataFrame, spy_m: pd.Series) -> pd.DataFrame:
    spy_m = spy_m.dropna()
    df = df.copy()
    for h in (1, 3, 6, 12):
        fret, fdd = [], []
        for dt in df.index:
            cur = df.at[dt, "spy"]
            window = spy_m[(spy_m.index > dt)].iloc[:h]
            if cur is None or np.isnan(cur) or len(window) < h:
                fret.append(np.nan); fdd.append(np.nan); continue
            fret.append((window.iloc[-1] - cur) / cur * 100.0)
            fdd.append((window.min() - cur) / cur * 100.0)
        df[f"fwd_ret_{h}m"] = fret
        df[f"fwd_maxdd_{h}m"] = fdd
    return df


def band(score: float) -> str:
    if score < 35: return "LOW"
    if score < 50: return "MODERATE"
    if score < 70: return "ELEVATED"
    return "HIGH"


def analyze(df: pd.DataFrame, label: str, horizon: int, dd_event: float) -> dict:
    ddcol = f"fwd_maxdd_{horizon}m"
    d = df.dropna(subset=[ddcol]).copy()
    if len(d) == 0:
        return {"label": label, "n_months": 0}
    d["band"] = d["crash_score"].apply(band)

    cal = {}
    for b in ["LOW", "MODERATE", "ELEVATED", "HIGH"]:
        sub = d[d["band"] == b]
        if len(sub) == 0:
            cal[b] = {"n": 0}
            continue
        cal[b] = {
            "n": int(len(sub)),
            "pct_dd_event": round(float((sub[ddcol] <= dd_event).mean()) * 100, 1),
            f"mean_fwd_maxdd_{horizon}m": round(float(sub[ddcol].mean()), 2),
            f"mean_fwd_ret_{horizon}m": round(float(sub[f'fwd_ret_{horizon}m'].mean()), 2)
                if sub[f'fwd_ret_{horizon}m'].notna().any() else None,
        }

    # monotonicity: spearman(crash_score, -fwd_maxdd)  (higher score should -> deeper dd)
    valid = d.dropna(subset=["crash_score", ddcol])
    rho, pval = spearmanr(valid["crash_score"], -valid[ddcol]) if len(valid) > 5 else (np.nan, np.nan)

    # event-rate band monotonicity (only over bands with n>=10)
    rates = [(b, cal[b]["pct_dd_event"]) for b in ["LOW", "MODERATE", "ELEVATED", "HIGH"]
             if cal[b].get("n", 0) >= 10]
    band_monotonic = all(rates[i][1] <= rates[i + 1][1] for i in range(len(rates) - 1)) if len(rates) >= 2 else None

    elevated_plus = d[d["crash_score"] >= 50]
    low = d[d["crash_score"] < 35]
    tp_rate = float((elevated_plus[ddcol] <= dd_event).mean()) * 100 if len(elevated_plus) else None
    miss_rate = float((low[ddcol] <= dd_event).mean()) * 100 if len(low) else None
    base_rate = float((d[ddcol] <= dd_event).mean()) * 100 if len(d) else None

    return {
        "label": label,
        "window": [str(d.index.min().date()), str(d.index.max().date())],
        "n_months": int(len(d)),
        "dd_event_def": f"SPY {horizon}mo fwd max drawdown <= {dd_event}% (month-end)",
        "base_rate_dd_event_pct": round(base_rate, 1) if base_rate is not None else None,
        "calibration_by_band": cal,
        "spearman_score_vs_dd": {"rho": round(float(rho), 3) if not np.isnan(rho) else None,
                                 "p": round(float(pval), 4) if not np.isnan(pval) else None},
        "band_event_rate_monotonic": band_monotonic,
        "n_elevated_plus(>=50)": int(len(elevated_plus)),
        "true_positive_rate_pct": round(tp_rate, 1) if tp_rate is not None else None,
        "n_low(<35)": int(len(low)),
        "miss_rate_pct": round(miss_rate, 1) if miss_rate is not None else None,
    }


def main():
    df, spy_m, coverage = build_monthly_scores()
    df = add_forward(df, spy_m)

    # sub-windows
    windows = {
        "full_1996_to_present":   df,
        "dotcom_gfc_1996_2012":   df[(df.index >= "1996-01-01") & (df.index < "2012-01-01")],
        "qe_bull_2012_to_present": df[df.index >= "2012-01-01"],
        "exp188_window_2010+":    df[df.index >= "2010-01-01"],
    }

    results = {
        "experiment": "exp189_crash_score_long_window_recalibration",
        "date": "2026-05-27",
        "recon_start": RECON_START,
        "data_coverage": coverage,
        "production_weights": PROD_WEIGHTS,
        "native_12mo_15pct": {},
        "operational_6mo_10pct": {},
        "crash_score_distribution": {},
    }

    for wname, wdf in windows.items():
        cs = wdf["crash_score"].dropna()
        if len(cs):
            results["crash_score_distribution"][wname] = {
                "min": round(float(cs.min()), 1), "max": round(float(cs.max()), 1),
                "mean": round(float(cs.mean()), 1), "median": round(float(cs.median()), 1),
                "n": int(len(cs)),
            }
        results["native_12mo_15pct"][wname] = analyze(wdf, wname, horizon=12, dd_event=-15.0)
        results["operational_6mo_10pct"][wname] = analyze(wdf, wname, horizon=6, dd_event=-10.0)

    (OUTPUT_DIR / "exp189_results.json").write_text(json.dumps(results, indent=2, default=str))

    df_out = df[["crash_score", "spy", "fwd_maxdd_6m", "fwd_maxdd_12m", "fwd_ret_6m", "fwd_ret_12m"]].copy()
    df_out.index = df_out.index.strftime("%Y-%m")
    df_out.round(2).to_csv(OUTPUT_DIR / "exp189_monthly_series.csv")

    print(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    main()
