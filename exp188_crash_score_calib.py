"""
exp188 — Live-calibration check of the macro crash-score.

Reconstructs the production crash-score (market_health.py weights + band-scoring
functions) at MONTHLY frequency back as far as the indicators allow, then measures
whether elevated readings ACTUALLY preceded SPY drawdowns. This is a TRUST CHECK on
the most safety-critical signal (it gates V4's graduated cash-buffer + regime allocator).

Method (fidelity-first):
  * Raw indicator series fetched via weight_optimizer.fetch_fred_full / fetch_yf_close.
  * Each indicator converted to its 0-100 component score using the EXACT _score_*
    functions imported from market_health.py.
  * Composite = sum(component_score * production_weight) using the live production
    weights from market_health.crash_risk_breakdown.
  * Forward SPY drawdown / returns measured at 1/3/6/12 months from each month-end.

No production change. Output: trust verdict + recalibration recommendation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import market_health as mh
from weight_optimizer import fetch_fred_full, fetch_yf_close

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Production weights — mirror of market_health.crash_risk_breakdown (2026-05-10 long-history refit)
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

RECON_START = "2010-01-01"   # captures 2011 EU, 2015-16, 2018-Q4, 2020 COVID, 2022 bear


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
    """Resample to month-end, last obs, forward-fill (matches weight_optimizer)."""
    if s.empty:
        return s
    return s.resample("ME").last().ffill()


def build_monthly_scores() -> pd.DataFrame:
    """Build monthly panel of component scores (0-100) for the 11 production indicators."""
    print("Fetching raw indicator series...")
    gdp     = _retry_fred("GDP")                 # quarterly $B
    epu     = _retry_fred("USEPUINDXM")          # monthly EPU
    t10y3m  = _retry_fred("T10Y3M")              # daily, 10y-3mo spread (raw, NOT inverted)
    margin  = _retry_fred("BOGZ1FL663067003Q")   # quarterly broker-dealer margin loans $M
    jobless = _retry_fred("ICSA")                # weekly initial claims
    sahm    = _retry_fred("SAHMREALTIME")        # monthly Sahm
    cpi     = _retry_fred("CPIAUCSL")            # monthly CPI
    totll   = _retry_fred("TOTLL")               # weekly loans & leases
    hy      = _retry_fred("BAMLH0A0HYM2")        # daily HY OAS (free CSV ~2023-05+)

    will5000 = _retry_yf("^W5000", start="1985-01-01")
    spy      = _retry_yf("SPY", start="1990-01-01")
    gspc     = _retry_yf("^GSPC", start="1990-01-01")
    spy_long = spy.combine_first(gspc).sort_index()

    # --- monthly raw levels ---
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

    # --- derived raw indicator values ---
    cpi_yoy = cpi_m.pct_change(12) * 100.0
    credit_growth_yoy = totll_m.pct_change(12) * 100.0
    spy_12m_mom = spy_m.pct_change(12)          # fractional
    spy_3m_mom = spy_m.pct_change(3)
    spy_accel = (spy_3m_mom * 4.0) - spy_12m_mom

    # margin YoY series for _score_margin_debt (needs iloc[-5] lookback -> 4 quarters)
    # We compute score per-month using a rolling window of the margin series up to that month.

    # Build the index union (month-ends from RECON_START)
    idx = pd.date_range(start=RECON_START, end=spy_m.index.max(), freq="ME")

    rows = []
    for dt in idx:
        def at(s):
            sub = s[s.index <= dt]
            return float(sub.iloc[-1]) if len(sub) else None

        # buffett
        w = at(w5000_m); g = at(gdp_m)
        _, buf_score, _ = mh._score_buffett(w, g)

        # margin: needs a series ending at dt for YoY
        msub = margin_m[margin_m.index <= dt]
        m_raw = float(msub.iloc[-1]) if len(msub) else None
        _, mar_score, _ = mh._score_margin_debt(m_raw, margin_series=msub if len(msub) else None)

        # spy momentum / acceleration
        mom = spy_12m_mom[spy_12m_mom.index <= dt]
        mom_v = float(mom.iloc[-1]) if len(mom) and not np.isnan(mom.iloc[-1]) else None
        _, mom_score, _ = mh._score_spy_momentum(mom_v)
        acc = spy_accel[spy_accel.index <= dt]
        acc_v = float(acc.iloc[-1]) if len(acc) and not np.isnan(acc.iloc[-1]) else None
        _, acc_score, _ = mh._score_spy_acceleration(acc_v)

        # yield curve (raw T10Y3M)
        yc_v = at(t10y3m_m)
        _, yc_score, _ = mh._score_yield_curve(yc_v)

        # cpi yoy
        cy = cpi_yoy[cpi_yoy.index <= dt]
        cy_v = float(cy.iloc[-1]) if len(cy) and not np.isnan(cy.iloc[-1]) else None
        _, cpi_score, _ = mh._score_cpi_yoy(cy_v)

        # sahm
        _, sahm_score, _ = mh._score_sahm_rule(at(sahm_m))

        # hy spread
        _, hy_score, _ = mh._score_hy_spread(at(hy_m))

        # credit growth
        cg = credit_growth_yoy[credit_growth_yoy.index <= dt]
        cg_v = float(cg.iloc[-1]) if len(cg) and not np.isnan(cg.iloc[-1]) else None
        _, cg_score, _ = mh._score_credit_growth(cg_v)

        # epu / geopolitical
        _, epu_score, _ = mh._score_gprc(at(epu_m))

        # jobless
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
    return df, spy_m


def add_forward(df: pd.DataFrame, spy_m: pd.Series) -> pd.DataFrame:
    """Add forward SPY point returns + forward max drawdown at 1/3/6/12 months."""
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
            fdd.append((window.min() - cur) / cur * 100.0)   # most negative trough
        df[f"fwd_ret_{h}m"] = fret
        df[f"fwd_maxdd_{h}m"] = fdd
    return df


def band(score: float) -> str:
    if score < 35: return "LOW"
    if score < 50: return "MODERATE"
    if score < 70: return "ELEVATED"
    return "HIGH"


def analyze(df: pd.DataFrame, label: str, horizon: int, dd_event: float) -> dict:
    """Calibration table + TP/miss rates for a (horizon, drawdown-event) definition.
    horizon in months; dd_event e.g. -10.0 means 'fwd Nmo max drawdown <= -10%'."""
    ddcol = f"fwd_maxdd_{horizon}m"
    d = df.dropna(subset=[ddcol]).copy()
    d["band"] = d["crash_score"].apply(band)

    cal = {}
    for b in ["LOW", "MODERATE", "ELEVATED", "HIGH"]:
        sub = d[d["band"] == b]
        if len(sub) == 0:
            cal[b] = {"n": 0}
            continue
        cal[b] = {
            "n": int(len(sub)),
            f"mean_fwd_maxdd_{horizon}m": round(float(sub[ddcol].mean()), 2),
            f"median_fwd_maxdd_{horizon}m": round(float(sub[ddcol].median()), 2),
            f"worst_fwd_maxdd_{horizon}m": round(float(sub[ddcol].min()), 2),
            "pct_dd_event": round(float((sub[ddcol] <= dd_event).mean()) * 100, 1),
            "mean_fwd_ret_3m": round(float(sub["fwd_ret_3m"].mean()), 2) if sub["fwd_ret_3m"].notna().any() else None,
            "mean_fwd_ret_6m": round(float(sub["fwd_ret_6m"].mean()), 2) if sub["fwd_ret_6m"].notna().any() else None,
            "mean_fwd_ret_12m": round(float(sub["fwd_ret_12m"].mean()), 2) if sub["fwd_ret_12m"].notna().any() else None,
        }

    elevated_plus = d[d["crash_score"] >= 50]
    low = d[d["crash_score"] < 35]
    tp_rate = float((elevated_plus[ddcol] <= dd_event).mean()) * 100 if len(elevated_plus) else None
    miss_rate = float((low[ddcol] <= dd_event).mean()) * 100 if len(low) else None
    base_rate = float((d[ddcol] <= dd_event).mean()) * 100 if len(d) else None

    return {
        "label": label,
        "window": [str(d.index.min().date()), str(d.index.max().date())],
        "n_months": int(len(d)),
        "dd_event_def": f"SPY {horizon}mo forward max drawdown <= {dd_event}% (month-end closes)",
        "base_rate_dd_event_pct": round(base_rate, 1) if base_rate is not None else None,
        "calibration_by_band": cal,
        "elevated_plus_threshold": 50,
        "n_elevated_plus": int(len(elevated_plus)),
        "true_positive_rate_pct": round(tp_rate, 1) if tp_rate is not None else None,
        "low_threshold": 35,
        "n_low": int(len(low)),
        "miss_rate_pct": round(miss_rate, 1) if miss_rate is not None else None,
    }


def main():
    df, spy_m = build_monthly_scores()
    df = add_forward(df, spy_m)

    df_recent = df[df.index >= "2023-01-01"]
    # Operational horizon (cash-buffer relevant): 6mo / -10%
    full_6m = analyze(df, "full_2010_to_present", horizon=6, dd_event=-10.0)
    recent_6m = analyze(df_recent, "recent_2023_to_present", horizon=6, dd_event=-10.0)
    # Native target horizon (matches AUC 0.66 design): 12mo / -15%
    full_12m = analyze(df, "full_2010_to_present", horizon=12, dd_event=-15.0)
    recent_12m = analyze(df_recent, "recent_2023_to_present", horizon=12, dd_event=-15.0)

    # crash-score distribution summary
    cs = df["crash_score"].dropna()
    cs_recent = df[df.index >= "2023-01-01"]["crash_score"].dropna()
    dist = {
        "full": {"min": round(float(cs.min()), 1), "max": round(float(cs.max()), 1),
                 "mean": round(float(cs.mean()), 1), "median": round(float(cs.median()), 1)},
        "recent_2023+": {"min": round(float(cs_recent.min()), 1), "max": round(float(cs_recent.max()), 1),
                         "mean": round(float(cs_recent.mean()), 1), "median": round(float(cs_recent.median()), 1)},
    }

    results = {
        "experiment": "exp188_crash_score_live_calibration",
        "date": "2026-05-27",
        "production_weights": PROD_WEIGHTS,
        "crash_score_distribution": dist,
        "operational_6mo_10pct": {"full": full_6m, "recent": recent_6m},
        "native_12mo_15pct": {"full": full_12m, "recent": recent_12m},
    }

    (OUTPUT_DIR / "exp188_results.json").write_text(json.dumps(results, indent=2, default=str))

    # monthly series for inspection
    df_out = df[["crash_score", "spy", "fwd_maxdd_6m", "fwd_ret_6m", "fwd_ret_12m"]].copy()
    df_out.index = df_out.index.strftime("%Y-%m")
    df_out.round(2).to_csv(OUTPUT_DIR / "exp188_monthly_series.csv")

    print(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    main()
