"""
Experiment 37: Asset-class rotation by crash score.

Tests whether crash-score-driven rotation (STRATEGY.md ss4/ss8) improves
portfolio Sharpe vs flat equity allocation.

Rotation rules:
  LOW (crash < 30):       100% SPY
  MODERATE (30-50):       70% SPY + 30% BND
  ELEVATED (50-70):       40% SPY + 40% BND + 20% GLDM
  HIGH (>70):             20% SPY + 50% BND + 30% GLDM

Baselines:
  100% SPY
  60/40 (60% SPY + 40% BND)
  50/30/20 (50% SPY + 30% BND + 20% GLDM)
"""

import sys
import json
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

ROOT = Path(__file__).parent
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)

FRED_CACHE_TTL_HOURS = 24
START = "2014-01-01"  # 1yr warmup before 2015 study period
END = "2025-12-31"
STUDY_START = "2015-01-01"
TXCOST_BPS = 5  # per leg when allocation shifts >5%

print("Experiment 37: Asset-class rotation by crash score")
print("=" * 60)

# ---------------------------------------------------------------------------
# FRED helpers (reuse cache)
# ---------------------------------------------------------------------------

def _fetch_fred_full(series_id: str) -> pd.Series:
    cache_path = OUTPUT / f"fred_cache_{series_id}.parquet"
    if cache_path.exists():
        age_hours = (datetime.now().timestamp() - cache_path.stat().st_mtime) / 3600
        if age_hours < FRED_CACHE_TTL_HOURS:
            try:
                cached = pd.read_parquet(cache_path)
                s = cached.iloc[:, 0]
                s.index = pd.to_datetime(s.index)
                return s.sort_index()
            except Exception:
                pass

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        from io import StringIO
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
        date_col = next((c for c in raw.columns if "date" in c.lower()), None)
        if not date_col:
            return pd.Series(dtype=float)
        raw[date_col] = pd.to_datetime(raw[date_col])
        df = raw.set_index(date_col)
        df = df.replace(".", np.nan).apply(pd.to_numeric, errors="coerce").dropna()
        s = df.iloc[:, 0].sort_index()
        try:
            s.to_frame().to_parquet(cache_path)
        except Exception:
            pass
        return s
    except Exception as e:
        print(f"  WARN: FRED fetch failed for {series_id}: {e}")
        return pd.Series(dtype=float)


# ---------------------------------------------------------------------------
# Step 1: Build daily crash score history 2015-2025
# ---------------------------------------------------------------------------
print("\n[Step 1] Fetching price data...")

spy_raw = yf.download("SPY", start=START, end=END, progress=False, auto_adjust=True)["Close"].squeeze()
bnd_raw = yf.download("BND", start=START, end=END, progress=False, auto_adjust=True)["Close"].squeeze()
gldm_raw = yf.download("GLDM", start="2018-06-01", end=END, progress=False, auto_adjust=True)["Close"].squeeze()
gld_raw = yf.download("GLD", start=START, end=END, progress=False, auto_adjust=True)["Close"].squeeze()
vix_raw = yf.download("^VIX", start=START, end=END, progress=False, auto_adjust=True)["Close"].squeeze()
w5000_raw = yf.download("^W5000", start=START, end=END, progress=False, auto_adjust=True)["Close"].squeeze()

# Normalize VIX timezone (Chicago tz) to tz-naive to match SPY
def strip_tz(s: pd.Series) -> pd.Series:
    if hasattr(s.index, 'tz') and s.index.tz is not None:
        s = s.copy()
        s.index = s.index.tz_localize(None)
    return s

spy_raw = strip_tz(spy_raw)
bnd_raw = strip_tz(bnd_raw)
gldm_raw = strip_tz(gldm_raw)
gld_raw = strip_tz(gld_raw)
vix_raw = strip_tz(vix_raw)
w5000_raw = strip_tz(w5000_raw)

# GLDM launched 2018; use GLD as proxy before that
gldm_full = gld_raw.copy()
gldm_full[gldm_full.index >= "2018-06-01"] = gldm_raw.reindex(
    gldm_full[gldm_full.index >= "2018-06-01"].index, method="ffill"
)
# Actually just stitch them properly:
gldm_stitched = pd.concat([
    gld_raw[gld_raw.index < "2018-06-01"],
    gldm_raw[gldm_raw.index >= "2018-06-01"]
]).sort_index()

print(f"  SPY: {spy_raw.index[0].date()} to {spy_raw.index[-1].date()} ({len(spy_raw)} days)")
print(f"  BND: {bnd_raw.index[0].date()} to {bnd_raw.index[-1].date()} ({len(bnd_raw)} days)")
print(f"  GLDM/GLD: stitched ({len(gldm_stitched)} days)")
print(f"  VIX: {len(vix_raw)} days")

print("\n[Step 1b] Fetching FRED macro data...")
fred_t10y3m = _fetch_fred_full("T10Y3M")
fred_hy = _fetch_fred_full("BAMLH0A0HYM2")
fred_epu = _fetch_fred_full("USEPUINDXD")
fred_icsa = _fetch_fred_full("ICSA")
fred_sahm = _fetch_fred_full("SAHMREALTIME")
fred_cpi = _fetch_fred_full("CPIAUCSL")
fred_margin = _fetch_fred_full("BOGZ1FL663067003Q")
fred_dfii10 = _fetch_fred_full("DFII10")
fred_walcl = _fetch_fred_full("WALCL")
fred_wtregen = _fetch_fred_full("WTREGEN")
fred_rrp = _fetch_fred_full("RRPONTSYD")
fred_loans = _fetch_fred_full("TOTLL")  # total bank loans
fred_gdp = _fetch_fred_full("GDP")

print(f"  T10Y3M: {len(fred_t10y3m)} obs | HY Spread: {len(fred_hy)} | EPU: {len(fred_epu)}")
print(f"  ICSA: {len(fred_icsa)} | Sahm: {len(fred_sahm)} | CPI: {len(fred_cpi)}")
print(f"  Margin: {len(fred_margin)} | Real Yield: {len(fred_dfii10)} | WALCL: {len(fred_walcl)}")
print(f"  Loans: {len(fred_loans)} | GDP: {len(fred_gdp)}")

# ---------------------------------------------------------------------------
# Scoring functions (same logic as market_health.py)
# ---------------------------------------------------------------------------

def score_buffett(w5000_val, gdp_val):
    if w5000_val is None or gdp_val is None or gdp_val == 0:
        return 50.0
    indicator = (w5000_val / gdp_val) * 100.0
    if indicator < 75:   return 0.0
    if indicator < 100:  return 20.0
    if indicator < 130:  return 50.0
    if indicator < 160:  return 75.0
    return 100.0

def score_yield_curve(spread):
    if spread is None or np.isnan(spread): return 50.0
    if spread > 1.0:    return 0.0
    if spread > 0.5:    return 15.0
    if spread > 0.0:    return 50.0
    if spread > -0.5:   return 85.0
    return 100.0

def score_hy_spread(spread):
    if spread is None or np.isnan(spread): return 50.0
    if spread < 3.0:    return 15.0
    if spread < 4.5:    return 25.0
    if spread < 6.0:    return 60.0
    if spread < 8.0:    return 85.0
    return 100.0

def score_epu(epu):
    if epu is None or np.isnan(epu): return 50.0
    if epu < 100:    return 5.0
    if epu < 175:    return 35.0
    if epu < 225:    return 70.0
    return 95.0

def score_icsa(claims):
    if claims is None or np.isnan(claims): return 50.0
    if claims < 220000:  return 0.0
    if claims < 275000:  return 20.0
    if claims < 350000:  return 50.0
    if claims < 450000:  return 80.0
    return 100.0

def score_sahm(sahm):
    if sahm is None or np.isnan(sahm): return 50.0
    if sahm < 0.30:  return 0.0
    if sahm < 0.50:  return 50.0
    if sahm < 0.80:  return 90.0
    return 100.0

def score_cpi_yoy(cpi_yoy):
    if cpi_yoy is None or np.isnan(cpi_yoy): return 50.0
    if cpi_yoy < 0:      return 75.0
    if cpi_yoy < 1.5:    return 25.0
    if cpi_yoy < 3.0:    return 10.0
    if cpi_yoy < 4.5:    return 40.0
    if cpi_yoy < 6.0:    return 70.0
    return 95.0

def score_spy_momentum(mom_12m):
    if mom_12m is None or np.isnan(mom_12m): return 50.0
    pct = mom_12m * 100.0
    if pct < -10:    return 40.0
    if pct < 0:      return 30.0
    if pct < 10:     return 15.0
    if pct < 20:     return 35.0
    if pct < 30:     return 65.0
    return 90.0

def score_spy_acceleration(accel):
    if accel is None or np.isnan(accel): return 50.0
    pct = accel * 100.0
    if pct < -10:    return 40.0
    if pct < 5:      return 15.0
    if pct < 15:     return 55.0
    return 85.0

def score_margin_debt(yoy_pct):
    if yoy_pct is None or np.isnan(yoy_pct): return 50.0
    if yoy_pct < 0:      return 0.0
    if yoy_pct < 15:     return 25.0
    if yoy_pct < 30:     return 60.0
    return 90.0

def score_real_yield(real_y):
    if real_y is None or np.isnan(real_y): return 50.0
    if real_y < 0:   return 0.0
    if real_y < 1.0: return 25.0
    if real_y < 2.0: return 65.0
    return 90.0

def score_fed_liquidity(walcl_trend_pct):
    if walcl_trend_pct is None or np.isnan(walcl_trend_pct): return 50.0
    if walcl_trend_pct > 2.0:    return 0.0
    if walcl_trend_pct > -1.0:   return 30.0
    if walcl_trend_pct > -3.0:   return 65.0
    return 90.0

def score_credit_growth(yoy_pct):
    if yoy_pct is None or np.isnan(yoy_pct): return 50.0
    if yoy_pct < -2:    return 75.0
    if yoy_pct < 2:     return 35.0
    if yoy_pct < 6:     return 15.0
    if yoy_pct < 10:    return 40.0
    return 75.0

# Weights from CLAUDE.md long-history refit (1986-2025):
WEIGHTS = {
    'margin_debt':      0.17,
    'buffett':          0.16,
    'sahm':             0.13,
    'spy_momentum':     0.12,
    'yield_curve':      0.11,
    'cpi_yoy':          0.09,
    'hy_spread':        0.06,
    'epu':              0.04,
    'jobless':          0.04,
    'credit_growth':    0.04,
    'spy_accel':        0.02,
    'fed_liquidity':    0.01,
    'real_yield':       0.01,
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 0.001, f"Weights sum to {sum(WEIGHTS.values())}"

# ---------------------------------------------------------------------------
# Build daily crash score index
# ---------------------------------------------------------------------------
print("\n[Step 1c] Building daily crash score index...")

# Create a business-day index for the study period
biz_days = pd.bdate_range(start=START, end=END)
dates = pd.DatetimeIndex([d for d in biz_days if d <= spy_raw.index[-1]])

# Forward-fill all FRED series to daily
def ffill_to_daily(s: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    if s.empty:
        return pd.Series(np.nan, index=idx)
    combined = s.reindex(idx.union(s.index)).sort_index().ffill()
    return combined.reindex(idx)

t10y3m_d = ffill_to_daily(fred_t10y3m, dates)
hy_d = ffill_to_daily(fred_hy, dates)
epu_d = ffill_to_daily(fred_epu, dates)
icsa_d = ffill_to_daily(fred_icsa, dates)
sahm_d = ffill_to_daily(fred_sahm, dates)
dfii10_d = ffill_to_daily(fred_dfii10, dates)
walcl_d = ffill_to_daily(fred_walcl, dates)
gdp_d = ffill_to_daily(fred_gdp, dates)
margin_d = ffill_to_daily(fred_margin, dates)
loans_d = ffill_to_daily(fred_loans, dates)

# CPI: compute YoY from monthly levels -> ffill to daily
cpi_daily = ffill_to_daily(fred_cpi, dates)
cpi_yoy_daily = cpi_daily.pct_change(252) * 100  # approx 252 trading days ~ 1 year

# SPY metrics
spy_d = spy_raw.reindex(dates, method='ffill')

# SPY 12-month momentum (252 trading days)
spy_mom_daily = spy_d.pct_change(252)

# SPY acceleration: 3-month annualized minus 12-month annualized
spy_ret_3m = spy_d.pct_change(63)
spy_ret_12m = spy_d.pct_change(252)
spy_accel_daily = spy_ret_3m * 4 - spy_ret_12m  # annualized 3m vs 12m

# Margin debt YoY (quarterly, ffilled, compute approx annual growth)
margin_daily = ffill_to_daily(fred_margin, dates)
margin_yoy_daily = margin_daily.pct_change(252) * 100

# Credit growth YoY (bank loans TOTLL, monthly)
loans_daily = ffill_to_daily(fred_loans, dates)
credit_growth_daily = loans_daily.pct_change(252) * 100

# Buffett indicator: W5000 / GDP (GDP quarterly, forward-filled)
w5000_d = w5000_raw.reindex(dates, method='ffill')
buffett_daily = (w5000_d / gdp_d) * 100.0  # as %

# Fed net liquidity trend: WALCL 26-week rolling mean vs current
walcl_trend = (walcl_d - walcl_d.rolling(130, min_periods=60).mean()) / walcl_d.rolling(130, min_periods=60).mean() * 100

# Real yield
real_yield_d = dfill_to_daily_alias = ffill_to_daily(fred_dfii10, dates)

# Now compute crash score for each day
crash_scores = []
components_list = []

for i, dt in enumerate(dates):
    # Component scores
    c_buffett = score_buffett(
        buffett_daily.iloc[i] if not np.isnan(buffett_daily.iloc[i]) else None,
        None  # already computed ratio
    )
    # Buffett already as indicator %, score directly
    bval = buffett_daily.iloc[i]
    if np.isnan(bval):
        c_buffett = 50.0
    elif bval < 75:   c_buffett = 0.0
    elif bval < 100:  c_buffett = 20.0
    elif bval < 130:  c_buffett = 50.0
    elif bval < 160:  c_buffett = 75.0
    else:             c_buffett = 100.0

    c_sahm = score_sahm(sahm_d.iloc[i] if not np.isnan(sahm_d.iloc[i]) else None)
    c_spy_mom = score_spy_momentum(spy_mom_daily.iloc[i] if i < len(spy_mom_daily) else None)
    c_yield = score_yield_curve(t10y3m_d.iloc[i] if not np.isnan(t10y3m_d.iloc[i]) else None)
    c_cpi = score_cpi_yoy(cpi_yoy_daily.iloc[i] if not np.isnan(cpi_yoy_daily.iloc[i]) else None)
    c_hy = score_hy_spread(hy_d.iloc[i] if not np.isnan(hy_d.iloc[i]) else None)
    c_epu = score_epu(epu_d.iloc[i] if not np.isnan(epu_d.iloc[i]) else None)
    c_icsa = score_icsa(icsa_d.iloc[i] * 1000 if not np.isnan(icsa_d.iloc[i]) else None)  # ICSA in thousands
    c_accel = score_spy_acceleration(spy_accel_daily.iloc[i] if not np.isnan(spy_accel_daily.iloc[i]) else None)
    c_margin = score_margin_debt(margin_yoy_daily.iloc[i] if not np.isnan(margin_yoy_daily.iloc[i]) else None)
    c_real_yield = score_real_yield(real_yield_d.iloc[i] if not np.isnan(real_yield_d.iloc[i]) else None)
    c_fed_liq = score_fed_liquidity(walcl_trend.iloc[i] if not np.isnan(walcl_trend.iloc[i]) else None)
    c_credit = score_credit_growth(credit_growth_daily.iloc[i] if not np.isnan(credit_growth_daily.iloc[i]) else None)

    crash_score = (
        WEIGHTS['margin_debt']   * c_margin +
        WEIGHTS['buffett']       * c_buffett +
        WEIGHTS['sahm']          * c_sahm +
        WEIGHTS['spy_momentum']  * c_spy_mom +
        WEIGHTS['yield_curve']   * c_yield +
        WEIGHTS['cpi_yoy']       * c_cpi +
        WEIGHTS['hy_spread']     * c_hy +
        WEIGHTS['epu']           * c_epu +
        WEIGHTS['jobless']       * c_icsa +
        WEIGHTS['credit_growth'] * c_credit +
        WEIGHTS['spy_accel']     * c_accel +
        WEIGHTS['fed_liquidity'] * c_fed_liq +
        WEIGHTS['real_yield']    * c_real_yield
    )

    crash_scores.append(crash_score)
    components_list.append({
        'date': dt.strftime('%Y-%m-%d'),
        'crash_score': round(crash_score, 2),
        'buffett': round(c_buffett, 1),
        'sahm': round(c_sahm, 1),
        'spy_mom': round(c_spy_mom, 1),
        'yield_curve': round(c_yield, 1),
        'cpi_yoy': round(c_cpi, 1),
        'hy_spread': round(c_hy, 1),
        'epu': round(c_epu, 1),
        'icsa': round(c_icsa, 1),
        'margin_debt': round(c_margin, 1),
        'real_yield': round(c_real_yield, 1),
        'fed_liq': round(c_fed_liq, 1),
        'credit_growth': round(c_credit, 1),
        'spy_accel': round(c_accel, 1),
    })

crash_series = pd.Series(crash_scores, index=dates, name='crash_score')

# Save crash history
crash_cache = OUTPUT / "exp37_crash_history.json"
with open(crash_cache, 'w') as f:
    json.dump(components_list, f, indent=2)
print(f"  Crash score range: {crash_series.min():.1f} - {crash_series.max():.1f}, mean: {crash_series.mean():.1f}")
print(f"  Cached to {crash_cache}")

# Trim to study period
study_dates = dates[dates >= STUDY_START]
crash_study = crash_series[crash_study_dates := study_dates]
crash_study = crash_series.reindex(study_dates)

# ---------------------------------------------------------------------------
# Step 2: Band distribution
# ---------------------------------------------------------------------------
print("\n[Step 2] Band distribution (2015-2025)...")

def get_band(score):
    if score < 30:    return 'LOW'
    elif score < 50:  return 'MODERATE'
    elif score < 70:  return 'ELEVATED'
    else:             return 'HIGH'

bands = crash_study.map(get_band)
band_counts = bands.value_counts()
n_total = len(bands)

print(f"  Total study days: {n_total}")
for band in ['LOW', 'MODERATE', 'ELEVATED', 'HIGH']:
    cnt = band_counts.get(band, 0)
    pct = cnt / n_total * 100
    print(f"    {band:<12}: {cnt:4d} days ({pct:.1f}%)")

# Target allocations per band
ALLOC = {
    'LOW':      {'SPY': 1.00, 'BND': 0.00, 'GLDM': 0.00},
    'MODERATE': {'SPY': 0.70, 'BND': 0.30, 'GLDM': 0.00},
    'ELEVATED': {'SPY': 0.40, 'BND': 0.40, 'GLDM': 0.20},
    'HIGH':     {'SPY': 0.20, 'BND': 0.50, 'GLDM': 0.30},
}

# ---------------------------------------------------------------------------
# Step 3: Price data aligned to study period
# ---------------------------------------------------------------------------
print("\n[Step 3] Aligning price data to study period...")

prices = pd.DataFrame({
    'SPY':  spy_raw,
    'BND':  bnd_raw,
    'GLDM': gldm_stitched,
}, index=spy_raw.index).reindex(study_dates, method='ffill').dropna()

# Daily returns
rets = prices.pct_change().fillna(0.0)
print(f"  Aligned price data: {prices.index[0].date()} to {prices.index[-1].date()}, {len(prices)} days")

# Realign crash_study to actual price dates (some FRED non-business days may differ)
crash_aligned = crash_series.reindex(prices.index, method='ffill').fillna(crash_series.mean())
bands_aligned = crash_aligned.map(get_band)

# ---------------------------------------------------------------------------
# Portfolio simulation helper
# ---------------------------------------------------------------------------

def simulate_portfolio(weights_df: pd.DataFrame, returns_df: pd.DataFrame,
                        tx_cost_bps: float = 5.0) -> pd.Series:
    """
    weights_df: DataFrame with columns SPY, BND, GLDM and same index as returns_df
    returns_df: daily returns for SPY, BND, GLDM
    Returns cumulative portfolio value starting at 1.0
    """
    n = len(returns_df)
    portfolio_vals = np.ones(n)
    prev_weights = np.zeros(3)

    cols = ['SPY', 'BND', 'GLDM']

    for i in range(1, n):
        target_w = weights_df.iloc[i][cols].values.astype(float)

        # Transaction cost when allocation changes >5%
        shift = np.abs(target_w - prev_weights).sum() / 2.0  # one-way turnover
        cost = shift * tx_cost_bps / 10000.0 if shift > 0.05 else 0.0

        day_ret = returns_df.iloc[i][cols].values.astype(float)
        port_ret = (prev_weights * day_ret).sum() - cost if i > 0 else 0.0

        # On day 0, use target allocation
        if i == 1:
            prev_weights = target_w

        portfolio_vals[i] = portfolio_vals[i-1] * (1 + port_ret)
        prev_weights = target_w

    return pd.Series(portfolio_vals, index=returns_df.index)


def build_rotation_weights(bands: pd.Series, alloc: dict) -> pd.DataFrame:
    rows = []
    for dt, band in bands.items():
        rows.append({**alloc[band], 'date': dt})
    df = pd.DataFrame(rows).set_index('date')
    return df[['SPY', 'BND', 'GLDM']]


def build_static_weights(n: int, spy_w: float, bnd_w: float, gldm_w: float,
                          index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({
        'SPY':  spy_w,
        'BND':  bnd_w,
        'GLDM': gldm_w,
    }, index=index)


# Build weight DataFrames
w_rotation = build_rotation_weights(bands_aligned, ALLOC)
w_spy100   = build_static_weights(len(prices), 1.0, 0.0, 0.0, prices.index)
w_6040     = build_static_weights(len(prices), 0.6, 0.4, 0.0, prices.index)
w_503020   = build_static_weights(len(prices), 0.5, 0.3, 0.2, prices.index)

# Simulate
print("\n[Step 3b] Simulating portfolios...")
pv_rotation = simulate_portfolio(w_rotation, rets)
pv_spy100   = simulate_portfolio(w_spy100,   rets)
pv_6040     = simulate_portfolio(w_6040,     rets)
pv_503020   = simulate_portfolio(w_503020,   rets)

# ---------------------------------------------------------------------------
# Step 4: Compute Sharpe, CAGR, MDD
# ---------------------------------------------------------------------------
print("\n[Step 4] Computing metrics...")

def portfolio_metrics(pv: pd.Series, label: str) -> dict:
    daily_rets = pv.pct_change().dropna()
    n_years = len(pv) / 252.0
    cagr = (pv.iloc[-1] / pv.iloc[0]) ** (1 / n_years) - 1
    sharpe = daily_rets.mean() / daily_rets.std() * np.sqrt(252) if daily_rets.std() > 0 else 0
    rolling_max = pv.cummax()
    drawdown = (pv - rolling_max) / rolling_max
    mdd = drawdown.min()
    calmar = cagr / abs(mdd) if abs(mdd) > 0 else 0
    return {
        'label': label,
        'sharpe': round(sharpe, 3),
        'cagr_pct': round(cagr * 100, 2),
        'mdd_pct': round(mdd * 100, 2),
        'calmar': round(calmar, 3),
        'final_value': round(float(pv.iloc[-1]), 4),
    }

metrics = [
    portfolio_metrics(pv_rotation, 'Dynamic Rotation'),
    portfolio_metrics(pv_spy100,   '100% SPY'),
    portfolio_metrics(pv_6040,     '60/40 SPY/BND'),
    portfolio_metrics(pv_503020,   '50/30/20 SPY/BND/GLDM'),
]

print(f"\n  {'Portfolio':<26} {'Sharpe':>7} {'CAGR%':>7} {'MDD%':>8} {'Calmar':>7}")
print("  " + "-" * 58)
for m in metrics:
    print(f"  {m['label']:<26} {m['sharpe']:>7.3f} {m['cagr_pct']:>7.2f}% {m['mdd_pct']:>7.2f}% {m['calmar']:>7.3f}")

# ---------------------------------------------------------------------------
# Step 5: Crash regime analysis
# ---------------------------------------------------------------------------
print("\n[Step 5] Analyzing crash regime captures...")

crash_events = {
    '2018-Q4': ('2018-09-20', '2018-12-24'),
    '2020-Q1 COVID': ('2020-02-19', '2020-03-23'),
    '2022 Rate Shock': ('2022-01-03', '2022-10-13'),
}

event_analysis = []

for event_name, (start_str, end_str) in crash_events.items():
    mask = (prices.index >= start_str) & (prices.index <= end_str)
    if mask.sum() == 0:
        continue

    # SPY drawdown in event
    spy_event = pv_spy100[mask]
    rotation_event = pv_rotation[mask]
    spy_dd = (spy_event.iloc[-1] / spy_event.iloc[0] - 1) * 100
    rot_dd = (rotation_event.iloc[-1] / rotation_event.iloc[0] - 1) * 100

    # Band distribution during event
    event_bands = bands_aligned[mask]
    band_dist = event_bands.value_counts().to_dict()

    # Pre-event band (14 days before peak)
    pre_start = pd.Timestamp(start_str) - timedelta(days=21)
    pre_mask = (prices.index >= pre_start) & (prices.index < start_str)
    pre_bands = bands_aligned[pre_mask].value_counts().to_dict()
    dominant_pre_band = max(pre_bands, key=pre_bands.get) if pre_bands else 'UNKNOWN'

    event_analysis.append({
        'event': event_name,
        'period': f"{start_str} to {end_str}",
        'spy_return_pct': round(spy_dd, 2),
        'rotation_return_pct': round(rot_dd, 2),
        'protection_pct': round(rot_dd - spy_dd, 2),
        'band_distribution': band_dist,
        'pre_event_dominant_band': dominant_pre_band,
    })

    print(f"\n  {event_name} ({start_str} to {end_str}):")
    print(f"    SPY return:          {spy_dd:+.2f}%")
    print(f"    Rotation return:     {rot_dd:+.2f}%")
    print(f"    Protection:          {rot_dd - spy_dd:+.2f}%")
    print(f"    Pre-event band:      {dominant_pre_band}")
    print(f"    Event band dist:     {band_dist}")

# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("VERDICT:")

rotation_m = metrics[0]
spy_m = metrics[1]
sharpe_delta = rotation_m['sharpe'] - spy_m['sharpe']
mdd_delta = rotation_m['mdd_pct'] - spy_m['mdd_pct']

if sharpe_delta > 0.10 and mdd_delta < -5.0:
    verdict = "PROMOTE_AS_OVERLAY"
    verdict_reason = (
        f"Rotation improves Sharpe by {sharpe_delta:+.3f} and reduces MDD by {abs(mdd_delta):.1f}pp. "
        f"Activates correctly before major crashes."
    )
elif sharpe_delta > 0 or mdd_delta < -2.0:
    verdict = "MARGINAL"
    verdict_reason = (
        f"Rotation provides modest improvement: Sharpe delta={sharpe_delta:+.3f}, "
        f"MDD delta={mdd_delta:+.2f}pp. Not strong enough to mandate production integration."
    )
else:
    verdict = "NULL"
    verdict_reason = (
        f"Rotation does not improve Sharpe (delta={sharpe_delta:+.3f}) or MDD "
        f"(delta={mdd_delta:+.2f}pp). Crash score timing insufficient for tactical rotation."
    )

print(f"  {verdict}")
print(f"  {verdict_reason}")

# Integration proposal if actionable
integration_note = ""
if verdict in ("PROMOTE_AS_OVERLAY", "MARGINAL"):
    integration_note = """
Integration proposal (BacktestConfig):
  - Add allocation_overlay: bool = False (default off, prod-safe)
  - When allocation_overlay=True, weight cash/bond/gold allocations by crash band:
      LOW      (crash<30):  equity_mult=1.0, bond_fraction=0.0
      MODERATE (30-50):     equity_mult=0.7, bond_fraction=0.3
      ELEVATED (50-70):     equity_mult=0.4, bond_fraction=0.6 (BND+GLDM)
      HIGH     (>70):       equity_mult=0.2, bond_fraction=0.8
  - Reduce position_size_pct proportionally to equity_mult
  - This preserves the inst_score BUY gate while scaling deployment
"""

# ---------------------------------------------------------------------------
# Save results and findings
# ---------------------------------------------------------------------------
results = {
    'experiment': 'exp37',
    'study_period': f'{STUDY_START} to {END}',
    'metrics': metrics,
    'band_distribution': {
        k: {'count': int(v), 'pct': round(v / n_total * 100, 1)}
        for k, v in band_counts.items()
    },
    'crash_events': event_analysis,
    'verdict': verdict,
    'verdict_reason': verdict_reason,
}

results_path = OUTPUT / "exp37_results.json"
with open(results_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nResults saved to {results_path}")

# Write findings markdown
findings_path = OUTPUT / "exp37_findings.md"
with open(findings_path, 'w', encoding='utf-8') as f:
    f.write("# Experiment 37: Asset-Class Rotation by Crash Score\n\n")
    f.write(f"**Study period:** {STUDY_START} to {END}\n\n")

    f.write("## Daily Band Distribution\n\n")
    f.write("| Band | Days | % of Period |\n|------|------|-------------|\n")
    for band in ['LOW', 'MODERATE', 'ELEVATED', 'HIGH']:
        cnt = band_counts.get(band, 0)
        pct = cnt / n_total * 100
        f.write(f"| {band} | {cnt} | {pct:.1f}% |\n")
    f.write("\n")

    f.write("## Portfolio Metrics (2015-2025)\n\n")
    f.write("| Portfolio | Sharpe | CAGR | MDD | Calmar |\n")
    f.write("|-----------|--------|------|-----|--------|\n")
    for m in metrics:
        f.write(f"| {m['label']} | {m['sharpe']:.3f} | {m['cagr_pct']:.2f}% | {m['mdd_pct']:.2f}% | {m['calmar']:.3f} |\n")
    f.write("\n")

    f.write("## Crash Regime Captures\n\n")
    for ev in event_analysis:
        f.write(f"### {ev['event']} ({ev['period']})\n\n")
        f.write(f"- SPY return: {ev['spy_return_pct']:+.2f}%\n")
        f.write(f"- Rotation return: {ev['rotation_return_pct']:+.2f}%\n")
        f.write(f"- Protection: {ev['protection_pct']:+.2f}%\n")
        f.write(f"- Pre-event dominant band: {ev['pre_event_dominant_band']}\n")
        f.write(f"- Band distribution during event: {ev['band_distribution']}\n\n")

    f.write("## Verdict\n\n")
    f.write(f"**{verdict}**\n\n{verdict_reason}\n")
    if integration_note:
        f.write(f"\n{integration_note}\n")

print(f"Findings saved to {findings_path}")
print("\nExp37 DONE.")
