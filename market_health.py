"""
Market health composite score + crash risk monitoring system.

Pulls VIX, yield curve, tech sector relative strength, gold/dollar signals,
and macro crash-risk indicators (Buffett indicator, credit spreads, consumer
stress, 200-day MA regime, copper/gold ratio) from yfinance and FRED free CSV
API (no key required). Produces:

  - health score (0–100, higher = healthier)  — existing dimension
  - crash_risk_score (0–100, higher = more danger)  — new dimension

FRED data is cached in output/fred_cache_<series>.parquet for 24 hours to
avoid hammering the endpoint on every run.
"""

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 60
FRED_CACHE_DIR = Path(__file__).parent / "output"
FRED_CACHE_TTL_HOURS = 24

# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------

@dataclass
class MarketHealth:
    # --- existing fields ---
    score: float             # 0–100, higher = healthier market
    vix: float
    vix_signal: str          # CALM / ELEVATED / FEAR
    yield_spread: float      # 10yr - 3mo spread in %
    yield_signal: str        # NORMAL / FLATTENING / INVERTED
    tech_vs_spy_20d: float   # XLK relative perf vs SPY over 20 days
    tech_signal: str         # LEADING / NEUTRAL / LAGGING
    gold_trend: str          # RISING / FLAT / FALLING (flight-to-safety indicator)
    arkk_trend: str          # RISING / FLAT / FALLING (risk appetite)
    bubble_risk: str         # LOW / MEDIUM / HIGH
    action: str              # BUY_AGGRESSIVELY / BUY / HOLD / REDUCE / AVOID
    summary: str

    # --- new crash-risk fields (all have defaults so existing callers don't break) ---
    crash_risk_score: float = 0.0        # 0–100, higher = more crash danger
    buffett_indicator: float = 0.0       # market cap / GDP as %
    buffett_signal: str = "UNKNOWN"      # UNDERVALUED / FAIR / OVERVALUED / HIGH / EXTREME
    credit_spread_pct: float = 0.0       # HYG vs IEI 20d return spread
    credit_signal: str = "UNKNOWN"       # TIGHT / NORMAL / WIDE / STRESS
    cc_delinquency: float = 0.0          # credit card delinquency rate %
    auto_delinquency: float = 0.0        # auto loan delinquency rate %
    savings_rate: float = 0.0            # personal savings rate %
    spy_above_200ma: bool = True         # SPY above 200-day MA
    copper_gold_ratio: float = 0.0       # CPER/GLD ratio (latest)
    geopolitical_risk: float = 0.0       # FRED USEPUINDXD — Economic Policy Uncertainty Index
    gprc_signal: str = "UNKNOWN"         # LOW / ELEVATED / HIGH / EXTREME
    yield_curve_t10y3m: float = 0.0      # FRED T10Y3M — 10yr - 3mo treasury spread
    yield_curve_signal: str = "UNKNOWN"  # NORMAL / FLAT / INVERTED / DEEPLY_INVERTED
    hy_credit_spread: float = 0.0        # FRED BAMLH0A0HYM2 — ICE BofA HY OAS
    hy_credit_signal: str = "UNKNOWN"    # TIGHT / NORMAL / ELEVATED / WIDE / STRESS
    jobless_claims: float = 0.0          # FRED ICSA — initial jobless claims
    jobless_signal: str = "UNKNOWN"      # STRONG / NORMAL / SOFTENING / WEAK / CRISIS
    fed_net_liquidity: float = 0.0       # WALCL − WTREGEN − RRPONTSYD (Druckenmiller's #1)
    fed_liquidity_signal: str = "UNKNOWN"  # EXPANDING / NEUTRAL / CONTRACTING / DRAINING
    real_yield_10y: float = 0.0          # FRED DFII10 — 10yr TIPS yield (Dalio's "core var")
    real_yield_signal: str = "UNKNOWN"   # ACCOMMODATIVE / NEUTRAL / RESTRICTIVE / TIGHT
    margin_debt: float = 0.0             # FRED BOGZ1FL663067003Q — broker-dealer margin loans
    margin_debt_signal: str = "UNKNOWN"  # LOW / NORMAL / ELEVATED / EXTREME
    sahm_rule: float = 0.0               # FRED SAHMREALTIME — recession trigger (>0.5 = active)
    sahm_signal: str = "UNKNOWN"         # NORMAL / WATCH / TRIGGERED / CONFIRMED
    move_index: float = 0.0              # yfinance ^MOVE — bond market volatility
    move_signal: str = "UNKNOWN"         # LOW / NORMAL / ELEVATED / HIGH / EXTREME
    crash_risk_breakdown: dict = field(default_factory=dict)
    crash_risk_label: str = "UNKNOWN"


# ---------------------------------------------------------------------------
# Helpers — yfinance
# ---------------------------------------------------------------------------

def _fetch(ticker: str, days: int = LOOKBACK_DAYS) -> pd.Series:
    end = datetime.today()
    start = end - timedelta(days=days)
    try:
        df = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
        if df.empty:
            return pd.Series(dtype=float)
        return df["Close"].squeeze()
    except Exception as exc:
        logger.warning("yfinance fetch failed for %s: %s", ticker, exc)
        return pd.Series(dtype=float)


def _trend(series: pd.Series, window: int = 10) -> str:
    if len(series) < window + 1:
        return "FLAT"
    delta = series.iloc[-1] - series.iloc[-window]
    pct = delta / series.iloc[-window]
    if pct > 0.03:
        return "RISING"
    if pct < -0.03:
        return "FALLING"
    return "FLAT"


# ---------------------------------------------------------------------------
# Helpers — FRED free CSV API (no key required)
# ---------------------------------------------------------------------------

def _fetch_fred(series_id: str, days: int = 500) -> pd.Series:
    """
    Fetch a FRED data series via the free CSV endpoint.

    Results are cached in output/fred_cache_<series_id>.parquet for 24 hours.
    Returns an empty pd.Series on any failure.
    """
    FRED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = FRED_CACHE_DIR / f"fred_cache_{series_id}.parquet"

    # Check cache freshness
    if cache_path.exists():
        age_hours = (datetime.now().timestamp() - cache_path.stat().st_mtime) / 3600
        if age_hours < FRED_CACHE_TTL_HOURS:
            try:
                cached = pd.read_parquet(cache_path)
                series = cached.iloc[:, 0]
                series.index = pd.to_datetime(series.index)
                logger.debug("FRED cache hit for %s (age %.1fh)", series_id, age_hours)
                return series
            except Exception as exc:
                logger.warning("FRED cache read failed for %s: %s", series_id, exc)

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        from io import StringIO
        # FRED uses either "DATE" or "observation_date" as the date column
        raw = pd.read_csv(StringIO(resp.text))
        date_col = next((c for c in raw.columns if "date" in c.lower()), None)
        if not date_col:
            raise ValueError(f"No date column found in FRED response for {series_id}")
        raw[date_col] = pd.to_datetime(raw[date_col])
        df = raw.set_index(date_col)
        # Replace "." (missing value sentinel) with NaN and drop
        df = df.replace(".", np.nan)
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        series = df.iloc[:, 0]
        series.index = pd.to_datetime(series.index)
        series = series.sort_index()

        # Keep only recent data to limit file size
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
        series = series[series.index >= cutoff]

        # Persist to cache
        try:
            series.to_frame().to_parquet(cache_path)
        except Exception as exc:
            logger.warning("FRED cache write failed for %s: %s", series_id, exc)

        logger.debug("FRED fetched %s (%d observations)", series_id, len(series))
        return series

    except Exception as exc:
        logger.warning("FRED fetch failed for %s: %s", series_id, exc)
        return pd.Series(dtype=float)


def _latest_fred(series_id: str, days: int = 500) -> float | None:
    """Return the most recent non-NaN value for a FRED series, or None."""
    s = _fetch_fred(series_id, days=days)
    if s.empty:
        return None
    return float(s.dropna().iloc[-1])


# ---------------------------------------------------------------------------
# Crash risk component calculators
# ---------------------------------------------------------------------------

def _score_buffett(will5000: float | None, gdp: float | None) -> tuple[float, float, str]:
    """
    Returns (indicator_pct, component_score 0-100, signal_str).
    Uses neutral score=50 on data failure.
    """
    if will5000 is None or gdp is None or gdp == 0:
        logger.warning("Buffett indicator: missing data, using neutral score")
        return 0.0, 50.0, "UNKNOWN"

    indicator = (will5000 / gdp) * 100.0  # expressed as %

    if indicator < 75:
        signal, score = "UNDERVALUED", 0.0
    elif indicator < 100:
        signal, score = "FAIR", 20.0
    elif indicator < 130:
        signal, score = "OVERVALUED", 50.0
    elif indicator < 160:
        signal, score = "HIGH", 75.0
    else:
        signal, score = "EXTREME", 100.0

    return round(indicator, 1), score, signal


def _score_credit_spreads(hyg_series: pd.Series, iei_series: pd.Series) -> tuple[float, float, str]:
    """
    Returns (spread_pct, component_score 0-100, signal_str).
    """
    if len(hyg_series) < 21 or len(iei_series) < 21:
        logger.warning("Credit spreads: insufficient data, using neutral score")
        return 0.0, 50.0, "UNKNOWN"

    # Align on common dates
    combined = pd.DataFrame({"HYG": hyg_series, "IEI": iei_series}).dropna()
    if len(combined) < 21:
        logger.warning("Credit spreads: not enough aligned data, using neutral score")
        return 0.0, 50.0, "UNKNOWN"

    hyg_ret = (combined["HYG"].iloc[-1] - combined["HYG"].iloc[-21]) / combined["HYG"].iloc[-21]
    iei_ret = (combined["IEI"].iloc[-1] - combined["IEI"].iloc[-21]) / combined["IEI"].iloc[-21]
    spread = float((hyg_ret - iei_ret) * 100)  # percentage points

    if spread < -5.0:
        signal, score = "STRESS", 100.0
    elif spread < -2.0:
        signal, score = "WIDE", 75.0
    elif spread < 0.0:
        signal, score = "NORMAL", 25.0
    else:
        signal, score = "TIGHT", 0.0

    return round(spread, 2), score, signal


def _score_200ma_regime(spy_series: pd.Series) -> tuple[bool, float, float]:
    """
    Returns (above_200ma, pct_distance, component_score).
    """
    if len(spy_series) < 200:
        logger.warning("200-day MA: insufficient data (%d bars), using neutral score", len(spy_series))
        return True, 0.0, 50.0

    ma200 = float(spy_series.iloc[-200:].mean())
    current = float(spy_series.iloc[-1])
    pct_dist = (current - ma200) / ma200 * 100.0
    above = current > ma200
    score = 0.0 if above else 100.0

    return above, round(pct_dist, 2), score


def _score_cc_delinquency(rate: float | None) -> tuple[float, float]:
    """Returns (rate, component_score)."""
    if rate is None:
        logger.warning("CC delinquency: no data, using neutral score")
        return 0.0, 50.0
    if rate < 2.0:
        score = 0.0
    elif rate < 3.0:
        score = 40.0
    elif rate < 4.0:
        score = 70.0
    else:
        score = 100.0
    return round(rate, 2), score


def _score_auto_delinquency(rate: float | None) -> tuple[float, float]:
    """Returns (rate, component_score)."""
    if rate is None:
        logger.warning("Auto delinquency: no data, using neutral score")
        return 0.0, 50.0
    if rate < 1.0:
        score = 0.0
    elif rate < 1.5:
        score = 40.0
    elif rate < 2.0:
        score = 70.0
    else:
        score = 100.0
    return round(rate, 2), score


def _score_savings_rate(rate: float | None) -> tuple[float, float]:
    """Returns (rate, component_score)."""
    if rate is None:
        logger.warning("Savings rate: no data, using neutral score")
        return 0.0, 50.0
    if rate > 8.0:
        score = 0.0
    elif rate > 5.0:
        score = 25.0
    elif rate > 3.0:
        score = 60.0
    else:
        score = 90.0
    return round(rate, 2), score


def _score_copper_gold(cper_series: pd.Series, gld_series: pd.Series) -> tuple[float, float]:
    """
    Returns (ratio_latest, component_score).
    Rising ratio = economic optimism (score=0), falling = recession signal (score=70).
    """
    if len(cper_series) < 21 or len(gld_series) < 21:
        logger.warning("Copper/Gold: insufficient data, using neutral score")
        return 0.0, 50.0

    combined = pd.DataFrame({"CPER": cper_series, "GLD": gld_series}).dropna()
    if len(combined) < 21:
        logger.warning("Copper/Gold: not enough aligned data, using neutral score")
        return 0.0, 50.0

    ratio_now = combined["CPER"].iloc[-1] / combined["GLD"].iloc[-1]
    ratio_20d_ago = combined["CPER"].iloc[-21] / combined["GLD"].iloc[-21]
    trend_pct = (ratio_now - ratio_20d_ago) / ratio_20d_ago * 100.0

    # Falling ratio over 20 days = recession signal
    score = 0.0 if trend_pct > 0 else 70.0

    return round(float(ratio_now), 4), score


def _score_gprc(epu: float | None) -> tuple[float, float, str]:
    """
    Returns (index_value, component_score 0-100, signal_str).
    EPU = Baker-Bloom-Davis Economic Policy Uncertainty Index (FRED: USEPUINDXD).
    Historical avg ~120. Captures tariffs, trade wars, political crises, sanctions.
    Pre-COVID baseline ~100-150. Trade war 2018-19 peak ~300. COVID peak ~600+.
    """
    if epu is None:
        logger.warning("Policy uncertainty index: no data, using neutral score")
        return 0.0, 50.0, "UNKNOWN"
    if epu < 100:
        signal, score = "LOW", 5.0
    elif epu < 175:
        signal, score = "ELEVATED", 35.0
    elif epu < 225:
        signal, score = "HIGH", 70.0
    else:
        signal, score = "EXTREME", 95.0
    return round(epu, 1), score, signal


def _score_yield_curve(spread: float | None) -> tuple[float, float, str]:
    """
    T10Y3M: 10yr minus 3mo treasury spread, in percentage points.
    Inversion has predicted every US recession since 1950 (6-18 month lag).
    """
    if spread is None:
        logger.warning("Yield curve T10Y3M: no data, using neutral score")
        return 0.0, 50.0, "UNKNOWN"
    if spread > 1.0:
        signal, score = "NORMAL", 0.0
    elif spread > 0.5:
        signal, score = "NORMAL", 15.0
    elif spread > 0.0:
        signal, score = "FLAT", 50.0
    elif spread > -0.5:
        signal, score = "INVERTED", 85.0
    else:
        signal, score = "DEEPLY_INVERTED", 100.0
    return round(spread, 2), score, signal


def _score_hy_spread(spread: float | None) -> tuple[float, float, str]:
    """
    BAMLH0A0HYM2: ICE BofA US High Yield Index Option-Adjusted Spread (%).
    Real credit risk premium. Historical avg ~5%. Above 6% = stress, above 8% = crisis.
    Tight spreads (<3%) score 15 (not 0) — complacency penalty: markets priced for
    perfection historically precede corrections even without a recession signal.
    """
    if spread is None:
        logger.warning("HY credit spread: no data, using neutral score")
        return 0.0, 50.0, "UNKNOWN"
    if spread < 3.0:
        signal, score = "TIGHT", 15.0
    elif spread < 4.5:
        signal, score = "NORMAL", 25.0
    elif spread < 6.0:
        signal, score = "ELEVATED", 60.0
    elif spread < 8.0:
        signal, score = "WIDE", 85.0
    else:
        signal, score = "STRESS", 100.0
    return round(spread, 2), score, signal


def _score_jobless_claims(claims: float | None) -> tuple[float, float, str]:
    """
    ICSA: initial unemployment claims, weekly. Leading labor indicator.
    Below 250k = strong labor. Above 350k = softening. Above 450k = recession.
    """
    if claims is None:
        logger.warning("Jobless claims: no data, using neutral score")
        return 0.0, 50.0, "UNKNOWN"
    if claims < 220_000:
        signal, score = "STRONG", 0.0
    elif claims < 275_000:
        signal, score = "NORMAL", 20.0
    elif claims < 350_000:
        signal, score = "SOFTENING", 50.0
    elif claims < 450_000:
        signal, score = "WEAK", 80.0
    else:
        signal, score = "CRISIS", 100.0
    return round(claims, 0), score, signal


def _score_fed_liquidity(walcl: float | None, tga: float | None,
                         rrp: float | None, walcl_series: pd.Series | None = None) -> tuple[float, float, str]:
    """
    Fed Net Liquidity = WALCL − Treasury General Account − Reverse Repo (in $M).
    Druckenmiller's primary indicator. Scoring is direction-based: contraction = risk-on
    air pocket, expansion = bullish. Compares to series 26-week average for trend.
    Returns (net_liquidity_trillions, score, signal).
    """
    if walcl is None or tga is None or rrp is None:
        logger.warning("Fed net liquidity: missing component, using neutral")
        return 0.0, 50.0, "UNKNOWN"

    # WALCL/TGA in $M, RRPONTSYD in $B — normalize to $M
    rrp_in_m = rrp * 1000
    net_liquidity_m = walcl - tga - rrp_in_m
    net_liquidity_t = net_liquidity_m / 1_000_000  # to trillions

    # Trend test: compare current to 26-week average if we have history
    trend_pct = 0.0
    if walcl_series is not None and len(walcl_series) >= 26:
        recent_avg = walcl_series.tail(26).mean()
        trend_pct = (walcl - recent_avg) / recent_avg * 100.0

    # Score by trend, not absolute level (level varies with QE/QT regime)
    if trend_pct > 2.0:
        signal, score = "EXPANDING", 0.0
    elif trend_pct > -1.0:
        signal, score = "NEUTRAL", 30.0
    elif trend_pct > -3.0:
        signal, score = "CONTRACTING", 65.0
    else:
        signal, score = "DRAINING", 90.0

    return round(net_liquidity_t, 2), score, signal


def _score_real_yield(real_y: float | None) -> tuple[float, float, str]:
    """
    DFII10: 10-year TIPS yield. Dalio's "core variable in monetary policy".
    Negative = highly accommodative. Above 1.5% = restrictive. Above 2.5% = very tight.
    Pre-2022 average ~0.5%.
    """
    if real_y is None:
        logger.warning("Real 10y yield: no data, using neutral")
        return 0.0, 50.0, "UNKNOWN"
    if real_y < 0:
        signal, score = "ACCOMMODATIVE", 0.0
    elif real_y < 1.0:
        signal, score = "NEUTRAL", 25.0
    elif real_y < 2.0:
        signal, score = "RESTRICTIVE", 65.0
    else:
        signal, score = "TIGHT", 90.0
    return round(real_y, 2), score, signal


def _score_margin_debt(margin_b: float | None, margin_series: pd.Series | None = None) -> tuple[float, float, str]:
    """
    Broker-dealer margin loans (FRED Z.1 BOGZ1FL663067003Q), in $M.
    Burry-style late-cycle leverage indicator. Scoring is YoY growth based —
    rising margin debt is the late-cycle euphoria signal.
    """
    if margin_b is None:
        logger.warning("Margin debt: no data, using neutral")
        return 0.0, 50.0, "UNKNOWN"

    margin_t = margin_b / 1_000_000  # to trillions
    yoy_pct = 0.0
    if margin_series is not None and len(margin_series) >= 5:  # 4 quarters back + 1
        try:
            yoy_pct = (margin_b - margin_series.iloc[-5]) / margin_series.iloc[-5] * 100.0
        except Exception:
            pass

    if yoy_pct < 0:
        signal, score = "LOW", 0.0
    elif yoy_pct < 15:
        signal, score = "NORMAL", 25.0
    elif yoy_pct < 30:
        signal, score = "ELEVATED", 60.0
    else:
        signal, score = "EXTREME", 90.0
    return round(margin_t, 3), score, signal


def _score_sahm_rule(sahm: float | None) -> tuple[float, float, str]:
    """
    Sahm Rule (FRED SAHMREALTIME): triggers when 3-month avg unemployment rises
    0.5pp above its 12-month low. Has called every US recession since 1960
    with no false positives. Returns (value, score, signal).
    """
    if sahm is None:
        logger.warning("Sahm rule: no data, using neutral")
        return 0.0, 50.0, "UNKNOWN"
    if sahm < 0.30:
        signal, score = "NORMAL", 0.0
    elif sahm < 0.50:
        signal, score = "WATCH", 50.0
    elif sahm < 0.80:
        signal, score = "TRIGGERED", 90.0
    else:
        signal, score = "CONFIRMED", 100.0
    return round(sahm, 2), score, signal


def _score_move(move: float | None) -> tuple[float, float, str]:
    """
    MOVE Index: ICE BofAML US Bond Market Option Volatility Estimate.
    'VIX for bonds' — often spikes BEFORE equity VIX during stress events.
    Pre-2022 normal range: 50-90. Crisis: >150.
    """
    if move is None:
        logger.warning("MOVE index: no data, using neutral")
        return 0.0, 50.0, "UNKNOWN"
    if move < 80:
        signal, score = "LOW", 0.0
    elif move < 100:
        signal, score = "NORMAL", 20.0
    elif move < 130:
        signal, score = "ELEVATED", 55.0
    elif move < 170:
        signal, score = "HIGH", 80.0
    else:
        signal, score = "EXTREME", 100.0
    return round(move, 1), score, signal


def _score_cpi_yoy(cpi_yoy: float | None) -> tuple[float, float, str]:
    """
    CPI year-over-year inflation rate. Pooled academic studies (Hong et al., Goyal-Welch
    surveys) find inflation level is the single strongest crash predictor (t-stat ~5.3).
    Fed target is 2%. Deflation also penalized (demand collapse signal).
    Returns (level_pct, component_score 0-100, signal_str).
    """
    if cpi_yoy is None:
        logger.warning("CPI YoY: no data, using neutral")
        return 0.0, 50.0, "UNKNOWN"
    if cpi_yoy < 0:
        signal, score = "DEFLATION", 75.0  # demand collapse risk
    elif cpi_yoy < 1.5:
        signal, score = "LOW", 25.0
    elif cpi_yoy < 3.0:
        signal, score = "NORMAL", 10.0    # Fed target zone — safest
    elif cpi_yoy < 4.5:
        signal, score = "ELEVATED", 40.0
    elif cpi_yoy < 6.0:
        signal, score = "HIGH", 70.0
    else:
        signal, score = "EXTREME", 95.0
    return round(cpi_yoy, 2), score, signal


def _score_spy_momentum(mom_12m: float | None) -> tuple[float, float, str]:
    """SPY 12-month total return as bubble-dynamics proxy. High sustained momentum
    historically precedes corrections (1999-2000, 2007, 2021). The L1 long-history
    optimizer (1986-2025, 5/5 runs active, SNR 7.4) confirmed this as a top signal.
    Returns (mom_pct, component_score 0-100, signal_str)."""
    if mom_12m is None:
        return 0.0, 50.0, "UNKNOWN"
    pct = mom_12m * 100.0
    if pct < -10:
        signal, score = "DRAWDOWN", 40.0          # already in correction
    elif pct < 0:
        signal, score = "WEAK", 30.0
    elif pct < 10:
        signal, score = "NORMAL", 15.0
    elif pct < 20:
        signal, score = "STRONG", 35.0
    elif pct < 30:
        signal, score = "EUPHORIC", 65.0
    else:
        signal, score = "BUBBLE", 90.0            # >30% 12mo gain = late-cycle melt-up
    return round(pct, 1), score, signal


def _score_credit_growth(yoy_pct: float | None) -> tuple[float, float, str]:
    """Bank loan growth YoY. Schularick-Taylor: rapid credit expansion precedes
    banking crises. Long-history optimizer SNR 2.03 (modest but consistent across
    5/5 runs). Below-zero credit growth = recession in progress."""
    if yoy_pct is None:
        return 0.0, 50.0, "UNKNOWN"
    if yoy_pct < -2:
        signal, score = "CONTRACTING", 75.0       # credit crunch
    elif yoy_pct < 2:
        signal, score = "WEAK", 35.0
    elif yoy_pct < 6:
        signal, score = "NORMAL", 15.0
    elif yoy_pct < 10:
        signal, score = "STRONG", 40.0
    else:
        signal, score = "OVERHEATED", 75.0        # >10% YoY credit = bubble territory
    return round(yoy_pct, 2), score, signal


def _score_spy_acceleration(accel: float | None) -> tuple[float, float, str]:
    """Short-term minus long-term annualized return — bubble-acceleration signal.
    Positive = price accelerating (Sornette LPPL family of crash precursors)."""
    if accel is None:
        return 0.0, 50.0, "UNKNOWN"
    pct = accel * 100.0
    if pct < -10:
        signal, score = "DECEL", 40.0
    elif pct < 5:
        signal, score = "NORMAL", 15.0
    elif pct < 15:
        signal, score = "ACCELERATING", 55.0
    else:
        signal, score = "PARABOLIC", 85.0
    return round(pct, 1), score, signal


def _score_vix_crash(vix: float) -> float:
    """VIX contribution to crash risk score (separate from health score)."""
    if vix > 30:
        return 80.0   # FEAR — active panic
    elif vix > 20:
        return 50.0   # ELEVATED
    elif vix < 15:
        return 30.0   # Complacency — historically precedes crashes
    else:
        return 15.0   # Normal range


def _crash_risk_label(score: float) -> str:
    if score < 25:
        return "LOW — no major warning signs"
    elif score < 50:
        return "MODERATE — monitor closely"
    elif score < 70:
        return "ELEVATED — reduce risk exposure"
    elif score < 85:
        return "HIGH — Buffett/Burry-style caution warranted"
    else:
        return "CRITICAL — major crash indicators active"


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def get_market_health() -> MarketHealth:
    """Compute composite market health score and crash risk from free data sources."""

    # -----------------------------------------------------------------------
    # EXISTING INDICATORS
    # -----------------------------------------------------------------------

    # --- VIX ---
    vix_series = _fetch("^VIX")
    vix = float(vix_series.iloc[-1]) if not vix_series.empty else 20.0

    if vix < 15:
        vix_signal = "CALM"
        vix_score = 100
    elif vix < 20:
        vix_signal = "CALM"
        vix_score = 85
    elif vix < 25:
        vix_signal = "ELEVATED"
        vix_score = 60
    elif vix < 30:
        vix_signal = "ELEVATED"
        vix_score = 40
    else:
        vix_signal = "FEAR"
        vix_score = 10

    # --- Yield Curve (10yr - 3mo) ---
    tnx = _fetch("^TNX")
    irx = _fetch("^IRX")

    if not tnx.empty and not irx.empty:
        ten_yr = float(tnx.iloc[-1])
        three_mo = float(irx.iloc[-1])
        yield_spread = ten_yr - three_mo
    else:
        yield_spread = 1.0

    if yield_spread > 0.5:
        yield_signal = "NORMAL"
        yield_score = 100
    elif yield_spread > 0.1:
        yield_signal = "FLATTENING"
        yield_score = 60
    elif yield_spread > 0:
        yield_signal = "FLATTENING"
        yield_score = 35
    else:
        yield_signal = "INVERTED"
        yield_score = 10

    # --- Tech Sector vs S&P 500 (20-day relative performance) ---
    xlk = _fetch("XLK", days=40)
    spy_40 = _fetch("SPY", days=40)

    if len(xlk) >= 21 and len(spy_40) >= 21:
        xlk_ret = (xlk.iloc[-1] - xlk.iloc[-21]) / xlk.iloc[-21]
        spy_ret = (spy_40.iloc[-1] - spy_40.iloc[-21]) / spy_40.iloc[-21]
        tech_vs_spy = float(xlk_ret - spy_ret)
    else:
        tech_vs_spy = 0.0

    if tech_vs_spy > 0.03:
        tech_signal = "LEADING"
        tech_score = 100
    elif tech_vs_spy > -0.03:
        tech_signal = "NEUTRAL"
        tech_score = 65
    else:
        tech_signal = "LAGGING"
        tech_score = 20

    # --- Gold (flight to safety) ---
    gld = _fetch("GLD", days=LOOKBACK_DAYS)
    gold_trend = _trend(gld)
    gold_score = 40 if gold_trend == "RISING" else 80 if gold_trend == "FLAT" else 90

    # --- ARKK (risk appetite / speculative) ---
    arkk = _fetch("ARKK")
    arkk_trend = _trend(arkk)
    arkk_score = 90 if arkk_trend == "RISING" else 65 if arkk_trend == "FLAT" else 30

    # --- Existing Composite Health Score ---
    score = (
        vix_score * 0.35
        + yield_score * 0.25
        + tech_score * 0.20
        + gold_score * 0.10
        + arkk_score * 0.10
    )

    # --- Bubble Risk ---
    if vix < 16 and tech_vs_spy > 0.05 and arkk_trend == "RISING":
        bubble_risk = "HIGH"
    elif vix < 20 and tech_vs_spy > 0.02:
        bubble_risk = "MEDIUM"
    else:
        bubble_risk = "LOW"

    # --- Action ---
    # Action label combines BOTH dimensions (health + crash risk) per LOGIC_SPEC bands:
    #   crash 0-30  = LOW (deploy aggressively)
    #   crash 30-50 = MODERATE (normal cadence)
    #   crash 50-70 = ELEVATED (reduce, build hedges)
    #   crash 70+   = HIGH/EXTREME (defensive)
    # Health acts as a multiplier within each crash band — strong health unlocks
    # the higher action within the band; weak health drops to the lower one.
    # Note: crash_risk_score is computed below, so we re-compute action there.
    if score >= 80:
        action = "BUY_AGGRESSIVELY"
    elif score >= 65:
        action = "BUY"
    elif score >= 45:
        action = "HOLD"
    elif score >= 25:
        action = "REDUCE"
    else:
        action = "AVOID"

    # -----------------------------------------------------------------------
    # NEW CRASH RISK INDICATORS
    # -----------------------------------------------------------------------

    # --- Buffett Indicator (weight 20%) ---
    # Use ^W5000 (Wilshire 5000 price index) from yfinance as market cap proxy.
    # 1 index point ≈ $1B of US equity market cap (well-known approximation).
    w5000_series = _fetch("^W5000", days=10)
    will5000_val = float(w5000_series.iloc[-1]) if not w5000_series.empty else None
    gdp_val = _latest_fred("GDP", days=500)
    buffett_indicator, buffett_comp_score, buffett_signal = _score_buffett(will5000_val, gdp_val)

    # --- Credit Spreads (weight 20%) — kept for backwards-compat in summary ---
    hyg_series = _fetch("HYG", days=60)
    iei_series = _fetch("IEI", days=60)
    credit_spread_pct, _, credit_signal = _score_credit_spreads(hyg_series, iei_series)

    # --- Real HY Credit Spread from FRED (BAMLH0A0HYM2) — replaces synthetic ---
    hy_spread_raw = _latest_fred("BAMLH0A0HYM2", days=500)
    hy_credit_spread, hy_comp_score, hy_credit_signal = _score_hy_spread(hy_spread_raw)

    # --- Yield Curve T10Y3M from FRED — best historical recession predictor ---
    yc_raw = _latest_fred("T10Y3M", days=500)
    yield_curve_t10y3m, yc_comp_score, yield_curve_signal = _score_yield_curve(yc_raw)

    # --- Initial Jobless Claims (ICSA) — leading labor indicator ---
    icsa_raw = _latest_fred("ICSA", days=500)
    jobless_claims, jobless_comp_score, jobless_signal = _score_jobless_claims(icsa_raw)

    # --- Fed Net Liquidity (Druckenmiller) — WALCL minus TGA minus Reverse Repo ---
    walcl_series = _fetch_fred("WALCL", days=400)
    walcl_raw = float(walcl_series.iloc[-1]) if not walcl_series.empty else None
    tga_raw = _latest_fred("WTREGEN", days=400)
    rrp_raw = _latest_fred("RRPONTSYD", days=400)
    fed_net_liquidity, fed_liq_comp_score, fed_liquidity_signal = _score_fed_liquidity(
        walcl_raw, tga_raw, rrp_raw, walcl_series=walcl_series
    )

    # --- Real 10yr Yield (Dalio's "core variable") — TIPS yield ---
    real_y_raw = _latest_fred("DFII10", days=500)
    real_yield_10y, real_y_comp_score, real_yield_signal = _score_real_yield(real_y_raw)

    # --- Margin Debt (Burry-style late-cycle leverage) — broker-dealer Z.1 ---
    margin_series = _fetch_fred("BOGZ1FL663067003Q", days=2000)
    margin_raw = float(margin_series.iloc[-1]) if not margin_series.empty else None
    margin_debt, margin_comp_score, margin_debt_signal = _score_margin_debt(margin_raw, margin_series=margin_series)

    # --- Sahm Rule — best-validated recession trigger ---
    sahm_raw = _latest_fred("SAHMREALTIME", days=400)
    sahm_rule, sahm_comp_score, sahm_signal = _score_sahm_rule(sahm_raw)

    # --- MOVE Index — bond market volatility (often leads VIX in stress) ---
    move_series = _fetch("^MOVE", days=60)
    move_raw = float(move_series.iloc[-1]) if not move_series.empty else None
    move_index, move_comp_score, move_signal = _score_move(move_raw)

    # --- 200-Day MA Regime (weight 15%) ---
    # Need ~280 calendar days to get ~200 trading days reliably
    spy_long = _fetch("SPY", days=400)   # need ≥252 trading days for 12mo momentum
    spy_above_200ma, spy_dist_pct, ma200_comp_score = _score_200ma_regime(spy_long)

    # --- Credit Card Delinquency (weight 15%) ---
    cc_delinquency_raw = _latest_fred("DRCCLACBS", days=500)
    cc_delinquency, cc_comp_score = _score_cc_delinquency(cc_delinquency_raw)

    # --- Auto Delinquency (weight 10%) ---
    auto_delinquency_raw = _latest_fred("DRALACBN", days=500)  # auto loan delinquency rate, all banks
    auto_delinquency, auto_comp_score = _score_auto_delinquency(auto_delinquency_raw)

    # --- Personal Savings Rate (weight 10%) ---
    savings_rate_raw = _latest_fred("PSAVERT", days=500)
    savings_rate, savings_comp_score = _score_savings_rate(savings_rate_raw)

    # --- Copper/Gold Ratio (weight 5%) ---
    cper_series = _fetch("CPER", days=60)
    gld_long = _fetch("GLD", days=60)
    copper_gold_ratio, copper_gold_comp_score = _score_copper_gold(cper_series, gld_long)

    # --- VIX crash contribution (weight 4%) ---
    vix_crash_comp_score = _score_vix_crash(vix)

    # --- Economic Policy Uncertainty (weight 10%) ---
    # FRED USEPUINDXD: Baker-Bloom-Davis EPU index, daily frequency.
    # Captures tariff announcements, trade wars, sanctions, political crises.
    # Historical avg ~120. Currently extreme due to tariff escalation.
    gprc_raw = _latest_fred("USEPUINDXD", days=500)
    geopolitical_risk, gprc_comp_score, gprc_signal = _score_gprc(gprc_raw)

    # --- CPI YoY inflation rate ---
    # Pulled as a 14-month series so we can compute true YoY change.
    cpi_series = _fetch_fred("CPIAUCSL", days=500)
    if len(cpi_series) >= 13:
        cpi_yoy_raw = (cpi_series.iloc[-1] / cpi_series.iloc[-13] - 1.0) * 100.0
    else:
        cpi_yoy_raw = None
    cpi_yoy_pct, cpi_comp_score, cpi_signal = _score_cpi_yoy(cpi_yoy_raw)

    # --- SPY 12-month momentum + acceleration (bubble-dynamics signals) ---
    # spy_long is already a pd.Series of close prices (from _fetch)
    spy_close = spy_long if (spy_long is not None and not spy_long.empty) else None
    spy_12m_mom_raw = None
    spy_accel_raw = None
    if spy_close is not None and len(spy_close) >= 252:
        try:
            spy_12m_mom_raw = float(spy_close.iloc[-1] / spy_close.iloc[-252] - 1.0)
            ret_3m = float(spy_close.iloc[-1] / spy_close.iloc[-63] - 1.0) if len(spy_close) >= 63 else 0.0
            # Acceleration: annualized 3mo return minus 12mo return
            spy_accel_raw = (ret_3m * 4.0) - spy_12m_mom_raw
        except Exception:
            pass
    spy_mom_pct, spy_mom_comp_score, spy_mom_signal = _score_spy_momentum(spy_12m_mom_raw)
    spy_accel_pct, spy_accel_comp_score, spy_accel_signal = _score_spy_acceleration(spy_accel_raw)

    # --- Bank loan growth YoY (TOTLL) — Schularick-Taylor credit-cycle signal ---
    totll_series = _fetch_fred("TOTLL", days=500)
    if len(totll_series) >= 53:  # ~52 weekly observations = 1 year
        credit_growth_raw = (totll_series.iloc[-1] / totll_series.iloc[-53] - 1.0) * 100.0
    else:
        credit_growth_raw = None
    credit_growth_pct, credit_comp_score, credit_signal = _score_credit_growth(credit_growth_raw)

    # --- Weighted Crash Risk Score ---
    # 2026-05-10 LONG-HISTORY refit: weights from weight_optimizer.py --long
    # (bootstrap LR + GBM consensus over 1986-2025 monthly data, 473 months /
    # 79 crashes — 2.7× more data than prior 22-year run). Five indicators
    # went flat-zero across all 5 long-history runs because they fired only
    # in post-2003 regimes (GFC/COVID/Rates) — kept at 1% so they remain in
    # the dashboard signal but don't dominate the score.
    # NEW indicators added: spy_12m_momentum (bubble dynamics, SNR 7.4 in
    # 5/5 runs), credit_growth_yoy (Schularick-Taylor, SNR 2.0), spy_acceleration.
    # Total = 1.00.
    crash_risk_breakdown = {
        # Weights from SAMPLE-WEIGHTED aggregate (each label config weighted by
        # n_months × n_crashes, then averaged). More robust than "best-run-by-AUC".
        # All weights have wide 95% bootstrap CIs (every indicator's lower bound
        # is at or near 0%, except spy_12m_momentum which has lo=0.2%). Treat
        # point estimates as one defensible allocation among many.
        "buffett_indicator":    {"score": buffett_comp_score,    "weight": 0.17, "signal": buffett_signal},
        "margin_debt":          {"score": margin_comp_score,     "weight": 0.16, "signal": margin_debt_signal},
        "spy_12m_momentum":     {"score": spy_mom_comp_score,    "weight": 0.15, "signal": f"{spy_mom_signal} {spy_mom_pct:+.1f}%"},
        "yield_curve":          {"score": yc_comp_score,         "weight": 0.13, "signal": yield_curve_signal},
        "cpi_yoy":              {"score": cpi_comp_score,        "weight": 0.12,
                                 "signal": f"{cpi_signal} {cpi_yoy_pct:.2f}%" if cpi_yoy_pct is not None else cpi_signal},
        "sahm_rule":            {"score": sahm_comp_score,       "weight": 0.07, "signal": sahm_signal},
        "hy_credit_spread":     {"score": hy_comp_score,         "weight": 0.05, "signal": hy_credit_signal},
        "credit_growth_yoy":    {"score": credit_comp_score,     "weight": 0.05,
                                 "signal": f"{credit_signal} {credit_growth_pct:+.2f}%" if credit_growth_pct is not None else credit_signal},
        "geopolitical_risk":    {"score": gprc_comp_score,       "weight": 0.04, "signal": gprc_signal},
        "jobless_claims":       {"score": jobless_comp_score,    "weight": 0.04, "signal": jobless_signal},
        "spy_acceleration":     {"score": spy_accel_comp_score,  "weight": 0.02, "signal": f"{spy_accel_signal} {spy_accel_pct:+.1f}%"},
        # Long-history-zeroed indicators retained at 0% (kept in dashboard for
        # diagnostic value but contribute nothing to the composite score).
        # real_yield_10y + auto_delinquency reconfirmed at 0% by exp163
        # (2026-05-27): only 2 of 5 exp161-proposed drops were HURTS on ≥2/3
        # crash horizons (real_yield_10y, auto_delinquency). The other 3 drops
        # (fed_net_liquidity, margin_debt, jobless_claims) flipped sign across
        # horizons — exp163 verdict was NO_CHANGE on full bundle, safer subset
        # = drop these two only. They are already at 0% from the long-history
        # refit; this comment records the cross-horizon confirmation.
        "fed_net_liquidity":    {"score": fed_liq_comp_score,    "weight": 0.00, "signal": fed_liquidity_signal},
        "real_yield_10y":       {"score": real_y_comp_score,     "weight": 0.00, "signal": real_yield_signal},
        "cc_delinquency":       {"score": cc_comp_score,         "weight": 0.00, "signal": f"{cc_delinquency:.2f}%"},
        "auto_delinquency":     {"score": auto_comp_score,       "weight": 0.00, "signal": f"{auto_delinquency:.2f}%"},
        "move_index":           {"score": move_comp_score,       "weight": 0.00, "signal": move_signal},
        # sum = 0.17+0.16+0.15+0.13+0.12+0.07+0.05+0.05+0.04+0.04+0.02 = 1.00
    }

    crash_risk_score = sum(
        v["score"] * v["weight"] for v in crash_risk_breakdown.values()
    )
    crash_risk_score = round(min(100.0, max(0.0, crash_risk_score)), 1)
    crash_risk_label = _crash_risk_label(crash_risk_score)

    # --- Recompute action using BOTH health and crash bands (per LOGIC_SPEC) ---
    # Crash band determines max permissible action; health refines within band.
    if crash_risk_score >= 70:
        action = "REDUCE_AND_HEDGE"
    elif crash_risk_score >= 50:
        # ELEVATED — reduce, build hedges
        action = "HEDGE" if score < 65 else "BUY_HEDGES"
    elif crash_risk_score >= 30:
        # MODERATE — normal cadence (default)
        if score >= 80:
            action = "BUY_NORMAL"
        elif score >= 65:
            action = "BUY_NORMAL"
        elif score >= 45:
            action = "HOLD"
        else:
            action = "REDUCE"
    else:
        # LOW crash — deploy aggressively, modulated by health
        if score >= 80:
            action = "BUY_AGGRESSIVELY"
        elif score >= 65:
            action = "BUY"
        elif score >= 45:
            action = "HOLD"
        elif score >= 25:
            action = "REDUCE"
        else:
            action = "AVOID"

    # -----------------------------------------------------------------------
    # Summary — highlight most alarming signals
    # -----------------------------------------------------------------------
    parts = []
    parts.append(f"VIX {vix:.1f} ({vix_signal})")
    parts.append(f"yield curve {yield_spread:+.2f}% ({yield_signal})")
    parts.append(f"tech vs SPY 20d {tech_vs_spy:+.1%} ({tech_signal})")
    if gold_trend == "RISING":
        parts.append("gold rising (flight-to-safety signal)")
    if bubble_risk == "HIGH":
        parts.append("BUBBLE RISK HIGH — complacency + tech euphoria")

    # Crash risk highlights
    if buffett_signal in ("EXTREME", "HIGH"):
        parts.append(f"Buffett indicator {buffett_indicator:.0f}% ({buffett_signal})")
    if credit_signal in ("STRESS", "WIDE"):
        parts.append(f"credit spreads {credit_spread_pct:+.1f}pp ({credit_signal})")
    if not spy_above_200ma:
        parts.append(f"SPY below 200MA ({spy_dist_pct:+.1f}%) — BEAR regime")
    if cc_comp_score >= 70:
        parts.append(f"CC delinquency {cc_delinquency:.2f}% (elevated)")
    if savings_comp_score >= 60:
        parts.append(f"savings rate {savings_rate:.1f}% (depleted)")

    parts.append(f"CRASH RISK: {crash_risk_score:.0f}/100 — {crash_risk_label}")

    summary = " | ".join(parts)

    return MarketHealth(
        # existing fields
        score=round(score, 1),
        vix=round(vix, 2),
        vix_signal=vix_signal,
        yield_spread=round(yield_spread, 3),
        yield_signal=yield_signal,
        tech_vs_spy_20d=round(tech_vs_spy, 4),
        tech_signal=tech_signal,
        gold_trend=gold_trend,
        arkk_trend=arkk_trend,
        bubble_risk=bubble_risk,
        action=action,
        summary=summary,
        # new crash-risk fields
        crash_risk_score=crash_risk_score,
        buffett_indicator=buffett_indicator,
        buffett_signal=buffett_signal,
        credit_spread_pct=credit_spread_pct,
        credit_signal=credit_signal,
        cc_delinquency=cc_delinquency,
        auto_delinquency=auto_delinquency,
        savings_rate=savings_rate,
        spy_above_200ma=spy_above_200ma,
        copper_gold_ratio=copper_gold_ratio,
        geopolitical_risk=geopolitical_risk,
        gprc_signal=gprc_signal,
        yield_curve_t10y3m=yield_curve_t10y3m,
        yield_curve_signal=yield_curve_signal,
        hy_credit_spread=hy_credit_spread,
        hy_credit_signal=hy_credit_signal,
        jobless_claims=jobless_claims,
        jobless_signal=jobless_signal,
        fed_net_liquidity=fed_net_liquidity,
        fed_liquidity_signal=fed_liquidity_signal,
        real_yield_10y=real_yield_10y,
        real_yield_signal=real_yield_signal,
        margin_debt=margin_debt,
        margin_debt_signal=margin_debt_signal,
        sahm_rule=sahm_rule,
        sahm_signal=sahm_signal,
        move_index=move_index,
        move_signal=move_signal,
        crash_risk_breakdown=crash_risk_breakdown,
        crash_risk_label=crash_risk_label,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    print("\nFetching market data...")
    health = get_market_health()

    # ---------- existing health report ----------
    print("\n" + "=" * 62)
    print("  MARKET HEALTH REPORT")
    print("=" * 62)
    print(f"  Health Score : {health.score:>6.1f} / 100")
    print(f"  Action       : {health.action}")
    print(f"  Bubble Risk  : {health.bubble_risk}")
    print(f"  VIX          : {health.vix:.1f}  ({health.vix_signal})")
    print(f"  Yield Curve  : {health.yield_spread:+.2f}%  ({health.yield_signal})")
    print(f"  Tech vs SPY  : {health.tech_vs_spy_20d:+.1%}  ({health.tech_signal})")
    print(f"  Gold Trend   : {health.gold_trend}")
    print(f"  ARKK Trend   : {health.arkk_trend}")

    # ---------- crash risk report ----------
    print("\n" + "=" * 62)
    print("  CRASH RISK MONITOR")
    print("=" * 62)

    label_width = 22
    bd = health.crash_risk_breakdown
    rows = [
        ("Buffett Indicator",   bd["buffett_indicator"],  f"{health.buffett_indicator:.0f}%  =>{health.buffett_signal}  (Buffett's own)"),
        ("Policy Uncertainty",  bd["geopolitical_risk"],  f"{health.geopolitical_risk:.0f}  =>{health.gprc_signal}"),
        ("Fed Net Liquidity",   bd["fed_net_liquidity"],  f"${health.fed_net_liquidity:.2f}T  =>{health.fed_liquidity_signal}  (Druckenmiller-style)"),
        ("Yield Curve T10Y3M",  bd["yield_curve"],        f"{health.yield_curve_t10y3m:+.2f}pp  =>{health.yield_curve_signal}"),
        ("Real 10y TIPS",       bd["real_yield_10y"],     f"{health.real_yield_10y:+.2f}%  =>{health.real_yield_signal}  (Dalio framework)"),
        ("HY Credit Spread",    bd["hy_credit_spread"],   f"{health.hy_credit_spread:.2f}%  =>{health.hy_credit_signal}"),
        ("CC Delinquency",      bd["cc_delinquency"],     f"{health.cc_delinquency:.2f}%"),
        ("Margin Debt",         bd["margin_debt"],        f"${health.margin_debt:.2f}T  =>{health.margin_debt_signal}  (late-cycle)"),
        ("Jobless Claims",      bd["jobless_claims"],     f"{health.jobless_claims/1000:.0f}k  =>{health.jobless_signal}"),
        ("Sahm Rule",           bd["sahm_rule"],          f"{health.sahm_rule:.2f}  =>{health.sahm_signal}  (recession trigger)"),
        ("Auto Delinquency",    bd["auto_delinquency"],   f"{health.auto_delinquency:.2f}%  (Burry-style)"),
        ("MOVE Index",          bd["move_index"],         f"{health.move_index:.0f}  =>{health.move_signal}  (bond vol)"),
    ]

    print(f"  {'Component':<22}  {'Wt':>4}  {'Comp Score':>10}  {'Weighted':>8}  Detail")
    print(f"  {'-'*22}  {'-'*4}  {'-'*10}  {'-'*8}  {'-'*30}")
    for name, info, detail in rows:
        weighted = info["score"] * info["weight"]
        print(f"  {name:<22}  {info['weight']:>4.0%}  {info['score']:>10.1f}  {weighted:>8.1f}  {detail}")

    print(f"  {'-'*22}  {'-'*4}  {'-'*10}  {'-'*8}")
    print(f"  {'TOTAL CRASH RISK':<22}  {'100%':>4}  {'':>10}  {health.crash_risk_score:>8.1f}")
    print()
    print(f"  Verdict: {health.crash_risk_label}")
    print("=" * 62)
    print(f"\n  Summary: {health.summary}\n")
