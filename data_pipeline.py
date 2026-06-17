"""
Data pipeline for fetching OHLCV data and computing technical indicators.

Fetches historical market data via yfinance and builds a feature matrix
of 25+ technical indicators using vectorized NumPy operations. Includes
data caching, retry logic, and lookback window features.
"""

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".cache")
_PER_TICKER_HP_PATH = Path(__file__).parent / "config_per_ticker_hp.json"

# Forward-Sharpe target horizon in trading days. Promoted to 20 by exp43
# (2/3 windows W3+W6 show BUY@0.55 > 52%). exp41 validated W6; exp43 W3+W4.
FORWARD_HORIZON_DAYS = 20


def load_per_ticker_lookback(ticker: str, default: int) -> int:
    """Return per-ticker training lookback (years), or default if no override.

    8 OOS-validated overrides from exp142 (W3-survivors of exp140 W6-selected set):
    T=25, JPM=12, PG=12, INTC=12, WMT=30, BA=30, CAT=30, CSCO=30.
    """
    hp = load_per_ticker_hp(ticker)
    val = hp.get("lookback_years")
    if isinstance(val, int) and val > 0:
        return val
    return default


def load_per_ticker_inst_threshold(ticker: str, default: float = 0.03) -> float:
    """Return per-ticker inst_score BUY threshold, or default if no override.

    5 OOS-validated overrides from exp167 (W3-survivors of W6 per-ticker sweep):
    AMZN=0.06, MSFT=0.05, MMM=0.05, JNJ=0.01, SHOP=0.01.
    """
    hp = load_per_ticker_hp(ticker)
    val = hp.get("inst_score_threshold")
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    return default


def load_per_ticker_hp(ticker: str) -> dict:
    """Return Optuna-tuned GBM hyperparams for ticker, or {} if not in config.

    Only MSFT and AMZN have validated configs (exp63: +3.55pp / +7.97pp W6 BUY@0.55).
    Other tickers were excluded — Optuna results were noisy or degraded.
    """
    try:
        if _PER_TICKER_HP_PATH.exists():
            with open(_PER_TICKER_HP_PATH, encoding="utf-8") as f:
                cfg = json.load(f)
            return cfg.get(ticker, {})
    except Exception:
        pass
    return {}


def fetch_ohlcv(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
    use_cache: bool = True,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch historical OHLCV data from Yahoo Finance with caching and retries.

    Args:
        ticker: Stock symbol (e.g., 'AAPL').
        start: Start date in YYYY-MM-DD format.
        end: End date in YYYY-MM-DD format.
        interval: Data interval ('1d', '1wk', '1mo').
        use_cache: Whether to cache downloaded data to disk.
        max_retries: Number of download attempts on failure.

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume.

    Raises:
        ValueError: If no data is returned for the given ticker/range.
    """
    # Skip non-tradeable identifiers (CUSIPs, CVRs) before hitting yfinance
    from ticker_utils import is_tradeable_symbol
    if not is_tradeable_symbol(ticker):
        raise ValueError(f"Non-tradeable symbol skipped: {ticker}")

    # Check cache first
    if use_cache:
        cached = _load_cache(ticker, start, end, interval)
        if cached is not None:
            logger.info("Loaded %d rows from cache for %s", len(cached), ticker)
            return cached

    logger.info("Fetching %s data from %s to %s", ticker, start, end)

    df = None
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
            if not df.empty:
                break
        except Exception as e:
            logger.warning("Attempt %d/%d failed for %s: %s", attempt, max_retries, ticker, e)
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    if df is None or df.empty:
        raise ValueError(f"No data returned for {ticker} ({start} to {end})")

    # Flatten multi-level columns if present (yfinance >= 0.2.31)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in fetched data: {missing}")

    df = df[required].copy()

    # Data quality: detect and log gaps
    _check_data_quality(df, ticker)

    df.dropna(inplace=True)
    logger.info("Fetched %d rows for %s", len(df), ticker)

    # Cache to disk
    if use_cache:
        _save_cache(df, ticker, start, end, interval)

    return df


def _cache_key(ticker: str, start: str, end: str, interval: str) -> str:
    raw = f"{ticker}_{start}_{end}_{interval}"
    return hashlib.md5(raw.encode()).hexdigest()


def _load_cache(ticker: str, start: str, end: str, interval: str) -> Optional[pd.DataFrame]:
    key = _cache_key(ticker, start, end, interval)
    path = CACHE_DIR / f"{key}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return None


def _save_cache(df: pd.DataFrame, ticker: str, start: str, end: str, interval: str) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    key = _cache_key(ticker, start, end, interval)
    path = CACHE_DIR / f"{key}.parquet"
    df.to_parquet(path)
    logger.debug("Cached data to %s", path)


def _check_data_quality(df: pd.DataFrame, ticker: str) -> None:
    """Log warnings for data quality issues."""
    # Check for large gaps (> 5 trading days)
    if len(df) > 1:
        gaps = df.index.to_series().diff()
        large_gaps = gaps[gaps > pd.Timedelta(days=5)]
        for date, gap in large_gaps.items():
            logger.warning("%s: %d-day gap ending %s", ticker, gap.days, date.strftime("%Y-%m-%d"))

    # Check for zero-volume days (possible bad data)
    zero_vol = (df["Volume"] == 0).sum()
    if zero_vol > 0:
        logger.warning("%s: %d zero-volume days detected", ticker, zero_vol)

    # Check for extreme outliers (>20% single-day move)
    returns = df["Close"].pct_change().abs()
    extremes = returns[returns > 0.20]
    for date, ret in extremes.items():
        logger.warning("%s: %.1f%% move on %s", ticker, ret * 100, date.strftime("%Y-%m-%d"))


def compute_features(df: pd.DataFrame, horizon: Optional[int] = None) -> pd.DataFrame:
    """Compute 25+ technical indicators from OHLCV data.

    All computations use vectorized NumPy/pandas operations.

    Indicators:
      - Trend: SMA-20, SMA-50, SMA-200, EMA-12, EMA-26
      - Momentum: RSI-14, MACD/Signal/Hist, Stochastic %K/%D,
                  Williams %R, CCI-20, ROC-10
      - Volatility: Bollinger Bands (upper/lower/width/%B), ATR-14
      - Volume: OBV, VWAP, Dollar Volume, Volume Ratio
      - Trend Strength: ADX-14
      - Lookback: 5/10/20-day momentum, 5/10/20-day volatility
      - Lag features: 1/2/3/5-day lagged returns

    Args:
        df: DataFrame with Open, High, Low, Close, Volume columns.

    Returns:
        DataFrame with original OHLCV + computed feature columns, NaN rows dropped.
    """
    close = df["Close"].values.astype(np.float64)
    high = df["High"].values.astype(np.float64)
    low = df["Low"].values.astype(np.float64)
    open_ = df["Open"].values.astype(np.float64)
    volume = df["Volume"].values.astype(np.float64)
    close_s = pd.Series(close, index=df.index)
    volume_s = pd.Series(volume, index=df.index)

    feat = df.copy()

    # ── Trend: Moving Averages ─────────────────────────────────────
    feat["SMA_20"] = close_s.rolling(20).mean()
    feat["SMA_50"] = close_s.rolling(50).mean()
    feat["SMA_200"] = close_s.rolling(200).mean()
    feat["EMA_12"] = close_s.ewm(span=12, adjust=False).mean()
    feat["EMA_26"] = close_s.ewm(span=26, adjust=False).mean()

    # ── MACD (12, 26, 9) ──────────────────────────────────────────
    feat["MACD"] = feat["EMA_12"] - feat["EMA_26"]
    feat["MACD_Signal"] = feat["MACD"].ewm(span=9, adjust=False).mean()
    feat["MACD_Hist"] = feat["MACD"] - feat["MACD_Signal"]

    # ── RSI (14-day) ──────────────────────────────────────────────
    feat["RSI_14"] = _compute_rsi(close, period=14, index=df.index)

    # ── Stochastic Oscillator (%K, %D) ────────────────────────────
    period_k = 14
    low_roll = pd.Series(low, index=df.index).rolling(period_k).min()
    high_roll = pd.Series(high, index=df.index).rolling(period_k).max()
    feat["Stoch_K"] = 100.0 * (close_s - low_roll) / (high_roll - low_roll + 1e-10)
    feat["Stoch_D"] = feat["Stoch_K"].rolling(3).mean()

    # ── Williams %R ───────────────────────────────────────────────
    feat["Williams_R"] = -100.0 * (high_roll - close_s) / (high_roll - low_roll + 1e-10)

    # ── Commodity Channel Index (CCI-20) ──────────────────────────
    typical_price = (pd.Series(high, index=df.index) + pd.Series(low, index=df.index) + close_s) / 3.0
    tp_sma = typical_price.rolling(20).mean()
    tp_mad = typical_price.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    feat["CCI_20"] = (typical_price - tp_sma) / (0.015 * tp_mad + 1e-10)

    # ── Rate of Change (ROC-10) ───────────────────────────────────
    feat["ROC_10"] = close_s.pct_change(periods=10) * 100.0

    # ── Bollinger Bands (20-day, 2σ) ──────────────────────────────
    bb_sma = close_s.rolling(20).mean()
    bb_std = close_s.rolling(20).std()
    feat["BB_Upper"] = bb_sma + 2.0 * bb_std
    feat["BB_Lower"] = bb_sma - 2.0 * bb_std
    feat["BB_Width"] = (feat["BB_Upper"] - feat["BB_Lower"]) / (bb_sma + 1e-10)
    feat["BB_Pct"] = (close_s - feat["BB_Lower"]) / (feat["BB_Upper"] - feat["BB_Lower"] + 1e-10)

    # ── Average True Range (14-day) ───────────────────────────────
    feat["ATR_14"] = _compute_atr(high, low, close, period=14, index=df.index)

    # ── On-Balance Volume ─────────────────────────────────────────
    feat["OBV"] = _compute_obv(close, volume, index=df.index)

    # ── VWAP (rolling 20-day approximation) ───────────────────────
    cum_vol_price = (typical_price * volume_s).rolling(20).sum()
    cum_vol = volume_s.rolling(20).sum()
    feat["VWAP_20"] = cum_vol_price / (cum_vol + 1e-10)

    # ── Dollar Volume ─────────────────────────────────────────────
    feat["Dollar_Volume"] = close_s * volume_s
    feat["Dollar_Volume_SMA20"] = feat["Dollar_Volume"].rolling(20).mean()

    # ── Average Directional Index (14-day) ────────────────────────
    feat["ADX_14"] = _compute_adx(high, low, close, period=14, index=df.index)

    # ── Derived Ratios ────────────────────────────────────────────
    feat["Close_to_SMA20"] = close_s / (feat["SMA_20"] + 1e-10)
    feat["Close_to_SMA50"] = close_s / (feat["SMA_50"] + 1e-10)
    feat["Close_to_SMA200"] = close_s / (feat["SMA_200"] + 1e-10)
    feat["Volume_SMA20"] = volume_s.rolling(20).mean()
    feat["Volume_Ratio"] = volume_s / (feat["Volume_SMA20"] + 1e-10)

    # ── Lookback Window Features ──────────────────────────────────
    for window in [5, 10, 20]:
        feat[f"Momentum_{window}d"] = close_s.pct_change(periods=window)
        feat[f"Volatility_{window}d"] = close_s.pct_change().rolling(window).std()
        feat[f"High_{window}d"] = pd.Series(high, index=df.index).rolling(window).max()
        feat[f"Low_{window}d"] = pd.Series(low, index=df.index).rolling(window).min()
        feat[f"Range_{window}d"] = (feat[f"High_{window}d"] - feat[f"Low_{window}d"]) / (close_s + 1e-10)

    # ── Lag Features ──────────────────────────────────────────────
    returns = close_s.pct_change()
    for lag in [1, 2, 3, 5]:
        feat[f"Return_Lag{lag}"] = returns.shift(lag)

    # ── Candlestick Features ──────────────────────────────────────
    feat["Body_Size"] = (close_s - pd.Series(open_, index=df.index)).abs() / (close_s + 1e-10)
    feat["Upper_Shadow"] = (pd.Series(high, index=df.index) - pd.concat([close_s, pd.Series(open_, index=df.index)], axis=1).max(axis=1)) / (close_s + 1e-10)
    feat["Lower_Shadow"] = (pd.concat([close_s, pd.Series(open_, index=df.index)], axis=1).min(axis=1) - pd.Series(low, index=df.index)) / (close_s + 1e-10)

    # ── Target: forward N-day risk-adjusted excess return ─────────
    # Replaces next-day direction (which was ~50% noise). The new target asks:
    # "Over the next N trading days, is this ticker's risk-adjusted return in
    # the top half of its rolling distribution?"
    # Default horizon=5 aligns with the dashboard's weekly cadence
    # (STRATEGY.md §13); exp41 explores 20/30 to match the 13F/Form 4 cycle.
    h = horizon if horizon is not None else FORWARD_HORIZON_DAYS
    feat["Return"] = returns
    fwd_ret = close_s.pct_change(h).shift(-h)  # next N-day cumulative return
    fwd_vol = returns.rolling(20).std() * np.sqrt(h)  # trailing realized vol, N-day scaled
    fwd_sharpe = fwd_ret / (fwd_vol + 1e-6)
    # Label: top-half of rolling 252-day forward-Sharpe distribution = "1"
    rolling_median = fwd_sharpe.rolling(252, min_periods=60).median()
    feat["Target"] = (fwd_sharpe > rolling_median).astype(int)
    # Drop rows where target can't be computed (last N rows + warmup)
    feat["_fwd_sharpe"] = fwd_sharpe  # debug; excluded from features via get_feature_columns

    feat.dropna(inplace=True)
    logger.info("Feature matrix: %d rows, %d columns", *feat.shape)
    return feat


def _compute_rsi(close: np.ndarray, period: int, index: pd.Index) -> pd.Series:
    """Compute RSI using exponential moving average of gains/losses."""
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gains, index=index).ewm(span=period, adjust=False).mean()
    avg_loss = pd.Series(losses, index=index).ewm(span=period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int,
    index: pd.Index,
) -> pd.Series:
    """Compute Average True Range."""
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    return pd.Series(tr, index=index).rolling(period).mean()


def _compute_obv(close: np.ndarray, volume: np.ndarray, index: pd.Index) -> pd.Series:
    """Compute On-Balance Volume."""
    direction = np.sign(np.diff(close, prepend=close[0]))
    obv = np.cumsum(direction * volume)
    return pd.Series(obv, index=index)


def _compute_adx(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int,
    index: pd.Index,
) -> pd.Series:
    """Compute Average Directional Index (ADX)."""
    up_move = np.diff(high, prepend=high[0])
    down_move = np.diff(low, prepend=low[0])

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = _compute_atr(high, low, close, period, index)

    plus_di = 100.0 * pd.Series(plus_dm, index=index).ewm(span=period, adjust=False).mean() / (atr + 1e-10)
    minus_di = 100.0 * pd.Series(minus_dm, index=index).ewm(span=period, adjust=False).mean() / (atr + 1e-10)

    dx = 100.0 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
    adx = dx.ewm(span=period, adjust=False).mean()
    return adx


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of feature column names (excludes OHLCV, target, return)."""
    exclude = {"Open", "High", "Low", "Close", "Volume", "Target", "Return", "_fwd_sharpe"}
    return [c for c in df.columns if c not in exclude]


def build_feature_matrix(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
    use_cache: bool = True,
    enable_signal_features: bool = False,
    enrichment_lookups: Optional[dict] = None,
    horizon: Optional[int] = None,
) -> pd.DataFrame:
    """End-to-end pipeline: fetch data → compute features → return clean matrix.

    Args:
        ticker: Stock symbol.
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).
        interval: Data interval.
        use_cache: Cache downloaded data to disk.
        enable_signal_features: opt-in (exp40) — append 13F / Form 4 / earnings /
            sector-momentum signal columns to the matrix. Default False.
        enrichment_lookups: dict with optional keys ``inst_lookup``,
            ``form4_lookup``, ``earnings_dir``, ``sector_mom_rank`` passed
            through to ``feature_enrichment.enrich_features``. Ignored unless
            ``enable_signal_features`` is True.
        horizon: forward-Sharpe target horizon in trading days. None ->
            ``FORWARD_HORIZON_DAYS`` (5). exp41 tests 20/30.

    Returns:
        Feature-enriched DataFrame ready for modeling.
    """
    raw = fetch_ohlcv(ticker, start, end, interval, use_cache=use_cache)
    features = compute_features(raw, horizon=horizon)
    if enable_signal_features:
        from feature_enrichment import enrich_features
        lk = enrichment_lookups or {}
        features = enrich_features(
            features,
            ticker,
            enable_signal_features=True,
            inst_lookup=lk.get("inst_lookup"),
            form4_lookup=lk.get("form4_lookup"),
            earnings_dir=lk.get("earnings_dir"),
            sector_mom_rank=lk.get("sector_mom_rank"),
        )
    return features
