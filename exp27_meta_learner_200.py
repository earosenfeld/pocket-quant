#!/usr/bin/env python3
"""
Experiment 27: 200+ ticker meta-learner test.

Does a learned combiner beat C9 hand-tuned composite weights (SM=0.50/Q=0.25/Mom=0.15/Val=0.10/Earn=0.00)
at scale (200+ S&P 500 tickers), where exp12+exp17 found meta-learner NULL on N=37?

Root cause per exp17: "Bottleneck is universe size = 37, not feature quality."
This is the definitive test.

Outputs:
  output/exp27_pit_panel_200.parquet     -- PIT fundamentals for 200+ tickers
  output/exp27_features_200.parquet      -- enriched feature matrix
  output/exp27_results.json              -- AUC + IC + feature importance
  output/exp27_findings.md               -- narrative report
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import warnings
import logging
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

from edgar_xbrl_fetcher import (
    build_pit_panel, ticker_to_cik,
    CACHE_DIR as XBRL_CACHE_DIR,
)

CWD = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

# ── Dates ─────────────────────────────────────────────────────────────────────
BT_START    = "2023-04-07"
BT_END      = "2025-04-04"
PRICE_START = "2022-01-01"
PRICE_END   = "2025-05-01"

# ── 200+ S&P 500 static universe (domestic US, SEC CIK expected) ──────────────
# Excludes known foreign ADRs: BABA, NIO, JD, BAYRY, INTL
# ~260 tickers; expect ~150-220 to pass XBRL fetch
SP500_UNIVERSE = sorted({
    # Technology (mega / large)
    "AAPL", "MSFT", "NVDA", "AMD", "INTC", "QCOM", "TXN", "AVGO", "ORCL", "IBM",
    "CSCO", "ACN", "CRM", "NOW", "INTU", "ADBE", "AMAT", "KLAC", "LRCX", "MCHP",
    "ADI", "SNPS", "CDNS", "AKAM", "GDDY", "JNPR", "HPQ", "HPE", "STX", "NTAP",
    "KEYS", "TER", "ANET", "EPAM", "PLTR", "PATH", "ZM", "PYPL", "SHOP",
    # Communications
    "GOOGL", "META", "DIS", "NFLX", "T", "VZ", "CMCSA", "TMUS", "CHTR",
    "WBD", "PINS", "SNAP", "MTCH",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "TGT", "BKNG",
    "RCL", "CCL", "HLT", "MAR", "MGM", "WYNN", "F", "GM", "PTON",
    "ETSY", "DPZ", "YUM", "CMG",
    # Consumer Staples
    "KO", "PEP", "WMT", "COST", "PG", "CL", "KMB", "GIS", "K", "SJM",
    "MKC", "HSY", "MDLZ", "MO", "EL", "ULTA", "CLX", "TSN", "HRL", "DG",
    # Healthcare
    "JNJ", "UNH", "LLY", "ABBV", "PFE", "MRK", "TMO", "ABT", "DHR", "AMGN",
    "GILD", "BIIB", "REGN", "VRTX", "ISRG", "BSX", "EW", "SYK", "BDX", "ZTS",
    "HCA", "CVS", "CI", "HUM", "ELV", "IQV", "LH", "DGX", "IDXX",
    "ILMN", "INO", "EDIT", "SYRE", "TDOC",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "AXP", "V", "MA", "BLK", "SCHW",
    "COF", "DFS", "USB", "PNC", "TFC", "FITB", "HBAN", "KEY", "RF", "CFG",
    "STT", "BK", "NTRS", "TROW", "AMP", "ICE", "CME", "CBOE",
    "MET", "PRU", "AIG", "AFL", "ALL", "PGR", "CB", "TRV",
    # Industrials
    "BA", "CAT", "HON", "UPS", "GE", "RTX", "LMT", "NOC", "GD",
    "EMR", "ETN", "ITW", "DE", "PH", "ROK", "GNRC", "ODFL", "NSC",
    "CSX", "UNP", "FDX", "FAST", "PCAR", "CMI", "TXT", "AME", "IR", "MMM",
    # Energy
    "XOM", "CVX", "COP", "EOG", "SLB", "OXY", "PSX", "VLO", "MPC", "HES",
    "DVN", "HAL", "BKR", "OKE", "WMB", "KMI",
    # Materials
    "LIN", "APD", "ECL", "SHW", "PPG", "NUE", "FCX", "NEM", "ALB", "CF",
    "MOS", "IFF", "PKG", "IP",
    # Utilities
    "NEE", "DUK", "SO", "D", "EXC", "AEP", "SRE", "PEG", "XEL", "CMS",
    # Real Estate
    "PLD", "AMT", "CCI", "EQIX", "PSA", "WELL", "EQR", "AVB", "DLR", "VICI",
    "IRM", "O", "STAG",
    # Additional exp17 tickers for reverse-validation overlap
    "SMTC", "POET",
})

# exp17 37-ticker subset for reverse-validation
EXP17_UNIVERSE = sorted({
    "AMZN", "AMD", "BA", "BAC", "CVS", "DG", "DIS",
    "EDIT", "GOOGL", "ILMN", "INO", "INTC", "JNJ",
    "META", "MMM", "MSFT", "NVDA", "PATH", "PINS", "PLTR",
    "POET", "PTON", "PYPL", "SHOP", "SMTC", "SYRE", "T", "TDOC",
    "TSLA", "TSN", "USB", "WBD", "ZM",
})

# C9 weights (promoted 2026-05-13)
C9_SM   = 0.50
C9_QUAL = 0.25
C9_MOM  = 0.15
C9_VAL  = 0.10
C9_EARN = 0.00

FEATURES = [
    "quality_pit", "value_pit", "earnings_pit",
    "inst_score_hist",
    "ret21", "ret63", "rsi14",
    "vix",
    "momentum_score",  # normalized 0-100 from ret21/ret63/rsi
    "composite_c9",    # C9 composite as feature
]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Price download
# ─────────────────────────────────────────────────────────────────────────────

def load_prices_200(tickers: list) -> dict:
    """Download or load cached prices for 200+ ticker universe."""
    cache = OUTPUT / "exp27_price_cache.parquet"
    if cache.exists():
        print(f"  Loading 200-ticker price cache ({cache.stat().st_size // 1024} KB)")
        raw = pd.read_parquet(cache)
        # Reconstruct close_df
        if isinstance(raw.columns, pd.MultiIndex):
            try:
                close_df = raw["Close"]
            except Exception:
                close_df = raw.xs("Close", axis=1, level=0, drop_level=True) if "Close" in raw.columns.get_level_values(0) else raw
        else:
            close_df = raw
        prices = {}
        for t in close_df.columns:
            s = close_df[t].dropna()
            if len(s) > 10:
                prices[t] = pd.DataFrame({"Close": s})
        print(f"  Loaded prices: {len(prices)} tickers")
        return prices

    print(f"  Downloading prices for {len(tickers)} tickers via yfinance...")
    import yfinance as yf
    # Batch download in chunks of 50 to avoid timeouts
    chunk_size = 50
    all_close = {}
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            df = yf.download(
                chunk, start=PRICE_START, end=PRICE_END,
                auto_adjust=True, progress=False, timeout=60,
            )
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                try:
                    c = df["Close"]
                except Exception:
                    continue
            else:
                c = df[["Close"]] if "Close" in df.columns else df
            for t in c.columns:
                s = c[t].dropna()
                if len(s) > 10:
                    all_close[t] = s
            print(f"    chunk {i//chunk_size + 1}: {len(chunk)} requested, {len(c.columns)} downloaded")
        except Exception as e:
            print(f"    chunk {i//chunk_size + 1} error: {e}")
        time.sleep(0.5)

    if all_close:
        combined = pd.DataFrame(all_close)
        combined.to_parquet(cache)
        print(f"  Saved price cache: {len(all_close)} tickers")

    prices = {}
    for t, s in all_close.items():
        prices[t] = pd.DataFrame({"Close": s})
    return prices


# ─────────────────────────────────────────────────────────────────────────────
# 2. PIT panel
# ─────────────────────────────────────────────────────────────────────────────

def load_pit_panel_200(tickers_with_cik: list, weekly_grid: list, prices_dict: dict) -> pd.DataFrame:
    """Build or load 200-ticker PIT panel."""
    cache = OUTPUT / "exp27_pit_panel_200.parquet"
    if cache.exists():
        print(f"  Loading PIT panel cache ({cache.stat().st_size // 1024} KB)")
        pit = pd.read_parquet(cache)
        print(f"  PIT panel: {len(pit)} rows, {pit['ticker'].nunique()} tickers, {pit['week'].nunique()} weeks")
        return pit

    print(f"  Building PIT panel for {len(tickers_with_cik)} tickers x {len(weekly_grid)} weeks...")
    print(f"  (XBRL cache dir: {XBRL_CACHE_DIR})")
    pit = build_pit_panel(tickers_with_cik, weekly_grid, prices_dict=prices_dict, verbose=True)
    pit.to_parquet(cache, index=False)
    print(f"  Saved {cache}: {len(pit)} rows")
    return pit


# ─────────────────────────────────────────────────────────────────────────────
# 3. Inst score lookup
# ─────────────────────────────────────────────────────────────────────────────

def load_inst_score_200(tickers: list) -> dict:
    """Build or load inst_score history for 200-ticker universe."""
    cache = OUTPUT / "exp27_inst_score_lookup.json"
    if cache.exists():
        print(f"  Loading inst_score cache ({cache.stat().st_size // 1024} KB)")
        raw = json.loads(cache.read_text(encoding="utf-8"))
        lookup = {}
        for k, v in raw.items():
            parts = k.split("|")
            if len(parts) == 2:
                lookup[(parts[0], parts[1])] = v
        nonzero = sum(1 for v in lookup.values() if v != 0.0)
        print(f"  Loaded {len(lookup)} cells, {nonzero} non-zero")
        return lookup

    print(f"  Building inst_score history for {len(tickers)} tickers...")
    try:
        from inst_score_lookup import compute_inst_score_history
        lookup = compute_inst_score_history(
            tickers=tickers,
            start_date=BT_START,
            end_date=BT_END,
            n_filings=40,
            # Re-use existing raw EDGAR holdings cache (from exp12)
            cache_path=OUTPUT / "inst_score_raw_cache.json",
        )
        serializable = {f"{t}|{d}": v for (t, d), v in lookup.items()}
        cache.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        nonzero = sum(1 for v in lookup.values() if v != 0.0)
        print(f"  Built {len(lookup)} cells, {nonzero} non-zero. Cached.")
        return lookup
    except Exception as e:
        print(f"  WARNING: inst_score_lookup failed ({e}) -- returning empty")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# 4. Momentum features from prices
# ─────────────────────────────────────────────────────────────────────────────

def compute_momentum_ts(prices_dict: dict) -> dict:
    ts = {}
    for ticker, df in prices_dict.items():
        close = df["Close"].astype(float)
        ret21 = close.pct_change(21) * 100.0
        ret63 = close.pct_change(63) * 100.0
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / (loss + 1e-10)
        rsi14 = 100.0 - 100.0 / (1.0 + rs)
        ts[ticker] = pd.DataFrame({"ret21": ret21, "ret63": ret63, "rsi14": rsi14})
    return ts


def _norm(val, low, high, invert=False):
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return 50.0
    v = float(val)
    if high == low:
        return 50.0
    p = max(0.0, min(100.0, (v - low) / (high - low) * 100.0))
    return 100.0 - p if invert else p


def compute_momentum_score(ret21, ret63, rsi14):
    r21s = _norm(ret21, -20, 40)
    r63s = _norm(ret63, -30, 60)
    rs   = _norm(rsi14, 20, 80)
    return r21s * 0.35 + r63s * 0.35 + rs * 0.30


def inst_to_score(val: float) -> float:
    """Normalize inst_score [-1, +1] -> [0, 100] for composite."""
    return _norm(val, -1.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Forward returns
# ─────────────────────────────────────────────────────────────────────────────

def compute_forward_returns(tickers: list, weekly_grid: list, prices_dict: dict) -> dict:
    """
    For each (ticker, week), compute fwd_1w and fwd_4w.
    Returns dict: {(ticker, week): {"fwd_1w": float, "fwd_4w": float}}
    """
    grid_ts = [pd.Timestamp(w) for w in weekly_grid]
    results = {}
    for ticker in tickers:
        if ticker not in prices_dict:
            continue
        close = prices_dict[ticker]["Close"].astype(float)
        # tz-naive index
        close.index = pd.to_datetime(close.index).tz_localize(None) if close.index.tzinfo is not None else pd.to_datetime(close.index)

        for i, wk_ts in enumerate(grid_ts):
            # price at wk (or nearest prior)
            idx_now = close.index[close.index <= wk_ts]
            if idx_now.empty:
                continue
            p_now = float(close.loc[idx_now[-1]])
            if p_now <= 0:
                continue

            # fwd_1w: ~5 trading days = 7 calendar days
            tgt1 = wk_ts + pd.Timedelta(days=7)
            idx1 = close.index[(close.index >= tgt1) & (close.index <= tgt1 + pd.Timedelta(days=10))]
            fwd1 = float(close.loc[idx1[0]]) / p_now - 1.0 if not idx1.empty else np.nan

            # fwd_4w: ~20 trading days = 28 calendar days
            tgt4 = wk_ts + pd.Timedelta(days=28)
            idx4 = close.index[(close.index >= tgt4) & (close.index <= tgt4 + pd.Timedelta(days=14))]
            fwd4 = float(close.loc[idx4[0]]) / p_now - 1.0 if not idx4.empty else np.nan

            results[(ticker, weekly_grid[i])] = {"fwd_1w": fwd1, "fwd_4w": fwd4}
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 6. Enriched feature matrix
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_matrix(
    pit: pd.DataFrame,
    mom_ts: dict,
    inst_lookup: dict,
    fwd_returns: dict,
    vix_ts: pd.Series,
) -> pd.DataFrame:
    """Merge PIT scores + momentum + inst_score + fwd returns into feature matrix."""
    records = []
    skipped = 0

    for _, row in pit.iterrows():
        ticker = row["ticker"]
        week_str = row["week"]
        wk_ts = pd.Timestamp(week_str)

        # Raw momentum
        ret21, ret63, rsi14 = 0.0, 0.0, 50.0
        if ticker in mom_ts:
            mts = mom_ts[ticker]
            # tz-safe
            try:
                if mts.index.tzinfo is not None:
                    mts = mts.copy()
                    mts.index = mts.index.tz_localize(None)
            except Exception:
                pass
            hist = mts[mts.index <= wk_ts]
            if not hist.empty:
                r = hist.iloc[-1]
                ret21 = float(r["ret21"]) if not np.isnan(r["ret21"]) else 0.0
                ret63 = float(r["ret63"]) if not np.isnan(r["ret63"]) else 0.0
                rsi14 = float(r["rsi14"]) if not np.isnan(r["rsi14"]) else 50.0

        # VIX
        vix_val = 20.0
        if not vix_ts.empty:
            try:
                vx = vix_ts.copy()
                if vx.index.tzinfo is not None:
                    vx.index = vx.index.tz_localize(None)
                hv = vx[vx.index <= wk_ts]
                if not hv.empty:
                    vix_val = float(hv.iloc[-1])
            except Exception:
                pass

        # Inst score
        inst_score = inst_lookup.get((ticker, week_str), 0.0)

        # PIT scores from edgar_xbrl_fetcher (already 0-100)
        q_pit = float(row.get("quality_pit", 50.0)) if not pd.isna(row.get("quality_pit", np.nan)) else 50.0
        v_pit = float(row.get("value_pit", 50.0)) if not pd.isna(row.get("value_pit", np.nan)) else 50.0
        e_pit = float(row.get("earnings_pit", 50.0)) if not pd.isna(row.get("earnings_pit", np.nan)) else 50.0

        # Derived scores
        mom_score = compute_momentum_score(ret21, ret63, rsi14)
        sm_score  = inst_to_score(inst_score)   # 0-100

        # C9 composite
        composite_c9 = (
            C9_SM   * sm_score   +
            C9_QUAL * q_pit      +
            C9_MOM  * mom_score  +
            C9_VAL  * v_pit      +
            C9_EARN * e_pit
        )

        # Forward returns
        fwd = fwd_returns.get((ticker, week_str), {})
        fwd1 = fwd.get("fwd_1w", np.nan)
        fwd4 = fwd.get("fwd_4w", np.nan)

        records.append({
            "week":           week_str,
            "ticker":         ticker,
            "quality_pit":    q_pit,
            "value_pit":      v_pit,
            "earnings_pit":   e_pit,
            "inst_score_hist": inst_score,
            "ret21":          ret21,
            "ret63":          ret63,
            "rsi14":          rsi14,
            "vix":            vix_val,
            "momentum_score": mom_score,
            "composite_c9":   composite_c9,
            "fwd_1w":         fwd1,
            "fwd_4w":         fwd4,
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# 7. IC computation + bootstrap CI
# ─────────────────────────────────────────────────────────────────────────────

def compute_ic_series(df: pd.DataFrame, score_col: str, ret_col: str = "fwd_4w") -> tuple:
    from scipy.stats import spearmanr
    ics = []
    for week, grp in df.groupby("week"):
        sub = grp[[score_col, ret_col]].dropna()
        if len(sub) < 5:
            continue
        corr, _ = spearmanr(sub[score_col], sub[ret_col])
        if not np.isnan(corr):
            ics.append(corr)
    if not ics:
        return np.array([]), 0.0, 0.0, 0.0, 0
    arr = np.array(ics)
    mean_ic = float(np.mean(arr))
    std_ic  = float(np.std(arr))
    n       = len(arr)
    t_stat  = mean_ic / (std_ic / np.sqrt(n) + 1e-10)
    return arr, mean_ic, std_ic, t_stat, n


def bootstrap_ci(ics: np.ndarray, n_boot: int = 1000) -> tuple:
    if len(ics) == 0:
        return 0.0, 0.0
    np.random.seed(42)
    means = [np.mean(np.random.choice(ics, len(ics), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def build_binary_targets(df: pd.DataFrame, horizon: str = "fwd_4w") -> pd.Series:
    labels = pd.Series(np.nan, index=df.index)
    for week, grp in df.groupby("week"):
        col = grp[horizon].dropna()
        if len(col) < 4:
            continue
        labels.loc[col.index] = (col > col.median()).astype(float)
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# 8. Decile portfolio simulation
# ─────────────────────────────────────────────────────────────────────────────

def sim_decile_portfolio(df: pd.DataFrame, score_col: str, tc_bps: float = 5) -> dict:
    tc = tc_bps / 10_000.0
    p1_rets, pls_rets = [], []
    for week, g in df.groupby("week"):
        g = g.dropna(subset=[score_col, "fwd_1w"])
        n = len(g)
        if n < 5:
            continue
        g = g.copy()
        g["rank"] = g[score_col].rank(ascending=False, method="first")
        n_d = max(1, n // 10)
        top  = g[g["rank"] <= n_d]
        bot  = g[g["rank"] > n - n_d]
        p1   = float(top["fwd_1w"].mean()) - tc if len(top) > 0 else 0.0
        bl   = float(bot["fwd_1w"].mean())  - tc if len(bot) > 0 else 0.0
        p1_rets.append(p1)
        pls_rets.append(p1 - bl)

    def metrics(rets):
        r = np.array(rets)
        if len(r) == 0:
            return {"sharpe": 0.0, "cagr": 0.0, "mdd": 0.0, "n_weeks": 0}
        cum  = np.cumprod(1.0 + r)
        n_yr = len(r) / 52.0
        cagr = float(cum[-1]) ** (1.0 / max(n_yr, 0.01)) - 1.0
        sharpe = float(np.mean(r)) / (float(np.std(r)) + 1e-10) * np.sqrt(52)
        roll_max = np.maximum.accumulate(cum)
        mdd = float(np.min((cum - roll_max) / roll_max))
        return {"sharpe": round(sharpe, 3), "cagr": round(cagr, 4), "mdd": round(mdd, 4), "n_weeks": len(r)}

    return {"P1": metrics(p1_rets), "P_LS": metrics(pls_rets)}


# ─────────────────────────────────────────────────────────────────────────────
# 9. Train + evaluate meta-learner
# ─────────────────────────────────────────────────────────────────────────────

def train_evaluate(df: pd.DataFrame, label: str = "200tk") -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import RobustScaler
    from sklearn.metrics import roc_auc_score

    df = df.copy()
    df["target_4w"] = build_binary_targets(df, "fwd_4w")

    # Drop rows with NaN features or target
    feat_ok = df[FEATURES].notna().all(axis=1)
    mask = df["target_4w"].notna() & feat_ok
    df_valid = df[mask].copy().sort_values(["week", "ticker"]).reset_index(drop=True)

    if len(df_valid) < 200:
        print(f"  WARNING [{label}]: only {len(df_valid)} valid rows")

    weeks = sorted(df_valid["week"].unique())
    n_w = len(weeks)
    cut = int(n_w * 0.70)
    train_w = set(weeks[:cut])
    test_w  = set(weeks[cut:])

    tr_mask = df_valid["week"].isin(train_w)
    te_mask = df_valid["week"].isin(test_w)

    X_tr = df_valid.loc[tr_mask, FEATURES].values.astype(float)
    y_tr = df_valid.loc[tr_mask, "target_4w"].values
    X_te = df_valid.loc[te_mask, FEATURES].values.astype(float)
    y_te = df_valid.loc[te_mask, "target_4w"].values

    print(f"  [{label}] Train: {len(X_tr)} rows ({len(train_w)} wks), Test: {len(X_te)} rows ({len(test_w)} wks)")

    scaler = RobustScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    results = {}

    # LR
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_tr_s, y_tr)
    lr_proba = lr.predict_proba(X_te_s)[:, 1]
    lr_auc = roc_auc_score(y_te, lr_proba)

    te_df = df_valid[te_mask].copy()
    te_df["lr_score"] = lr_proba
    ic_arr_lr, ic_lr, std_lr, t_lr, n_lr = compute_ic_series(te_df, "lr_score", "fwd_4w")
    ci_lo_lr, ci_hi_lr = bootstrap_ci(ic_arr_lr)

    coef_df = pd.DataFrame({
        "feature": FEATURES,
        "coef": lr.coef_[0],
        "abs_coef": np.abs(lr.coef_[0]),
    }).sort_values("abs_coef", ascending=False)

    results["lr"] = {
        "auc": round(lr_auc, 4),
        "ic":  round(ic_lr,  4),
        "ic_std": round(std_lr, 4),
        "t_stat": round(t_lr,  3),
        "ci_lo":  round(ci_lo_lr, 4),
        "ci_hi":  round(ci_hi_lr, 4),
        "n_weeks_test": n_lr,
        "feature_importance": [
            {"feature": r["feature"], "coef": round(float(r["coef"]), 4), "abs": round(float(r["abs_coef"]), 4)}
            for _, r in coef_df.iterrows()
        ],
    }
    print(f"  [{label}] LR  AUC={lr_auc:.4f}  IC(4w)={ic_lr:.4f}  t={t_lr:.2f}")

    # GBT
    gbt = GradientBoostingClassifier(max_depth=3, n_estimators=100, learning_rate=0.05,
                                     subsample=0.8, random_state=42)
    gbt.fit(X_tr_s, y_tr)
    gbt_proba = gbt.predict_proba(X_te_s)[:, 1]
    gbt_auc = roc_auc_score(y_te, gbt_proba)

    te_df["gbt_score"] = gbt_proba
    ic_arr_gbt, ic_gbt, std_gbt, t_gbt, n_gbt = compute_ic_series(te_df, "gbt_score", "fwd_4w")
    ci_lo_gbt, ci_hi_gbt = bootstrap_ci(ic_arr_gbt)

    gbt_imp_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": gbt.feature_importances_,
    }).sort_values("importance", ascending=False)

    results["gbt"] = {
        "auc": round(gbt_auc, 4),
        "ic":  round(ic_gbt,  4),
        "ic_std": round(std_gbt, 4),
        "t_stat": round(t_gbt,  3),
        "ci_lo":  round(ci_lo_gbt, 4),
        "ci_hi":  round(ci_hi_gbt, 4),
        "n_weeks_test": n_gbt,
        "feature_importance": [
            {"feature": r["feature"], "importance": round(float(r["importance"]), 4)}
            for _, r in gbt_imp_df.iterrows()
        ],
    }
    print(f"  [{label}] GBT AUC={gbt_auc:.4f}  IC(4w)={ic_gbt:.4f}  t={t_gbt:.2f}")

    # C9 composite baseline (test set)
    ic_arr_c9, ic_c9, std_c9, t_c9, n_c9 = compute_ic_series(df_valid[te_mask], "composite_c9", "fwd_4w")
    ci_lo_c9, ci_hi_c9 = bootstrap_ci(ic_arr_c9)
    print(f"  [{label}] C9  composite IC(4w)={ic_c9:.4f}  t={t_c9:.2f}")

    results["c9_baseline"] = {
        "ic":  round(ic_c9,  4),
        "ic_std": round(std_c9, 4),
        "t_stat": round(t_c9,  3),
        "ci_lo":  round(ci_lo_c9, 4),
        "ci_hi":  round(ci_hi_c9, 4),
        "n_weeks_test": n_c9,
    }

    # Decile portfolio (full dataset scored with trained models)
    full = df_valid.copy()
    X_all_s = scaler.transform(full[FEATURES].values.astype(float))
    full["lr_score"]  = lr.predict_proba(X_all_s)[:, 1]
    full["gbt_score"] = gbt.predict_proba(X_all_s)[:, 1]

    results["portfolio"] = {
        "lr":      sim_decile_portfolio(full, "lr_score"),
        "gbt":     sim_decile_portfolio(full, "gbt_score"),
        "c9":      sim_decile_portfolio(full, "composite_c9"),
    }

    # Walk-forward IC
    results["walk_forward"] = walk_forward_ic(df_valid)

    results["meta"] = {
        "label": label,
        "n_tickers": df_valid["ticker"].nunique(),
        "n_weeks": n_w,
        "n_rows": len(df_valid),
    }

    return results, df_valid, te_df, coef_df, gbt_imp_df


def walk_forward_ic(df: pd.DataFrame) -> list:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import RobustScaler

    weeks = sorted(df["week"].unique())
    n = len(weeks)
    min_train = 26

    folds = []
    for test_start_i in range(min_train, n, 4):
        train_ws = set(weeks[:test_start_i])
        test_ws  = set(weeks[test_start_i : test_start_i + 4])
        if not test_ws:
            continue
        tr = df[df["week"].isin(train_ws)]
        te = df[df["week"].isin(test_ws)]

        mk_tr = tr["target_4w"].notna() & tr[FEATURES].notna().all(axis=1)
        mk_te = te["target_4w"].notna() & te[FEATURES].notna().all(axis=1)
        tr = tr[mk_tr]; te = te[mk_te]
        if len(tr) < 50 or len(te) < 5:
            continue

        scaler = RobustScaler()
        X_tr = scaler.fit_transform(tr[FEATURES].values.astype(float))
        X_te = scaler.transform(te[FEATURES].values.astype(float))

        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=42)
        try:
            model.fit(X_tr, tr["target_4w"].values)
        except Exception:
            continue

        proba = model.predict_proba(X_te)[:, 1]
        te2 = te.copy()
        te2["wf_score"] = proba
        _, ic_wf, _, _, _ = compute_ic_series(te2, "wf_score", "fwd_4w")
        folds.append({
            "train_end_week":  sorted(train_ws)[-1],
            "test_start_week": sorted(test_ws)[0],
            "n_train": len(tr),
            "n_test":  len(te),
            "ic_4w":   round(ic_wf, 4),
        })
    return folds


# ─────────────────────────────────────────────────────────────────────────────
# 10. Reverse-validation on 37-ticker exp17 subset
# ─────────────────────────────────────────────────────────────────────────────

def run_reverse_validation(
    full_df_200: pd.DataFrame,
    mom_ts: dict,
    inst_lookup: dict,
    fwd_returns: dict,
    vix_ts: pd.Series,
) -> dict:
    """
    Re-run meta-learner on the 37-ticker exp17 subset.
    Two sources:
      A. Subset the 200-ticker panel to exp17 tickers that were included
      B. Load exp17_merged_features.parquet + rebuild inst_score for that subset
    Use A if exp17 tickers are in the 200-ticker panel.
    """
    exp17_in_200 = [t for t in EXP17_UNIVERSE if t in full_df_200["ticker"].unique()]
    print(f"  Reverse-val: {len(exp17_in_200)}/{len(EXP17_UNIVERSE)} exp17 tickers in 200-ticker panel")

    if len(exp17_in_200) >= 15:
        # Use subset of 200-ticker panel
        sub = full_df_200[full_df_200["ticker"].isin(exp17_in_200)].copy()
        print(f"  Using 200-ticker panel subset: {len(sub)} rows, {sub['ticker'].nunique()} tickers")
    else:
        # Fall back to building from exp17_merged_features
        exp17_path = OUTPUT / "exp17_merged_features.parquet"
        if not exp17_path.exists():
            return {"error": "exp17_merged_features.parquet not found", "n_tickers": 0}
        raw = pd.read_parquet(exp17_path)
        # Add inst_score + momentum from prices
        pit_cols = ["week", "ticker", "quality_pit", "value_pit", "earnings_pit"]
        pit_sub = raw[pit_cols].copy()

        # Load exp12 inst_score (covers exp17 tickers)
        exp12_inst = OUTPUT / "exp12_inst_score_lookup.json"
        if exp12_inst.exists():
            raw12 = json.loads(exp12_inst.read_text(encoding="utf-8"))
            inst_37 = {}
            for k, v in raw12.items():
                parts = k.split("|")
                if len(parts) == 2:
                    inst_37[(parts[0], parts[1])] = v
        else:
            inst_37 = {}

        records = []
        for _, row in raw.iterrows():
            ticker = row["ticker"]
            week_str = row["week"]
            wk_ts = pd.Timestamp(week_str)

            ret21, ret63, rsi14 = 0.0, 0.0, 50.0
            if ticker in mom_ts:
                mts = mom_ts[ticker]
                try:
                    if mts.index.tzinfo is not None:
                        mts = mts.copy()
                        mts.index = mts.index.tz_localize(None)
                except Exception:
                    pass
                hist = mts[mts.index <= wk_ts]
                if not hist.empty:
                    r = hist.iloc[-1]
                    ret21 = float(r["ret21"]) if not np.isnan(r["ret21"]) else 0.0
                    ret63 = float(r["ret63"]) if not np.isnan(r["ret63"]) else 0.0
                    rsi14 = float(r["rsi14"]) if not np.isnan(r["rsi14"]) else 50.0

            vix_val = 20.0
            if not vix_ts.empty:
                try:
                    vx = vix_ts.copy()
                    if vx.index.tzinfo is not None:
                        vx.index = vx.index.tz_localize(None)
                    hv = vx[vx.index <= wk_ts]
                    if not hv.empty:
                        vix_val = float(hv.iloc[-1])
                except Exception:
                    pass

            inst_score = inst_37.get((ticker, week_str), inst_lookup.get((ticker, week_str), 0.0))
            q_pit = float(row.get("quality_pit", 50.0)) if not pd.isna(row.get("quality_pit", np.nan)) else 50.0
            v_pit = float(row.get("value_pit",   50.0)) if not pd.isna(row.get("value_pit",   np.nan)) else 50.0
            e_pit = float(row.get("earnings_pit",50.0)) if not pd.isna(row.get("earnings_pit",np.nan)) else 50.0
            mom_score = compute_momentum_score(ret21, ret63, rsi14)
            sm_score  = inst_to_score(inst_score)
            composite_c9 = C9_SM*sm_score + C9_QUAL*q_pit + C9_MOM*mom_score + C9_VAL*v_pit

            fwd = fwd_returns.get((ticker, week_str), {})
            fwd1 = fwd.get("fwd_1w", float(row.get("fwd_1w", np.nan)))
            fwd4 = fwd.get("fwd_4w", float(row.get("fwd_4w", np.nan)))

            records.append({
                "week": week_str, "ticker": ticker,
                "quality_pit": q_pit, "value_pit": v_pit, "earnings_pit": e_pit,
                "inst_score_hist": inst_score, "ret21": ret21, "ret63": ret63,
                "rsi14": rsi14, "vix": vix_val, "momentum_score": mom_score,
                "composite_c9": composite_c9, "fwd_1w": fwd1, "fwd_4w": fwd4,
            })
        sub = pd.DataFrame(records)
        print(f"  Using exp17 panel fallback: {len(sub)} rows, {sub['ticker'].nunique()} tickers")

    if len(sub) < 50:
        return {"error": "insufficient data for reverse-val", "n_tickers": sub['ticker'].nunique()}

    res37, _, _, _, _ = train_evaluate(sub, label="37tk-rev-val")
    return res37


# ─────────────────────────────────────────────────────────────────────────────
# 11. Write findings
# ─────────────────────────────────────────────────────────────────────────────

def write_findings(
    res200: dict,
    res37:  dict,
    n_tickers_200: int,
    n_tickers_pit: int,
    coverage_stats: dict,
) -> str:
    lr   = res200["lr"]
    gbt  = res200["gbt"]
    c9   = res200["c9_baseline"]
    port = res200["portfolio"]
    wf   = res200["walk_forward"]
    meta = res200["meta"]

    best_auc = max(lr["auc"], gbt["auc"])
    best_ic  = max(lr["ic"], gbt["ic"])
    best_name = "LR" if lr["ic"] >= gbt["ic"] else "GBT"

    wf_ics = [f["ic_4w"] for f in wf]
    wf_pos_pct = sum(1 for ic in wf_ics if ic > 0) / max(len(wf_ics), 1) * 100

    # Verdict
    if best_auc > 0.55 and best_ic > 0.10:
        verdict = "ACTIONABLE"
        verdict_text = (
            f"Meta-learner beats C9 on 200-ticker universe: AUC={best_auc:.4f} > 0.55 AND "
            f"IC={best_ic:.4f} > 0.10. Large-N upgrade validated."
        )
        rec = (
            "Replace C9 composite_score with meta-learner weights. Retrain quarterly. "
            "Test in strategy_backtest.py signal pipeline (exp28)."
        )
    elif best_ic > c9["ic"] + 0.02:
        verdict = "MARGINAL-WIN"
        verdict_text = (
            f"Meta-learner IC ({best_ic:.4f}) beats C9 baseline ({c9['ic']:.4f}) by "
            f"+{best_ic - c9['ic']:.4f}, but AUC={best_auc:.4f} < 0.55 threshold. "
            "Improvement is real but not strong enough for production deployment."
        )
        rec = (
            "Use meta-learner as a secondary ranking signal. Blend: 0.7*C9 + 0.3*ML. "
            "Exp28: full strategy_backtest walk-forward with blended score."
        )
    elif best_ic > c9["ic"]:
        verdict = "MARGINAL"
        verdict_text = (
            f"Meta-learner IC ({best_ic:.4f}) marginally exceeds C9 ({c9['ic']:.4f}) "
            f"by +{best_ic - c9['ic']:.4f} -- within noise band. AUC={best_auc:.4f}. "
            "Not a clear win; scale-up helped but not enough."
        )
        rec = (
            "Retain C9 composite. Meta-learner improvement is within noise. "
            "Exp28: expand to 400+ tickers (full S&P 500) for stronger N."
        )
    else:
        verdict = "NULL"
        verdict_text = (
            f"Meta-learner IC ({best_ic:.4f}) does NOT beat C9 baseline ({c9['ic']:.4f}) "
            f"even at N={n_tickers_pit} tickers. AUC={best_auc:.4f}. "
            "Universe scale-up did not fix meta-learner underperformance."
        )
        rec = (
            "Keep C9 hand-tuned weights. The meta-learner bottleneck is not universe size -- "
            "investigate alternative hypothesis: feature quality / label quality / regime conditioning."
        )

    # Reverse-validation result
    if "error" in res37:
        rev_text = f"Reverse-validation skipped: {res37['error']}"
        rev_verdict = "N/A"
    else:
        lr37 = res37.get("lr", {})
        c9_37 = res37.get("c9_baseline", {})
        ic_lr37 = lr37.get("ic", 0.0)
        ic_c9_37 = c9_37.get("ic", 0.0)
        if ic_lr37 > c9_37.get("ic", 0.0):
            rev_verdict = "CONSISTENT"
            rev_text = (
                f"Meta-learner IC ({ic_lr37:.4f}) > C9 ({ic_c9_37:.4f}) on 37-ticker subset too. "
                "Improvement is from data scale, not algorithm overfitting to large N."
            )
        elif ic_lr37 < c9_37.get("ic", 0.0) - 0.01:
            rev_verdict = "INCONSISTENT"
            rev_text = (
                f"Meta-learner IC ({ic_lr37:.4f}) < C9 ({ic_c9_37:.4f}) on 37-ticker subset. "
                "Improvement on 200-ticker panel may be overfitting to large N."
            )
        else:
            rev_verdict = "NEUTRAL"
            rev_text = (
                f"Meta-learner IC ({ic_lr37:.4f}) ~= C9 ({ic_c9_37:.4f}) on 37-ticker subset. "
                "No clear overfitting signal."
            )

    top3_lr  = [x["feature"] for x in lr["feature_importance"][:3]]
    top3_gbt = [x["feature"] for x in gbt["feature_importance"][:3]]

    md = f"""# Experiment 27: 200+ Ticker Meta-Learner Test

**Date:** {datetime.now().strftime('%Y-%m-%d')}
**Period:** {BT_START} to {BT_END} (~{meta['n_weeks']} weeks)
**Universe:** {n_tickers_200} tickers attempted, {n_tickers_pit} with valid PIT data, {meta['n_tickers']} in feature matrix
**Target:** Forward 4-week return > universe-median (binary classification)
**C9 Composite baseline:** SM=0.50 / Q=0.25 / Mom=0.15 / Val=0.10 / Earn=0.00

---

## Universe Construction

| Item | Value |
|------|-------|
| Tickers attempted | {n_tickers_200} |
| Tickers with SEC CIK | {coverage_stats.get('n_cik', 'N/A')} |
| Tickers with PIT XBRL data | {n_tickers_pit} |
| Tickers in feature matrix | {meta['n_tickers']} |
| Total rows in panel | {meta['n_rows']} |
| Weeks | {meta['n_weeks']} |
| Tickers excluded (no CIK / no XBRL) | {n_tickers_200 - n_tickers_pit} |

Coverage notes: Foreign ADRs (BABA, NIO, JD, BAYRY, INTL) excluded by design.
Companies with IFRS filing only (no us-gaap XBRL) excluded at fetch time.

---

## Meta-Learner Performance

| Model | Test AUC | Test IC (4w) | IC Std | t-stat | 95% CI |
|-------|----------|--------------|--------|--------|--------|
| LogisticRegression (L2) | {lr['auc']:.4f} | {lr['ic']:.4f} | {lr['ic_std']:.4f} | {lr['t_stat']:.2f} | [{lr['ci_lo']:.4f}, {lr['ci_hi']:.4f}] |
| GradientBoosting (d=3, n=100) | {gbt['auc']:.4f} | {gbt['ic']:.4f} | {gbt['ic_std']:.4f} | {gbt['t_stat']:.2f} | [{gbt['ci_lo']:.4f}, {gbt['ci_hi']:.4f}] |
| **C9 Composite baseline** | *N/A* | **{c9['ic']:.4f}** | {c9['ic_std']:.4f} | {c9['t_stat']:.2f} | [{c9['ci_lo']:.4f}, {c9['ci_hi']:.4f}] |

Random AUC baseline = 0.50. AUC > 0.55 = ACTIONABLE threshold.
IC > 0.10 = ACTIONABLE threshold. Meta-learner vs C9 IC delta = {best_ic - c9['ic']:+.4f}.

---

## Feature Importance

### Logistic Regression (top-5 by |coefficient|)
| Rank | Feature | Coefficient | |Coef| |
|------|---------|-------------|------|
"""
    for i, x in enumerate(lr["feature_importance"][:5], 1):
        md += f"| {i} | {x['feature']} | {x['coef']:+.4f} | {x['abs']:.4f} |\n"

    md += f"""
### Gradient Boosting (top-5 by importance)
| Rank | Feature | Importance |
|------|---------|------------|
"""
    for i, x in enumerate(gbt["feature_importance"][:5], 1):
        md += f"| {i} | {x['feature']} | {x['importance']:.4f} |\n"

    md += f"""
**Top-3 LR features:** {', '.join(top3_lr)}
**Top-3 GBT features:** {', '.join(top3_gbt)}

---

## Decile Portfolio Performance (Full Dataset)

| Ranker | P1 Sharpe | P1 CAGR | P_LS Sharpe | P_LS CAGR |
|--------|-----------|---------|-------------|-----------|
| LR meta-learner | {port['lr']['P1']['sharpe']:.3f} | {port['lr']['P1']['cagr']*100:.1f}% | {port['lr']['P_LS']['sharpe']:.3f} | {port['lr']['P_LS']['cagr']*100:.1f}% |
| GBT meta-learner | {port['gbt']['P1']['sharpe']:.3f} | {port['gbt']['P1']['cagr']*100:.1f}% | {port['gbt']['P_LS']['sharpe']:.3f} | {port['gbt']['P_LS']['cagr']*100:.1f}% |
| C9 Composite | {port['c9']['P1']['sharpe']:.3f} | {port['c9']['P1']['cagr']*100:.1f}% | {port['c9']['P_LS']['sharpe']:.3f} | {port['c9']['P_LS']['cagr']*100:.1f}% |

---

## Walk-Forward Stability ({len(wf)} folds, 4-week test windows)

"""
    if wf:
        md += "| Fold | Train End | Test Start | n_train | n_test | IC (4w) |\n"
        md += "|------|-----------|------------|---------|--------|---------|\n"
        for f in wf:
            md += f"| | {f['train_end_week']} | {f['test_start_week']} | {f['n_train']} | {f['n_test']} | {f['ic_4w']:.4f} |\n"
        if wf_ics:
            md += f"\n**Walk-forward: mean IC={np.mean(wf_ics):.4f}, std={np.std(wf_ics):.4f}, {wf_pos_pct:.0f}% positive folds**\n"
    else:
        md += "No walk-forward folds computed.\n"

    md += f"""
---

## Reverse-Validation on 37-Ticker Exp17 Subset

**Result: {rev_verdict}**

{rev_text}
"""
    if "error" not in res37:
        lr37 = res37.get("lr", {})
        gbt37 = res37.get("gbt", {})
        c9_37 = res37.get("c9_baseline", {})
        md += f"""
| Model | Test IC (4w) | t-stat | 95% CI |
|-------|--------------|--------|--------|
| LR (37tk) | {lr37.get('ic', 0):.4f} | {lr37.get('t_stat', 0):.2f} | [{lr37.get('ci_lo', 0):.4f}, {lr37.get('ci_hi', 0):.4f}] |
| GBT (37tk) | {gbt37.get('ic', 0):.4f} | {gbt37.get('t_stat', 0):.2f} | [{gbt37.get('ci_lo', 0):.4f}, {gbt37.get('ci_hi', 0):.4f}] |
| C9 baseline (37tk) | {c9_37.get('ic', 0):.4f} | {c9_37.get('t_stat', 0):.2f} | [{c9_37.get('ci_lo', 0):.4f}, {c9_37.get('ci_hi', 0):.4f}] |

"""

    md += f"""---

## Verdict

**{verdict}: {verdict_text}**

**Recommendation:** {rec}

---

## Comparison to exp12/exp17 (37-ticker baseline)

| Metric | exp12/exp17 (N=37) | exp27 (N={meta['n_tickers']}) | Delta |
|--------|-------------------|------------------------------|-------|
| LR AUC | 0.521 | {lr['auc']:.4f} | {lr['auc']-0.521:+.4f} |
| GBT AUC | 0.520 | {gbt['auc']:.4f} | {gbt['auc']-0.520:+.4f} |
| Best IC (4w) | 0.061 | {best_ic:.4f} | {best_ic-0.061:+.4f} |
| C9 IC baseline | 0.097 | {c9['ic']:.4f} | {c9['ic']-0.097:+.4f} |

---

## Caveats

1. **Survivorship bias**: universe = current S&P 500 members. No delistings in panel.
2. **Forward-return target**: 4w return > universe median per week. Universe composition changes the median benchmark.
3. **Inst_score coverage**: 13F institutions cover mega-caps well; small/mid-cap coverage sparse.
4. **XBRL coverage**: ~{int(n_tickers_pit/n_tickers_200*100)}% of attempted tickers have valid PIT data. Bias toward larger, more-filing companies.
5. **Single regime**: 2023-2025 is a bull market; walk-forward spans limited regimes.
6. **PIT quality_pit/value_pit are now true PIT** (exp17 fix), but some tickers still default to 50.0 for missing quarters.

---

## Recommended Experiment 28

"""
    if verdict == "ACTIONABLE":
        md += """**Exp28: Production integration of meta-learner weights**

The meta-learner beats C9 at scale. Recommended path:
1. Export LR coefficients as composite weights (normalize to sum=1 over key features)
2. Integrate into multi_factor.py score_composite() as a learned-weight variant
3. Walk-forward validate in strategy_backtest.py across W1-W6 windows
4. Target: Sharpe improvement >= 0.10 vs current C9 production config
5. Gate: must beat on >=4/6 windows before production promotion
"""
    elif verdict in ("MARGINAL-WIN", "MARGINAL"):
        md += """**Exp28: Full S&P 500 expansion (400+ tickers)**

Meta-learner shows improvement but not strong enough at N=200. The real test is N=400+:
1. Expand universe to full S&P 500 (500 tickers)
2. Extend panel to 2021-2025 (4 years vs 2 years)
3. Add regime feature (VIX tercile) as meta-feature
4. Test meta-learner AUC on this larger panel
5. Target: AUC > 0.55, IC > 0.10 -- the ACTIONABLE threshold
"""
    else:
        md += """**Exp28: Feature engineering -- the bottleneck is features, not N**

Meta-learner NULL at N=200 means the bottleneck is not universe size.
Root cause: the features are too correlated or too noisy to learn from.
Recommended:
1. Add earnings surprise (actual vs consensus) -- the most reliable alpha factor
2. Add price-to-52-week-high ratio (momentum timing signal)
3. Test insider Form 4 purchases at 200+ ticker scale
4. Add sector-relative momentum (not absolute) as a feature
5. Hypothesis: earnings surprise + Form 4 buys = the features the learner needs
"""

    md += f"""
---

*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | exp27_meta_learner_200.py*
"""

    path = OUTPUT / "exp27_findings.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  Wrote {path}")
    return verdict


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("Experiment 27: 200+ Ticker Meta-Learner Test")
    print("=" * 72)
    print(f"Universe: {len(SP500_UNIVERSE)} tickers attempted")

    # Step 1 -- Build weekly grid (Fridays from BT_START to BT_END)
    print("\n[1/9] Building weekly grid...")
    weekly_grid = pd.date_range(start=BT_START, end=BT_END, freq="W-FRI")
    weekly_grid_str = [d.strftime("%Y-%m-%d") for d in weekly_grid]
    print(f"  Weekly grid: {len(weekly_grid_str)} weeks ({weekly_grid_str[0]} to {weekly_grid_str[-1]})")

    # Step 2 -- Download prices
    print("\n[2/9] Loading prices...")
    prices_dict = load_prices_200(SP500_UNIVERSE)
    print(f"  Prices loaded: {len(prices_dict)} tickers")
    tickers_with_prices = list(prices_dict.keys())

    # Step 3 -- Check CIK coverage
    print("\n[3/9] Checking CIK coverage...")
    cik_hits = [(t, ticker_to_cik(t)) for t in SP500_UNIVERSE]
    no_cik = [t for t, c in cik_hits if c is None]
    tickers_with_cik = [t for t, c in cik_hits if c is not None]
    print(f"  CIK coverage: {len(tickers_with_cik)}/{len(SP500_UNIVERSE)} tickers")
    if no_cik:
        print(f"  No CIK: {no_cik[:20]}{'...' if len(no_cik) > 20 else ''}")
    coverage_stats = {
        "n_attempted": len(SP500_UNIVERSE),
        "n_cik": len(tickers_with_cik),
        "no_cik": no_cik,
    }

    # Step 4 -- Build PIT panel
    print("\n[4/9] Building PIT fundamentals panel...")
    # Use tickers that have both CIK and prices for panel
    tickers_for_pit = [t for t in tickers_with_cik if t in prices_dict]
    print(f"  Tickers with CIK + prices: {len(tickers_for_pit)}")
    pit = load_pit_panel_200(tickers_for_pit, weekly_grid_str, prices_dict)
    n_tickers_pit = pit["ticker"].nunique()
    print(f"  PIT panel: {len(pit)} rows, {n_tickers_pit} tickers, {pit['week'].nunique()} weeks")

    # Coverage: tickers with ROE > 50% non-NaN
    cov = pit.groupby("ticker").apply(lambda g: g["quality_pit"].apply(lambda x: x != 50.0).mean())
    n_good_coverage = (cov > 0.5).sum()
    print(f"  Tickers with >50% non-default quality_pit: {n_good_coverage}")

    # Step 5 -- Compute momentum features from prices
    print("\n[5/9] Computing momentum features...")
    mom_ts = compute_momentum_ts(prices_dict)
    print(f"  Momentum features: {len(mom_ts)} tickers")

    # Step 6 -- Compute inst_score history
    print("\n[6/9] Building inst_score history...")
    tickers_in_pit = pit["ticker"].unique().tolist()
    inst_lookup = load_inst_score_200(tickers_in_pit)

    # Step 7 -- Compute forward returns
    print("\n[7/9] Computing forward returns...")
    fwd_returns = compute_forward_returns(tickers_in_pit, weekly_grid_str, prices_dict)
    n_fwd = sum(1 for v in fwd_returns.values() if not np.isnan(v.get("fwd_4w", np.nan)))
    print(f"  Forward returns: {len(fwd_returns)} (ticker, week) pairs, {n_fwd} with valid fwd_4w")

    # Load VIX
    print("  Loading VIX...")
    import yfinance as yf
    vix_ts = pd.Series(dtype=float)
    try:
        vix_cache = OUTPUT / "exp12_vix_cache.parquet"
        if vix_cache.exists():
            vix_df = pd.read_parquet(vix_cache)
            vix_ts = vix_df["Close"].squeeze()
        else:
            vix_df = yf.Ticker("^VIX").history(start=PRICE_START, end=PRICE_END, auto_adjust=True)
            if not vix_df.empty:
                vix_ts = vix_df["Close"].squeeze()
        print(f"  VIX: {len(vix_ts)} rows")
    except Exception as e:
        print(f"  VIX load failed ({e}) -- using neutral 20.0")

    # Step 8 -- Build enriched feature matrix
    print("\n[8/9] Building enriched feature matrix...")
    features_df = build_feature_matrix(pit, mom_ts, inst_lookup, fwd_returns, vix_ts)
    features_df.to_parquet(OUTPUT / "exp27_features_200.parquet", index=False)
    print(f"  Feature matrix: {len(features_df)} rows, {features_df['ticker'].nunique()} tickers")
    print(f"  Feature NaN counts:")
    for col in FEATURES + ["fwd_4w"]:
        n_nan = features_df[col].isna().sum() if col in features_df.columns else -1
        print(f"    {col}: {n_nan} NaN")

    # Step 9 -- Train + evaluate meta-learner
    print("\n[9/9] Training meta-learner on 200-ticker panel...")
    res200, df_valid, test_df, lr_coef_df, gbt_imp_df = train_evaluate(features_df, label="200tk")

    # Reverse-validation on 37-ticker subset
    print("\n[Rev] Reverse-validation on 37-ticker exp17 subset...")
    res37 = run_reverse_validation(features_df, mom_ts, inst_lookup, fwd_returns, vix_ts)

    # Save JSON results
    all_results = {"exp27_200tk": res200, "rev_val_37tk": res37}
    with open(OUTPUT / "exp27_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print("  Saved exp27_results.json")

    # Write findings
    verdict = write_findings(
        res200, res37,
        n_tickers_200=len(SP500_UNIVERSE),
        n_tickers_pit=n_tickers_pit,
        coverage_stats=coverage_stats,
    )

    # Summary
    lr   = res200["lr"]
    gbt  = res200["gbt"]
    c9   = res200["c9_baseline"]
    port = res200["portfolio"]
    wf   = res200["walk_forward"]
    best_auc = max(lr["auc"], gbt["auc"])
    best_ic  = max(lr["ic"], gbt["ic"])
    wf_ics = [f["ic_4w"] for f in wf]

    print("\n" + "=" * 72)
    print("RESULTS SUMMARY")
    print("=" * 72)
    print(f"\nUniverse: {len(SP500_UNIVERSE)} attempted, {n_tickers_pit} with PIT data, "
          f"{res200['meta']['n_tickers']} in feature matrix")
    print(f"\n{'Model':<30} {'AUC':>8} {'IC(4w)':>10} {'t-stat':>8}")
    print("-" * 60)
    print(f"{'LR (200tk)':<30} {lr['auc']:>8.4f} {lr['ic']:>10.4f} {lr['t_stat']:>8.2f}")
    print(f"{'GBT (200tk)':<30} {gbt['auc']:>8.4f} {gbt['ic']:>10.4f} {gbt['t_stat']:>8.2f}")
    print(f"{'C9 composite (200tk)':<30} {'N/A':>8} {c9['ic']:>10.4f} {c9['t_stat']:>8.2f}")
    print(f"\nMeta-learner vs C9 IC delta: {best_ic - c9['ic']:+.4f}")
    print(f"Best AUC: {best_auc:.4f}  Best IC: {best_ic:.4f}")
    print()
    print(f"Decile portfolio (full ds): LR P_LS Sharpe={port['lr']['P_LS']['sharpe']:.3f}  "
          f"GBT={port['gbt']['P_LS']['sharpe']:.3f}  C9={port['c9']['P_LS']['sharpe']:.3f}")
    if wf_ics:
        print(f"Walk-forward: {len(wf_ics)} folds, mean IC={np.mean(wf_ics):.4f}, "
              f"{sum(1 for ic in wf_ics if ic > 0)/len(wf_ics)*100:.0f}% positive")
    print()
    print(f"Reverse-val (37tk): LR IC={res37.get('lr', {}).get('ic', 'N/A'):.4f}  "
          f"C9 IC={res37.get('c9_baseline', {}).get('ic', 'N/A'):.4f}")
    print()
    print(f"VERDICT: {verdict}")
    print()
    print("Outputs: output/exp27_pit_panel_200.parquet, output/exp27_features_200.parquet,")
    print("         output/exp27_results.json, output/exp27_findings.md")


if __name__ == "__main__":
    main()
