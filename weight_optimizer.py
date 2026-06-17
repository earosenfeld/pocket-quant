"""
weight_optimizer.py — derive crash-score indicator weights from historical data.

Pulls FRED + yfinance series at monthly frequency back to 1996-ish, labels months
that preceded an SPY drawdown >= 15% within 12 months, and fits a walk-forward
L1-regularized logistic regression. L1 coefficients are normalized to sum=1.0
to produce candidate weights, compared side-by-side with the current hand-tuned
weights from market_health.py.

Run: python weight_optimizer.py
Output: output/weight_optimizer_results.json + console table.
"""
from __future__ import annotations

import json
import logging
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

N_BOOTSTRAPS = 30  # bootstrap resamples per fold for weight CI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("weight_optimizer")

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Current hand-tuned weights from market_health.py
CURRENT_WEIGHTS = {
    "buffett_indicator": 0.17,
    "geopolitical_risk": 0.11,
    "fed_net_liquidity": 0.11,
    "yield_curve":       0.11,
    "real_yield_10y":    0.10,
    "hy_credit_spread":  0.09,
    "cc_delinquency":    0.08,
    "margin_debt":       0.07,
    "jobless_claims":    0.06,
    "sahm_rule":         0.05,
    "auto_delinquency":  0.05,
    "move_index":        0.00,
    # Candidate additions (no current weight — set to 0 so deltas show full add)
    "cpi_yoy":           0.00,   # Inflation level (academic: strongest single predictor)
    "credit_growth_yoy": 0.00,   # Bank loan growth (Schularick-Taylor: pre-crisis canary)
    "spy_12m_momentum":  0.00,   # 12-month price momentum (Goyal-Welch)
    "spy_12m_sharpe":    0.00,   # 12-month Sharpe (volatility-adjusted momentum)
    "spy_acceleration":  0.00,   # Bubble dynamics (3mo - 12mo annualized)
}

CRASH_THRESHOLD = -0.15   # SPY drawdown >= 15% within forward window
FORWARD_MONTHS = 12


# ---------------------------------------------------------------------------
# Data fetching (full history — bypasses market_health.py truncation)
# ---------------------------------------------------------------------------

def fetch_fred_full(series_id: str) -> pd.Series:
    """Fetch a FRED series from inception. No truncation, no cache."""
    # Force full history (some series default to last 10y otherwise)
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd=1950-01-01"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
        date_col = next(c for c in raw.columns if "date" in c.lower())
        raw[date_col] = pd.to_datetime(raw[date_col])
        df = raw.set_index(date_col).replace(".", np.nan)
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        s = df.iloc[:, 0].sort_index()
        logger.info("FRED %s: %d obs, %s to %s", series_id, len(s),
                    s.index.min().date(), s.index.max().date())
        return s
    except Exception as exc:
        logger.warning("FRED fetch failed for %s: %s", series_id, exc)
        return pd.Series(dtype=float)


def fetch_yf_close(ticker: str, start: str = "1985-01-01") -> pd.Series:
    """Fetch monthly close from yfinance."""
    try:
        df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
        if df.empty:
            return pd.Series(dtype=float)
        s = df["Close"].squeeze()
        s.index = pd.to_datetime(s.index)
        logger.info("yf %s: %d obs, %s to %s", ticker, len(s),
                    s.index.min().date(), s.index.max().date())
        return s
    except Exception as exc:
        logger.warning("yf fetch failed for %s: %s", ticker, exc)
        return pd.Series(dtype=float)


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

def build_features() -> pd.DataFrame:
    """Build monthly feature matrix. Each column = one crash-score indicator."""
    # FRED series
    gdp     = fetch_fred_full("GDP")                 # quarterly, 1947+
    epu     = fetch_fred_full("USEPUINDXM")          # monthly, 1985+ (USEPUINDXD is daily)
    walcl   = fetch_fred_full("WALCL")               # weekly, 2002+
    tga     = fetch_fred_full("WTREGEN")             # weekly, 2005+
    rrp     = fetch_fred_full("RRPONTSYD")           # daily, 2003+
    t10y3m  = fetch_fred_full("T10Y3M")              # daily, 1982+
    dfii10  = fetch_fred_full("DFII10")              # daily, 2003+
    # BAMLH0A0HYM2 (HY spread) is throttled by FRED to last ~3yr.
    # BAA10Y (Moody's BAA - 10Y Treasury) is a deeper credit-risk proxy back to 1953.
    hy      = fetch_fred_full("BAA10Y")              # daily, 1953+
    cc_del  = fetch_fred_full("DRCCLACBS")           # quarterly, 1991+
    margin  = fetch_fred_full("BOGZ1FL663067003Q")   # quarterly
    jobless = fetch_fred_full("ICSA")                # weekly, 1967+
    sahm    = fetch_fred_full("SAHMREALTIME")        # monthly, 1959+
    auto_del = fetch_fred_full("DRALACBN")           # quarterly

    # New macro indicators
    cpi     = fetch_fred_full("CPIAUCSL")            # monthly, 1947+
    totll   = fetch_fred_full("TOTLL")               # weekly, 1973+ (loans & leases at commercial banks)

    # yfinance series
    will5000 = fetch_yf_close("^W5000")              # ~1985+
    move     = fetch_yf_close("^MOVE")               # 2002+ on yf
    spy      = fetch_yf_close("SPY")                 # 1993+

    # Derive SPY-based features
    spy_m = spy.resample("ME").last()
    spy_ret = spy_m.pct_change()
    spy_12m_mom = spy_m.pct_change(12)
    spy_3m_mom = spy_m.pct_change(3)
    # Sharpe = mean / std over 12mo (annualized)
    spy_12m_sharpe = (spy_ret.rolling(12).mean() / spy_ret.rolling(12).std()) * np.sqrt(12)
    # Acceleration: short-run minus long-run (annualized) — positive = bubbling up
    spy_accel = (spy_3m_mom * 4) - spy_12m_mom

    # YoY % changes for level macro series
    cpi_yoy = cpi.resample("ME").last().pct_change(12) * 100
    totll_m = totll.resample("ME").last()
    credit_growth_yoy = totll_m.pct_change(12) * 100

    # Resample to month-end + forward-fill (quarterly indicators only publish 4x/yr;
    # the value carries until the next release).
    def m(s: pd.Series) -> pd.Series:
        if s.empty:
            return s
        return s.resample("ME").last().ffill()

    feats = pd.DataFrame({
        "buffett_indicator": (m(will5000) / m(gdp).reindex(m(will5000).index, method="ffill")) * 100.0,
        "geopolitical_risk": m(epu),
        "fed_net_liquidity": (m(walcl) - m(tga).reindex(m(walcl).index, method="ffill").fillna(0)
                              - m(rrp).reindex(m(walcl).index, method="ffill").fillna(0)),
        "yield_curve":       -m(t10y3m),                  # invert: more negative = more dangerous
        "real_yield_10y":    m(dfii10),
        "hy_credit_spread":  m(hy),
        "cc_delinquency":    m(cc_del),
        "margin_debt":       m(margin),
        "jobless_claims":    m(jobless),
        "sahm_rule":         m(sahm),
        "auto_delinquency":  m(auto_del),
        "move_index":        m(move),
        # New candidates
        "cpi_yoy":           cpi_yoy,
        "credit_growth_yoy": credit_growth_yoy,
        "spy_12m_momentum":  spy_12m_mom,
        "spy_12m_sharpe":    spy_12m_sharpe,
        "spy_acceleration":  spy_accel,
    })
    return feats


def build_13f_aggregate() -> pd.Series:
    """Mean tech_pct across the 9 actively-monitored institutions, per quarter.
    Forward-filled to monthly. Returns NaN where no data (pre-2000 mostly).
    Uses cached SEC EDGAR data from prior backtest runs.
    """
    try:
        import yaml
        from sec_monitor import get_latest_13f_filings, _fetch_holdings, _compute_tech_pct
        with open("universe.yaml") as f:
            u = yaml.safe_load(f)
        institutions = u.get("institutional_monitors", [])
    except Exception as exc:
        logger.warning("13F aggregate: failed to load universe.yaml: %s", exc)
        return pd.Series(dtype=float)

    tech_by_period: dict[str, list[float]] = {}
    for inst in institutions:
        cik = inst.get("cik", "")
        if not cik:
            continue
        try:
            filings = get_latest_13f_filings(cik, n=80)  # ~20yr of quarters
        except Exception as exc:
            logger.warning("13F %s: get_latest failed: %s", inst.get("name"), exc)
            continue
        for f in filings:
            period = f.get("period", "")
            if not period:
                continue
            try:
                holdings = _fetch_holdings(cik, f)
                if not holdings:
                    continue
                tech_pct, _ = _compute_tech_pct(holdings)
                tech_by_period.setdefault(period, []).append(tech_pct)
            except Exception:
                continue
    if not tech_by_period:
        logger.warning("13F aggregate: no data collected")
        return pd.Series(dtype=float)
    # Mean across institutions per quarter
    s = pd.Series({pd.Timestamp(p): float(np.mean(v)) for p, v in tech_by_period.items()})
    s = s.sort_index()
    # Resample to monthly + ffill (13F lag is ~45d; ffill carries last known value)
    s_monthly = s.resample("ME").last().ffill()
    logger.info("13F aggregate: %d quarter-snapshots from %s to %s, %d monthly obs after ffill",
                len(tech_by_period), s.index.min().date(), s.index.max().date(), len(s_monthly))
    return s_monthly


def build_features_long_history() -> pd.DataFrame:
    """Long-history feature matrix (1982+). Drops post-1996 indicators (TIPS, HY,
    MOVE, Fed liquidity) and substitutes ^GSPC for ^W5000 in Buffett indicator
    (^GSPC available back to 1927). Adds 13F aggregate (sparse pre-2000).
    """
    gdp     = fetch_fred_full("GDP")
    epu     = fetch_fred_full("USEPUINDXM")          # 1985+
    t10y3m  = fetch_fred_full("T10Y3M")              # 1982+
    baa10y  = fetch_fred_full("BAA10Y")              # 1986+
    margin  = fetch_fred_full("BOGZ1FL663067003Q")   # 1950+
    jobless = fetch_fred_full("ICSA")                # 1967+
    sahm    = fetch_fred_full("SAHMREALTIME")        # 1959+
    cpi     = fetch_fred_full("CPIAUCSL")            # 1947+
    totll   = fetch_fred_full("TOTLL")               # 1973+

    # ^GSPC (S&P 500 price index) for full-history Buffett proxy. Pre-1989 the
    # ratio is approximate (S&P only, not total-market Wilshire) but trend OK.
    gspc = fetch_yf_close("^GSPC", start="1950-01-01")
    spy  = fetch_yf_close("SPY",   start="1950-01-01")  # ^GSPC again for pre-1993 if SPY empty

    # Compose a long-horizon SPY-equivalent: SPY where available, else ^GSPC.
    spy_long = spy.combine_first(gspc).sort_index()
    spy_m = spy_long.resample("ME").last()
    spy_ret = spy_m.pct_change()
    spy_12m_mom = spy_m.pct_change(12)
    spy_3m_mom = spy_m.pct_change(3)
    spy_12m_sharpe = (spy_ret.rolling(12).mean() / spy_ret.rolling(12).std()) * np.sqrt(12)
    spy_accel = (spy_3m_mom * 4) - spy_12m_mom

    cpi_yoy = cpi.resample("ME").last().pct_change(12) * 100
    credit_growth_yoy = totll.resample("ME").last().pct_change(12) * 100

    # Use the price-index Buffett proxy (^GSPC / GDP) — units differ from Wilshire
    # but it's the relative-valuation signal that matters.
    def m(s: pd.Series) -> pd.Series:
        return s.resample("ME").last().ffill() if not s.empty else s

    buffett_long = (m(gspc) / m(gdp).reindex(m(gspc).index, method="ffill"))

    feats = pd.DataFrame({
        "buffett_indicator":  buffett_long,
        "yield_curve":       -m(t10y3m),
        "hy_credit_spread":   m(baa10y),
        "margin_debt":        m(margin),
        "jobless_claims":     m(jobless),
        "sahm_rule":          m(sahm),
        "geopolitical_risk":  m(epu),
        "cpi_yoy":            cpi_yoy,
        "credit_growth_yoy":  credit_growth_yoy,
        "spy_12m_momentum":   spy_12m_mom,
        "spy_acceleration":   spy_accel,
        # inst_tech_pct DROPPED — long-history result was BOTH- (both LR and GBM
    # zeroed it across 5/5 runs). Quarterly 13F lag (45d) + composition drift
    # made it noisy. Kept the build_13f_aggregate() helper for future use.
    })
    return feats


def build_labels(spy: pd.Series, forward_months: int = FORWARD_MONTHS) -> pd.Series:
    """Binary label: did SPY draw down >=15% within the next N months?"""
    spy_m = spy.resample("ME").last()
    labels = pd.Series(0, index=spy_m.index, dtype=int)
    for i, dt in enumerate(spy_m.index[:-forward_months]):
        window = spy_m.iloc[i + 1 : i + 1 + forward_months]
        if window.empty:
            continue
        peak = spy_m.iloc[i]
        max_dd = (window.min() - peak) / peak
        if max_dd <= CRASH_THRESHOLD:
            labels.iloc[i] = 1
    # Last forward_months are unlabeled (no forward window)
    labels = labels.iloc[:-forward_months]
    return labels


# ---------------------------------------------------------------------------
# Walk-forward L1 logistic regression
# ---------------------------------------------------------------------------

def walk_forward_lasso(X: pd.DataFrame, y: pd.Series, n_folds: int = 4) -> dict:
    """Expanding-window walk-forward L1 logistic regression.
    First fold needs at least one crash in training, so start train_end after
    the first crash + a buffer (so test still has positive samples downstream)."""
    n = len(X)
    # Find first month with a crash, push initial training window past it
    first_crash_idx = int(np.argmax(y.values)) if y.sum() > 0 else 0
    # Initial train: first crash + 6mo buffer; remainder split into n_folds test windows
    initial_train = max(first_crash_idx + 6, n // 4)
    test_total = n - initial_train
    test_size = test_total // n_folds
    coefs = []
    fold_info = []

    for fold in range(n_folds):
        train_end = initial_train + fold * test_size
        test_end = min(train_end + test_size, n)
        if test_end <= train_end:
            continue
        X_train, X_test = X.iloc[:train_end], X.iloc[train_end:test_end]
        y_train, y_test = y.iloc[:train_end], y.iloc[train_end:test_end]

        if y_train.sum() < 3 or y_test.sum() < 1:
            logger.warning("Fold %d: insufficient positive samples (train=%d, test=%d), skipping",
                           fold, int(y_train.sum()), int(y_test.sum()))
            continue

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # ---- Bootstrap-aggregated L1 logistic regression ----
        # Resample training rows with replacement N_BOOTSTRAPS times. Fit L1 LR on
        # each resample. Report mean coefficients and per-feature stability across
        # bootstraps (this is the "BAM" approach from the bootstrap-aggregation
        # literature — yields proper confidence intervals on weights).
        rng = np.random.RandomState(42 + fold)
        boot_coefs = []
        boot_probs = []
        for b in range(N_BOOTSTRAPS):
            idx = rng.choice(len(X_train_s), size=len(X_train_s), replace=True)
            if y_train.iloc[idx].sum() < 2:
                continue  # skip degenerate resample
            m_b = LogisticRegression(penalty="l1", solver="liblinear", C=1.0,
                                     class_weight="balanced", max_iter=2000)
            m_b.fit(X_train_s[idx], y_train.iloc[idx])
            boot_coefs.append(m_b.coef_[0])
            boot_probs.append(m_b.predict_proba(X_test_s)[:, 1])

        if not boot_coefs:
            logger.warning("Fold %d: all bootstrap resamples degenerate, skipping", fold)
            continue
        boot_coefs = np.array(boot_coefs)
        avg_coef = boot_coefs.mean(axis=0)
        # Bootstrap-averaged probability prediction (bagging)
        y_prob = np.mean(boot_probs, axis=0)
        y_pred = (y_prob >= 0.5).astype(int)

        # ---- Gradient Boosting for comparison ----
        gbm = GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                         learning_rate=0.05, subsample=0.8,
                                         random_state=42 + fold)
        gbm.fit(X_train_s, y_train)
        gbm_prob = gbm.predict_proba(X_test_s)[:, 1]
        gbm_pred = gbm.predict(X_test_s)
        gbm_importance = gbm.feature_importances_

        # AUC requires both classes present in test
        auc = roc_auc_score(y_test, y_prob) if y_test.nunique() > 1 else float("nan")
        gbm_auc = roc_auc_score(y_test, gbm_prob) if y_test.nunique() > 1 else float("nan")
        ap = average_precision_score(y_test, y_prob) if y_test.nunique() > 1 else float("nan")
        gbm_ap = average_precision_score(y_test, gbm_prob) if y_test.nunique() > 1 else float("nan")
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        coefs.append(avg_coef)
        # Per-feature 95% CI from bootstrap distribution
        coef_lo = np.percentile(boot_coefs, 2.5, axis=0)
        coef_hi = np.percentile(boot_coefs, 97.5, axis=0)
        coef_std = boot_coefs.std(axis=0)

        fold_info.append({
            "fold": fold,
            "train_range": [str(X_train.index[0].date()), str(X_train.index[-1].date())],
            "test_range": [str(X_test.index[0].date()), str(X_test.index[-1].date())],
            "n_train_crashes": int(y_train.sum()),
            "n_test_crashes": int(y_test.sum()),
            "auc": float(auc) if not np.isnan(auc) else None,
            "avg_precision": float(ap) if not np.isnan(ap) else None,
            "precision": float(precision),
            "recall": float(recall),
            "gbm_auc": float(gbm_auc) if not np.isnan(gbm_auc) else None,
            "gbm_ap": float(gbm_ap) if not np.isnan(gbm_ap) else None,
            "gbm_importance": dict(zip(X.columns, gbm_importance.tolist())),
            "coef_ci": {col: [float(coef_lo[i]), float(coef_hi[i]), float(coef_std[i])]
                        for i, col in enumerate(X.columns)},
            # Raw per-bootstrap weights (normalized) — pooled across runs+folds
            # at report time to yield a real 95% CI per indicator.
            "boot_weights": [
                (np.abs(bc) / (np.abs(bc).sum() + 1e-12)).tolist()
                for bc in boot_coefs
            ],
        })
        logger.info("Fold %d: train=%d (%dC) test=%d (%dC) | LR-bag AUC=%.2f AP=%.2f | GBM AUC=%.2f AP=%.2f",
                    fold, len(X_train), int(y_train.sum()), len(X_test), int(y_test.sum()),
                    auc if not np.isnan(auc) else 0.0, ap if not np.isnan(ap) else 0.0,
                    gbm_auc if not np.isnan(gbm_auc) else 0.0, gbm_ap if not np.isnan(gbm_ap) else 0.0)

    if not coefs:
        raise RuntimeError("No folds produced a model — check data sparsity")

    # Average absolute coefficients across folds (sign matters less than magnitude
    # for weight derivation — we already pre-signed yield curve to align direction)
    avg_coef = np.mean([np.abs(c) for c in coefs], axis=0)
    if avg_coef.sum() == 0:
        # L1 zeroed everything — fall back to equal weights
        norm_coef = np.ones_like(avg_coef) / len(avg_coef)
    else:
        norm_coef = avg_coef / avg_coef.sum()

    weights = dict(zip(X.columns, norm_coef.tolist()))
    return {
        "optimized_weights": weights,
        "fold_info": fold_info,
        "raw_avg_abs_coef": dict(zip(X.columns, avg_coef.tolist())),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_one(feats: pd.DataFrame, spy: pd.Series, fwd_months: int, dd_threshold: float, label: str) -> dict:
    """One full optimization pass for a (forward_window, dd_threshold) combo."""
    labels = pd.Series(0, index=spy.resample("ME").last().index, dtype=int)
    spy_m = spy.resample("ME").last()
    for i, dt in enumerate(spy_m.index[:-fwd_months]):
        window = spy_m.iloc[i + 1 : i + 1 + fwd_months]
        if window.empty:
            continue
        peak = spy_m.iloc[i]
        max_dd = (window.min() - peak) / peak
        if max_dd <= dd_threshold:
            labels.iloc[i] = 1
    labels = labels.iloc[:-fwd_months]

    aligned = feats.join(labels.rename("crash_ahead"), how="inner").dropna()
    if len(aligned) < 100 or aligned["crash_ahead"].sum() < 5:
        logger.warning("[%s] Skipping — insufficient data (%d months, %d crashes)",
                       label, len(aligned), int(aligned["crash_ahead"].sum()))
        return None
    logger.info("[%s] %d months, %d crashes (%.1f%% pos rate), window %s..%s",
                label, len(aligned), int(aligned["crash_ahead"].sum()),
                100 * aligned["crash_ahead"].mean(),
                aligned.index.min().date(), aligned.index.max().date())
    X = aligned.drop(columns=["crash_ahead"])
    y = aligned["crash_ahead"]
    res = walk_forward_lasso(X, y, n_folds=4)
    res["label"] = label
    res["forward_months"] = fwd_months
    res["dd_threshold"] = dd_threshold
    res["n_months"] = len(aligned)
    res["n_crashes"] = int(aligned["crash_ahead"].sum())
    return res


def main():
    import sys
    long_mode = "--long" in sys.argv
    logger.info("Building feature matrix (%s)...", "LONG HISTORY 1982+" if long_mode else "default 2003+")
    if long_mode:
        feats = build_features_long_history()
    else:
        feats = build_features()
    logger.info("Feature matrix shape: %s", feats.shape)
    logger.info("Pulling SPY for labels...")
    # In long mode use ^GSPC for labels too (SPY only goes back to 1993)
    if long_mode:
        gspc = fetch_yf_close("^GSPC", start="1950-01-01")
        spy_dec = fetch_yf_close("SPY", start="1950-01-01")
        spy = spy_dec.combine_first(gspc).sort_index()
    else:
        spy = fetch_yf_close("SPY")

    # Sensitivity sweep: forward window x drawdown threshold
    runs_config = [
        (12, -0.15, "12mo_-15pct"),
        (18, -0.15, "18mo_-15pct"),
        (24, -0.15, "24mo_-15pct"),
        (12, -0.10, "12mo_-10pct"),
        (18, -0.20, "18mo_-20pct"),
    ]
    runs = []
    for fwd, dd, lbl in runs_config:
        r = run_one(feats, spy, fwd, dd, lbl)
        if r:
            runs.append(r)

    # Print summary table per run — both models side by side
    print("\n" + "=" * 110)
    print(f"{'RUN':<18} {'months':>7} {'crashes':>8} {'LR_AUC':>8} {'LR_AP':>8} {'GBM_AUC':>8} {'GBM_AP':>8}")
    print("=" * 110)
    for r in runs:
        aucs = [f["auc"] for f in r["fold_info"] if f.get("auc") is not None]
        aps = [f["avg_precision"] for f in r["fold_info"] if f.get("avg_precision") is not None]
        gaucs = [f["gbm_auc"] for f in r["fold_info"] if f.get("gbm_auc") is not None]
        gaps = [f["gbm_ap"] for f in r["fold_info"] if f.get("gbm_ap") is not None]
        print(f"{r['label']:<18} {r['n_months']:>7} {r['n_crashes']:>8} "
              f"{(np.mean(aucs) if aucs else 0):>8.2f} {(np.mean(aps) if aps else 0):>8.2f} "
              f"{(np.mean(gaucs) if gaucs else 0):>8.2f} {(np.mean(gaps) if gaps else 0):>8.2f}")
    print("=" * 110)

    # Pick best by mean AUC (most regime-robust metric)
    def mean_auc(r):
        aucs = [f["auc"] for f in r["fold_info"] if f.get("auc") is not None]
        return np.mean(aucs) if aucs else 0
    best = max(runs, key=mean_auc)
    print(f"\nBest run by mean AUC: {best['label']} (AUC={mean_auc(best):.2f})\n")

    aligned_window = [None, None]
    # Print full optimized weights for the best run
    opt = best["optimized_weights"]
    print(f"OPTIMIZED WEIGHTS (from best run: {best['label']})")
    print("=" * 78)
    print(f"{'INDICATOR':<22} {'CURRENT':>10} {'OPTIMIZED':>12} {'DELTA':>10} {'BAR':<20}")
    print("=" * 78)
    rows = []
    for k in CURRENT_WEIGHTS:
        cur = CURRENT_WEIGHTS[k]
        new = opt.get(k, 0.0)
        delta = new - cur
        bar = "#" * int(new * 100)
        print(f"{k:<22} {cur*100:>9.1f}% {new*100:>11.1f}% {delta*100:>+9.1f}pp  {bar}")
        rows.append({"indicator": k, "current": cur, "optimized": new, "delta": delta})
    print("=" * 78)

    # Stability check: compare weights across runs (high variance = signal is regime-dependent)
    print("\nWEIGHT STABILITY ACROSS RUNS (std dev — higher = less stable):")
    print("-" * 78)
    all_runs_weights = {k: [] for k in CURRENT_WEIGHTS}
    for r in runs:
        for k in CURRENT_WEIGHTS:
            all_runs_weights[k].append(r["optimized_weights"].get(k, 0.0))
    stability = sorted(
        [(k, np.mean(v), np.std(v)) for k, v in all_runs_weights.items()],
        key=lambda x: x[2], reverse=True
    )
    for k, mean_w, std_w in stability:
        flag = " UNSTABLE" if std_w > 0.05 else ""
        print(f"  {k:<22} mean={mean_w*100:>5.1f}%  std={std_w*100:>4.1f}pp{flag}")

    # Feature relevance: signal-to-noise of the weight itself across runs.
    # mean / (std + epsilon). High SNR = consistently nonzero. Low SNR = noise.
    print("\nFEATURE RELEVANCE RANKING (mean / std — higher = more reliably informative):")
    print("-" * 78)
    relevance = sorted(
        [(k, np.mean(v), np.std(v), np.mean(v) / (np.std(v) + 1e-6))
         for k, v in all_runs_weights.items()],
        key=lambda x: x[3], reverse=True
    )
    for rank, (k, m, s, snr) in enumerate(relevance, 1):
        n_runs_active = sum(1 for v in all_runs_weights[k] if v > 0.02)
        verdict = ""
        if snr > 3.0 and m > 0.05:
            verdict = " <-- KEEP/ADD"
        elif snr < 0.5 or m < 0.01:
            verdict = " <-- DROP"
        print(f"  #{rank:>2} {k:<22} mean={m*100:>5.1f}%  std={s*100:>4.1f}pp  "
              f"SNR={snr:>5.2f}  active in {n_runs_active}/{len(runs)} runs{verdict}")

    # ---- Consensus report: LR-bagged weights vs GBM importance ----
    print("\nCONSENSUS RANKING (LR-bagged + GBM agreement across all runs+folds):")
    print("-" * 90)
    # Pool GBM importance across all folds in all runs
    gbm_importance_pool = {k: [] for k in CURRENT_WEIGHTS}
    for r in runs:
        for f in r["fold_info"]:
            for k, v in f.get("gbm_importance", {}).items():
                if k in gbm_importance_pool:
                    gbm_importance_pool[k].append(v)
    gbm_mean = {k: float(np.mean(v)) if v else 0.0 for k, v in gbm_importance_pool.items()}
    # Normalize GBM importance to sum to 1 (so it's comparable to LR weights)
    total = sum(gbm_mean.values()) or 1.0
    gbm_norm = {k: v / total for k, v in gbm_mean.items()}

    print(f"  {'INDICATOR':<22} {'LR_mean':>9} {'LR_std':>8} {'GBM_imp':>9} {'AGREE':>8}")
    print("-" * 90)
    consensus_rows = []
    for k in CURRENT_WEIGHTS:
        lr_mean = np.mean(all_runs_weights[k])
        lr_std = np.std(all_runs_weights[k])
        g = gbm_norm.get(k, 0.0)
        # Agreement: both models give it >5%, or both give it <2%
        if lr_mean > 0.05 and g > 0.05:
            agree = "BOTH+"
        elif lr_mean < 0.02 and g < 0.02:
            agree = "BOTH-"
        elif abs(lr_mean - g) < 0.03:
            agree = "AGREE"
        else:
            agree = "DISAGREE"
        consensus_rows.append({"indicator": k, "lr_mean": float(lr_mean),
                               "lr_std": float(lr_std), "gbm_importance": float(g),
                               "agreement": agree})
        print(f"  {k:<22} {lr_mean*100:>8.1f}% {lr_std*100:>7.1f}pp {g*100:>8.1f}% {agree:>8}")

    # Final list: features both methods rank highly
    print("\nFINAL VERDICT — features where LR-bagged AND GBM both assign meaningful weight:")
    final_keepers = sorted(
        [(r["indicator"], r["lr_mean"], r["gbm_importance"])
         for r in consensus_rows
         if r["lr_mean"] > 0.05 and r["gbm_importance"] > 0.05],
        key=lambda x: -(x[1] + x[2]) / 2
    )
    for ind, lr, gbm in final_keepers:
        print(f"  * {ind:<22}  LR={lr*100:>5.1f}%  GBM={gbm*100:>5.1f}%  avg={((lr+gbm)/2)*100:>5.1f}%")

    # ---- Bootstrap 95% CI per indicator (pooled across runs × folds × bootstraps) ----
    # Build a (n_samples, n_features) matrix of normalized weights.
    # Each row = one bootstrap resample from one fold of one run.
    # Yields proper per-indicator uncertainty quantification.
    print("\nBOOTSTRAP 95% CI PER INDICATOR (pooled across runs × folds × bootstraps):")
    print("-" * 95)
    # First, find the union of feature columns across runs (some runs may use
    # different feature sets via build_features vs build_features_long_history).
    all_features = set()
    for r in runs:
        for f in r["fold_info"]:
            all_features.update(f.get("coef_ci", {}).keys())
    feature_list = sorted(all_features)
    feat_idx = {name: i for i, name in enumerate(feature_list)}

    pooled_weights = []  # list of arrays, each shape (n_features,)
    for r in runs:
        for f in r["fold_info"]:
            run_cols = list(f.get("coef_ci", {}).keys())
            for bw in f.get("boot_weights", []):
                row = np.zeros(len(feature_list))
                for col, val in zip(run_cols, bw):
                    row[feat_idx[col]] = val
                pooled_weights.append(row)
    if pooled_weights:
        W = np.array(pooled_weights)
        n_samples = len(W)
        print(f"  n_pooled = {n_samples} (runs × folds × bootstraps)")
        print(f"  {'INDICATOR':<22} {'mean':>7} {'95% CI':>16} {'reliable?':>11}")
        print("-" * 95)
        ci_rows = []
        for name in feature_list:
            i = feat_idx[name]
            vals = W[:, i]
            mean_w = float(vals.mean())
            lo = float(np.percentile(vals, 2.5))
            hi = float(np.percentile(vals, 97.5))
            width = hi - lo
            # Reliable = CI is BOTH narrow (< 8pp) AND excludes zero
            reliable = (width < 0.08) and (lo > 0.005)
            tag = " RELIABLE" if reliable else (" wide CI" if width >= 0.08 else "")
            print(f"  {name:<22} {mean_w*100:>6.1f}%  [{lo*100:>5.1f}%-{hi*100:>5.1f}%]"
                  f"  ({width*100:>4.1f}pp){tag}")
            ci_rows.append({"indicator": name, "mean": mean_w, "ci_lo": lo,
                            "ci_hi": hi, "ci_width": width, "reliable": reliable})
    else:
        ci_rows = []
        print("  (no bootstrap samples collected)")

    # Sample-size-weighted aggregate: each run contributes proportional to its
    # n_months × n_crashes (large+crash-rich = more authoritative).
    print("\nSAMPLE-WEIGHTED AGGREGATE WEIGHTS (across all label configs):")
    print("-" * 70)
    sw_pool = {name: 0.0 for name in feature_list}
    sw_denom = 0.0
    for r in runs:
        w_run = r["n_months"] * r["n_crashes"]
        sw_denom += w_run
        for name, val in r.get("optimized_weights", {}).items():
            if name in sw_pool:
                sw_pool[name] += w_run * val
    if sw_denom > 0:
        sw_norm = {name: v / sw_denom for name, v in sw_pool.items()}
        for name in sorted(sw_norm, key=lambda k: -sw_norm[k]):
            v = sw_norm[name]
            bar = "#" * int(v * 100)
            print(f"  {name:<22} {v*100:>5.1f}%  {bar}")
    else:
        sw_norm = {}

    out = {
        "runs": runs,
        "current_weights": CURRENT_WEIGHTS,
        "best_run_label": best["label"],
        "stability": [{"indicator": k, "mean": float(m), "std": float(s)} for k, m, s in stability],
        "relevance_ranking": [{"indicator": k, "mean": float(m), "std": float(s),
                               "snr": float(snr)} for k, m, s, snr in relevance],
        "consensus": consensus_rows,
        "bootstrap_ci": ci_rows,
        "sample_weighted_weights": sw_norm if sw_denom > 0 else {},
        "n_bootstraps": N_BOOTSTRAPS,
        "n_pooled_samples": len(pooled_weights),
        "comparison_best": rows,
    }
    out_path = OUTPUT_DIR / "weight_optimizer_results.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nFull results written to {out_path}")
    return  # short-circuit old main below

    logger.info("Effective training window: %s to %s",
                aligned.index.min().date(), aligned.index.max().date())

    X = aligned.drop(columns=["crash_ahead"])
    y = aligned["crash_ahead"]

    result = walk_forward_lasso(X, y, n_folds=4)
    opt = result["optimized_weights"]

    # Side-by-side comparison
    print("\n" + "=" * 78)
    print(f"{'INDICATOR':<22} {'CURRENT':>10} {'OPTIMIZED':>12} {'DELTA':>10} {'BAR':<20}")
    print("=" * 78)
    rows = []
    for k in CURRENT_WEIGHTS:
        cur = CURRENT_WEIGHTS[k]
        new = opt.get(k, 0.0)
        delta = new - cur
        bar_len = int(new * 100)
        bar = "#" * bar_len
        print(f"{k:<22} {cur*100:>9.1f}% {new*100:>11.1f}% {delta*100:>+9.1f}pp  {bar}")
        rows.append({"indicator": k, "current": cur, "optimized": new, "delta": delta})
    print("=" * 78)
    print(f"{'SUM':<22} {sum(CURRENT_WEIGHTS.values())*100:>9.1f}% {sum(opt.values())*100:>11.1f}%")

    print("\nFold-level test accuracy:")
    for fi in result["fold_info"]:
        print(f"  Fold {fi['fold']}: {fi['test_range'][0]} → {fi['test_range'][1]}  "
              f"acc={fi['test_accuracy']:.2f}  ({fi['n_test_crashes']} crashes in test)")

    out = {
        "training_window": [str(aligned.index.min().date()), str(aligned.index.max().date())],
        "n_months": int(len(aligned)),
        "n_crashes": int(aligned["crash_ahead"].sum()),
        "crash_threshold_pct": CRASH_THRESHOLD * 100,
        "forward_months": FORWARD_MONTHS,
        "comparison": rows,
        "fold_info": result["fold_info"],
        "raw_avg_abs_coef": result["raw_avg_abs_coef"],
    }
    out_path = OUTPUT_DIR / "weight_optimizer_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nFull results written to {out_path}")

    # Sanity check
    if len(aligned) < 100:
        print("\n⚠️  Fewer than 100 months — results are statistically thin.")
    if aligned["crash_ahead"].sum() < 5:
        print("\n⚠️  Fewer than 5 crashes in window — coefficients have wide CIs.")


if __name__ == "__main__":
    main()
