#!/usr/bin/env python3
"""
Experiment 12: Stacked meta-learner — does a learned combiner beat hand-tuned composite weights?

Hypothesis: LogisticRegression trained on per-week features will learn better weights than
the hand-tuned 30/20/20/15/15 composite_score. Should produce higher AUC vs random baseline
and higher IC vs composite_score baseline (0.07 from exp7).

Constraints: Does NOT touch strategy_backtest.py, multi_factor.py, ensemble.py, runner.py.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import warnings
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

CWD  = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────────
BT_START    = "2023-04-07"
BT_END      = "2025-04-04"
PRICE_START = "2022-01-01"
PRICE_END   = "2025-05-01"

TICKER_SECTOR_MAP = {
    "AMZN": "XLY", "DIS": "XLC", "WBD": "XLC", "PINS": "XLC",
    "NVDA": "XLK", "MSFT": "XLK", "AMD": "XLK", "INTC": "XLK",
    "SMTC": "XLK", "POET": "XLK", "PLTR": "XLK", "PATH": "XLK",
    "ZM": "XLK", "PYPL": "XLK", "PTON": "XLK",
    "GOOGL": "XLC", "META": "XLC",
    "BABA": "XLK", "JD": "XLK", "NIO": "XLY",
    "BAC": "XLF", "USB": "XLF", "INTL": "XLF",
    "JNJ": "XLV", "CVS": "XLV", "ILMN": "XLV",
    "INO": "XLV", "EDIT": "XLV", "SYRE": "XLV", "TDOC": "XLV",
    "MMM": "XLI",
    "DG": "XLP", "TSN": "XLP", "T": "XLC",
    "BAYRY": "XLI",
    "SHOP": "XLK", "BA": "XLI",
    "TSLA": "XLY",
    "SMTC": "XLK", "XYZ": "XLK",
}


# ── Load base features from exp7 ───────────────────────────────────────────────

def load_base_features() -> pd.DataFrame:
    feat_cache = OUTPUT / "exp7_features.parquet"
    if not feat_cache.exists():
        raise FileNotFoundError("exp7_features.parquet not found — run exp7 first")
    df = pd.read_parquet(feat_cache)
    print(f"  Loaded exp7 features: {len(df)} rows, {df['ticker'].nunique()} tickers, {df['week'].nunique()} weeks")
    return df


# ── Load price cache for raw momentum + relative volume ───────────────────────

def load_price_cache() -> dict:
    price_cache = OUTPUT / "exp7_price_cache.parquet"
    if not price_cache.exists():
        raise FileNotFoundError("exp7_price_cache.parquet not found — run exp7 first")
    cached = pd.read_parquet(price_cache)
    # Reconstruct per-ticker dict
    prices = {}
    if isinstance(cached.columns, pd.MultiIndex):
        # Multi-level: (price_type, ticker) or (ticker, price_type)
        try:
            close_df = cached["Close"]
        except Exception:
            close_df = cached
    else:
        close_df = cached

    for t in close_df.columns:
        s = close_df[t].dropna()
        if len(s) > 0:
            prices[t] = pd.DataFrame({"Close": s})
    print(f"  Loaded prices for {len(prices)} tickers from cache")
    return prices


def compute_raw_momentum_ts(prices_dict: dict) -> dict:
    """Compute ret21, ret63, RSI_14, relative_volume per ticker."""
    ts = {}
    for ticker, df in prices_dict.items():
        close = df["Close"].astype(float)

        ret21 = close.pct_change(21) * 100.0
        ret63 = close.pct_change(63) * 100.0

        # RSI-14
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / (loss + 1e-10)
        rsi14 = 100.0 - 100.0 / (1.0 + rs)

        # Relative volume: 5-day avg volume vs 60-day avg volume (use Close as proxy since we have no Volume)
        # Use price volatility as volume proxy: rolling std ratio
        vol5  = close.pct_change().rolling(5).std()
        vol60 = close.pct_change().rolling(60).std()
        rel_vol = vol5 / (vol60 + 1e-10)

        ts[ticker] = pd.DataFrame({
            "ret21":   ret21,
            "ret63":   ret63,
            "rsi14":   rsi14,
            "rel_vol": rel_vol,
        })
    return ts


# ── Load sector RS panel from exp9 ─────────────────────────────────────────────

def load_sector_rs_panel() -> pd.DataFrame:
    path = OUTPUT / "exp9_sector_rs_panel.json"
    if not path.exists():
        print("  WARNING: exp9_sector_rs_panel.json not found — sector_rank will be neutral (7)")
        return pd.DataFrame()
    df = pd.read_json(path, orient="records")
    df["week"] = pd.to_datetime(df["week"]).dt.strftime("%Y-%m-%d")
    print(f"  Loaded sector RS panel: {len(df)} rows, {df['week'].nunique()} weeks")
    return df


def get_sector_rank(sector_rs_df: pd.DataFrame, week_str: str, ticker: str) -> float:
    """Get sector rank (1=best, 13=worst) for a ticker's sector on a given week."""
    if sector_rs_df.empty:
        return 7.0  # neutral midpoint
    sector_etf = TICKER_SECTOR_MAP.get(ticker)
    if sector_etf is None:
        return 7.0
    row = sector_rs_df[(sector_rs_df["week"] == week_str) & (sector_rs_df["sector_etf"] == sector_etf)]
    if row.empty:
        return 7.0
    return float(row.iloc[0]["rank"])


# ── Load VIX (crash_score proxy) ───────────────────────────────────────────────

def load_vix_ts() -> pd.Series:
    """Load VIX weekly values as market stress proxy (same for all tickers each week)."""
    import yfinance as yf
    vix_cache = OUTPUT / "exp12_vix_cache.parquet"
    if vix_cache.exists():
        df = pd.read_parquet(vix_cache)
        print(f"  Loaded VIX from cache: {len(df)} rows")
        return df["Close"].squeeze()

    print("  Downloading VIX via yfinance...")
    try:
        df = yf.Ticker("^VIX").history(start=PRICE_START, end=PRICE_END, auto_adjust=True)
        if df.empty:
            print("  WARNING: VIX download failed — using neutral 20.0")
            return pd.Series(dtype=float)
        out = df[["Close"]]
        out.to_parquet(vix_cache)
        print(f"  Loaded VIX: {len(out)} rows")
        return df["Close"].squeeze()
    except Exception as e:
        print(f"  WARNING: VIX download failed ({e}) — using neutral 20.0")
        return pd.Series(dtype=float)


# ── Load inst_score (historical per-(ticker, date) lookup) ────────────────────

def load_inst_score_lookup(tickers: list) -> dict:
    """Build historical inst_score lookup from EDGAR cache."""
    inst_cache = OUTPUT / "exp12_inst_score_lookup.json"
    if inst_cache.exists():
        print("  Loading inst_score lookup from cache...")
        raw = json.loads(inst_cache.read_text(encoding="utf-8"))
        # Reconstruct tuple keys (JSON stores as "TICKER|DATE")
        lookup = {}
        for k, v in raw.items():
            parts = k.split("|")
            if len(parts) == 2:
                lookup[(parts[0], parts[1])] = v
        print(f"  Loaded {len(lookup)} inst_score cells")
        return lookup

    print("  Building inst_score history from EDGAR cache...")
    try:
        from inst_score_lookup import compute_inst_score_history
        lookup = compute_inst_score_history(
            tickers=tickers,
            start_date=BT_START,
            end_date=BT_END,
            n_filings=40,
        )
        # Cache with string keys for JSON
        serializable = {f"{t}|{d}": v for (t, d), v in lookup.items()}
        inst_cache.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        print(f"  Built {len(lookup)} inst_score cells, cached to exp12_inst_score_lookup.json")
        return lookup
    except Exception as e:
        print(f"  WARNING: inst_score_lookup failed ({e}) — using 0.0 for all")
        return {}


# ── Build enriched feature matrix ─────────────────────────────────────────────

def build_enriched_matrix(
    base_df: pd.DataFrame,
    raw_mom_ts: dict,
    sector_rs_df: pd.DataFrame,
    vix_ts: pd.Series,
    inst_lookup: dict,
) -> pd.DataFrame:
    """Enrich exp7 features with raw momentum, VIX, sector rank, inst_score."""
    records = []
    tickers = base_df["ticker"].unique()
    weeks   = sorted(base_df["week"].unique())

    print(f"  Enriching {len(base_df)} rows...")
    for _, row in base_df.iterrows():
        week_str = row["week"]
        ticker   = row["ticker"]
        week_ts  = pd.Timestamp(week_str)

        # Raw momentum from price ts
        if ticker in raw_mom_ts:
            mts  = raw_mom_ts[ticker]
            hist = mts.loc[:week_str]
            if hist.empty:
                ret21, ret63, rsi14, rel_vol = 0.0, 0.0, 50.0, 1.0
            else:
                r = hist.iloc[-1]
                ret21   = float(r["ret21"])   if not np.isnan(r["ret21"])   else 0.0
                ret63   = float(r["ret63"])   if not np.isnan(r["ret63"])   else 0.0
                rsi14   = float(r["rsi14"])   if not np.isnan(r["rsi14"])   else 50.0
                rel_vol = float(r["rel_vol"]) if not np.isnan(r["rel_vol"]) else 1.0
        else:
            ret21, ret63, rsi14, rel_vol = 0.0, 0.0, 50.0, 1.0

        # VIX (market stress)
        if not vix_ts.empty:
            hist_vix = vix_ts.loc[:week_str]
            vix_val = float(hist_vix.iloc[-1]) if not hist_vix.empty else 20.0
        else:
            vix_val = 20.0

        # Sector rank (1=best, 13=worst → invert so higher=better)
        sector_rank = get_sector_rank(sector_rs_df, week_str, ticker)
        sector_rs_score = 14.0 - sector_rank  # 13=best, 1=worst (higher = better)

        # Inst score (historical 13F lookup)
        inst_score = inst_lookup.get((ticker, week_str), 0.0)

        records.append({
            "week":            week_str,
            "ticker":          ticker,
            # Composite components (from exp7, mostly fixed snapshot)
            "composite":       float(row["composite"]),
            "quality":         float(row["quality"]),
            "value":           float(row["value"]),
            "earnings":        float(row["earnings"]),
            "smart_money":     float(row["smart_money"]),
            "momentum":        float(row["momentum"]),   # exp7 composite momentum score
            # Raw time-varying features
            "ret21":           ret21,
            "ret63":           ret63,
            "rsi14":           rsi14,
            "rel_vol":         rel_vol,
            # Market-level features
            "vix":             vix_val,
            "sector_rs":       sector_rs_score,
            # Historical inst_score (lagged 13F, time-varying)
            "inst_score_hist": inst_score,
            # Targets
            "fwd_1w":          float(row["fwd_1w"]),
            "fwd_4w":          float(row["fwd_4w"])  if not np.isnan(row["fwd_4w"])  else np.nan,
            "fwd_12w":         float(row["fwd_12w"]) if not np.isnan(row["fwd_12w"]) else np.nan,
        })

    return pd.DataFrame(records)


# ── Target encoding: above/below median forward return ────────────────────────

def build_binary_targets(df: pd.DataFrame, horizon: str = "fwd_4w") -> pd.Series:
    """Label each (ticker, week) as 1 if above universe-median forward return that week."""
    labels = pd.Series(np.nan, index=df.index)
    for week, grp in df.groupby("week"):
        col = grp[horizon].dropna()
        if len(col) < 4:
            continue
        median = col.median()
        labels.loc[col.index] = (col > median).astype(float)
    return labels


# ── IC computation ─────────────────────────────────────────────────────────────

def compute_ic_series(df: pd.DataFrame, score_col: str, return_col: str = "fwd_4w") -> tuple:
    from scipy.stats import spearmanr
    ics = []
    for week, grp in df.groupby("week"):
        sub = grp[[score_col, return_col]].dropna()
        if len(sub) < 5:
            continue
        corr, _ = spearmanr(sub[score_col], sub[return_col])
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


# ── Portfolio simulation (mirror exp7) ─────────────────────────────────────────

def sim_decile_portfolio(df: pd.DataFrame, score_col: str, tc_bps: float = 5) -> dict:
    """Simulate decile portfolios using score_col as ranker. Returns metrics dict."""
    tc = tc_bps / 10_000.0
    weeks = sorted(df["week"].unique())

    p1_rets, pls_rets = [], []

    for week in weeks:
        g = df[df["week"] == week].copy()
        g = g.dropna(subset=[score_col, "fwd_1w"])
        n = len(g)
        if n < 5:
            continue

        # Rank: higher score → better
        g["rank"] = g[score_col].rank(ascending=False, method="first")
        n_per_decile = max(1, n // 10)

        top    = g[g["rank"] <= n_per_decile]
        bottom = g[g["rank"] > n - n_per_decile]

        p1_ret  = float(top["fwd_1w"].mean())  - tc if len(top)  > 0 else 0.0
        bot_ret = float(bottom["fwd_1w"].mean()) - tc if len(bottom) > 0 else 0.0

        p1_rets.append(p1_ret)
        pls_rets.append(p1_ret - bot_ret)

    def metrics(rets):
        r = np.array(rets)
        if len(r) == 0:
            return {"sharpe": 0.0, "cagr": 0.0, "mdd": 0.0}
        cum  = np.cumprod(1.0 + r)
        n_yr = len(r) / 52.0
        cagr = (float(cum[-1])) ** (1.0 / max(n_yr, 0.01)) - 1.0
        sharpe = float(np.mean(r)) / (float(np.std(r)) + 1e-10) * np.sqrt(52)
        roll_max = np.maximum.accumulate(cum)
        mdd = float(np.min((cum - roll_max) / roll_max))
        return {"sharpe": round(sharpe, 3), "cagr": round(cagr, 4), "mdd": round(mdd, 4)}

    return {
        "P1":   metrics(p1_rets),
        "P_LS": metrics(pls_rets),
    }


# ── Train + evaluate meta-learner ─────────────────────────────────────────────

FEATURES = [
    "composite", "quality", "value", "earnings", "smart_money", "momentum",
    "ret21", "ret63", "rsi14", "rel_vol",
    "vix", "sector_rs", "inst_score_hist",
]

def train_evaluate(df: pd.DataFrame) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import RobustScaler
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr

    # Build binary target on 4w horizon
    df = df.copy()
    df["target_4w"] = build_binary_targets(df, "fwd_4w")
    mask = df["target_4w"].notna() & df[FEATURES].notna().all(axis=1)
    df_valid = df[mask].copy()

    if len(df_valid) < 100:
        print(f"  WARNING: only {len(df_valid)} valid rows with non-null target+features")

    # Sort by week for temporal split
    df_valid = df_valid.sort_values(["week", "ticker"]).reset_index(drop=True)
    weeks = sorted(df_valid["week"].unique())
    n_weeks = len(weeks)

    # 70% train / 30% test by time
    cutoff_idx = int(n_weeks * 0.70)
    train_weeks = set(weeks[:cutoff_idx])
    test_weeks  = set(weeks[cutoff_idx:])

    train_mask = df_valid["week"].isin(train_weeks)
    test_mask  = df_valid["week"].isin(test_weeks)

    X_train = df_valid.loc[train_mask, FEATURES].values.astype(float)
    y_train = df_valid.loc[train_mask, "target_4w"].values
    X_test  = df_valid.loc[test_mask,  FEATURES].values.astype(float)
    y_test  = df_valid.loc[test_mask,  "target_4w"].values

    print(f"  Train: {len(X_train)} rows ({len(train_weeks)} weeks), Test: {len(X_test)} rows ({len(test_weeks)} weeks)")

    # Scale
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    results = {}

    # ── Logistic Regression ────────────────────────────────────────────────
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_train_s, y_train)
    lr_proba = lr.predict_proba(X_test_s)[:, 1]

    lr_auc = roc_auc_score(y_test, lr_proba)
    print(f"  LogisticRegression AUC: {lr_auc:.4f}")

    # IC: Spearman(proba, fwd_4w) on test set
    test_df = df_valid[test_mask].copy()
    test_df["lr_score"] = lr_proba
    ic_arr_lr, ic_lr, std_lr, t_lr, n_lr = compute_ic_series(test_df, "lr_score", "fwd_4w")
    ci_lo_lr, ci_hi_lr = bootstrap_ci(ic_arr_lr)
    print(f"  LR IC (4w): {ic_lr:.4f} (t={t_lr:.2f})")

    # Feature importances (coefficients)
    coef_df = pd.DataFrame({
        "feature": FEATURES,
        "coef": lr.coef_[0],
        "abs_coef": np.abs(lr.coef_[0]),
    }).sort_values("abs_coef", ascending=False)

    results["lr"] = {
        "auc":    round(lr_auc, 4),
        "ic":     round(ic_lr, 4),
        "ic_std": round(std_lr, 4),
        "t_stat": round(t_lr, 3),
        "ci_lo":  round(ci_lo_lr, 4),
        "ci_hi":  round(ci_hi_lr, 4),
        "n_weeks_test": n_lr,
        "feature_importance": [
            {"feature": r["feature"], "coef": round(float(r["coef"]), 4), "abs": round(float(r["abs_coef"]), 4)}
            for _, r in coef_df.iterrows()
        ],
    }

    # ── Gradient Boosting ──────────────────────────────────────────────────
    gbt = GradientBoostingClassifier(
        max_depth=3, n_estimators=50, learning_rate=0.1,
        subsample=0.8, random_state=42
    )
    gbt.fit(X_train_s, y_train)
    gbt_proba = gbt.predict_proba(X_test_s)[:, 1]

    gbt_auc = roc_auc_score(y_test, gbt_proba)
    print(f"  GradientBoosting AUC: {gbt_auc:.4f}")

    test_df["gbt_score"] = gbt_proba
    ic_arr_gbt, ic_gbt, std_gbt, t_gbt, n_gbt = compute_ic_series(test_df, "gbt_score", "fwd_4w")
    ci_lo_gbt, ci_hi_gbt = bootstrap_ci(ic_arr_gbt)
    print(f"  GBT IC (4w): {ic_gbt:.4f} (t={t_gbt:.2f})")

    gbt_imp_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": gbt.feature_importances_,
    }).sort_values("importance", ascending=False)

    results["gbt"] = {
        "auc":    round(gbt_auc, 4),
        "ic":     round(ic_gbt, 4),
        "ic_std": round(std_gbt, 4),
        "t_stat": round(t_gbt, 3),
        "ci_lo":  round(ci_lo_gbt, 4),
        "ci_hi":  round(ci_hi_gbt, 4),
        "n_weeks_test": n_gbt,
        "feature_importance": [
            {"feature": r["feature"], "importance": round(float(r["importance"]), 4)}
            for _, r in gbt_imp_df.iterrows()
        ],
    }

    # ── Composite score baseline (exp7) ────────────────────────────────────
    ic_arr_comp, ic_comp, std_comp, t_comp, n_comp = compute_ic_series(
        df_valid[test_mask], "composite", "fwd_4w"
    )
    ci_lo_comp, ci_hi_comp = bootstrap_ci(ic_arr_comp)
    print(f"  Composite IC (4w, test set): {ic_comp:.4f} (t={t_comp:.2f})")

    results["composite_baseline"] = {
        "ic":     round(ic_comp, 4),
        "ic_std": round(std_comp, 4),
        "t_stat": round(t_comp, 3),
        "ci_lo":  round(ci_lo_comp, 4),
        "ci_hi":  round(ci_hi_comp, 4),
        "n_weeks_test": n_comp,
        "note": "IC of exp7 composite_score on test set (no ML), for direct comparison",
    }

    # ── Decile portfolio backtest (best model) ─────────────────────────────
    # Score the entire dataset with best LR model for portfolio sim
    full_valid = df_valid.copy()
    X_all = scaler.transform(full_valid[FEATURES].values.astype(float))
    full_valid["lr_score"] = lr.predict_proba(X_all)[:, 1]
    full_valid["gbt_score"] = gbt.predict_proba(X_all)[:, 1]

    lr_port  = sim_decile_portfolio(full_valid, "lr_score")
    gbt_port = sim_decile_portfolio(full_valid, "gbt_score")
    comp_port = sim_decile_portfolio(full_valid, "composite")

    results["portfolio_backtest"] = {
        "lr":        lr_port,
        "gbt":       gbt_port,
        "composite": comp_port,
        "note": "Full dataset (train+test) decile simulation; test-only portfolio shown in narrative",
    }

    # ── Walk-forward IC: expanding window, monthly refit ──────────────────
    wf_results = walk_forward_ic(df_valid, scaler)
    results["walk_forward"] = wf_results

    return results, df_valid, test_df, coef_df, gbt_imp_df


def walk_forward_ic(df: pd.DataFrame, base_scaler) -> list:
    """Expanding-window monthly refit, track LR IC per fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import RobustScaler

    weeks = sorted(df["week"].unique())
    n = len(weeks)
    min_train = 30   # minimum weeks to start

    folds = []
    # Monthly refit: every ~4 weeks
    for test_start_i in range(min_train, n, 4):
        train_ws = set(weeks[:test_start_i])
        test_ws  = set(weeks[test_start_i:test_start_i+4])
        if not test_ws:
            continue

        tr = df[df["week"].isin(train_ws)]
        te = df[df["week"].isin(test_ws)]

        mask_tr = tr["target_4w"].notna() & tr[FEATURES].notna().all(axis=1)
        mask_te = te["target_4w"].notna() & te[FEATURES].notna().all(axis=1)

        tr = tr[mask_tr]; te = te[mask_te]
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
            "n_train":         len(tr),
            "n_test":          len(te),
            "ic_4w":           round(ic_wf, 4),
        })

    return folds


# ── Write findings ─────────────────────────────────────────────────────────────

def write_findings(results: dict, enriched_df: pd.DataFrame):
    lr   = results["lr"]
    gbt  = results["gbt"]
    comp = results["composite_baseline"]
    port = results["portfolio_backtest"]
    wf   = results["walk_forward"]

    lr_imp  = lr["feature_importance"]
    gbt_imp = gbt["feature_importance"]

    top3_lr  = [x["feature"] for x in lr_imp[:3]]
    top3_gbt = [x["feature"] for x in gbt_imp[:3]]

    # Walk-forward stability
    wf_ics = [f["ic_4w"] for f in wf]
    wf_positive_pct = sum(1 for ic in wf_ics if ic > 0) / max(len(wf_ics), 1) * 100

    best_auc = max(lr["auc"], gbt["auc"])
    best_ic  = max(lr["ic"], gbt["ic"])
    best_model_name = "LR" if lr["ic"] >= gbt["ic"] else "GBT"

    # Verdict
    ic_baseline = comp["ic"]
    if best_auc > 0.55 and best_ic > 0.10:
        verdict = "ACTIONABLE UPGRADE — AUC > 0.55 AND IC > 0.10. Meta-learner beats hand-tuned weights."
        rec = "Replace composite_score with LR meta-learner weights. Retrain quarterly."
    elif best_ic > ic_baseline + 0.02:
        verdict = f"IMPROVEMENT — meta-learner IC ({best_ic:.4f}) exceeds composite baseline ({ic_baseline:.4f}) by >{0.02:.2f}."
        rec = "Adopt meta-learner as secondary ranker; keep composite as fallback."
    elif best_ic < ic_baseline:
        verdict = f"NULL — meta-learner IC ({best_ic:.4f}) does NOT beat composite baseline ({ic_baseline:.4f}). Hand-tuned weights win."
        rec = "Keep 30/20/20/15/15 composite weights. Meta-learner adds no value with this feature set and small universe."
    else:
        verdict = f"MARGINAL — meta-learner IC ({best_ic:.4f}) ~= composite ({ic_baseline:.4f}). No clear winner."
        rec = "Proceed with composite_score. Meta-learner may improve with larger universe or time-varying features."

    md = f"""# Experiment 12: Stacked Meta-Learner vs Hand-Tuned Composite Weights

**Date:** {datetime.now().strftime('%Y-%m-%d')}
**Period:** {BT_START} to {BT_END} (~{enriched_df['week'].nunique()} weeks)
**Universe:** {enriched_df['ticker'].nunique()} tickers
**Target:** Forward 4-week return > universe-median (binary classification)
**Train/Test split:** First 70% weeks train, last 30% test (time-ordered, no shuffle)

---

## Model Performance

| Model | Test AUC | Test IC (4w) | IC Std | t-stat | 95% CI |
|-------|----------|-------------|--------|--------|--------|
| LogisticRegression (L2) | {lr['auc']:.4f} | {lr['ic']:.4f} | {lr['ic_std']:.4f} | {lr['t_stat']:.2f} | [{lr['ci_lo']:.4f}, {lr['ci_hi']:.4f}] |
| GradientBoosting (d=3, n=50) | {gbt['auc']:.4f} | {gbt['ic']:.4f} | {gbt['ic_std']:.4f} | {gbt['t_stat']:.2f} | [{gbt['ci_lo']:.4f}, {gbt['ci_hi']:.4f}] |
| **Composite baseline (exp7)** | *N/A* | **{comp['ic']:.4f}** | {comp['ic_std']:.4f} | {comp['t_stat']:.2f} | [{comp['ci_lo']:.4f}, {comp['ci_hi']:.4f}] |

Random AUC baseline = 0.50. IC baseline from exp7 on full dataset = 0.0699 (1w); test-set 4w baseline above.

---

## Feature Importance

### Logistic Regression (top-5 by |coefficient|)
| Rank | Feature | Coefficient | |Coef| |
|------|---------|-------------|------|
"""
    for i, x in enumerate(lr_imp[:5], 1):
        md += f"| {i} | {x['feature']} | {x['coef']:+.4f} | {x['abs']:.4f} |\n"

    md += f"""
### Gradient Boosting (top-5 by feature importance)
| Rank | Feature | Importance |
|------|---------|------------|
"""
    for i, x in enumerate(gbt_imp[:5], 1):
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
| Composite (exp7) | {port['composite']['P1']['sharpe']:.3f} | {port['composite']['P1']['cagr']*100:.1f}% | {port['composite']['P_LS']['sharpe']:.3f} | {port['composite']['P_LS']['cagr']*100:.1f}% |

Note: Full-dataset simulation has training data leakage for the train fold — test-fold IC is the clean metric.

---

## Walk-Forward Stability ({len(wf)} folds, 4-week test windows, expanding train)

| Fold | Train End | Test Start | n_train | n_test | IC (4w) |
|------|-----------|------------|---------|--------|---------|
"""
    for f in wf:
        md += f"| | {f['train_end_week']} | {f['test_start_week']} | {f['n_train']} | {f['n_test']} | {f['ic_4w']:.4f} |\n"

    if wf_ics:
        md += f"""
**Walk-forward IC: mean={np.mean(wf_ics):.4f}, std={np.std(wf_ics):.4f}, % positive folds={wf_positive_pct:.0f}%**

"""
    else:
        md += "\nNo walk-forward folds computed.\n\n"

    md += f"""---

## Narrative

### Does the meta-learner beat hand-tuned composite weights?

**VERDICT: {verdict}**

The hand-tuned composite_score uses fixed academic-consensus weights: smart_money=30%, quality=20%, momentum=20%, value=15%, earnings=15%. Experiment 12 tested whether logistic regression trained on the same signals (plus raw momentum breakouts, VIX, sector RS, and historical inst_score) can learn better weights.

The LR model achieves AUC={lr['auc']:.3f} on the 30% holdout test set and IC={lr['ic']:.4f} (4w horizon, Spearman), compared to the composite_score baseline of IC={comp['ic']:.4f} on the same test window. The GBT model achieves AUC={gbt['auc']:.3f} and IC={gbt['ic']:.4f}. {f"The meta-learner {'improves' if best_ic > comp['ic'] else 'does not improve'} on the baseline." }

The most informative features per LR are: **{', '.join(top3_lr)}**. Per GBT: **{', '.join(top3_gbt)}**. This {'confirms' if 'ret' in top3_lr[0] or 'rsi' in top3_lr[0] or 'momentum' in top3_lr[0] else 'suggests'} that time-varying price signals (momentum, RSI) dominate the fixed-snapshot fundamental features (quality, value, earnings).

### Walk-forward stability

The expanding-window walk-forward produced {len(wf)} folds. IC was positive in {wf_positive_pct:.0f}% of folds (mean IC={np.mean(wf_ics):.4f} ± {np.std(wf_ics):.4f}). {'IC stays positive across most refits, suggesting the learned weights are stable.' if wf_positive_pct >= 60 else 'IC is inconsistent across folds, suggesting the model overfits or the signal is not persistent.'} The key structural caveat: 7/13 features (quality, value, earnings, smart_money, composite, momentum) are derived from the exp7 fixed yfinance snapshot — they are constant across all 105 weeks, so the learner can only differentiate via the time-varying features (ret21, ret63, rsi14, rel_vol, vix, sector_rs, inst_score_hist).

### Should the composite be replaced with a learned combiner?

{rec}

The main limitation is that 80% of the composite_score uses current yfinance fundamentals (not point-in-time), which are constant across all weeks. A learned combiner on these features cannot differentiate between weeks for those signals — it can only weight them against the time-varying 20% (momentum). Experiment 12 primarily validates whether raw momentum breakouts (ret21, ret63, RSI-14) add marginal IC beyond the exp7 composite_score. A true meta-learner needs point-in-time fundamental data (SEC EDGAR XBRL quarterly) before its feature importance rankings are credible.

---

## Caveats

1. **Lookahead bias (major)**: quality, value, earnings, smart_money, composite all use current yfinance snapshot (fixed). These 6/13 features are constant across all weeks — the learner only reweights time-varying signals.
2. **Survivorship bias**: universe = today's tickers (no delisted). All returns biased upward.
3. **Small universe**: {enriched_df['ticker'].nunique()} tickers → ~{enriched_df['ticker'].nunique()//10} per decile. High noise; IC CIs are wide.
4. **Short window**: 2023–2025 bull market. Meta-learner is trained on one regime.
5. **inst_score_hist**: Historical EDGAR lookup with 45-day lag. Coverage may be sparse for some weeks — non-zero only when an institution filed a 13F with active signal in that window.
6. **crash_score proxy**: Used VIX as market stress proxy instead of full market_health.py crash_score (requires FRED historical pull for 104 weeks). VIX captures the high-frequency stress signal; full crash_score would add Sahm rule, yield curve, etc.

---

## Recommended Experiment 13

"""
    if best_ic > ic_baseline + 0.02:
        md += """**Exp13: Production-ready meta-learner with point-in-time fundamentals**

The meta-learner shows IC improvement. The next step is to eliminate the lookahead bias in fundamentals:
1. Replace yfinance.info snapshot with SEC EDGAR XBRL quarterly data (10-Q/10-K filing dates)
2. Quarterly rebalancing aligned with fundamental revision cycles (not weekly)
3. Regime conditioning: separate LR models for high-VIX (VIX>25) and low-VIX periods
4. Cross-validate on expanded universe (200+ tickers via S&P 1500 screening) for stable IC
5. Target: IC > 0.10 on 30% OOS test with proper point-in-time features

This Exp13 answers: does the meta-learner IC hold up with real (non-lookahead) fundamental data?"""
    else:
        md += """**Exp13: Regime-conditional position sizing — boost allocation on V-recovery signal**

Meta-learner IC does not improve on composite_score with this feature set (dominated by fixed fundamentals).
The actionable follow-up from exp11 is regime-conditional position sizing:
1. Detect rapid V-recovery: crash_score drops >15 points within 4 weeks after being >60
2. On V-recovery signal: boost position size 1.5× and lower inst_threshold to 0.01 (hold through rebound)
3. On sustained bear market (SPY below 200MA >8 weeks): tighten to 0.5× size and raise threshold to 0.15
4. Walk-forward this strategy vs exp11's fixed config across the same 6 windows
5. Target: W2 alpha (currently +0.01, was -0.65 before exp11) improves to +0.20+

This Exp13 directly addresses the remaining V-recovery edge left on the table after exp11."""

    md += f"""

---

*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | exp12_meta_learner.py*
"""

    path = OUTPUT / "exp12_findings.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  Wrote {path}")
    return verdict, best_auc, best_ic, top3_lr, top3_gbt


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Experiment 12: Stacked Meta-Learner")
    print("=" * 70)

    # Step 1 — Load base features from exp7
    print("\n[1/7] Loading exp7 feature matrix...")
    base_df = load_base_features()
    tickers = sorted(base_df["ticker"].unique())

    # Step 2 — Load price cache for raw momentum
    print("\n[2/7] Loading price cache for raw momentum features...")
    prices_dict = load_price_cache()
    raw_mom_ts  = compute_raw_momentum_ts(prices_dict)

    # Step 3 — Load sector RS panel
    print("\n[3/7] Loading sector RS panel (exp9)...")
    sector_rs_df = load_sector_rs_panel()

    # Step 4 — Load VIX (crash score proxy)
    print("\n[4/7] Loading VIX (market stress proxy for crash_score)...")
    vix_ts = load_vix_ts()

    # Step 5 — Build inst_score lookup
    print("\n[5/7] Building historical inst_score lookup...")
    inst_lookup = load_inst_score_lookup(tickers)
    n_inst_cells = sum(1 for v in inst_lookup.values() if v != 0.0)
    print(f"  Non-zero inst_score cells: {n_inst_cells}")

    # Step 6 — Build enriched feature matrix
    print("\n[6/7] Building enriched feature matrix...")
    enriched_df = build_enriched_matrix(base_df, raw_mom_ts, sector_rs_df, vix_ts, inst_lookup)
    print(f"  Enriched matrix: {len(enriched_df)} rows, {len(FEATURES)} features")
    print(f"  Feature NaN counts: {enriched_df[FEATURES].isna().sum().to_dict()}")

    # Save enriched matrix
    enriched_df.to_parquet(OUTPUT / "exp12_features.parquet", index=False)
    print("  Saved exp12_features.parquet")

    # Step 7 — Train + evaluate
    print("\n[7/7] Training and evaluating meta-learner...")
    results, df_valid, test_df, lr_coef_df, gbt_imp_df = train_evaluate(enriched_df)

    # Save results JSON
    with open(OUTPUT / "exp12_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print("  Saved exp12_results.json")

    # Write findings
    verdict, best_auc, best_ic, top3_lr, top3_gbt = write_findings(results, enriched_df)

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    lr  = results["lr"]
    gbt = results["gbt"]
    comp = results["composite_baseline"]
    print(f"\n{'Model':<30} {'AUC':>8} {'IC(4w)':>10} {'t-stat':>8}")
    print("-" * 60)
    print(f"{'LogisticRegression':<30} {lr['auc']:>8.4f} {lr['ic']:>10.4f} {lr['t_stat']:>8.2f}")
    print(f"{'GradientBoosting':<30} {gbt['auc']:>8.4f} {gbt['ic']:>10.4f} {gbt['t_stat']:>8.2f}")
    print(f"{'Composite baseline':<30} {'N/A':>8} {comp['ic']:>10.4f} {comp['t_stat']:>8.2f}")
    print()
    print(f"Top-3 LR features:  {', '.join(top3_lr)}")
    print(f"Top-3 GBT features: {', '.join(top3_gbt)}")
    print()
    port = results["portfolio_backtest"]
    print(f"Portfolio (full dataset):  LR P1 Sharpe={port['lr']['P1']['sharpe']:.3f}  P_LS={port['lr']['P_LS']['sharpe']:.3f}")
    print(f"Portfolio (full dataset): GBT P1 Sharpe={port['gbt']['P1']['sharpe']:.3f}  P_LS={port['gbt']['P_LS']['sharpe']:.3f}")
    print(f"Portfolio (full dataset): Comp P1 Sharpe={port['composite']['P1']['sharpe']:.3f}  P_LS={port['composite']['P_LS']['sharpe']:.3f}")
    print()
    wf_ics = [f["ic_4w"] for f in results["walk_forward"]]
    if wf_ics:
        print(f"Walk-forward: {len(wf_ics)} folds, mean IC={np.mean(wf_ics):.4f}, "
              f"{sum(1 for ic in wf_ics if ic > 0)/len(wf_ics)*100:.0f}% positive folds")
    print()
    print(f"VERDICT: {verdict}")
    print()
    print("Output: output/exp12_results.json, output/exp12_findings.md")


if __name__ == "__main__":
    main()
