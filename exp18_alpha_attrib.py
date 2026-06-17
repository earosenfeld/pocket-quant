"""
Experiment 18 — Day-level alpha attribution.

Decompose the exp11 winner config's daily alpha vs SPY across 6 walk-forward windows
(2015-2025). Goal: find regime/feature patterns behind big-win and big-loss days that
can become surgical rule proposals (exp19+).

Output:
- output/exp18_daily_panel.parquet  — full day×window feature matrix + alpha + class
- output/exp18_results.json         — summary stats, hypothesis tests, Pareto, clusters
- output/exp18_findings.md          — 7-section human-readable report
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from strategy_backtest import BacktestConfig, run_strategy_backtest

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR = OUTPUT_DIR / "exp18_cache"
CACHE_DIR.mkdir(exist_ok=True)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

WINDOWS = [
    ("W1", "2015-01-01", "2018-01-01", "grind-up bull, low vol"),
    ("W2", "2017-01-01", "2020-01-01", "bull + Q4-2018 vol spike"),
    ("W3", "2019-01-01", "2022-01-01", "COVID crash + V-shaped recovery"),
    ("W4", "2020-01-01", "2023-01-01", "recovery + 2022 rate shock bear"),
    ("W5", "2021-01-01", "2024-01-01", "rate shock + AI rally"),
    ("W6", "2022-04-01", "2025-04-01", "rate shock + partial AI rally"),
]

# Sector ETFs for rotation analysis (GICS sectors)
SECTOR_ETFS = {
    "XLK": "Tech", "XLF": "Financials", "XLE": "Energy", "XLV": "Healthcare",
    "XLI": "Industrials", "XLY": "ConsDisc", "XLP": "ConsStap", "XLB": "Materials",
    "XLU": "Utilities", "XLRE": "RealEst", "XLC": "Comm",
}


def _yf_cache(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Yfinance with parquet cache."""
    safe = ticker.replace("^", "_")
    fp = CACHE_DIR / f"{safe}_{start}_{end}.parquet"
    if fp.exists():
        try:
            return pd.read_parquet(fp)
        except Exception:
            pass
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.to_parquet(fp)
    return df


def get_equity_curve(window_id: str, start: str, end: str) -> pd.Series:
    """Run (or load cached) exp11-winner backtest, return equity curve."""
    cache_fp = CACHE_DIR / f"equity_{window_id}.parquet"
    if cache_fp.exists():
        s = pd.read_parquet(cache_fp).iloc[:, 0]
        s.index = pd.to_datetime(s.index)
        return s

    print(f"  [BT] {window_id} {start}-{end} running...", flush=True)
    cfg = BacktestConfig(
        start_date=start, end_date=end, universe=UNIVERSE,
        max_positions=16, position_size_pct=0.08,
        enable_composite_gate=False, enable_ml_confirm=False,
        enable_real_inst_score=True, inst_supports_buy_threshold=0.03,
        label=f"exp18_{window_id}",
    )
    result = run_strategy_backtest(cfg)
    eq = result.equity_curve.copy()
    eq.index = pd.to_datetime(eq.index)
    eq.to_frame("equity").to_parquet(cache_fp)
    return eq


def build_features(start: str, end: str) -> pd.DataFrame:
    """SPY/VIX features + sector momentum, indexed by trading date."""
    # extend lookback for momentum features
    pad_start = (pd.Timestamp(start) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    spy = _yf_cache("SPY", pad_start, end)
    vix = _yf_cache("^VIX", pad_start, end)

    feat = pd.DataFrame(index=spy.index)
    feat["spy_close"] = spy["Adj Close"] if "Adj Close" in spy else spy["Close"]
    feat["spy_ret"] = feat["spy_close"].pct_change()
    feat["spy_mom_21"] = feat["spy_close"].pct_change(21)
    feat["spy_mom_63"] = feat["spy_close"].pct_change(63)
    feat["vix"] = vix["Adj Close"] if "Adj Close" in vix else vix["Close"]
    feat["vix_chg_5d"] = feat["vix"].diff(5)
    feat["vix_regime"] = pd.cut(
        feat["vix"], bins=[0, 15, 22, 200], labels=["LOW_VOL", "NORMAL", "HIGH_VOL"]
    ).astype(str)

    # crash proxy: simple z of VIX + spy drawdown 252
    rolling_max = feat["spy_close"].rolling(252, min_periods=20).max()
    feat["spy_dd_252"] = (feat["spy_close"] / rolling_max) - 1
    feat["crash_proxy"] = (
        (feat["vix"] - feat["vix"].rolling(252, min_periods=20).mean()) /
        feat["vix"].rolling(252, min_periods=20).std()
    ).clip(-3, 3)

    # sector leadership
    sector_rets = {}
    for tkr, name in SECTOR_ETFS.items():
        df = _yf_cache(tkr, pad_start, end)
        if df.empty:
            continue
        px = df["Adj Close"] if "Adj Close" in df else df["Close"]
        sector_rets[name] = px.pct_change()
    sec_df = pd.DataFrame(sector_rets).reindex(feat.index)
    # drop sector columns with no data in this window (e.g., XLC pre-2018)
    sec_df = sec_df.dropna(axis=1, how="all")
    feat["leading_sector"] = sec_df.apply(
        lambda row: row.idxmax() if row.notna().any() else None, axis=1
    )
    feat["sector_rs_var"] = sec_df.rolling(5).mean().var(axis=1) * 1e4  # x10k for legibility

    # trim to the original window
    feat = feat.loc[start:end].copy()
    return feat


def classify_alpha(a: float) -> str:
    if a > 0.005:
        return "BIG_WIN"
    if a > 0:
        return "WIN"
    if a > -0.005:
        return "LOSS"
    return "BIG_LOSS"


def _strip_tz(idx: pd.Index) -> pd.Index:
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        return idx.tz_localize(None)
    return idx


def analyse_window(window_id: str, start: str, end: str, regime: str) -> dict:
    eq = get_equity_curve(window_id, start, end)
    feat = build_features(start, end)
    eq.index = _strip_tz(pd.DatetimeIndex(eq.index)).normalize()
    feat.index = _strip_tz(pd.DatetimeIndex(feat.index)).normalize()

    strat_ret = eq.pct_change()
    spy_ret = feat["spy_ret"]

    df = pd.DataFrame({"strat_ret": strat_ret, "spy_ret": spy_ret}).join(
        feat[["vix", "vix_chg_5d", "vix_regime", "spy_mom_21", "spy_mom_63",
              "spy_dd_252", "crash_proxy", "leading_sector", "sector_rs_var"]]
    )
    df = df.dropna(subset=["strat_ret", "spy_ret"]).copy()
    df["alpha"] = df["strat_ret"] - df["spy_ret"]
    df["class"] = df["alpha"].apply(classify_alpha)
    df["window"] = window_id

    return {"df": df, "window_id": window_id, "regime": regime}


def pareto_check(df: pd.DataFrame) -> dict:
    """How concentrated is the alpha?"""
    s = df["alpha"].dropna().sort_values(ascending=False)
    total = s.sum()
    n = len(s)
    if n == 0 or total == 0:
        return {"total_alpha": 0.0, "n_days": n}
    pos_sum = s[s > 0].sum()
    neg_sum = s[s < 0].sum()
    top10 = s.iloc[: max(1, n // 10)].sum()
    top5 = s.iloc[: max(1, n // 20)].sum()
    top1 = s.iloc[: max(1, n // 100)].sum()
    return {
        "total_alpha_cum": float(total),
        "n_days": int(n),
        "pos_day_count": int((s > 0).sum()),
        "neg_day_count": int((s < 0).sum()),
        "pos_alpha_sum": float(pos_sum),
        "neg_alpha_sum": float(neg_sum),
        "top10pct_share": float(top10 / total) if total else None,
        "top5pct_share": float(top5 / total) if total else None,
        "top1pct_share": float(top1 / total) if total else None,
        "alpha_mean_bps": float(s.mean() * 1e4),
        "alpha_std_bps": float(s.std() * 1e4),
    }


def class_features(df: pd.DataFrame) -> dict:
    """Average feature values per day-class — JSON-friendly nested dict."""
    cols = ["vix", "vix_chg_5d", "spy_mom_21", "spy_mom_63",
            "spy_dd_252", "crash_proxy", "sector_rs_var", "spy_ret", "alpha"]
    out = {}
    for cls, sub in df.groupby("class"):
        out[cls] = {
            "n": int(len(sub)),
            "means": {c: float(sub[c].mean()) if pd.notna(sub[c].mean()) else None for c in cols},
            "medians": {c: float(sub[c].median()) if pd.notna(sub[c].median()) else None for c in cols},
        }
    return out


def cluster_big_loss(df_all: pd.DataFrame) -> dict:
    """KMeans k=4 on BIG_LOSS days' features. Surface what they have in common."""
    bl = df_all[df_all["class"] == "BIG_LOSS"].copy()
    feat_cols = ["vix", "vix_chg_5d", "spy_mom_21", "spy_mom_63",
                 "spy_dd_252", "crash_proxy", "sector_rs_var", "spy_ret"]
    bl = bl.dropna(subset=feat_cols)
    if len(bl) < 12:
        return {"note": f"too few BIG_LOSS days ({len(bl)}) for clustering"}
    X = StandardScaler().fit_transform(bl[feat_cols])
    k = min(4, max(2, len(bl) // 15))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    bl["cluster"] = km.labels_
    centers = pd.DataFrame(km.cluster_centers_, columns=feat_cols)
    # unscale centers to raw means
    means = bl[feat_cols].mean()
    stds = bl[feat_cols].std()
    raw_centers = centers * stds.values + means.values
    raw_centers["count"] = bl["cluster"].value_counts().sort_index().values
    raw_centers["mean_alpha_bps"] = bl.groupby("cluster")["alpha"].mean().values * 1e4
    return {
        "k": int(k),
        "centers": raw_centers.round(3).to_dict(orient="index"),
        "leading_sector_modes": (
            bl.groupby("cluster")["leading_sector"]
              .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else None)
              .to_dict()
        ),
        "n_big_loss": int(len(bl)),
    }


def cluster_big_win(df_all: pd.DataFrame) -> dict:
    bw = df_all[df_all["class"] == "BIG_WIN"].copy()
    feat_cols = ["vix", "vix_chg_5d", "spy_mom_21", "spy_mom_63",
                 "spy_dd_252", "crash_proxy", "sector_rs_var", "spy_ret"]
    bw = bw.dropna(subset=feat_cols)
    if len(bw) < 12:
        return {"note": f"too few BIG_WIN days ({len(bw)})"}
    X = StandardScaler().fit_transform(bw[feat_cols])
    k = min(4, max(2, len(bw) // 15))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    bw["cluster"] = km.labels_
    means = bw[feat_cols].mean()
    stds = bw[feat_cols].std()
    centers = pd.DataFrame(km.cluster_centers_, columns=feat_cols)
    raw = centers * stds.values + means.values
    raw["count"] = bw["cluster"].value_counts().sort_index().values
    raw["mean_alpha_bps"] = bw.groupby("cluster")["alpha"].mean().values * 1e4
    return {
        "k": int(k),
        "centers": raw.round(3).to_dict(orient="index"),
        "n_big_win": int(len(bw)),
    }


def test_hypotheses(df_all: pd.DataFrame) -> dict:
    """Three a-priori hypotheses about alpha-leak patterns."""
    out = {}

    # H1: lags SPY on low-vol bull days
    h1_mask = (df_all["vix"] < 15) & (df_all["spy_ret"] > 0.01)
    sub = df_all[h1_mask]
    out["H1_low_vol_bull_day"] = {
        "condition": "VIX<15 AND SPY 1d return > +1%",
        "n_days": int(len(sub)),
        "mean_alpha_bps": float(sub["alpha"].mean() * 1e4) if len(sub) else None,
        "win_rate": float((sub["alpha"] > 0).mean()) if len(sub) else None,
        "alpha_cum_bps": float(sub["alpha"].sum() * 1e4) if len(sub) else None,
    }

    # H2: rapid recovery days post correction
    h2_mask = (df_all["spy_dd_252"] < -0.05) & (df_all["spy_ret"] > 0.015)
    sub = df_all[h2_mask]
    out["H2_post_correction_bounce"] = {
        "condition": "SPY in -5%+ DD AND single-day SPY return > +1.5%",
        "n_days": int(len(sub)),
        "mean_alpha_bps": float(sub["alpha"].mean() * 1e4) if len(sub) else None,
        "win_rate": float((sub["alpha"] > 0).mean()) if len(sub) else None,
        "alpha_cum_bps": float(sub["alpha"].sum() * 1e4) if len(sub) else None,
    }

    # H3: sector rotation days (high RS variance)
    rs_thr = df_all["sector_rs_var"].quantile(0.9)
    h3_mask = df_all["sector_rs_var"] > rs_thr
    sub = df_all[h3_mask]
    out["H3_sector_rotation"] = {
        "condition": f"sector_rs_var > p90 ({rs_thr:.3f})",
        "n_days": int(len(sub)),
        "mean_alpha_bps": float(sub["alpha"].mean() * 1e4) if len(sub) else None,
        "win_rate": float((sub["alpha"] > 0).mean()) if len(sub) else None,
        "alpha_cum_bps": float(sub["alpha"].sum() * 1e4) if len(sub) else None,
    }

    # H4 bonus: SPY-down days — strategy's hedging behavior
    h4_mask = df_all["spy_ret"] < -0.01
    sub = df_all[h4_mask]
    out["H4_spy_down_day_hedge"] = {
        "condition": "SPY 1d return < -1%",
        "n_days": int(len(sub)),
        "mean_alpha_bps": float(sub["alpha"].mean() * 1e4) if len(sub) else None,
        "win_rate": float((sub["alpha"] > 0).mean()) if len(sub) else None,
        "alpha_cum_bps": float(sub["alpha"].sum() * 1e4) if len(sub) else None,
    }

    # H5: high-vol regime alpha
    sub = df_all[df_all["vix"] > 22]
    out["H5_high_vol_regime"] = {
        "condition": "VIX > 22",
        "n_days": int(len(sub)),
        "mean_alpha_bps": float(sub["alpha"].mean() * 1e4) if len(sub) else None,
        "win_rate": float((sub["alpha"] > 0).mean()) if len(sub) else None,
        "alpha_cum_bps": float(sub["alpha"].sum() * 1e4) if len(sub) else None,
    }

    return out


def per_window_class_table(df_all: pd.DataFrame) -> dict:
    out = {}
    for w in df_all["window"].unique():
        sub = df_all[df_all["window"] == w]
        out[w] = sub["class"].value_counts().to_dict()
        out[w]["total_days"] = int(len(sub))
        out[w]["cum_alpha_bps"] = float(sub["alpha"].sum() * 1e4)
    return out


def main():
    print(f"[exp18] starting alpha attribution at {datetime.now().isoformat()}", flush=True)
    all_dfs = []
    per_window = {}
    for wid, start, end, regime in WINDOWS:
        print(f"[exp18] {wid} {start} to {end}", flush=True)
        out = analyse_window(wid, start, end, regime)
        all_dfs.append(out["df"])
        per_window[wid] = {
            "regime": regime,
            "start": start,
            "end": end,
            "pareto": pareto_check(out["df"]),
        }

    df_all = pd.concat(all_dfs)
    df_all.to_parquet(OUTPUT_DIR / "exp18_daily_panel.parquet")
    print(f"[exp18] daily panel: {len(df_all)} days across {df_all['window'].nunique()} windows", flush=True)

    results = {
        "generated_at": datetime.now().isoformat(),
        "windows": per_window,
        "class_distribution_overall": df_all["class"].value_counts().to_dict(),
        "class_distribution_per_window": per_window_class_table(df_all),
        "class_feature_stats": class_features(df_all),
        "pareto_overall": pareto_check(df_all),
        "hypotheses": test_hypotheses(df_all),
        "big_loss_clusters": cluster_big_loss(df_all),
        "big_win_clusters": cluster_big_win(df_all),
    }

    with open(OUTPUT_DIR / "exp18_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("[exp18] results.json written", flush=True)

    return results, df_all


if __name__ == "__main__":
    main()
