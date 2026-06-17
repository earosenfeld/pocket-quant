"""
exp213: Triple-barrier labeling (Lopez de Prado, AFML ch.3).

Replaces the fixed-horizon "20d forward Sharpe vs rolling median" target with
path-aware triple-barrier labels: each sample is labeled by which of
{profit-take, stop-loss, vertical/time} barrier is touched first.

  - profit barrier: +k * daily_vol  -> label 1 (good buy)
  - stop barrier:   -k * daily_vol  -> label 0
  - vertical (time): max hold days   -> label sign(return at vertical)

Hypothesis: the 58.9% per-ticker W6 BUY@0.55 ceiling may be a TARGET problem.
Fixed-horizon labels are noisy (up at day 20 but crashed -15% mid-window).
Triple-barrier aligns the target with how the strategy actually trades.

Sweep: k in {1.0, 1.5, 2.0}, vertical in {10, 20, 30}.
Compare W6 BUY hit rate + AUC vs fixed-horizon baseline (58.9%).
OOS-validate best config on W3.
"""
import json
import numpy as np
import pandas as pd
from datetime import datetime
from exp_helpers import (
    get_exp_tickers, get_cached_ohlcv, compute_features,
    get_feature_columns, W6_START, W6_END, W3_START, W3_END,
)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score

BASELINE_W6 = 58.9  # fixed-horizon per-ticker GBM W6 BUY@0.55 ceiling


def daily_vol(close: pd.Series, span: int = 20) -> pd.Series:
    """AFML getDailyVol approximation: EWM std of daily returns."""
    return close.pct_change().ewm(span=span).std()


def triple_barrier_target(df: pd.DataFrame, k: float, vertical: int) -> pd.DataFrame:
    """
    Label each sample by first-touch of triple barrier (uses Close path).
      label=1 if profit-take (+k*vol) touched first
      label=0 if stop-loss (-k*vol) touched first
      vertical reached: label = 1 if return>0 else 0
    """
    df = df.copy()
    close = df['Close'].values
    vol = daily_vol(df['Close']).values
    n = len(close)
    labels = np.full(n, np.nan)

    for i in range(n):
        v = vol[i]
        if not np.isfinite(v) or v <= 0:
            continue
        end = min(i + vertical, n - 1)
        if end <= i:
            continue
        up = close[i] * (1.0 + k * v)
        dn = close[i] * (1.0 - k * v)
        label = None
        for j in range(i + 1, end + 1):
            if close[j] >= up:
                label = 1
                break
            if close[j] <= dn:
                label = 0
                break
        if label is None:  # vertical barrier
            label = 1 if close[end] > close[i] else 0
        labels[i] = label

    df['target'] = labels
    return df


def eval_window(ticker, k, vertical, train_end, test_start, test_end):
    """Train on <=train_end, eval on [test_start, test_end]. Returns metrics dict."""
    df = get_cached_ohlcv(ticker)
    if df.empty or len(df) < 300:
        return None
    df = compute_features(df)
    df = triple_barrier_target(df, k, vertical)
    feature_cols = get_feature_columns()
    df = df.dropna(subset=feature_cols + ['target'])

    train_df = df[df.index <= train_end]
    test_df = df[(df.index >= test_start) & (df.index <= test_end)]
    if len(train_df) < 200 or len(test_df) < 20:
        return None
    if train_df['target'].nunique() < 2:
        return None

    X_train = train_df[feature_cols].values
    y_train = train_df['target'].astype(int).values
    X_test = test_df[feature_cols].values
    y_test = test_df['target'].astype(int).values

    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GradientBoostingClassifier(random_state=42)
    try:
        cal = CalibratedClassifierCV(model, method='isotonic', cv=3)
        cal.fit(X_train_s, y_train)
        proba = cal.predict_proba(X_test_s)[:, 1]
    except Exception:
        model.fit(X_train_s, y_train)
        proba = model.predict_proba(X_test_s)[:, 1]

    buy_mask = proba > 0.55
    n_signals = int(buy_mask.sum())
    if n_signals == 0:
        return {"ticker": ticker, "hit_rate": None, "auc": None,
                "n_signals": 0, "base_rate": float(y_test.mean())}
    hit_rate = float(y_test[buy_mask].mean())
    try:
        auc = float(roc_auc_score(y_test, proba))
    except Exception:
        auc = None
    return {"ticker": ticker, "hit_rate": hit_rate, "auc": auc,
            "n_signals": n_signals, "base_rate": float(y_test.mean())}


def agg(per_ticker):
    """Aggregate hit rate / AUC across tickers (signal-weighted hit rate)."""
    hits = [(r["hit_rate"], r["n_signals"]) for r in per_ticker
            if r and r["hit_rate"] is not None]
    aucs = [r["auc"] for r in per_ticker if r and r["auc"] is not None]
    if not hits:
        return {"hit_rate": None, "auc": None, "n_signals": 0, "n_tickers": 0}
    total_sig = sum(n for _, n in hits)
    whr = sum(h * n for h, n in hits) / total_sig if total_sig else None
    mhr = float(np.mean([h for h, _ in hits]))
    return {
        "hit_rate_weighted": round(whr * 100, 2) if whr else None,
        "hit_rate_mean": round(mhr * 100, 2),
        "auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "n_signals": total_sig,
        "n_tickers": len(hits),
    }


def run():
    tickers = get_exp_tickers()
    ks = [1.0, 1.5, 2.0]
    verticals = [10, 20, 30]

    results = {"baseline_w6_fixed_horizon": BASELINE_W6, "sweep": {}}

    print(f"=== exp213 triple-barrier sweep over {len(tickers)} tickers ===")
    for k in ks:
        for vert in verticals:
            cfg = f"k{k}_v{vert}"
            per_ticker = [eval_window(t, k, vert, W6_START, W6_START, W6_END)
                          for t in tickers]
            a = agg(per_ticker)
            results["sweep"][cfg] = {"k": k, "vertical": vert, "w6": a}
            print(f"  {cfg}: W6 hit(wtd)={a.get('hit_rate_weighted')}% "
                  f"hit(mean)={a.get('hit_rate_mean')}% auc={a.get('auc')} "
                  f"n_sig={a.get('n_signals')}")
            # checkpoint per config
            with open("output/exp213_results.json", "w") as f:
                json.dump(results, f, indent=2)

    # pick best by weighted W6 hit rate
    valid = {c: v for c, v in results["sweep"].items()
             if v["w6"].get("hit_rate_weighted") is not None}
    best_cfg = max(valid, key=lambda c: valid[c]["w6"]["hit_rate_weighted"])
    best = valid[best_cfg]
    print(f"\nBest W6 config: {best_cfg} -> {best['w6']['hit_rate_weighted']}%")

    # OOS-validate best on W3
    per_ticker_w3 = [eval_window(t, best["k"], best["vertical"],
                                 W3_START, W3_START, W3_END) for t in tickers]
    w3 = agg(per_ticker_w3)
    print(f"W3 OOS for {best_cfg}: hit(wtd)={w3.get('hit_rate_weighted')}% "
          f"auc={w3.get('auc')}")

    best_w6 = best["w6"]["hit_rate_weighted"]
    best_w3 = w3.get("hit_rate_weighted")
    ship = (best_w6 is not None and best_w6 > BASELINE_W6
            and best_w3 is not None and best_w3 >= 50.0)
    decision = "SHIP" if ship else "NO-SHIP"

    results["best_config"] = best_cfg
    results["best_w6_hit_weighted"] = best_w6
    results["w3_oos"] = w3
    results["decision"] = decision
    results["generated"] = datetime.now().strftime("%Y-%m-%d %H:%M")

    with open("output/exp213_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDECISION: {decision} (best W6 {best_w6}% vs {BASELINE_W6}%, W3 {best_w3}%)")
    return results


if __name__ == "__main__":
    run()
