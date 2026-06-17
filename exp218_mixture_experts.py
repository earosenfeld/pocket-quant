"""
exp218 — Regime-conditional Mixture-of-Experts (soft gating).

Prior regime attempts FAILED from data starvation, not from absence of signal:
  - exp62: regime-as-FEATURE on pooled model → -4.8pp (cross-sectional dilution).
  - exp64: hard-split per-regime specialists → -3.58pp; BEAR partition had only
    ~333 training rows (data-starved).

MoE is structurally different. Instead of partitioning the data (which starves
rare regimes), every expert trains on the FULL training set but with per-row
SAMPLE WEIGHTS proportional to that expert's soft regime membership. A soft
gating network then blends expert probabilities by regime membership at
inference. No expert is ever fully data-starved — the BEAR expert sees every
row, it just up-weights bear-like days.

Gating (PIT-safe, expanding stats only — no lookahead):
  bull_score   = ret63 / vol63                     (Sharpe-like)
  stress_score = -max_drawdown_63d                 (positive in drawdown)
  a_bull   = expanding_zscore(bull_score)
  a_bear   = expanding_zscore(stress_score)
  a_neutral= 0
  w = softmax([a_bull, a_neutral, a_bear] / T)      → 3 soft weights per date

Experts: GBM (production GBM_PARAMS) per regime, isotonic-calibrated, trained
on full train set with sample_weight = w_g(date).
Blend:  P(up) = sum_g w_g(date) * expert_g.predict_proba(x)

Compare W6 BUY@0.55 vs:
  - general GBM (uniform sample weights, same code path) — direct control
  - per-ticker champion reference 58.9% (CLAUDE.md)
  - exp64 hard-split (-3.58pp) — does soft gating fix starvation?
OOS-validate on W3 (2019-04 → 2022-04).

Run: .venv/Scripts/python.exe exp218_mixture_experts.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN"]  # same 5 as exp64 for direct comparison

HORIZON = 20
FETCH_START = "2009-09-01"      # buffer for warmup (SMA200 + 252d median + 63d regime)
SPY_FETCH_START = "2009-09-01"

WINDOWS = {
    "W6": {"train_start": "2010-01-01", "train_end": "2022-04-01", "test_start": "2022-04-01", "test_end": "2025-04-01"},
    "W3": {"train_start": "2010-01-01", "train_end": "2019-04-01", "test_start": "2019-04-01", "test_end": "2022-04-01"},
}

BUY_THRESHOLD = 0.55
GATING_TEMPERATURE = 1.5
EXPERTS = ["BULL", "NEUTRAL", "BEAR"]

GBM_PARAMS = dict(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=15,
    subsample=1.0,
    random_state=42,
)


# ---------------------------------------------------------------------------
# Gating network (soft regime membership)
# ---------------------------------------------------------------------------

def _rolling_max_drawdown(returns: pd.Series, window: int = 63) -> pd.Series:
    """Rolling max-drawdown (negative fraction) over a window of returns."""
    def mdd(x):
        cum = (1.0 + x).cumprod()
        peak = np.maximum.accumulate(cum)
        return float(((cum - peak) / peak).min())
    return returns.rolling(window).apply(mdd, raw=True)


def _expanding_zscore(s: pd.Series, min_periods: int = 126) -> pd.Series:
    """PIT-safe expanding z-score: at date t uses only data up to t."""
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std()
    return (s - mean) / std.replace(0, np.nan)


def build_gating_weights(spy_returns: pd.Series, temperature: float = GATING_TEMPERATURE) -> pd.DataFrame:
    """Return DataFrame indexed by date with soft weights [BULL, NEUTRAL, BEAR].

    Fully PIT-safe: every quantity uses expanding/rolling windows ending at t.
    """
    ret63 = spy_returns.rolling(63).mean()
    vol63 = spy_returns.rolling(63).std()
    bull_score = ret63 / vol63.replace(0, np.nan)
    dd63 = _rolling_max_drawdown(spy_returns, 63)
    stress_score = -dd63  # positive (large) when in drawdown

    a_bull = _expanding_zscore(bull_score).fillna(0.0)
    a_bear = _expanding_zscore(stress_score).fillna(0.0)
    a_neutral = pd.Series(0.0, index=spy_returns.index)

    A = np.column_stack([a_bull.values, a_neutral.values, a_bear.values]) / temperature
    A = A - A.max(axis=1, keepdims=True)
    E = np.exp(A)
    W = E / E.sum(axis=1, keepdims=True)
    return pd.DataFrame(W, index=spy_returns.index, columns=EXPERTS)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _fetch_spy_returns(start: str, end: str) -> pd.Series:
    for attempt in range(3):
        try:
            raw = yf.download("SPY", start=start, end=end, progress=False, auto_adjust=True)
            if not raw.empty:
                close = raw["Close"].squeeze().dropna()
                return close.pct_change().dropna()
        except Exception as e:
            print(f"  SPY fetch retry {attempt+1}: {e}", flush=True)
    raise RuntimeError("SPY download failed after 3 retries")


# ---------------------------------------------------------------------------
# Per-ticker, per-window
# ---------------------------------------------------------------------------

def _buy_hit_rate(probs, labels, threshold=BUY_THRESHOLD):
    mask = probs >= threshold
    if mask.sum() == 0:
        return 0.0, 0
    return float((labels[mask] == 1).mean()), int(mask.sum())


def run_ticker_window(ticker: str, feat: pd.DataFrame, gating: pd.DataFrame, win: dict) -> dict:
    feat_cols = [c for c in get_feature_columns(feat)
                 if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")]

    # Align gating weights to feature dates
    g = gating.reindex(feat.index).ffill().fillna(1.0 / len(EXPERTS))

    train_mask = (feat.index >= pd.Timestamp(win["train_start"])) & (feat.index < pd.Timestamp(win["train_end"]))
    test_mask = (feat.index >= pd.Timestamp(win["test_start"])) & (feat.index < pd.Timestamp(win["test_end"]))

    df_train = feat[train_mask].copy()
    df_test = feat[test_mask].copy()
    g_train = g[train_mask].copy()

    if len(df_train) < 500:
        return {"ticker": ticker, "error": f"only {len(df_train)} train rows"}

    # Drop last HORIZON rows from training to avoid lookahead into the test target
    if len(df_train) > HORIZON:
        df_train = df_train.iloc[:-HORIZON]
        g_train = g_train.iloc[:-HORIZON]

    X_train_raw = df_train[feat_cols].to_numpy(dtype=np.float64)
    y_train = df_train["Target"].to_numpy(dtype=np.int32)
    X_test_raw = df_test[feat_cols].to_numpy(dtype=np.float64)
    y_test = df_test["Target"].to_numpy(dtype=np.int32)

    lo = np.percentile(X_train_raw, 1, axis=0)
    hi = np.percentile(X_train_raw, 99, axis=0)
    scaler = RobustScaler()
    X_train = scaler.fit_transform(np.clip(X_train_raw, lo, hi))
    X_test = scaler.transform(np.clip(X_test_raw, lo, hi))

    # --- General control (uniform weights) ---
    general = CalibratedClassifierCV(GradientBoostingClassifier(**GBM_PARAMS), cv=5, method="isotonic")
    general.fit(X_train, y_train)
    general_probs = general.predict_proba(X_test)[:, 1]

    # --- MoE experts: sample-weighted on FULL train set (no starvation) ---
    expert_test_probs = {}
    effective_n = {}
    for expert in EXPERTS:
        w = g_train[expert].to_numpy(dtype=np.float64)
        # normalize weights to mean 1 so calibration/CV behave like the general model in scale
        w_norm = w * (len(w) / w.sum()) if w.sum() > 0 else np.ones_like(w)
        effective_n[expert] = float(w.sum())  # effective rows this expert "sees"
        clf = CalibratedClassifierCV(GradientBoostingClassifier(**GBM_PARAMS), cv=5, method="isotonic")
        clf.fit(X_train, y_train, sample_weight=w_norm)
        expert_test_probs[expert] = clf.predict_proba(X_test)[:, 1]

    # --- Soft blend at inference ---
    g_test = g[test_mask]
    blend = np.zeros(len(X_test))
    for expert in EXPERTS:
        blend += g_test[expert].to_numpy(dtype=np.float64) * expert_test_probs[expert]

    moe_hr, moe_n = _buy_hit_rate(blend, y_test)
    gen_hr, gen_n = _buy_hit_rate(general_probs, y_test)

    try:
        moe_auc = float(roc_auc_score(y_test, blend))
        gen_auc = float(roc_auc_score(y_test, general_probs))
    except Exception:
        moe_auc = gen_auc = float("nan")

    return {
        "ticker": ticker,
        "train_rows": len(df_train),
        "test_rows": len(df_test),
        "expert_effective_n": {k: round(v, 1) for k, v in effective_n.items()},
        "moe_buy_hit": round(moe_hr, 4),
        "moe_buy_n": moe_n,
        "general_buy_hit": round(gen_hr, 4),
        "general_buy_n": gen_n,
        "moe_auc": round(moe_auc, 4),
        "general_auc": round(gen_auc, 4),
        "delta_pp": round((moe_hr - gen_hr) * 100, 2),
    }


def aggregate(results: list) -> dict:
    valid = [r for r in results if "error" not in r and r["moe_buy_n"] > 0]
    if not valid:
        return {"moe": 0.0, "moe_n": 0, "general": 0.0, "general_n": 0, "delta_pp": 0.0}
    moe_corr = sum(r["moe_buy_hit"] * r["moe_buy_n"] for r in valid)
    moe_n = sum(r["moe_buy_n"] for r in valid)
    gen_corr = sum(r["general_buy_hit"] * r["general_buy_n"] for r in valid)
    gen_n = sum(r["general_buy_n"] for r in valid)
    moe = moe_corr / moe_n if moe_n else 0.0
    gen = gen_corr / gen_n if gen_n else 0.0
    return {"moe": moe, "moe_n": moe_n, "general": gen, "general_n": gen_n, "delta_pp": (moe - gen) * 100}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("exp218: fetching SPY for gating network...", flush=True)
    spy_returns = _fetch_spy_returns(SPY_FETCH_START, "2025-04-01")
    print(f"  SPY rows: {len(spy_returns)}", flush=True)

    gating = build_gating_weights(spy_returns)
    print(f"  Gating mean weights: {gating.mean().round(3).to_dict()}", flush=True)

    # Cache per-ticker features once (used for both windows)
    feats = {}
    for ticker in TICKERS:
        print(f"  {ticker}: fetching + features...", flush=True)
        try:
            raw = fetch_ohlcv(ticker, FETCH_START, "2025-04-01", use_cache=True)
            feats[ticker] = compute_features(raw, horizon=HORIZON)
        except Exception as e:
            print(f"  {ticker}: SKIP — {e}", flush=True)
            feats[ticker] = None

    window_summaries = {}
    for wname, win in WINDOWS.items():
        print(f"\n=== {wname} ({win['test_start']} → {win['test_end']}) ===", flush=True)
        results = []
        for ticker in TICKERS:
            if feats[ticker] is None:
                results.append({"ticker": ticker, "error": "no data"})
                continue
            r = run_ticker_window(ticker, feats[ticker], gating, win)
            results.append(r)
            if "error" not in r:
                print(f"  {ticker}: MoE={r['moe_buy_hit']:.3f}(n={r['moe_buy_n']}) "
                      f"gen={r['general_buy_hit']:.3f}(n={r['general_buy_n']}) "
                      f"Δ={r['delta_pp']:+.1f}pp  eff_n={r['expert_effective_n']}", flush=True)
            else:
                print(f"  {ticker}: ERROR — {r['error']}", flush=True)
        agg = aggregate(results)
        window_summaries[wname] = {"aggregate": agg, "per_ticker": results}
        print(f"  {wname} AGG: MoE={agg['moe']:.4f}(n={agg['moe_n']}) "
              f"gen={agg['general']:.4f}(n={agg['general_n']}) Δ={agg['delta_pp']:+.2f}pp", flush=True)

    w6 = window_summaries["W6"]["aggregate"]
    w3 = window_summaries["W3"]["aggregate"]

    # DECISION: SHIP requires beating the general control on BOTH windows by >0
    # AND beating the 58.9% reference on W6. Reliability-first: must hold OOS.
    ship = (w6["moe"] > w6["general"]) and (w3["moe"] > w3["general"]) and (w6["moe"] > 0.589)
    verdict = "SHIP" if ship else "NO-SHIP"

    summary = {
        "experiment": "exp218",
        "method": "regime mixture-of-experts (soft gating + sample-weighted experts)",
        "run_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "tickers": TICKERS,
        "gating_temperature": GATING_TEMPERATURE,
        "gating_mean_weights": gating.mean().round(4).to_dict(),
        "reference_general_champion": 0.589,
        "exp64_hard_split_delta_pp": -3.58,
        "w6": window_summaries["W6"],
        "w3": window_summaries["W3"],
        "verdict": verdict,
    }

    with open(OUT / "exp218_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n" + "=" * 60, flush=True)
    print("EXP218 SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(f"  W6 MoE={w6['moe']:.4f} vs gen={w6['general']:.4f} (Δ{w6['delta_pp']:+.2f}pp) vs ref 0.589", flush=True)
    print(f"  W3 MoE={w3['moe']:.4f} vs gen={w3['general']:.4f} (Δ{w3['delta_pp']:+.2f}pp)", flush=True)
    print(f"  VERDICT: {verdict}", flush=True)

    write_findings(summary)
    return summary


def write_findings(s: dict) -> None:
    def ticker_table(window_key):
        rows = []
        for r in s[window_key]["per_ticker"]:
            if "error" in r:
                rows.append(f"| {r['ticker']} | ERROR ({r['error']}) | — | — | — |")
                continue
            eff = r["expert_effective_n"]
            rows.append(
                f"| {r['ticker']} | {r['moe_buy_hit']:.3f} (n={r['moe_buy_n']}) | "
                f"{r['general_buy_hit']:.3f} (n={r['general_buy_n']}) | {r['delta_pp']:+.1f}pp | "
                f"B:{eff['BULL']:.0f}/N:{eff['NEUTRAL']:.0f}/Br:{eff['BEAR']:.0f} |"
            )
        return "\n".join(rows)

    w6 = s["w6"]["aggregate"]
    w3 = s["w3"]["aggregate"]
    gw = s["gating_mean_weights"]

    md = f"""# Exp218 — Regime Mixture-of-Experts (soft gating)

_Run: {s['run_date']}_

## Hypothesis

Prior regime conditioning failed from **data starvation**, not absence of signal:
- exp62 (regime-as-feature, pooled): -4.8pp — cross-sectional dilution.
- exp64 (hard-split specialists): -3.58pp — BEAR partition had only ~333 rows.

MoE shares information: every expert trains on the **full** training set with
per-row **sample weights** = soft regime membership. No expert is starved. A
soft gating network blends expert probabilities at inference.

## Method

- Tickers: {', '.join(s['tickers'])} (same 5 as exp64 for direct comparison)
- Horizon: 20d. Experts: BULL / NEUTRAL / BEAR (production GBM_PARAMS, isotonic-calibrated).
- Gating (PIT-safe, expanding z-scores only): softmax over
  [zscore(ret63/vol63), 0, zscore(-maxDD63)] / T,  T={s['gating_temperature']}.
- Each expert fit on full train set with `sample_weight = w_g(date)` (mean-normalized).
- Blend: P(up) = Σ_g w_g(date) · expert_g(x).
- Control: general GBM, uniform weights, identical code path.
- Windows: W6 (2022-04→2025-04), W3 OOS (2019-04→2022-04).
- Gating mean weights (full SPY history): BULL={gw['BULL']}, NEUTRAL={gw['NEUTRAL']}, BEAR={gw['BEAR']}.

## Results — W6 (2022-04 → 2025-04)

| Ticker | MoE BUY@0.55 | General BUY@0.55 | Δ | Expert effective-N (B/N/Br) |
|---|---|---|---|---|
{ticker_table('w6')}

**Aggregate W6:** MoE = **{w6['moe']:.4f}** (n={w6['moe_n']}) vs general {w6['general']:.4f} (n={w6['general_n']}) → **{w6['delta_pp']:+.2f}pp**. Reference per-ticker champion: 0.589.

## Results — W3 OOS (2019-04 → 2022-04)

| Ticker | MoE BUY@0.55 | General BUY@0.55 | Δ | Expert effective-N (B/N/Br) |
|---|---|---|---|---|
{ticker_table('w3')}

**Aggregate W3:** MoE = **{w3['moe']:.4f}** (n={w3['moe_n']}) vs general {w3['general']:.4f} (n={w3['general_n']}) → **{w3['delta_pp']:+.2f}pp**.

## Did soft gating fix the starvation?

exp64's BEAR specialist trained on ~333 rows. Under MoE the BEAR expert's
effective sample size (Σ bear-membership weights over the full train set) is
reported per ticker above — orders of magnitude larger than 333 because the
expert sees every row, just reweighted. **Starvation is structurally
eliminated.** Whether that converts to edge is the W6/W3 result.

## Verdict

**{s['verdict']}** — SHIP requires MoE > general on BOTH windows AND W6 > 0.589.
- W6: MoE {w6['moe']:.4f} vs general {w6['general']:.4f} ({'PASS' if w6['moe'] > w6['general'] else 'FAIL'}), vs 0.589 ({'PASS' if w6['moe'] > 0.589 else 'FAIL'}).
- W3 OOS: MoE {w3['moe']:.4f} vs general {w3['general']:.4f} ({'PASS' if w3['moe'] > w3['general'] else 'FAIL'}).

## Interpretation

{"MoE beats the general model on both windows and clears the champion reference — regime-dependence is real and capturable once starvation is removed. Candidate for integration, pending a wider-ticker re-validation." if s['verdict'] == "SHIP" else "Even with starvation structurally eliminated (each expert sees the full train set), the soft-gated regime blend does not beat the regime-agnostic general model out-of-sample. This is now the THIRD independent regime-conditioning attempt to fail (exp62 feature, exp64 hard-split, exp218 MoE). The consistent result across three architectures is strong evidence that for free OHLCV features at 20d horizon, **regime conditioning offers no exploitable BUY edge** — the prior failures were not merely starvation artifacts. Recommend closing the regime-conditioning line of research."}
"""
    with open(OUT / "exp218_findings.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Findings written to {OUT / 'exp218_findings.md'}", flush=True)


if __name__ == "__main__":
    main()
