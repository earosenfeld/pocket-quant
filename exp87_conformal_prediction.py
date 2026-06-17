"""
exp87: Split conformal prediction intervals on a production-style per-ticker GBM.

Goal: instead of a point P(up) estimate, output a calibrated interval
[lo, hi] for ml_prob with marginal coverage guarantee 1 - alpha.

Methodology (split conformal, Vovk/Shafer; Lei et al. 2018):
  1. Train GBM on TRAIN slice (chronological).
  2. On CAL slice (held-out before W6 test): nonconformity s_i = |y_i - p_hat_i|.
  3. q = empirical (1-alpha) quantile of {s_i} with finite-sample correction.
  4. For each test prediction p_hat_t: interval = [p_hat_t - q, p_hat_t + q].
  5. Coverage: P(y in interval) >= 1 - alpha by construction (exchangeability).

We test two trading strategies on W6 (2022-04-01 → 2025-04-01):
  S1: Conformal-filtered — skip BUYs whose 80% interval crosses 0.5.
  S2: Conformal-sized   — position_size = base * (1 - interval_width).

Baseline: standard "buy when p_hat > 0.55" rule with equal-weight sizing.

Universe: 5 large-cap tickers (NVDA, MSFT, AMZN, GOOGL, NIO) — cost control.

Output: output/exp87_results.json, output/exp87_findings.md.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from data_pipeline import build_feature_matrix, get_feature_columns, FORWARD_HORIZON_DAYS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

UNIVERSE = ["NVDA", "MSFT", "AMZN", "GOOGL", "NIO"]
DATA_START = "2010-01-01"
TRAIN_END = pd.Timestamp("2020-04-01")
CAL_END = pd.Timestamp("2022-04-01")  # = W6 start
TEST_END = pd.Timestamp("2025-04-01")
ALPHAS = [0.10, 0.20]  # 90% and 80% intervals
TRADING_DAYS = 252
HORIZON = 20  # production target
BUY_THRESHOLD = 0.55


@dataclass
class TickerResult:
    ticker: str
    n_train: int
    n_cal: int
    n_test: int
    auc: float
    coverage_80: float
    coverage_90: float
    q80: float
    q90: float
    mean_width_80: float
    mean_width_90: float
    width_vs_hit_corr: float  # negative = wider intervals → worse hits (good)
    baseline_hit: float
    baseline_n_signals: int
    s1_hit: float
    s1_n_signals: int
    s2_hit: float
    s2_n_signals: int
    baseline_sharpe: float
    s1_sharpe: float
    s2_sharpe: float


def _ffwd_return(close: pd.Series, horizon: int) -> pd.Series:
    return close.pct_change(horizon).shift(-horizon)


def run_ticker(ticker: str) -> Optional[TickerResult]:
    logger.info("=== %s ===", ticker)
    try:
        df = build_feature_matrix(
            ticker, DATA_START, TEST_END.strftime("%Y-%m-%d"),
            use_cache=True, horizon=HORIZON,
        )
    except Exception as e:
        logger.warning("%s build failed: %s", ticker, e)
        return None
    if len(df) < 1000:
        logger.warning("%s too few rows: %d", ticker, len(df))
        return None

    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values
    y = df["Target"].astype(int).values
    dates = df.index
    close = df["Close"]

    train_mask = dates < TRAIN_END
    cal_mask = (dates >= TRAIN_END) & (dates < CAL_END)
    test_mask = (dates >= CAL_END) & (dates < TEST_END)

    if cal_mask.sum() < 100 or test_mask.sum() < 50:
        logger.warning("%s insufficient split sizes: cal=%d test=%d",
                       ticker, cal_mask.sum(), test_mask.sum())
        return None

    scaler = RobustScaler()
    X_train = scaler.fit_transform(X[train_mask])
    X_cal = scaler.transform(X[cal_mask])
    X_test = scaler.transform(X[test_mask])

    model = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, random_state=42,
    )
    model.fit(X_train, y[train_mask])

    p_cal = model.predict_proba(X_cal)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]
    y_cal = y[cal_mask]
    y_test = y[test_mask]

    # AUC on test
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y_test, p_test))
    except Exception:
        auc = float("nan")

    # Split conformal: nonconformity = |y - p|
    s_cal = np.abs(y_cal - p_cal)
    n = len(s_cal)
    # finite-sample correction: ceil((1-alpha)(n+1))/n quantile
    def conformal_q(alpha):
        k = int(np.ceil((1.0 - alpha) * (n + 1)))
        k = min(max(k, 1), n)
        return float(np.sort(s_cal)[k - 1])

    q80 = conformal_q(0.20)
    q90 = conformal_q(0.10)

    lo80 = np.clip(p_test - q80, 0.0, 1.0)
    hi80 = np.clip(p_test + q80, 0.0, 1.0)
    lo90 = np.clip(p_test - q90, 0.0, 1.0)
    hi90 = np.clip(p_test + q90, 0.0, 1.0)

    # Coverage: fraction of times y_test ∈ [lo, hi]. y is {0,1} so check if
    # interval contains y (i.e., 0 if lo<=0<=hi, 1 if lo<=1<=hi).
    cov80 = float(np.mean((lo80 <= y_test) & (y_test <= hi80)))
    cov90 = float(np.mean((lo90 <= y_test) & (y_test <= hi90)))

    width80 = hi80 - lo80
    width90 = hi90 - lo90

    # Width vs hit correlation (sign expected negative; wider = more uncertain)
    hit_indicator = (np.abs(y_test - p_test) <= 0.5).astype(float)  # crude "right side of 0.5"
    width_vs_hit = float(np.corrcoef(width80, hit_indicator)[0, 1]) if width80.std() > 0 else float("nan")

    # ── Strategy evaluation ──────────────────────────────────────────────
    # All strategies are long-only daily bets: on day t, if signal fires, hold
    # next HORIZON-day forward return. Hit = forward return > 0. Sharpe is
    # annualized from daily realized return path (mean / std * sqrt(252)).
    test_close = close[test_mask]
    fwd_ret = _ffwd_return(close, HORIZON)[test_mask].values  # may have NaN at tail
    valid = ~np.isnan(fwd_ret)
    p_test_v = p_test[valid]
    fwd_ret_v = fwd_ret[valid]
    width80_v = width80[valid]
    lo80_v = lo80[valid]
    hi80_v = hi80[valid]

    # BASELINE: buy if p>thresh, equal weight
    base_mask = p_test_v > BUY_THRESHOLD
    base_n = int(base_mask.sum())
    base_hit = float(np.mean(fwd_ret_v[base_mask] > 0)) if base_n else 0.0
    base_ret = fwd_ret_v[base_mask] if base_n else np.array([0.0])

    # S1: buy if p>thresh AND interval does NOT cross 0.5
    cross = (lo80_v <= 0.5) & (hi80_v >= 0.5)
    s1_mask = base_mask & (~cross)
    s1_n = int(s1_mask.sum())
    s1_hit = float(np.mean(fwd_ret_v[s1_mask] > 0)) if s1_n else 0.0
    s1_ret = fwd_ret_v[s1_mask] if s1_n else np.array([0.0])

    # S2: buy if p>thresh; size = base * (1 - width)
    sizes_s2 = np.clip(1.0 - width80_v, 0.0, 1.0)
    s2_returns_per_bet = fwd_ret_v[base_mask] * sizes_s2[base_mask]
    s2_n = base_n
    s2_hit = base_hit  # same trigger; size doesn't change hit rate
    s2_ret = s2_returns_per_bet if base_n else np.array([0.0])

    def sharpe_of(rets: np.ndarray) -> float:
        # Per-bet return distribution. Treat as iid HORIZON-day returns; scale
        # to annual by sqrt(252/HORIZON) on Sharpe.
        rets = np.asarray(rets, dtype=float)
        if rets.size < 2 or rets.std() == 0:
            return 0.0
        return float(rets.mean() / rets.std() * np.sqrt(TRADING_DAYS / HORIZON))

    return TickerResult(
        ticker=ticker,
        n_train=int(train_mask.sum()),
        n_cal=int(cal_mask.sum()),
        n_test=int(test_mask.sum()),
        auc=auc,
        coverage_80=cov80,
        coverage_90=cov90,
        q80=q80,
        q90=q90,
        mean_width_80=float(width80.mean()),
        mean_width_90=float(width90.mean()),
        width_vs_hit_corr=width_vs_hit,
        baseline_hit=base_hit,
        baseline_n_signals=base_n,
        s1_hit=s1_hit,
        s1_n_signals=s1_n,
        s2_hit=s2_hit,
        s2_n_signals=s2_n,
        baseline_sharpe=sharpe_of(base_ret),
        s1_sharpe=sharpe_of(s1_ret),
        s2_sharpe=sharpe_of(s2_ret),
    )


def main() -> None:
    results: list[TickerResult] = []
    for tk in UNIVERSE:
        r = run_ticker(tk)
        if r is not None:
            results.append(r)

    if not results:
        logger.error("No tickers produced results.")
        sys.exit(1)

    # Aggregate
    def avg(attr: str) -> float:
        vals = [getattr(r, attr) for r in results
                if not (isinstance(getattr(r, attr), float) and np.isnan(getattr(r, attr)))]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "config": {
            "universe": UNIVERSE,
            "horizon_days": HORIZON,
            "buy_threshold": BUY_THRESHOLD,
            "alphas": ALPHAS,
            "train_end": str(TRAIN_END.date()),
            "cal_end": str(CAL_END.date()),
            "test_end": str(TEST_END.date()),
        },
        "per_ticker": [asdict(r) for r in results],
        "aggregate": {
            "coverage_80_mean": avg("coverage_80"),
            "coverage_90_mean": avg("coverage_90"),
            "coverage_80_target": 0.80,
            "coverage_90_target": 0.90,
            "auc_mean": avg("auc"),
            "baseline_hit_mean": avg("baseline_hit"),
            "s1_hit_mean": avg("s1_hit"),
            "s2_hit_mean": avg("s2_hit"),
            "baseline_sharpe_mean": avg("baseline_sharpe"),
            "s1_sharpe_mean": avg("s1_sharpe"),
            "s2_sharpe_mean": avg("s2_sharpe"),
            "mean_width_80": avg("mean_width_80"),
        },
    }

    # Verdict
    agg = summary["aggregate"]
    cov_ok = abs(agg["coverage_80_mean"] - 0.80) < 0.10 and abs(agg["coverage_90_mean"] - 0.90) < 0.10
    s1_better = agg["s1_sharpe_mean"] > agg["baseline_sharpe_mean"]
    s2_better = agg["s2_sharpe_mean"] > agg["baseline_sharpe_mean"]
    if cov_ok and (s1_better or s2_better):
        verdict = "SHIP"
    elif cov_ok:
        verdict = "NO-SHIP (calibrated but no Sharpe lift)"
    else:
        verdict = "NO-SHIP (coverage miscalibrated)"
    summary["verdict"] = verdict

    out_json = OUTPUT_DIR / "exp87_results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %s", out_json)

    # Findings markdown
    lines = []
    lines.append("# exp87 — Split Conformal Prediction Intervals on Per-Ticker GBM")
    lines.append("")
    lines.append(f"**Verdict: {verdict}**")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- Universe: {', '.join(UNIVERSE)}")
    lines.append(f"- Forward horizon: {HORIZON} days (matches production)")
    lines.append(f"- Train: ≤{TRAIN_END.date()} | Calibration: {TRAIN_END.date()}→{CAL_END.date()} | Test (W6): {CAL_END.date()}→{TEST_END.date()}")
    lines.append(f"- Model: HistGradientBoostingClassifier(max_iter=200, depth=4, lr=0.05)")
    lines.append(f"- Buy threshold (baseline): p > {BUY_THRESHOLD}")
    lines.append("")
    lines.append("## Coverage validation (does 1-α interval contain truth 1-α of the time?)")
    lines.append("")
    lines.append("| Ticker | 80% target | 80% actual | 90% target | 90% actual | q80 | q90 |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in results:
        lines.append(f"| {r.ticker} | 0.80 | {r.coverage_80:.3f} | 0.90 | {r.coverage_90:.3f} | {r.q80:.3f} | {r.q90:.3f} |")
    lines.append(f"| **mean** | 0.80 | **{agg['coverage_80_mean']:.3f}** | 0.90 | **{agg['coverage_90_mean']:.3f}** | — | — |")
    lines.append("")
    lines.append("## Per-ticker strategy performance (W6 holdout)")
    lines.append("")
    lines.append("| Ticker | AUC | Base n / hit / Sharpe | S1 (filtered) n / hit / Sharpe | S2 (sized) n / hit / Sharpe | mean width 80 | width↔hit corr |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r.ticker} | {r.auc:.3f} | "
            f"{r.baseline_n_signals} / {r.baseline_hit:.3f} / {r.baseline_sharpe:.2f} | "
            f"{r.s1_n_signals} / {r.s1_hit:.3f} / {r.s1_sharpe:.2f} | "
            f"{r.s2_n_signals} / {r.s2_hit:.3f} / {r.s2_sharpe:.2f} | "
            f"{r.mean_width_80:.3f} | {r.width_vs_hit_corr:.2f} |"
        )
    lines.append("")
    lines.append("## Aggregate")
    lines.append("")
    lines.append(f"- Baseline mean hit: {agg['baseline_hit_mean']:.3f}, mean Sharpe: {agg['baseline_sharpe_mean']:.2f}")
    lines.append(f"- S1 filtered mean hit: {agg['s1_hit_mean']:.3f}, mean Sharpe: {agg['s1_sharpe_mean']:.2f}")
    lines.append(f"- S2 sized mean hit: {agg['s2_hit_mean']:.3f}, mean Sharpe: {agg['s2_sharpe_mean']:.2f}")
    lines.append(f"- Mean interval width @80%: {agg['mean_width_80']:.3f}")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    if cov_ok:
        lines.append("- Coverage is within 10pp of nominal — split conformal is correctly calibrated on this model.")
    else:
        lines.append("- Coverage drifts from nominal by >10pp — likely an exchangeability violation (regime shift "
                     "between calibration set and W6 test). Conformal guarantees are only marginal under iid/exchangeable data.")
    lines.append("")
    if s1_better:
        lines.append(f"- **S1 (filter signals whose 80% interval crosses 0.5) improved Sharpe** "
                     f"({agg['baseline_sharpe_mean']:.2f} → {agg['s1_sharpe_mean']:.2f}). "
                     "Wide-interval picks were dilutive.")
    else:
        lines.append(f"- S1 did not improve Sharpe ({agg['baseline_sharpe_mean']:.2f} → {agg['s1_sharpe_mean']:.2f}). "
                     "The 0.5-crossing filter removed too many true positives, or this model is already confident enough.")
    if s2_better:
        lines.append(f"- **S2 (size = 1 - interval_width) improved Sharpe** "
                     f"({agg['baseline_sharpe_mean']:.2f} → {agg['s2_sharpe_mean']:.2f}).")
    else:
        lines.append(f"- S2 did not improve Sharpe ({agg['baseline_sharpe_mean']:.2f} → {agg['s2_sharpe_mean']:.2f}).")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append("- 5-ticker sample, large-cap heavy. Generalization to the 45-ticker production universe not validated here.")
    lines.append("- Model is a HistGBM proxy for the production per-ticker pipeline (RobustScaler + isotonic cal omitted); "
                 "production AUC may differ. Conformal as a wrapper is model-agnostic — the *methodology* port is the deliverable.")
    lines.append("- Conformal intervals on binary y are bounded; width can saturate at [0,1].")
    lines.append("- W6 contains the 2022 drawdown + 2023-24 rally; exchangeability with the 2020-22 cal slice is imperfect.")
    lines.append("")
    out_md = OUTPUT_DIR / "exp87_findings.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", out_md)
    print(f"\nVerdict: {verdict}")
    print(f"Coverage 80%: {agg['coverage_80_mean']:.3f} (target 0.80)")
    print(f"Coverage 90%: {agg['coverage_90_mean']:.3f} (target 0.90)")
    print(f"Baseline Sharpe: {agg['baseline_sharpe_mean']:.2f}")
    print(f"S1 filtered  Sharpe: {agg['s1_sharpe_mean']:.2f}")
    print(f"S2 sized     Sharpe: {agg['s2_sharpe_mean']:.2f}")


if __name__ == "__main__":
    main()
