# Strategy Audit — 2026-06-11

**Verdict: the V6→V16 leveraged-sleeve promotion chain is invalid. The headline numbers
(V16: 113.88% 30yr CAGR, Sharpe 4.58, $100k → $803.7T) are artifacts of same-day
look-ahead bias in the overlay gates, compounded by zero transaction costs on sleeve
flips and 25+ rounds of selection on the same backtest windows.**

The V2–V5 layer (13F inst_score signal, trade-engine based) is largely unaffected and
remains the honest core of the strategy. The V4 graduated cash buffer needs re-testing
with lagged signals but will likely survive in weakened form.

This document is the execution handoff: findings with evidence first, then a phased
remediation plan with acceptance criteria.

---

## Finding F1 (CRITICAL): position recent-loss gate uses the same day's return it avoids

`strategy_backtest.py` lines ~1387–1423 (`_apply_cash_buffer_overlay`):

```python
def _cumret_gate(lookback: int, threshold: float) -> pd.Series:
    cr = (1.0 + lev_ret_aligned).rolling(window=lookback, min_periods=lookback)\
         .apply(lambda x: float(np.prod(x)) - 1.0, raw=True)
    return (cr < threshold).fillna(False)
triggered = _cumret_gate(rl_lookback, rl_threshold)
```

With `lookback=1` (V13–V16 default), `rolling(window=1)` at index *t* is **day t's own
TQQQ return**. `triggered[t]` then scales the sleeve that multiplies **day t's return**
(lines 1441–1449). There is no `.shift(1)` anywhere in the overlay. The strategy "holds
TQQQ except on the days TQQQ closes down ≥0.5%" — using information that doesn't exist
until that day's close. The V16 validation note "avg same-day TQQQ return on blocked
days = -4.995%" is definitionally true of the selection, not evidence of skill.

**Isolated quantification** (cached `output/tqqq_lev_etf_history.parquet`, 2010-02→2026-06,
sleeve=1.0, off-days→0%):

| Position gate (skip TQQQ days < -0.5%) | CAGR | Sharpe | MaxDD |
|---|---:|---:|---:|
| TQQQ buy & hold | 42.82% | 0.89 | -81.66% |
| **Same-day gate (engine behavior)** | **3200.37%** | **9.71** | **-1.09%** |
| **Lagged 1d gate (tradeable)** | **19.75%** | **0.64** | **-72.62%** |

The threshold sweep reproduces the V12→V16 promotion pattern exactly: same-day tightening
(-2%→-0.5%) monotonically "improves" CAGR 2016%→3200%, while the lagged version is flat
to worse. Every "Pareto-superior" promotion was harvesting more of the artifact. The
tradeable gate is **worse than doing nothing** (consistent with slight daily mean-reversion:
selling after a down day misses the bounce).

## Finding F2 (CRITICAL): all overlay gates apply day-t signals to day-t returns

Same function, same pattern, no shifts:

- VIX mask: `vix_aligned < lev_vix_max` (line ~1425) — `vix_aligned = vix.reindex(...).ffill()` (line 1115), no lag.
- VIX velocity: `(vix - vix.shift(N))/N` evaluated **at t** (lines ~1179, 1188) — includes day-t VIX.
- VVIX gate (lines ~1210–1215), SKEW, yield-curve, credit-spread gates — same.
- Adaptive sleeve sizing (lines ~1435–1442) — scales exposure using day-t velocity.
- TQQQ momentum gate v21B (lines ~1376–1385) — day-t price vs MA includes day-t return.
- Graduated cash buffer `cash_w` — built from same-day VIX (affects V3/V4 numbers too, smaller magnitude at 1× beta).

The same-day VIX gate's edge concentrates on exactly the days that matter: VIX crosses the
threshold *on* crash days, so the engine exits TQQQ the morning of every crash it couldn't
have foreseen. That is the entire source of the "GFC MaxDD -0.21%, COVID -0.61%, 2022 -0.95%"
claims. Isolated quantification (same setup):

| Gate stack on TQQQ sleeve=1.0 | Same-day (engine) | Lagged 1d (tradeable) |
|---|---|---|
| VIX<18 | 125.70% / 2.87 / -22.87% | 16.12% / 0.63 / -59.33% |
| V10 stack (VIX<18 + 3d/7d velocity<0.3) | 202.43% / 4.53 / -12.96% | 17.29% / 0.72 / -39.78% |
| V16 full stack (+ position gate) | 383.97% / 7.48 / -0.86% | 19.88% / 0.91 / -39.93% |

(format: CAGR / Sharpe / MaxDD)

**Every tradeable variant underperforms TQQQ buy-and-hold on CAGR.** What survives lagging
is a genuine but modest *risk* improvement (MaxDD -40% vs -82%) — a defensive overlay, not
a return engine. Note: these isolations use sleeve=1.0 with 0% off-days; the production
config blends with the V5 equity return at sleeve≤0.92, so the engine re-run (T2.1) is the
definitive measurement — but the direction and rough magnitude are not in doubt.

## Finding F3 (HIGH): zero transaction costs on sleeve flips

Line ~1456: slippage is charged only on `trigger` transitions (the cash-buffer trigger).
The TQQQ sleeve flipping between 0 and 0.92 of the portfolio — the position gate alone
fires on ~36% of TQQQ days, plus daily VIX/velocity flips and continuous adaptive-sleeve
resizing — incurs **no cost at all**. At realistic spread+slippage this is multiple
percentage points of annual drag at these flip frequencies.

## Finding F4 (HIGH): sequential selection overfitting; every window is burned

exp_v5→v25 each grid-searched dozens-to-hundreds of configs and selected winners on the
same windows (30yr, W6, W3, post-2010, pre_covid), then "validated" on those same windows
with the same engine — so validators reproduced the bug along with the numbers. The
compound search space across the chain is enormous; no untouched holdout remains.
`backtest_stats.deflated_sharpe` and `_add_dsr_pbo` exist in the codebase but the exp_v*
frontier scripts don't gate on them.

## Finding F5 (notes)

- `compute_metrics` Sharpe omits the risk-free leg (minor inflation; cash-heavy years flatter).
- Terminal-value framing ($803.7T) ignores capacity; never quote it.
- Gates silently no-op on data-fetch failure (`.fillna(True)` + silent skip) — this already
  produced exp_v19/v20 no-op experiments; configs can silently differ between runs.
- The V5 trade engine itself (BUY/SELL fills, slippage per trade) was separately
  cost-validated (exp realism, 2026-05-19) and is the credible part. Its same-bar
  decision-at-close convention should still be confirmed (T2.4), and trend_override /
  per-ticker momentum (V5) use day-t closes for day-t decisions — borderline-feasible
  (MOC-style) but worth measuring with a 1-day lag variant.

## What is real vs artifact

| Layer | Status |
|---|---|
| V2 13F inst_score BUY/SELL engine (Sharpe ~1.67 W6, cost-validated) | **Real** — keep |
| V-recovery rule, per-account routing | Real (trade-engine level) |
| V4 graduated VIX cash buffer (30yr Sharpe ~1.4 claim) | Probably survives weakened — re-test lagged (T2.2) |
| V5 trend override + per-ticker momentum (+0.37pp) | Marginal — re-test lagged |
| **V6–V16 leveraged sleeve chain (everything above ~7% → 113.88% CAGR)** | **Artifact — invalid** |
| ML per-ticker GBMs | Display-only since 2026-05-20; unaffected; leave retired |

---

# Remediation plan (for the executing agent)

Work top to bottom. The repo venv is **Windows**: `.venv/Scripts/python.exe` (not
`.venv/bin/python`); write throwaway scripts inside the repo dir, not /tmp. Test suite:
`.venv/Scripts/python.exe -m pytest tests/ -x -q` (~1463 tests). Never add Co-Authored-By
to commits.

## Phase 1 — Fix the engine (`strategy_backtest.py`)

**T1.1 — Lag all overlay signals.** Add `overlay_signal_lag_days: int = 1` to
`BacktestConfig`. In `_apply_cash_buffer_overlay`, after each gate/weight series is
computed (`vix_aligned`-derived masks, velocity, vvix/skew/yc/cs gates, `position_loss_scale`,
`tqqq_mom_ok`, `adaptive_sleeve`, `cash_w`, `trigger`), apply `.shift(lag)` **once at a
single choke point** before any series touches day-t returns (cleanest: compute every
boolean/float signal series, then shift them all together; fill leading NaNs with the
no-leverage/no-cash defaults). `lag=0` must reproduce current behavior bit-for-bit
(back-compat for comparison runs). Semantics: decide at close t-1, hold day t.

**T1.2 — Charge costs on sleeve and cash-weight turnover.** Compute the effective TQQQ
weight series `w_t` (sleeve × adaptive scale × gates) and effective cash weight; charge
`(|w_t − w_{t−1}| + |cash_t − cash_{t−1}|) × slippage_bps_per_side/1e4` per day against
`new_ret` (replaces the trigger-transition-only charge). Use the existing 3bps default.

**T1.3 — Sharpe with risk-free.** Subtract aligned BIL (or flat 2%) daily return in
`compute_metrics`' Sharpe/Sortino numerator; report as `sharpe` (keep `sharpe_raw` if
useful for old-number comparison).

**T1.4 — Strict data mode.** `strict_data: bool` config; when True, any gate-input fetch
failure raises instead of silently skipping the gate. Default True in experiment scripts.

Add regression tests: (a) lag=0 reproduces a frozen V16 NAV fixture; (b) lag=1 on a
synthetic series where day-t gating would be profitable confirms the shift; (c) turnover
cost > 0 when sleeve flips.

## Phase 2 — Re-measure and correct the record

**T2.1 — Truth table.** Re-run the promoted config hashes V5 (eb894b48), V6 (7657c2ac),
V7 (94f4559d), V8 (81fb7517), V9 (031cdd29), V10 (29f8758b), V11 (991b25cd), V12 (771a849a),
V13 (03edda0e), V14 (090ae621), V15 (08d6c982), V16 (6ffd6654) with `lag=1` + flip costs on
the standard windows (30yr, post-2010, W6, W3, pre_covid). One table: old vs corrected
CAGR/Sharpe/MaxDD. Write `output/vseries_corrected_2026-06.md`.

**T2.2 — Re-test V2/V3/V4 lagged.** Confirm the sober layers survive (expect small
degradation). If V4-lagged still beats V3-lagged on the exp158 OOS windows, keep graduated.

**T2.3 — Correct the docs and defaults.** In CLAUDE.md: collapse the V6–V16 promotion
sections into a single "V6–V16 INVALIDATED (look-ahead audit 2026-06-11)" note pointing
here, and restate production defaults. Set `BacktestConfig` defaults to the best
*corrected* config (expected: V5 + lagged graduated buffer; leverage only if it survives
T2.1 honestly). Update `signal_dashboard.py` strategy-version card and any V16 numbers.
Commit with plain message.

**T2.4 — Fill-timing audit of the V5 trade engine.** Verify BUY/SELL signal→fill timing
(decision inputs vs fill bar). Measure a t+1-open-fill variant; document the convention
and the delta in the same report.

## Phase 3 — Honest improvement levers (ranked)

**T3.1 — Vol-targeted leverage sleeve (replaces the binary gate family).** Lagged:
`w_t = min(w_cap, target_vol / realized_vol(t−1, 20d))` applied to a TQQQ/SSO sleeve, all
costs on. One parameter pair (target, cap). This is the literature-supported version of
what the VIX gates were pretending to do (vol-managed portfolios — Moreira & Muir 2017);
expect modest, real Sharpe improvement and large MaxDD improvement vs B&H — think Sharpe
~1.0–1.3, not 4+.

**T3.2 — Promotion protocol (mandatory for all future levers).** A lever ships only if:
(1) signals lagged ≥1d, all costs on; (2) walk-forward across ≥3 non-overlapping segments
with the config frozen per segment; (3) `deflated_sharpe` > 0 with `n_trials` = total
configs tried in the lever's family (the infra already exists — wire `_add_dsr_pbo` into
the frontier scripts and record `n_trials` honestly); (4) survives on a pseudo-OOS asset
(QLD/SSO/UPRO swap); (5) final gate: untouched holdout = live paper-tracking ≥1 month
(daily signals are already logged — `output/signals_*.json`).

**T3.3 — Live shadow tracking of overlay decisions.** Log the daily would-be sleeve
weight + gate states at signal time (before the close), so live decisions are timestamped
and immune to revision. Compare realized vs backtest monthly; extend `drift_detector.py`
to cover the sleeve.

**T3.4 — 13F layer (the real alpha) incremental work.** Only after the above: refresh
institutional weights on schedule, monitor the 5 per-ticker threshold overrides (exp167)
for decay, and keep ML retired per exp70. Free-data ceiling stands (memory: lift must come
from free alt-data + signal engineering, not more OHLCV tuning).

## Acceptance criteria

1. `lag=0` reproduces old V16 numbers; `lag=1` truth table published with all 12 hashes.
2. Engine changes covered by the three regression tests; full suite green.
3. CLAUDE.md, dashboard, and `BacktestConfig` defaults reflect corrected numbers; no doc
   anywhere still presents V6–V16 figures as valid.
4. Promotion protocol (T3.2) written into CLAUDE.md as a hard rule.
5. Verify line (pytest result) in the completion note.

---

*Audit: CEO session, 2026-06-11. Code evidence: `strategy_backtest.py` `_apply_cash_buffer_overlay`
(lines ~1115–1463). Quantifications run against `output/tqqq_lev_etf_history.parquet` + yfinance ^VIX.*
