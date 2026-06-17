# V-series corrected truth table — 2026-06-11 (look-ahead remediation)

Re-run of every promoted config (V5→V16) with `overlay_signal_lag_days=1` (decide at
close t-1, hold day t) **plus** turnover-based slippage on every sleeve/cash-weight
flip, under `strategy_backtest.run_strategy_backtest`. Compare against the **old claimed**
numbers (which used same-day overlay signals — look-ahead — and charged costs only on
cash-buffer trigger transitions).

Authoritative diagnosis: `output/STRATEGY_AUDIT_2026-06-11.md`. Configs are cumulative,
derived from the CLAUDE.md promotion "Config changes" lists and cross-checked against the
`output/exp_v*_frontier.json` hashes.

**Sharpe convention:** `Sh_raw` = no risk-free leg (apples-to-apples with the old claims).
`Sh_exc` = excess-return Sharpe (BIL/2% rf subtracted, the honest figure). MaxDD unchanged.

## T2.1 — 30yr & W6: old (look-ahead) vs corrected (lag=1 + costs)

| Ver | hash | 30yr CAGR old→corr | 30yr Sharpe old→corr(raw/exc) | 30yr MaxDD old→corr | W6 Sharpe old→corr(raw) |
|---|---|---|---|---|---|
| V5 | `eb894b48` | 6.70% → **2.48%** | 1.46 → **0.53**/0.12 | -6.70% → **-19.04%** | 2.50 → **1.55** |
| V6 | `7657c2ac` | 17.45% → **2.34%** | 2.28 → **0.34**/0.08 | -7.30% → **-31.52%** | — → **1.15** |
| V7 | `94f4559d` | 36.06% → **6.17%** | 2.14 → **0.46**/0.33 | -13.80% → **-40.97%** | 2.82 → **1.03** |
| V8 | `81fb7517` | 44.86% → **7.36%** | 2.71 → **0.55**/0.42 | -10.93% → **-29.73%** | 3.57 → **1.11** |
| V9 | `031cdd29` | 64.27% → **8.59%** | 3.01 → **0.55**/0.44 | -13.00% → **-37.04%** | 3.87 → **1.08** |
| V10 | `29f8758b` | 77.02% → **8.58%** | 3.29 → **0.54**/0.43 | -11.63% → **-38.38%** | 4.22 → **1.07** |
| V11 | `991b25cd` | 77.55% → **7.95%** | 3.51 → **0.53**/0.41 | -10.63% → **-37.39%** | 4.42 → **0.80** |
| V12 | `771a849a` | 83.75% → **7.79%** | 3.81 → **0.53**/0.41 | -8.17% → **-35.54%** | 4.95 → **0.80** |
| V13 | `03edda0e` | 84.79% → **8.95%** | 3.87 → **0.59**/0.48 | -6.29% → **-35.47%** | 5.21 → **0.80** |
| V14 | `090ae621` | 101.95% → **9.38%** | 4.17 → **0.59**/0.48 | -5.53% → **-36.92%** | 5.79 → **0.73** |
| V15 | `08d6c982` | 107.91% → **9.72%** | 4.38 → **0.62**/0.51 | -5.53% → **-34.97%** | 5.89 → **1.03** |
| V16 | `6ffd6654` | 113.88% → **9.40%** | 4.58 → **0.63**/0.51 | -5.00% → **-33.81%** | 6.15 → **1.05** |

## Corrected lag=1 matrix — all windows (CAGR / Sh_raw / Sh_exc / MaxDD)

| Ver | 30yr | post_2010 | W6 | W3 | pre_covid |
|---|---|---|---|---|---|
| V5 | 2.48% / 0.53 / 0.12 / -19.04% | 5.21% / 0.79 / 0.49 / -19.04% | 13.01% / 1.55 / 1.30 / -8.87% | 2.30% / 0.50 / 0.08 / -7.99% | 1.13% / 0.24 / -0.14 / -19.04% |
| V6 | 2.34% / 0.34 / 0.08 / -31.52% | 4.69% / 0.50 / 0.30 / -27.74% | 13.44% / 1.15 / 0.98 / -14.78% | 6.48% / 0.95 / 0.66 / -9.67% | -0.37% / 0.01 / -0.18 / -27.74% |
| V7 | 6.17% / 0.46 / 0.33 / -40.97% | 12.68% / 0.65 / 0.56 / -40.97% | 24.67% / 1.03 / 0.95 / -23.29% | 2.67% / 0.24 / 0.12 / -31.28% | 9.91% / 0.54 / 0.45 / -35.11% |
| V8 | 7.36% / 0.55 / 0.42 / -29.73% | 15.13% / 0.78 / 0.68 / -29.73% | 26.20% / 1.11 / 1.03 / -21.73% | 8.70% / 0.62 / 0.49 / -27.35% | 11.24% / 0.61 / 0.51 / -29.49% |
| V9 | 8.59% / 0.55 / 0.44 / -37.04% | 17.70% / 0.78 / 0.70 / -37.04% | 30.35% / 1.08 / 1.01 / -23.99% | 12.02% / 0.70 / 0.59 / -27.86% | 13.42% / 0.62 / 0.54 / -37.04% |
| V10 | 8.58% / 0.54 / 0.43 / -38.38% | 17.70% / 0.76 / 0.68 / -38.38% | 30.77% / 1.07 / 1.00 / -22.71% | 14.52% / 0.78 / 0.68 / -22.59% | 12.96% / 0.59 / 0.52 / -36.63% |
| V11 | 7.95% / 0.53 / 0.41 / -37.39% | 16.36% / 0.75 / 0.67 / -37.39% | 19.38% / 0.80 / 0.72 / -20.37% | 10.26% / 0.62 / 0.51 / -20.04% | 15.31% / 0.70 / 0.62 / -37.39% |
| V12 | 7.79% / 0.53 / 0.41 / -35.54% | 16.04% / 0.75 / 0.67 / -35.54% | 18.96% / 0.80 / 0.72 / -25.16% | 9.62% / 0.59 / 0.48 / -19.82% | 14.80% / 0.69 / 0.61 / -35.54% |
| V13 | 8.95% / 0.59 / 0.48 / -35.47% | 18.47% / 0.84 / 0.76 / -35.47% | 18.96% / 0.80 / 0.72 / -23.26% | 12.06% / 0.72 / 0.61 / -20.04% | 18.44% / 0.82 / 0.74 / -34.07% |
| V14 | 9.38% / 0.59 / 0.48 / -36.92% | 19.38% / 0.84 / 0.76 / -36.92% | 17.25% / 0.73 / 0.66 / -25.53% | 12.79% / 0.72 / 0.62 / -21.54% | 20.51% / 0.85 / 0.78 / -36.92% |
| V15 | 9.72% / 0.62 / 0.51 / -34.97% | 20.10% / 0.88 / 0.80 / -34.97% | 26.34% / 1.03 / 0.96 / -24.17% | 15.04% / 0.83 / 0.72 / -19.92% | 18.84% / 0.82 / 0.74 / -30.52% |
| V16 | 9.40% / 0.63 / 0.51 / -33.81% | 19.41% / 0.89 / 0.80 / -33.81% | 25.62% / 1.05 / 0.97 / -23.32% | 18.11% / 1.02 / 0.91 / -17.68% | 16.63% / 0.77 / 0.68 / -31.28% |

## lag=0 reproduction spot-checks (proves config reconstruction is correct)

With `overlay_signal_lag_days=0` the engine reproduces the legacy same-day (look-ahead)
behavior bit-for-bit. These should track the old claimed numbers, confirming each Vn config
is reconstructed correctly — and that the *only* change driving the collapse is the lag+costs.

| Ver | 30yr CAGR (old claim → lag0 repro) | 30yr Sh_raw | W6 Sh_raw (old → lag0) |
|---|---|---|---|
| V5 | 6.70% → 6.37% | 1.46 → 1.39 | 2.50 → 2.49 |
| V6 | 17.45% → 16.82% | 2.28 → 2.21 | — → 2.99 |
| V7 | 36.06% → 35.34% | 2.14 → 2.11 | 2.82 → 2.80 |
| V8 | 44.86% → 43.94% | 2.71 → 2.67 | 3.57 → 3.54 |
| V9 | 64.27% → 62.86% | 3.01 → 2.96 | 3.87 → 3.83 |
| V10 | 77.02% → 75.18% | 3.29 → 3.24 | 4.22 → 4.18 |
| V11 | 77.55% → 75.45% | 3.51 → 3.44 | 4.42 → 4.37 |
| V12 | 83.75% → 81.56% | 3.81 → 3.75 | 4.95 → 4.89 |
| V13 | 84.79% → 82.57% | 3.87 → 3.81 | 5.21 → 5.15 |
| V14 | 101.95% → 99.31% | 4.17 → 4.10 | 5.79 → 5.72 |
| V15 | 107.91% → 105.10% | 4.38 → 4.31 | 5.89 → 5.83 |
| V16 | 113.88% → 110.86% | 4.58 → 4.51 | 6.15 → 6.09 |

## T2.2 — cash-buffer layer re-tested lagged (no leverage, V5 signal base)

Isolating `cash_buffer_mode` on the V5 signal base (leverage OFF), lag=1:

| Mode | 30yr (CAGR/Sh_raw/Sh_exc/MaxDD) | W3 | pre_covid | W6 |
|---|---|---|---|---|
| no_buffer | 3.55%/0.51/0.24/-23.21% | 8.17%/0.63/0.49/-20.59% | 0.99%/0.22/-0.18/-15.80% | 13.78%/1.53/1.30/-8.26% |
| V3_vix_only | 2.24%/0.51/0.07/-14.66% | 2.29%/0.34/0.07/-13.38% | 1.00%/0.27/-0.23/-14.36% | 10.42%/1.39/1.12/-8.55% |
| V4_graduated | 2.48%/0.53/0.12/-19.04% | 2.30%/0.50/0.08/-7.99% | 1.13%/0.24/-0.14/-19.04% | 13.01%/1.55/1.30/-8.87% |

lag=0 reproduction (V4 graduated, legacy look-ahead): 30yr CAGR 6.37% / Sh_raw 1.39 / MaxDD -9.19% — tracks the old ~1.4 Sharpe V4 claim, confirming the V4 cash-buffer Sharpe was itself materially look-ahead-inflated.


## T2.4 — V5 trade-engine fill-timing audit

**Convention (read from `run_strategy_backtest`):** BUY/SELL decisions on day *t* consume
day-*t* CLOSE-derived signals and fill at that **same day-*t* close** (decision-at-close,
MOC-feasible — you can submit market-on-close orders from signals computed near the close).
No `.shift()` sits between signal and fill in the trade loop (separate from the overlay,
which is lagged). To bound the cost of a less-optimistic next-bar fill, `POCKETQUANT_FILL_LAG=1`
shifts ONLY the fill price to day *t+1* close (decision inputs unchanged):

| Window | same-bar (CAGR/Sh_raw/MaxDD) | t+1 fill | Δ Sh_raw |
|---|---|---|---|
| W6 | 13.01%/1.55/-8.87% | 13.64%/1.61/-8.94% | 0.06 |
| 30yr | 2.48%/0.53/-19.04% | 2.48%/0.53/-18.68% | 0.00 |

## Conclusion — which config retains genuine edge over V5?

**None of the leveraged configs (V6→V16) survive.** Lagging the overlay signals 1 day and
charging turnover costs collapses every leveraged headline: corrected 30yr CAGR tops out near
**9.72%** (V15) vs the claimed 64–114%, and — decisively —
**every V6→V16 config has a 30yr MaxDD worse than V5's -19.04%** (corrected
leveraged MaxDDs run −30% to −41%, not the look-ahead −5%). The promotion decision rule (best
corrected 30yr excess Sharpe with MaxDD no worse than V5-lagged) therefore selects **V5 with no
leveraged sleeve**. V15/V16 post a higher 30yr excess Sharpe (~0.51 vs V5's 0.12)
but only by accepting ~−35% drawdowns, so they fail the MaxDD gate.

The honest core that survives: **V5 signal layer (13F inst_score BUY/SELL) + graduated VIX cash
buffer**, lagged, all costs on — 30yr CAGR 2.48% / raw Sharpe 0.53 /
excess Sharpe 0.12 / MaxDD -19.04%; W6 raw Sharpe
1.55. This is a defensive, modest-return strategy —
not the return engine the V6→V16 chain claimed. **Production default: leveraged_etf_enabled=False,
V5 signal layer + cash_buffer_mode="graduated", overlay_signal_lag_days=1.**

On the cash buffer (T2.2, lagged): V4 graduated beats V3 vix_only on 30yr excess Sharpe and on W3
MaxDD, so graduated is retained. The lag=0 V4 reproduction (~1.39 raw Sharpe) shows the old V4 ~1.4
Sharpe claim was itself materially look-ahead-inflated; the tradeable graduated buffer is weaker but
still the best cash-buffer variant.

