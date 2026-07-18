# pocket-quant — Complete Recommendation Logic Spec

This document is the source-of-truth for **how the system makes BUY/SELL decisions**. Written so another AI / human reviewer can audit the logic.

Date: 2026-05-05
Codebase: github.com/earosenfeld/pocket-quant

> **V4 update (2026-05-28):** Several mechanics below are pre-V4 and partially superseded —
> read them as historical design rationale, with `CLAUDE.md` + `output/SESSION_SUMMARY_2026-05-28.md`
> as the current source of truth. Changes since this doc was written: (1) **ML is fully retired
> from both BUY and SELL gates** (exp70, 2026-05-20) — it is display/informational only, no longer
> a layered input. (2) **BUY gate is `inst_score > 0.03`** (+ 5 OOS-validated per-ticker overrides,
> exp167), not the multi-factor ≥2-align rule. (3) **Active SELL gates: trailing-stop TRIGGERED |
> inst EXIT | composite < 40.** (4) Production adds the **V4 graduated 5-band VIX cash-buffer**
> overlay (promoted 2026-05-27). The multi-factor composite below still ranks candidates but is not
> a hard BUY gate.

> **2026-07 update:** (1) `inst_score_lookup.py` now uses the true SEC `filingDate` for
> visibility timing instead of assuming `reportDate + 45 days` — a residual look-ahead
> the 2026-06-11 audit missed. (2) A live-vs-backtest divergence sweep (2026-07-07) found
> and fixed 15 places where the live BUY/SELL path had drifted from `strategy_backtest.py`
> (stale-13F-cache detection, removal of a zombie confidence gate and a tautological
> risk/reward gate from §5/§6 below, flat position sizing, retired-ML leftovers purged
> from ranking/sizing). See `README.md` and `docs/inst_score_mechanism_study.md` for detail.

---

## 1. PHILOSOPHY

We do NOT trust any single signal. The system layers **5 independent inputs** and only acts when ≥2 align. ML directional predictions are 45-55% accurate alone (no edge), so we treat them as one input among many.

Three questions every recommendation must answer:
1. Does the underlying stock pass quality / valuation thresholds? *(multi-factor)*
2. Are informed players (Buffett, Dalio, Renaissance, Congress) buying or selling? *(institutional + political)*
3. Does the technical setup confirm? *(RSI, momentum, trailing stops)*

A buy needs YES on #1 + #2 minimum. A sell needs YES on #1 + #3 (or just trailing stop trigger + earnings clearance).

---

## 2. MULTI-FACTOR SCORING (`multi_factor.py`)

Every ticker gets a **composite score 0-100** from 5 weighted factors:

```
composite = (smart_money × 0.50) + (quality × 0.25) + (momentum × 0.15) +
            (value × 0.10) + (earnings_quality × 0.00)
```

Weights updated 2026-05-13 per exp22b PIT panel (commit 166afc9): IC_4w 0.072 → 0.097 (p=0.001). Earnings quality dropped to 0 as PIT analysis showed its IC collapsed to 0.004.

### Factor 1: Smart Money (50% weight)
Combines 3 sub-signals:
```
smart_money = (institutional_13F × 0.60) +
              (congressional_flow × 0.25) +
              (analyst_consensus × 0.15)
```

- **institutional_13F**: weighted score from how the 12 tracked filers are positioning (see §3)
- **congressional_flow**: aggregate net dollars from Congress STOCK Act disclosures (90d window)
- **analyst_consensus**: yfinance recommendationMean → 0-100 (1=strong buy, 5=strong sell, scaled)

### Factor 2: Quality (25% weight)
- ROE (return on equity) → score
- Debt-to-equity → score
- Operating margin → score

### Factor 3: Momentum (15% weight)
```
momentum = (200_day_MA × 0.30) + (21d_return × 0.20) + (63d_return × 0.20) +
           (RSI × 0.15) + (sector_relative × 0.15)
```
- 200MA: % above/below 200-day moving average
- 21d/63d return: vs SPY benchmark
- RSI: oversold (<30) = bonus, overbought (>70) = penalty
- sector_relative: ticker vs its GICS sector ETF

### Factor 4: Value (10% weight)
```
value = (P/E × 0.35) + (PEG × 0.30) + (EV/EBITDA × 0.20) + (P/B × 0.15)
```
Lower P/E (<20) → higher score. PEG <1 → highest score. P/B <3 → bonus.

### Factor 5: Earnings Quality (0% weight)
- Revenue YoY growth
- Earnings YoY growth
- Days until next earnings (penalty if <7 days = high event risk)
- *Weight zeroed 2026-05-13: PIT panel (exp22b) showed IC collapsed to 0.004 — no predictive value.*

### Conviction tiers
- **Composite ≥ 65** = HIGH conviction
- **Composite 50-64** = MEDIUM conviction
- **Composite < 50** = LOW conviction (avoid)

### Backtested
- 19 HIGH conviction names + 63 MEDIUM as of 2026-05-04
- Multi-factor beats single-factor screens (per academic consensus, Asness/Frazzini)

---

## 3. INSTITUTIONAL WEIGHTS (`sec_monitor.py`)

Twelve 13F filers tracked. **Weights are evidence-based** per `institutional_backtest.py` (90-day forward returns of each filer's NEW + INCREASED positions vs SPY). Rebalanced 2026-05-10 from deep-history calibration (~10yr / up to 40 quarterly filings per institution). Prior single-quarter estimates overturned most earlier calls.

| Filer | Weight | Validated edge | Status |
|---|---|---|---|
| Scion (Burry) | **0.28** | +2.2pp / 26q / 75 buys | ✅ REVERSED — was -7.7pp on single quarter (noise) |
| Renaissance | **0.24** | +1.6pp / 23q / 1635 buys | ✅ CONFIRMED POSITIVE |
| Bridgewater (Dalio) | **0.20** | +0.7pp / 38q / 1869 buys (largest sample) | ✅ small but consistent |
| Berkshire (Buffett) | **0.09** | -0.3pp / 22q / 74 buys | ⚠️ REDUCED — +11pp was single-quarter noise |
| Pershing (Ackman) | 0.03 | +0.4pp / 22q / 28 buys | ⚪ n=28 too small to validate |
| Icahn | 0.03 | +5.7pp / 14q / 17 buys | ⚪ n=17 too small (tempting but unreliable) |
| Soros | 0.03 | -1.1pp / 38q / 567 buys | 🔴 small persistent negative (flagged `*`) |
| ARK (Wood) | 0.03 | no usable data | ⚪ |
| BlackRock | 0.03 | +2.1pp / 2q / 113 buys | ⚪ too few quarters |
| Vanguard | 0.03 | -0.2pp / 2q / 87 buys | ⚪ too few quarters |
| Appaloosa (Tepper) | 0.01 | CIK 404 — no data | ⚪ |
| Third Point (Loeb) | **0.00** | -1.8pp / 37q / 177 buys | 🔴 DROPPED — persistent negative (flagged `*`) |

### Per-ticker scoring
For each ticker, compute weighted score across institutions:
```
ticker_score = Σ (institution_weight × direction_score)
```
where direction_score:
- NEW position (0 → positive): +1.0
- INCREASED >10%: +0.5
- HELD stable: +0.1
- DECREASED >10%: -0.5
- EXITED entirely: -1.0

### Negative-edge institutions
Soros and Third Point (Loeb) buys are tracked but **flagged with `*` in rationale** because deep-history backtest shows persistent underperformance. Burry was removed from this set after the 2026-05-10 rebalance revealed the prior -7.7pp was a single-quarter artifact; 26 quarters of deep history show +2.2pp positive edge.

---

## 4. CRASH RISK SCORING (`market_health.py`)

12 macro indicators, each scored 0-100 (higher = more crash risk), weighted:

| Indicator | Weight | Source |
|---|---|---|
| Buffett Indicator (mkt cap / GDP) | **0.13** | yfinance ^W5000 / FRED GDP |
| Geopolitical Policy Uncertainty (EPU) | **0.11** | FRED USEPUINDXD |
| Fed Net Liquidity (Druckenmiller) | **0.11** | FRED WALCL - WTREGEN - RRPONTSYD |
| Yield Curve 10y-3m | **0.11** | FRED T10Y3M |
| Real 10y TIPS Yield | 0.10 | FRED DFII10 |
| HY Credit Spread (BofA) | 0.09 | FRED BAMLH0A0HYM2 |
| Credit Card Delinquency | 0.08 | FRED DRCCLACBS |
| Margin Debt | 0.07 | FRED BOGZ1FL663067003Q |
| Initial Jobless Claims | 0.06 | FRED ICSA |
| Sahm Rule (recession trigger) | 0.05 | FRED SAHMREALTIME |
| Auto Loan Delinquency (Burry-style) | 0.05 | FRED DRALACBN |
| MOVE Index (bond vol) | 0.04 | yfinance ^MOVE |

**Total: 1.00** = market crash score

### Final crash risk blend
```
crash_risk = (market × 0.75) + (institutional × 0.20) + (congressional × 0.05)
```

### Bands
- **0-30**: LOW (deploy aggressively)
- **30-50**: MODERATE (normal cadence)
- **50-70**: ELEVATED (reduce position sizes, build hedges)
- **70-85**: HIGH (Buffett/Burry-style caution)
- **85-100**: CRITICAL (defensive only)

### Bubble Risk subsystem
Separate from crash risk, fires when ALL 3 conditions:
1. VIX < 16 (complacency)
2. Tech leading SPY by +5%+ over 20 days
3. ARKK rising (speculative appetite)

---

## 5. BUY (DCA) FILTER

**Promoted 2026-05-13** (exp8/exp11 winner config — Sharpe 1.67, CAGR 23.6%, beats SPY in 6/6 historical windows).

A ticker is recommended for BUY only if **ALL** are true:

1. ✅ **In account watchlist** (`accounts.<X>.tickers` in universe.yaml)
2. ✅ **Institutional sentiment > +0.03** (`inst_score > 0.03` — active buying signal from 13F deep-history data). This is the primary BUY gate. Composite score is used as a ranker (top-composite positions preferred) but is not a hard gate.
3. ✅ **Crash risk < 65** (no buying in critical regime)
4. ✅ **No earnings ≤7 days** (event risk too high)
5. ✅ **Not over-concentrated**: factor exposure <30% in target factor
6. ✅ **Not in `conviction_holds`** with explicit "no add" rule

**ML is no longer a BUY condition.** ML BUY hit rate was 47.7% (structural noise per `signal_backtest.py` and RESEARCH.md §2). ML stays in the **SELL path** (54% hit rate — real edge) and in the dashboard for display. To re-enable ML in BUY path: set `enable_ml_confirm=True` in `BacktestConfig` or restore `ml_buy_signal` gate in `runner.py`.

### V-Recovery mode override (active by default, exp26 promoted 2026-05-13)

When SPY drops ≥5% from its recent peak, the strategy enters **recovery mode** for 30 calendar days. During recovery:
- `inst_score` threshold drops from **0.03 → 0.02** (captures more bounce candidates)
- Position size increases from **0.08 → 0.12** (larger allocation per name)
- Crash filter is **bypassed** (recovery-regime buys execute even at elevated crash score)
- VIX condition is disabled (`recovery_trigger_vix_delta_5d = -999`) — SPY-DD alone triggers

This rule added **+0.640 aggregate alpha** on W2+W3 windows (2017-2020, 2019-2022) vs no-recovery baseline, with W6 (2022-2025) stable (+0.010 delta). Knobs: `BacktestConfig.enable_recovery_mode`, `recovery_trigger_spy_dd`, `recovery_duration_days`, `recovery_inst_threshold`, `recovery_position_size_pct`, `recovery_bypass_crash_filter`. See `output/exp26_findings.md`.

### Sizing (`deployment_plan.py`)
```
suggested_dollars = (monthly_dca_target × allocation_factor) ÷ n_buys
```
Where `allocation_factor` is inverse-volatility:
```
allocation_factor = 1 / annualized_volatility
```
Hard cap: **40% of monthly budget per single ticker** (no position larger than this).

---

## 6. SELL TRIAGE FILTER

A ticker is recommended for SELL only if **ALL** are true:

1. ✅ **Currently in `current_holdings`** (the SELL guard — never recommends shorting)
2. ✅ **Not in `conviction_holds`** (INTC, POET protected)
3. ✅ **At least ONE of**:
   - ML signal = SELL with confidence ≥ MEDIUM
   - Trailing stop triggered (see §7)
   - Institutional EXIT signal (key filer dropped position entirely)
   - Multi-factor composite < 40 (poor across all factors)
4. ⚠️ **Soft caveat if earnings ≤7 days**: discount the ML signal (don't sell into earnings)

### Backtest evidence
- **SELL signals**: 54% hit rate (real edge per `signal_backtest.py`)
- **BUY signals**: 47.7% hit rate (essentially noise, hence stricter filter above)

---

## 7. TRAILING STOPS (`trailing_stops.py`)

Per-position **vol-adjusted trailing stop**. Trail width auto-tunes by volatility category:

| Category | Examples | Trail width |
|---|---|---|
| Low-vol mega-cap | KO, PG, SCHD | 10-13% |
| Standard large-cap | MSFT, GOOGL, JNJ | 16% |
| Aggressive mega-cap | NVDA, AVGO, TSLA | 20% |
| Speculative growth | PLTR, POET, RIVN | 25-30% |

### Status definitions
- **TRIGGERED**: current price < (peak × (1 - trail_width))
- **WATCH**: within 3% of trigger
- **SAFE**: more than 3% above trigger

### Drawdown alerts (`drawdown_alerts.py`)
Independent of trailing stops. Flags positions with:
- **MAJOR**: -20%+ from 90-day high
- **MODERATE**: -10%+ in 7 days
- **NOTABLE**: -5%+ today

---

## 8. ALLOCATION FRAMEWORK (`allocation_framework.py`)

By account risk tolerance:

| Risk | Equity | Bonds | Hedge | Cash |
|---|---|---|---|---|
| Aggressive (Roth, taxable brokerage) | 75% | 5% | 5% | 15% |
| Moderate (Rollover IRA) | 60% | 25% | 10% | 5% |
| Conservative (Inherited IRA) | 35% | 50% | 10% | 5% |

Adjusted by crash risk band:
- LOW (0-30): equity +10%
- MODERATE (30-50): default
- ELEVATED (50-70): equity -10%, hedge +5%, cash +5%
- HIGH (70+): equity -20%, hedge +10%, cash +10%

### ETF library category-diversity rule
Top 3 picks per account MUST include:
- 1 bond ETF
- 1 broad equity ETF
- 1 gold ETF

(Prevents the system from recommending 3 bonds back-to-back.)

---

## 9. CONVICTION HOLDS (NEW, 2026-05-05)

User-designated stocks the system **refuses to recommend selling**. Each operator defines their own in `universe.yaml::conviction_holds`. Illustrative schema (not real positions):

| Ticker | Thesis | Invalidation |
|---|---|---|
| EXMP1 | AI/foundry play | sustained price < floor OR foundry loses major customer |
| EXMP2 | Photonics for AI data centers | sustained price < floor OR cash burn > 18mo runway |

Stored in `universe.yaml::conviction_holds`. Action checklist + per-account view skip these.

---

## 10. CRASH THESIS (NEW, 2026-05-05)

After second-opinion analysis, the system shifted from "recession-style" to "stagflation-style" crash hedging:

```
Primary trigger: Middle East war / Hormuz oil disruption
  → oil $100-125
  → inflation reaccelerates (energy passthrough)
  → Fed paralyzed (can't cut)
  → expensive AI market reprices
```

### Hedge basket (recession vs stagflation differ!)

**Recession crash** (Fed cuts):
- ✅ Long Treasuries (TLT, EDV)
- ✅ Gold modest
- ✅ Cash holds value

**Stagflation crash** (Fed paralyzed):
- ❌ Long Treasuries LOSE (rates can't fall)
- ✅ Gold WINS BIG (1970s precedent)
- ✅ Energy stocks
- ✅ TIPS (inflation-protected)
- ✅ Cash holds value

Current allocation favors stagflation hedges (gold + TIPS + energy + cash) over long bonds.

### Monitor triggers
- WTI oil > $100 sustained 1 week → escalate
- WTI > $125 → crash score → 75+
- VIX > 22 → complacency cracking
- HY credit spreads > 5% → stress
- Sahm Rule fires → recession confirmed

---

## 11. ACTION CHECKLIST PRIORITIES (`signal_dashboard.py`)

When user opens dashboard, items appear ranked by priority:

1. **🚨 BROKEN THESIS** — trailing stop TRIGGERED + price >20% below peak
2. **🔻 ML TRIAGE** — held + ML SELL signal (ignored if conviction_hold)
3. **🛡️ FOUNDATIONAL HEDGE** — 0% bonds in moderate IRA, 0% gold in moderate+
4. **⚖️ CONCENTRATION REDUCE** — single position >25% of account
5. **💵 CASH OPTIMIZATION** — HYSA →BIL (state-tax-exempt arbitrage)
6. **💎 ASSET LOCATION** — high-growth in Roth, bonds in IRA, indexes in taxable

Each item = explicit ticker + qty + account + reason.

---

## 12. ASSET LOCATION RULES (`asset_location.py`)

Tax-aware placement:

| Asset type | Best account | Tax reasoning |
|---|---|---|
| High-growth stocks (NVDA, MU) | **Roth IRA** | Tax-free compounding |
| Bonds (BND, TLT, EDV) | **Trad/Rollover IRA** | Interest = ordinary income otherwise |
| Gold (GLDM) | **Trad/Rollover IRA** | Avoids 28% collectible tax |
| REITs | **Trad/Rollover IRA** | Distributions = ordinary income |
| Broad index (VTI, VOO) | **Brokerage or IRA** | Tax-efficient either way |
| Tax-loss harvest candidates | **Brokerage** (taxable) | Can't harvest losses in IRA |
| Conservative income (forced timeline) | **Inherited IRA** | Capital preservation > growth |

Per Morningstar 2024 research: proper asset location adds ~30bps/yr ($112k on $1M over 30-year retirement horizon) at zero added risk.

---

## 13. INHERITED IRA RULES (special)

**10-year rule applies** (inherited 2021, dad pre-RBD at 66):
- Must drain by Dec 31, 2031
- NO annual RMD required (because owner died before RBD)
- Withdrawals taxed as ordinary income

Strategy:
- Spread withdrawals over remaining years
- Take more in low-income years
- Time withdrawals against capital-loss harvests
- Glidepath more conservative each year

---

## 14. ORDER PLACEMENT GUARDRAILS (`schwab_client.py`)

Defense-in-depth before any live submission:

1. **DRY RUN default** (every order starts as preview)
2. **LIMIT-only by default** (refuses MARKET unless `allow_oversize=True`)
3. **Hard caps**: $5k/order, 100 sh/order, $20k/day, 20 orders/day
4. **Limit price tolerance**: rejects if limit >2% off market mid (catches typos)
5. **Type-to-confirm**: live submission requires typing the ticker symbol
6. **Fillability check**: shows whether limit will fill instantly vs sit on the book
7. **After-hours warning**: warns Schwab API auto-cancels most after-hours equity orders
8. **Exact-submission preview**: shows literal `account_hash` + `symbol` + `qty` + `action` + `limit_price` + `duration` + `session` that get passed to `place_equity_order()` — single source of truth

---

## 15. DATA SOURCES (all free)

| Source | Use | Refresh |
|---|---|---|
| **yfinance** | Prices, VIX, ETFs, MOVE, Wilshire 5000 | live + 60s cache in dashboard |
| **FRED CSV** | 12 macro indicators | 24h cache |
| **SEC EDGAR** | 13F filings (12 institutions) | 30-day cache, refreshed on demand |
| **QuiverQuant** | Congressional STOCK Act trades | 24h cache |
| **Schwab Trader API** | Holdings, cost basis, order placement | live + 60s cache |

---

## 16. WHAT'S TESTED vs ASSUMED
<!-- Last refreshed 2026-05-14 -->

### ✅ Backtested (research-validated)
- **Multi-factor scoring beats single-factor** (per Asness, Frazzini, et al)
- **SELL signals (RSI-based) have 54% hit rate** vs SPY (`signal_backtest.py`)
- **BUY signals (RSI-based) have 47.7% hit rate** vs SPY — essentially noise
- **Institutional edges (deep-history, ~10yr / up to 40 quarterly filings per institution, refit 2026-05-10):**
  - Renaissance +1.6pp (23q / 1635 buys) — confirmed positive edge, weight raised
  - Bridgewater / Dalio +0.7pp (38q / 1869 buys) — largest sample, small positive
  - Burry / Scion +2.2pp (26q / 75 buys) — **REVERSED** from single-quarter -7.7pp (was noise)
  - Buffett / Berkshire -0.3pp (22q / 74 buys) — no edge; prior +11pp was a single-quarter aberration
  - Third Point / Loeb -1.8pp (37q / 177 buys) — persistent small negative; weight dropped to 0.00
  - *Prior single-quarter estimates (Buffett +11pp, Dalio +4pp, Renaissance +3.6pp, Burry -7.7pp, Loeb -18.3pp) were each from one quarter — superseded by the deep-history pool.*
- **Asset location ~30bps/yr** alpha (Morningstar 2024)

### ⚠️ Assumed but not formally backtested
- 12-indicator crash risk weighting (heuristic, not optimized)
- Trailing stop volatility tiers (heuristic)
- Multi-factor weights (30/20/20/15/15) — based on academic consensus, not custom-fit
- Stagflation thesis (qualitative judgment, not historical regression)
- Conviction hold protection rules (user judgment)

### ❌ Known weaknesses
- ML ensemble accuracy ~55% — barely above coin flip
- Multi-factor scoring depends on yfinance fundamentals which can lag
- Political data updates daily but is sampled (1000 trades cap)
- 13F has 45-day reporting delay (Q1 2026 not yet visible as of 2026-05-05)
- BlackRock CIK has filing irregularities (some quarters missing)
- Tepper / Wood (ARK) tracking unreliable

---

## 17. EXAMPLE OUTPUT SHAPE (illustrative)

The system emits per-account recommendations of the following shape. The example
below is **synthetic** — it shows the *structure* of a daily recommendation set, not
any real portfolio. Concrete tickers, share counts, and dollar amounts are computed
from the operator's own `universe.yaml` holdings and live prices.

### Sells (smart-money exit + stop triggers)
- **EXMP_A** — institution exited, trailing stop triggered, partial trim
- **EXMP_B** — trailing stop triggered, half-trim

### Holds (smart money confirms)
- **EXMP_C** — multiple tracked institutions own; hold through noise
- **EXMP_D** — conviction hold; below 13F coverage threshold

### Tax-advantaged account buys (hedge-tilted stagflation basket)
- Broad-market ETF (e.g. VTI) — largest weight
- TIPS ETF (e.g. VTIP) — inflation hedge
- Gold ETF (e.g. GLDM) — stagflation hedge
- Mega-cap quality (e.g. GOOGL) — institution-validated
- Energy ETF (e.g. XLE) — oil-shock hedge
- T-bill ETF (e.g. BIL) — cash cushion

### Taxable / IRA rebalances
- Per-account category-diverse rebalance (1 bond + 1 equity + 1 gold in top picks),
  drawdown-tiered by crash-risk band per Section 8.

---

## 18. OPEN QUESTIONS FOR REVIEW

A reviewer should examine:

1. **Are the 12 institutional weights correctly calibrated?** Backtest shows 3 winners + 2 losers + 7 untested. Maybe drop untested filers entirely?

2. **Should multi-factor be re-weighted given current regime?** 30% smart money may overweight in late-cycle when even informed players are wrong.

3. **Crash risk components missing**: no commodity stress index, no real estate weakness, no consumer confidence. Should be added?

4. **Stagflation hedge bet**: are we over-allocating to gold/TIPS based on qualitative geopolitical analysis? What if war de-escalates?

5. **Trailing stop widths**: vol-tiers are heuristic. Could be optimized with backtest data per asset class.

6. **Multi-factor "Earnings" sub-score (15%)**: subtracts when earnings <7 days away. Is this too conservative? Some stocks have catalysts ON earnings.

7. **Conviction holds**: completely override system. Should there be a maximum portfolio % protected this way?

8. **Asset location**: enforced via prioritized recommendations but not enforced in trade gating. Should we add a hard-stop ("don't recommend bonds in Roth")?

9. **Inherited IRA glidepath**: aggressive in year 5, conservative in year 9. What's the optimal glide curve?

10. **Order safety**: 8 guardrails for live orders. Are any redundant? Are any missing?

---

## END OF SPEC

Most relevant modules: `multi_factor.py`, `sec_monitor.py`, `market_health.py`, `political_tracker.py`, `signal_dashboard.py`, `schwab_client.py`, `crash_playbook.py`, `trailing_stops.py`, `allocation_framework.py`.
