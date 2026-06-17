# Trading Strategy — Constitutional Doc

> **V4 update (2026-05-28):** Production is now **Strategy V4 — graduated 5-band VIX cash-buffer**
> (promoted 2026-05-27), layered on the V2 13F core and V3 cash overlay. It is a defensive
> drawdown-control overlay (30yr MaxDD -10.6% → -4.7%), not a return-maximizer. The investor
> profile and philosophy below are unchanged; V4 operationalizes §2 rule 3 ("avoid ruin"). For the
> current production state see `CLAUDE.md` and `output/SESSION_SUMMARY_2026-05-28.md`. ML is fully
> retired from BUY and SELL gates (exp70); active SELL gates are trailing-stop / inst-EXIT /
> composite<40. This doc was last substantively reviewed 2026-05-07 (pre-V4).

**Purpose:** The durable WHY behind every decision. Tactical files (TOMORROW_PLAN.md, CRASH_BUYLIST.md) say what to do today. This doc says what's true regardless of regime.

**Cadence:** Review every 90 days. Last reviewed: 2026-05-07.

**Hierarchy:** When this doc and TOMORROW_PLAN.md conflict, this doc wins. When this doc and an AI recommendation conflict, this doc wins. When this doc and a market signal conflict, see Section 9 (model-conflict rule).

---

## 1. Investor profile

- **Horizon:** 30+ years for Roth/Rollover; forced multi-year window for Inherited IRA; flexible for Brokerage; multi-year for cash-reserve dry powder.
- **Temperament:** Long-term compounder. Tolerates 30%+ drawdowns if thesis intact. Does not chase momentum.
- **Decision cadence:** Weekly portfolio review max; daily check limited to fills + critical alerts + cap breaches (see Section 13).
- **Optimizes for:** Compounding, tax efficiency, risk-adjusted return.
- **Explicitly rejects:** Active trading, leverage, options speculation, shorting, crypto allocation, single-AI-driven decisions.

## 2. Core philosophy

1. Compound patiently. Time in market > timing the market.
2. Models are tools, not masters. Use them as inputs, not as decisions.
3. Avoid ruin. The single rule that beats every other rule: don't blow up the account.
4. Tax efficiency is alpha. Asset location > asset selection in many years.
5. Conviction beats consensus. Multi-baggers come from holding through noise.
6. When uncertain, smaller size — never zero, never full.

## 3. Account roles

| Account | Role | Time horizon | Belongs here | Does NOT belong |
|---|---|---|---|---|
| **Roth IRA** | Long-term tax-free compounding | 30+ yr | Quality compounders (MSFT, GOOGL), broad equity (VTI), small speculative growth, asymmetric bets | Income/MLPs/REITs (default no — deliberate yes if part of plan), bonds (waste tax shelter), high-turnover positions |
| **Rollover IRA** | Balanced retirement | 25+ yr | ETFs (VTI, BND, VTIP, BIL, GLDM), quality stocks, hedge basket, single-stock bets ≤ 5% | High-turnover trading, ALL-cap concentration in any single stock |
| **Inherited IRA** | **Forced deadline** (SECURE Act 10-yr rule) | shrinks 1yr per year | Capital preservation tilt: BIL, BND, VTIP, small VTI, small GLDM | Volatile growth, EM equity, long-duration nominal bonds, single-stock concentration |
| **Taxable Brokerage** | Tax-efficient long holds + conviction | Indefinite | Multi-bagger conviction holds, low-turnover quality, opportunistic value | Bond ETFs (taxed at ordinary rates), high-yield, frequent trading, MLPs (K-1 hassle) |
| **Cash reserve (HYSA)** | Emergency + crash dry powder | Trigger-based | Per Section 11 tiering | Anything that isn't cash or near-cash |

## 4. Portfolio construction — target ranges, not exact targets

Across all accounts combined (excludes HYSA reserve portion):

| Bucket | Target range | Rebalance trigger |
|---|---|---|
| Broad equity (VTI/VOO) | 30-50% | Drift > 10pp from midpoint |
| Quality single stocks | 10-25% | Single position > cap (Section 6) |
| Hedge basket (gold, TIPS, short bonds) | 10-25% | Crash regime change |
| Long bonds | 0-10% | Stagflation regime → reduce |
| Cash | 5-15% | Crash score change |

Drift > 10pp triggers a review, not an automatic rebalance.

## 5. Security selection rules

**ETFs (allocation logic):** chosen for role, expense ratio, AUM, liquidity. Once chosen, held until role changes. No timing.

**Single stocks (signal logic):** evaluated using composite score:
- Smart money (13F flow): 30%
- Quality (ROE, debt, margins): 20%
- Momentum (200dMA + 21d/63d return): 20%
- Value (P/E, PEG, EV/EBITDA, P/B): 15%
- Earnings revisions: 15%

ML signals are an INPUT to evaluation, never the decision. Per backtest: ML SELL = 54% accuracy (real but weak edge), ML BUY = 47.7% (noise — don't act on alone).

13F institutional weights (evidence-based, rebalanced 2026-05-10 per deep-history calibration):
- Positive edge: Burry/Scion 0.28 (REVERSED — 26q deep history; single-quarter -7.7pp was noise), Renaissance 0.24, Dalio/Bridgewater 0.20, Buffett/Berkshire 0.09 (CUT — 22q shows no edge; +11pp was 1q noise)
- Small-n / unvalidated (all defaulted 0.03): Ackman, Icahn, Soros, ARK, BlackRock, Vanguard
- Dropped (persistent negative edge, flagged `*`): Third Point/Loeb 0.00 (-1.8pp / 37q), Soros 0.03 (-1.1pp / 38q)

Last refreshed 2026-05-14 per deep-history calibration (2026-05-10 rebalance).

## 6. Position caps (tiered)

| Tier | Max % of total portfolio | Action when exceeded |
|---|---|---|
| Normal single stock | 8% | Trim to 8% |
| Approved conviction hold | 10% | Trim to 10%, retain rest |
| Speculative conviction hold | 5% | Trim to 5%, retain rest |
| Moonshot biotech / lottery | 2-3% | Hard cap; trim above |
| Single sector (any) | 30% | Review/rebalance |
| Single factor (any) | 30% | Review concentration |

Cap breach triggers TRIM REVIEW, never automatic sell. Breach + thesis intact = trim. Breach + thesis broken = full exit.

## 7. Conviction holds (current)

Each conviction hold requires written thesis, cost basis, and invalidation criteria. New conviction holds need this doc.

_Illustrative — the production version is populated from each operator's own `universe.yaml` `conviction_holds` section. Example rows show the required schema (thesis tier + cap + invalidation), not real positions._

| Ticker | Status | Tier | Cap | Invalidation |
|---|---|---|---|---|
| **EXMP1** | Approved conviction | 10% | Foundry sale + AI roadmap fail OR price < floor sustained 6mo |
| **EXMP2** | Speculative | 5% | Customer wins fail to materialize OR price < floor sustained 3mo |
| **EXMP3** | Moonshot biotech | 2-3% (locked) | Phase 2/3 trial failure |

Adding a conviction hold requires:
1. Written thesis (1 paragraph minimum)
2. Specific invalidation criteria
3. Initial size and final cap
4. Review date (90 days from add)
5. Acknowledgment of which tier it occupies

## 8. Trigger response framework

**Hard triggers** (alerts fire automatically; human reviews; no auto-trade):

| Signal | Severity | Action review required |
|---|---|---|
| Crash score 50-70 (ELEVATED) | IMPORTANT | Pause new equity, review hedge basket |
| Crash score 70+ (HIGH) | CRITICAL | Move to capital preservation |
| WTI > $100 sustained 7d | IMPORTANT | Review energy hedge size |
| WTI > $125 | CRITICAL | Max defensive review |
| WTI < $95 for 5 closes | IMPORTANT | Stop adding energy hedge |
| HY spread > 5% | CRITICAL | STOP all new equity buys |
| VIX > 22 daily close | IMPORTANT | Pause new positions |
| SPY -10% from 90d high | IMPORTANT | Tier 1 deployment review (Rollover cash first, NOT HYSA) |
| SPY -20% from 90d high | CRITICAL | Tier 2 deployment review (HYSA crash dry powder eligible) |
| SPY -30%+ from 90d high | CRITICAL | Tier 3 review (only if credit + jobs + personal cash all green) |
| Position concentration > cap | IMPORTANT | Trim to cap |
| Earnings ≤ 3d on held position | IMPORTANT | Pre-earnings review |
| Held position -20% from 90d high | CRITICAL | Trailing stop review |
| Conviction hold falls > 30% | IMPORTANT | Re-validate thesis (don't auto-sell) |

**Soft signals** (dashboard-only, not alerted):
EPU spike alone, yield curve flip alone, ML BUY signals, watchlist price moves, news sentiment, daily P&L.

## 9. Model-conflict rule (the meta-rule)

When quantitative model, qualitative macro view, and personal risk comfort conflict:

**→ Default to smaller tranche size. Never full delay. Never full deployment.**

Example from 2026-05-05 reality:
- Platform crash score: 45 (MODERATE / normal cadence per spec)
- External AI qualitative score: 62 (max defensive)
- Personal risk comfort: cautious

Right action: deploy ~50-70% of plan size, not 0% (frozen) and not 100% (full plan).

If conflict persists past 1 review cycle (1 week), the model that was wrong gets weighted down per Section 14 (invalidation).

## 10. Trade execution rules

**Pre-trade checks (non-negotiable):**
1. Verify live price within 5% of plan price. If off >5%, stop and recalculate.
2. Verify cash availability in target account.
3. Verify limit order is within 2% of mid (avoid typos).
4. Verify ticker is current/active and not corp-action stub.

**Order placement:**
- LIMIT orders default; MARKET only when explicitly overridden.
- Day duration default; GTC only for hedge accumulators or known-illiquid.
- Submit during regular session (9:30-4:00 ET) when possible. After-hours via Schwab.com (web), not API.
- Type-to-confirm gate enforced for live submissions.

**Stale plan rule:**
Any tactical trade plan (TOMORROW_PLAN.md, CRASH_BUYLIST.md tier list) older than 1 market day MUST be refreshed before execution. Confirm:
- Crash score still matches plan
- WTI still in plan range
- VIX still in plan range
- Cash balances per Schwab live pull
- No new earnings within 3d window

If any drifted, refresh the plan first.

## 11. Cash-reserve deployment tiering

The high-yield cash reserve is tiered by purpose before any market-deployment rule applies. Amounts below are expressed as roles/fractions — populate concrete figures in your own `universe.yaml` `hysa_tiering` section.

**Tier the reserve before any deployment rule applies:**

| Tier | Role | Purpose | Touch-able? |
|---|---|---|---|
| Emergency reserve | Fixed floor (e.g. 6-12 mo expenses) | Job loss, medical, immediate liquidity | NEVER |
| Home reserve | Fixed floor | Major repairs, transition costs | NEVER for market deploy |
| Crash dry powder | Remainder above the two floors | Market drawdown deployment only | Per triggers below |

**Deployment by SPY drawdown:**

| Trigger | What deploys |
|---|---|
| SPY -10% from 90d high | **Tax-deferred account cash first** (not the reserve). Tier 1. |
| SPY -20% from 90d high | Crash-dry-powder eligible. Tier 2 — a slice of crash dry powder. |
| SPY -30%+ from 90d high | Aggressive deploy ONLY IF: credit spreads not collapsing AND jobs market not cratering AND personal cash buffer intact. |

Never deploy the emergency or home reserve regardless of trigger.

## 12. Funding vs buying — separated decisions

Contributing cash to a tax-advantaged account (Roth, IRA) is a SEPARATE decision from buying assets.

- Fund the Roth $7k/year as soon as eligible — no market timing.
- Then choose deployment timing based on regime, not contribution deadline.
- Acceptable to fund Roth and hold in BIL/cash for 30-60 days awaiting better entry.

Tax shelter compounding > entry timing. Get the money in.

## 13. Review cadence (with anxiety control)

| Cadence | Activity |
|---|---|
| **Daily (5 min max)** | Did orders fill? Did any CRITICAL alert fire? Did any account breach a cap? Stop. |
| **Weekly (30 min)** | Full portfolio review. Thesis check. Allocation drift. Active alert state. ONE strategy adjustment max. |
| **Monthly (1 hr)** | Regime check. Conviction-hold thesis review. Factor concentration. Asset location audit. |
| **Quarterly (2 hr)** | Backtest re-run. Weights review. Add/retire tickers. STRATEGY.md review. |

**Anxiety control rule:** No more than 1 full portfolio review per week unless a CRITICAL alert fires. Daily check is bounded — fills + criticals + caps. No daily strategy rewrites.

## 14. Strategy invalidation (when to fire parts of the system)

Concrete thresholds for retiring components:

| If | Then |
|---|---|
| 5-yr return trails 80% VTI / 20% BND benchmark by > 3pp/yr | Simplify to passive |
| Taxable trading creates avoidable tax drag > 1%/yr | Reduce taxable Brokerage activity |
| ML BUY signals < 50% accuracy for 4 consecutive quarters | Remove ML from BUY logic |
| ML SELL signals < 50% accuracy for 4 consecutive quarters | Remove ML from SELL logic |
| 13F-following edge disappears for 8 consecutive quarters | Reduce institutional weight |
| Repeatedly ignore alerts | Reduce alert complexity, raise severity bar |
| Crash score logic and SPY drawdown disagree consistently | Re-weight crash score components |

## 15. What I will NOT do (the negative space)

These rules likely save more money than the best stock pick.

- ❌ No options trading
- ❌ No leverage / margin
- ❌ No shorting
- ❌ No crypto allocation
- ❌ No mid/small caps as core (only via VTI broad exposure)
- ❌ No active mutual funds (cost too high, underperform — except retained legacy if liquidating creates tax issues)
- ❌ No frequent trading in taxable Brokerage (tax drag)
- ❌ No funding decisions made on a single AI's analysis (require 2+ corroborating signals)
- ❌ No emotional buying at ATH or panic selling on news
- ❌ No deviation from plan without written rationale here
- ❌ No portfolio decisions during major life events without 24h pause

## 16. Active thesis log

Active theses with invalidation criteria. When invalidated, document the close-out and update.

| Started | Thesis | Active hedges | Invalidates if |
|---|---|---|---|
| 2026-05-04 | Stagflation tilt — sticky inflation, oil/Hormuz, Fed paused | XLE, GLDM, VTIP, BIL | WTI < $80 sustained 30d AND CPI YoY < 2.5% AND Fed cuts |
| 2026-05-13 | ML-BUY layer retired — replaced by institutional gate (inst_score>0.03). Validated 6/6 historical walk-forward windows (2015-2025). BUY Sharpe 0.71→1.67, CAGR 3.5%→23.6%. Cited: output/exp11_findings.md. | — | If inst_score gate degrades below 52% BUY hit rate in live tracking over 6mo (re-evaluate Nov 2026) |
| 2026-05-13 | V-recovery rule active — when SPY drops >=5% from recent peak, recovery mode fires for 30d: inst threshold 0.03→0.02, pos size 0.08→0.12, crash filter bypassed. Adds +0.640 aggregate alpha (W2+W3), W6 stable. Inactive in normal regimes. Cited: output/exp26_findings.md. | — | If recovery triggers produce negative forward returns over 3+ consecutive events, re-evaluate threshold or disable |

When a thesis invalidates, write a one-paragraph postmortem with what changed and what was learned.

## 17. Document hygiene

- This doc is reviewed quarterly. Update the "Last reviewed" date.
- Conflicts between this doc and other files: this doc wins.
- All numerical thresholds (caps, triggers, tiers) live HERE and are imported by code, not duplicated.
- Anyone (future the operator, future AI, advisor) should be able to read this and reconstruct the decision framework without external context.

---

## Appendix: Glossary

- **BUY_NORMAL**: action label after May 2026 fix; means "deploy methodically per plan, neither aggressive nor defensive."
- **Conviction hold**: position with documented thesis exempt from automatic SELL signals up to its tier cap.
- **Tier 1/2/3 deployment**: SPY drawdown levels triggering staged HYSA crash-dry-powder deployment.
- **Stagflation thesis**: regime where inflation stays sticky AND growth slows AND nominal bonds underperform — favors gold, TIPS, energy, short-duration cash.
- **Materially-filtered alert**: notification that meets a threshold to interrupt; INFO-level signals stay dashboard-only.
- **Hard trigger**: fires an alert and requires human review; never auto-trades.
- **Soft signal**: dashboard-only, not interrupting; informational.
