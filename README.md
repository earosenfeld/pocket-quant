# pocket-quant

A **free-data quantitative trading research engine** with a Streamlit dashboard. It blends
a macro crash-risk model, institutional 13F flow tracking, and a rule-based signal layer
into per-account BUY / SELL / HOLD recommendations — using only free data sources
(yfinance, FRED, SEC EDGAR, QuiverQuant). No paid APIs.

> ⚠️ **Not investment advice.** This is a personal research project and educational
> showcase. Nothing here is a recommendation to buy or sell any security. Backtested
> results are historical, may contain methodological flaws (see the audit section
> below), and are not indicative of future returns. Trade your own capital at your own
> risk.

---

## What it does

1. **Crash-risk model** (`market_health.py`) — a composite 0–100 crash score from ~16
   leading macro indicators (Buffett indicator, margin debt, SPY momentum, yield curve,
   CPI, Sahm rule, HY credit spreads, jobless claims, EPU, …), weighted by a long-history
   logistic/gradient-boost calibration over 1986–2025.
2. **Institutional 13F signal** (`sec_monitor.py`, `institutional_backtest.py`) — tracks
   ~12 well-known institutions via SEC EDGAR 13F filings, evidence-weighted by each
   filer's measured forward edge (most "famous-investor edges" don't survive proper
   sample sizes — the weights reflect that).
3. **Congressional flow** (`political_tracker.py`) — aggregate congressional buy/sell
   pressure from STOCK Act disclosures via QuiverQuant.
4. **Rule-based signal layer** — multi-factor scoring (smart-money / quality / momentum /
   value / earnings), trailing stops, drawdown alerts, regime classification, and a
   graduated VIX cash-buffer overlay.
5. **Streamlit dashboard** (`signal_dashboard.py`) — per-account recommendations with
   inline indicator detail, plus a safety-railed order panel for the Schwab Trader API.

Machine-learning ensembles are trained per-ticker for **informational/display purposes
only** — they were measured to have no actionable edge on free OHLCV data (BUY ~47.7%,
SELL ~45.7% hit rates) and are **not used in any BUY or SELL gate**. The production BUY
gate is the institutional 13F `inst_score`; SELL is trailing-stop / institutional-exit /
composite-score.

---

## Data sources (all free)

| Source | Used for |
|---|---|
| **yfinance** | Prices, VIX, yields, ETFs, MOVE index |
| **FRED (CSV, no key)** | Macro series — yield curve, CPI, credit spreads, jobless claims, EPU, Sahm, liquidity |
| **SEC EDGAR** | 13F institutional filings (submissions API + Archives XML), Form 4 insider data |
| **QuiverQuant** | Congressional STOCK Act trade disclosures |
| **Schwab Trader API** | (Optional) live positions + order placement |

---

## Architecture / data flow

```
universe.yaml ─► runner.py ─► signals_<date>.json ─► signal_dashboard.py
                  │
                  ├─► market_health.py     (leading indicators ─► crash score)
                  ├─► sec_monitor.py       (SEC EDGAR 13F ─► institutional sentiment)
                  ├─► political_tracker.py (congressional trades)
                  ├─► drawdown_alerts.py   (per-position drop detection)
                  ├─► trailing_stops.py    (vol-adjusted stop levels)
                  ├─► clustering.py        (SPY regime classification)
                  └─► schwab_client.py     (optional live broker integration)
```

**Core pipeline:** `runner.py` orchestrates a daily *signal* pass or a weekly *train*
pass, assembles the payload, and feeds the dashboard. **Decision-aiding modules**
(`today_recommendation.py`, `deployment_plan.py`, `allocation_framework.py`) synthesize
posture and sizing. **Analysis modules** (`factor_exposure.py`, `correlation.py`,
`sector_momentum.py`, `cost_basis.py`, `asset_location.py`) handle concentration,
diversification, and tax-aware location. **Validation modules** (`strategy_backtest.py`,
`signal_backtest.py`, `weight_optimizer.py`, and the `exp_*.py` research scripts)
underpin every experiment.

The `exp_*.py` and `validate_*.py` scripts are the **authentic research history** — 250+
experiments, including the ones that failed or were later invalidated. That history,
warts and all, is part of the showcase.

See `LOGIC_SPEC.md` for the full recommendation logic and `STRATEGY.md` for the
strategy constitution.

---

## Strategy evolution (V2 → V5)

The strategy was developed in layers. The figures below are **as originally reported** in
each promotion's backtest; the overlay-dependent ones have since been re-measured with
properly lagged signals — see the audit note and corrected results that follow.

| Version | Change | Reported headline |
|---|---|---|
| **V2** (2026-05-13) | 13F `inst_score` BUY gate replaces ML; ML retired from BUY | W6: Sharpe 1.67 / CAGR 23.6% / MaxDD -13.7% / beats SPY 6/6 windows |
| **V3** (2026-05-26) | VIX>18 cash-buffer overlay + per-account routing | 30yr aggregate: Sharpe ~1.00 / MaxDD -10.7% / CAGR 4.2% |
| **V4** (2026-05-27) | Graduated 5-band VIX cash sleeve (replaces binary trigger) | 30yr: Sharpe 1.40 / MaxDD -4.7% |
| **V5** (2026-06-08) | Two-stage trend-override relaxing the BUY gate on momentum | 30yr: CAGR 6.70% / Sharpe 1.46 / MaxDD -6.7% |

**Honest framing:** even at V5 the strategy does **not** beat SPY buy-and-hold on absolute
return — it is a risk-management overlay on a 13F signal core, not a return-maximizer.
The V2 13F core is the most robust layer; the V3/V4 cash-buffer overlays are under
re-validation.

### ⚠️ 2026-06-11 backtest audit

An internal audit found that a later experimental layer (a leveraged-ETF "V6→V16" sleeve,
**not included in this repo's promoted defaults**) produced its headline numbers through
**same-day look-ahead bias** — the overlay gates applied a given day's VIX / VVIX /
position-return signals to that same day's returns, with no `.shift(1)`. Those numbers
(e.g. any claim of triple-digit CAGR or trillion-dollar terminal values) are **artifacts,
not real performance**, and must not be cited. The V3/V4 cash-buffer overlay was also
re-tested with lagged signals (it survives, weakened). The V2 13F trade-engine core is
unaffected — its fill timing was separately audited and is honest (t+1 fills score
marginally *better*).

The full write-up is in **[docs/strategy-audit-2026-06-11.md](docs/strategy-audit-2026-06-11.md)** —
publishing it is deliberate: honest accounting of a look-ahead bug is part of doing
quant research credibly.

### Corrected results (re-measured 2026-06-11 — signals lagged 1 day, full turnover costs)

Full table with all 12 configs across 5 windows:
**[docs/vseries-corrected-2026-06.md](docs/vseries-corrected-2026-06.md)**. Headline:

| Config | Claimed 30yr | Corrected 30yr |
|---|---|---|
| V16 (most aggressive leveraged variant) | 113.9% CAGR / Sharpe 4.58 / MaxDD -5.0% | **9.4% CAGR / Sharpe 0.63 / MaxDD -33.8%** |
| V5 (production default) | 6.7% CAGR / Sharpe 1.46 / MaxDD -6.7% | **2.5% CAGR / Sharpe 0.53 / MaxDD -19.0%** |

(Sharpe shown without a risk-free leg, matching the convention of the original claims.)

Once the look-ahead was removed, **every leveraged V6→V16 variant had worse drawdown than
the unleveraged baseline** (-30% to -41%), so the production default is the V5 signal layer
+ graduated cash buffer with **no leverage**. On the recent window (2022–2025), where 13F
filing data is dense, the corrected strategy shows 13.0% CAGR / 1.55 Sharpe / -8.9% MaxDD.
A configuration-reconstruction check at lag=0 reproduces the original claims almost exactly,
proving the collapse is attributable to the bug fix alone.

The lessons are now engine defaults: every overlay signal is lagged
(`overlay_signal_lag_days=1`), every weight change is charged transaction costs, and data
fetch failures can hard-fail instead of silently disabling gates (`strict_data`).

### 2026-07 engineering: PIT correction, divergence sweep, promotion protocol

**Point-in-time filing-date fix (2026-07-08).** A residual look-ahead survived the
2026-06-11 audit: `inst_score_lookup.py` fell back to a filing's *report date + 45
days* whenever the true SEC filing date was unavailable, silently assuming visibility
earlier than reality. It now uses the real EDGAR `filingDate` and only falls back to
the +45d estimate when that field is genuinely missing. Real code, a real bug, found
and fixed — the kind of thing a backtest-only audit doesn't catch.

**Divergence sweep (2026-07-07).** A live-vs-backtest parity pass found and fixed 15
issues where the live signal path had quietly drifted from `strategy_backtest.py`:
stale-13F-cache detection by filing content date (not file mtime), removal of a
zombie confidence gate and a tautological risk/reward gate from the live actionability
check, a switch to flat position sizing (a Kelly-sizing leftover from the retired ML
probability was still influencing size), and a full purge of retired-ML remnants from
the deployment plan, notifications, and dashboard ranking. Rule going forward: any new
live gate or sizing change must be audited against the backtest engine before shipping.

**Today's Actions panel** (`trade_actions.py`) — a consolidated trade-execution
worklist that turns the day's signals into concrete action tickets (BUY / SELL /
drawdown-triage / dry-powder-deployment rows), each with a checkbox, dollar/share
sizing, and — where connected — a one-click order-preview path into the Schwab
integration. Replaces what used to be scattered across several dashboard sections.

**Mandatory promotion protocol.** No strategy lever changes a production default
unless it clears five gates, enforced in code by `experiment_protocol.py`
(`run_protocol_eval` / `evaluate_candidate`): (1) honest lagged measurement with full
turnover costs, (2) walk-forward validation across ≥3 non-overlapping historical
segments, (3) a deflated Sharpe ratio using the *cumulative* trial count for that
lever family (not per-run), (4) survival on a pseudo-out-of-sample asset swap, and (5)
≥1 month of live paper-tracking before a default can move. This exists because the
V6→V16 collapse above was caused by a single missing `.shift`, and the protocol
makes that class of mistake structurally harder to repeat.

**inst_score mechanism study.** A follow-up investigation into *why* the 13F signal
works, run under the same honest-measurement conventions: the edge does **not** decay
with filing age (contrary to the naive assumption behind the 90-day decay window),
and INCREASED-position events (an existing holder adding to a position) carry a
stronger and more durable edge than NEW-position events. Neither finding changed a
default — see **[docs/inst_score_mechanism_study.md](docs/inst_score_mechanism_study.md)**
for the full writeup.

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt
# (optional alert deps: pip install -r requirements_alerts.txt)

# 2. Configure secrets
cp .env.example .env
#   edit .env — Gmail SMTP for alerts (optional), Schwab API keys (optional)

# 3. Configure your universe
cp universe.example.yaml universe.yaml
#   edit universe.yaml — your accounts, holdings, tickers, cash reserve

# 4. Run the dashboard
streamlit run signal_dashboard.py
```

`universe.yaml` and `.env` are git-ignored and never committed — keep your real holdings
and keys local.

### Tests

```bash
pytest tests/ -q
```

Some tests fetch live data (yfinance / FRED / EDGAR) and require network access; they may
be skipped or flaky offline.

---

## License

Personal research project, released for educational purposes. See repository for details.
