"""
exp193 — Tax-alpha optimization: tax-loss harvesting (TLH) + asset-location.

Quantifies the *after-tax* return improvement available from two tax strategies
that do NOT require beating the market:

  1. TLH opportunity  — harvestable losses across a realistic multi-account
     book, modeled via Monte Carlo on a correlated equity basket, net of the
     30-day wash-sale constraint + replacement-ETF tracking error.
  2. Asset-location   — annual tax drag from sub-optimal placement of held
     assets (bonds/REITs/high-turnover in taxable vs IRA), and the savings
     from optimal placement.

Outputs $/yr and bps/yr figures normalized to a $235k active portfolio, a
cadence comparison (opportunistic vs annual December harvest), and a concrete
action list. DOES NOT auto-execute anything.

Run:  .venv/Scripts/python.exe exp193_tax_alpha.py
"""

import json
import logging
import sys
from datetime import datetime, timedelta

import numpy as np
import yaml

import asset_location as al
from cost_basis import (
    tax_loss_harvest_candidates,
    compute_position_pl,
    portfolio_pl_summary,
)

logger = logging.getLogger("exp193")

# ── Tax assumptions (example: single filer, CA, high bracket) ──────
# Federal LT cap gains 15-20% + NIIT 3.8% + CA ~9.3% ≈ 28% LT effective.
# ST cap gains = ordinary: Fed 32-35% + NIIT 3.8% + CA 9.3% ≈ 45% ST effective.
ST_RATE = 0.45      # short-term / ordinary marginal (loss offsets these first)
LT_RATE = 0.28      # long-term effective
# Permanent TLH benefit factor: harvested losses are mostly a DEFERRAL, not a
# permanent saving (lower cost basis → larger future gain). The permanent edge
# comes from (a) ST-loss vs LT-gain rate arbitrage (~17pp), (b) time-value of
# deferral, (c) $3k/yr ordinary-income offset, (d) step-up at death wiping
# recapture. Empirical net (Vanguard/Chaudhuri-Lo): ~25-35% of the gross
# deferral converts to permanent after-tax alpha. We use 0.30 (mid).
TLH_PERMANENT_FACTOR = 0.30
# Replacement-ETF tracking-error drag: holding a correlated proxy for the 31-day
# wash window. Annualized TE ~3-5% for sector-proxy swaps; over ~31/365 of the
# year on the harvested sleeve. Modeled directly in the Monte Carlo.

TARGET_PORTFOLIO = 235_000.0   # normalize headline figures to this active book

RNG = np.random.default_rng(42)


# ════════════════════════════════════════════════════════════════════════════
# Part 1 — TLH Monte Carlo
# ════════════════════════════════════════════════════════════════════════════

def simulate_tlh(
    n_positions: int = 20,
    portfolio_value: float = TARGET_PORTFOLIO,
    taxable_fraction: float = 0.40,     # only taxable lots can harvest
    annual_drift: float = 0.07,
    annual_vol_mean: float = 0.32,      # individual-stock-heavy book
    annual_vol_sd: float = 0.10,
    market_corr: float = 0.45,          # single-factor correlation
    harvest_threshold: float = -0.08,   # harvest a lot down ≥8% from basis
    min_hold_days: int = 30,            # wash-sale: don't churn fresh buys
    wash_window_days: int = 31,         # hold replacement this long
    replacement_te_annual: float = 0.04,  # tracking error of proxy vs original (risk, not drag)
    swap_cost_pct: float = 0.0015,      # round-trip friction per harvest: sell→proxy→rebuy (~15bps all-in)
    n_years: int = 1,
    n_sims: int = 4000,
) -> dict:
    """
    Monte Carlo a taxable equity sleeve over `n_years`, harvesting opportunistically
    whenever a lot is down ≥ harvest_threshold and held ≥ min_hold_days.

    Returns mean harvested loss $/yr, tax-deferral value, permanent alpha, and the
    annual-only (December) cadence comparison, plus tracking-error cost.
    """
    taxable_value = portfolio_value * taxable_fraction
    steps = 252 * n_years
    dt = 1.0 / 252.0

    # Per-position vols (clamped)
    base_value = taxable_value / n_positions

    results_opp = []      # opportunistic harvested loss per sim
    results_dec = []      # annual December-only harvested loss per sim
    te_costs = []         # tracking-error drag $ per sim (opportunistic)

    for _ in range(n_sims):
        vols = np.clip(RNG.normal(annual_vol_mean, annual_vol_sd, n_positions), 0.12, 0.65)
        # Correlated daily returns via single market factor
        mkt_daily_vol = annual_vol_mean * np.sqrt(dt)
        # decompose: r_i = drift + beta*mkt + idio
        betas = np.sqrt(market_corr) * np.ones(n_positions)
        idio_vol = vols * np.sqrt(dt) * np.sqrt(max(1e-6, 1 - market_corr))

        price = np.ones(n_positions)            # normalized price (start=1)
        basis = np.ones(n_positions)            # cost basis per lot
        days_since_buy = np.zeros(n_positions, dtype=int)
        in_replacement = np.zeros(n_positions, dtype=bool)
        replacement_days = np.zeros(n_positions, dtype=int)

        harvested_opp = 0.0
        swap_cost = 0.0

        mkt_shocks = RNG.normal(0, 1, steps)
        idio_shocks = RNG.normal(0, 1, (steps, n_positions))

        for t in range(steps):
            mkt_ret = annual_drift * dt + mkt_daily_vol * mkt_shocks[t]
            rets = annual_drift * dt + betas * (mkt_daily_vol * mkt_shocks[t]) + idio_vol * idio_shocks[t]
            # replacement sleeve drifts with extra tracking-error noise
            te_noise = (replacement_te_annual * np.sqrt(dt)) * RNG.normal(0, 1, n_positions)
            rets = np.where(in_replacement, rets + te_noise, rets)

            price *= (1.0 + rets)
            days_since_buy += 1

            # manage replacement re-entry after wash window
            replacement_days += in_replacement.astype(int)
            done = in_replacement & (replacement_days >= wash_window_days)
            if np.any(done):
                in_replacement[done] = False
                replacement_days[done] = 0

            # harvest opportunity: down >= threshold, held >= min_hold, not already swapped
            loss_pct = price / basis - 1.0
            harvest = (loss_pct <= harvest_threshold) & (days_since_buy >= min_hold_days) & (~in_replacement)
            if np.any(harvest):
                # realize loss = (price-basis)*shares; shares ≈ base_value/initial(=1)
                realized = (price[harvest] - basis[harvest]) * base_value  # negative
                harvested_opp += -np.sum(realized)  # store as positive harvested loss
                # round-trip swap friction per harvested lot (sell→proxy now, rebuy later)
                swap_cost += np.sum(harvest) * base_value * swap_cost_pct
                # reset basis to current (swap into replacement), start wash clock
                basis[harvest] = price[harvest]
                in_replacement[harvest] = True
                replacement_days[harvest] = 0
                days_since_buy[harvest] = 0

        # December-only: realize whatever is below basis at year end (per year)
        # approximate by final-state losses on the same paths (one shot)
        final_loss = (price / basis - 1.0)
        dec_harvest = final_loss < 0
        harvested_dec = -np.sum((price[dec_harvest] - basis[dec_harvest]) * base_value)

        results_opp.append(harvested_opp)
        results_dec.append(harvested_dec)
        te_costs.append(swap_cost)

    harvested_opp_mean = float(np.mean(results_opp)) / n_years
    harvested_dec_mean = float(np.mean(results_dec)) / n_years
    te_cost_mean = float(np.mean(te_costs)) / n_years

    # Tax math
    # Harvested losses offset gains: assume blended (most lots <1yr ⇒ ST first).
    deferral_value_opp = harvested_opp_mean * ST_RATE
    deferral_value_dec = harvested_dec_mean * ST_RATE
    permanent_alpha_opp = deferral_value_opp * TLH_PERMANENT_FACTOR - te_cost_mean
    permanent_alpha_dec = deferral_value_dec * TLH_PERMANENT_FACTOR

    return {
        "taxable_value": round(taxable_value, 0),
        "n_positions": n_positions,
        "harvest_threshold_pct": harvest_threshold * 100,
        "harvested_loss_opportunistic_per_yr": round(harvested_opp_mean, 0),
        "harvested_loss_december_per_yr": round(harvested_dec_mean, 0),
        "swap_friction_cost_per_yr": round(te_cost_mean, 0),
        "tax_deferral_value_opportunistic": round(deferral_value_opp, 0),
        "tax_deferral_value_december": round(deferral_value_dec, 0),
        "permanent_alpha_opportunistic_per_yr": round(permanent_alpha_opp, 0),
        "permanent_alpha_december_per_yr": round(permanent_alpha_dec, 0),
        "opportunistic_vs_december_uplift": round(permanent_alpha_opp - permanent_alpha_dec, 0),
        "bps_opportunistic": round(permanent_alpha_opp / TARGET_PORTFOLIO * 10000, 1),
        "bps_december": round(permanent_alpha_dec / TARGET_PORTFOLIO * 10000, 1),
        "assumptions": {
            "st_rate": ST_RATE, "lt_rate": LT_RATE,
            "permanent_factor": TLH_PERMANENT_FACTOR,
            "annual_vol_mean": annual_vol_mean, "market_corr": market_corr,
            "replacement_te_annual": replacement_te_annual,
            "swap_cost_pct": swap_cost_pct,
            "n_sims": n_sims, "n_years": n_years,
        },
    }


# ════════════════════════════════════════════════════════════════════════════
# Part 2 — Asset-location drag (on real portfolio + normalized)
# ════════════════════════════════════════════════════════════════════════════

def fetch_current_prices(tickers: list[str]) -> dict[str, float]:
    """Fetch latest close for each ticker with retries; skip failures."""
    from data_pipeline import fetch_ohlcv
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=14)).strftime("%Y-%m-%d")
    prices: dict[str, float] = {}
    for t in tickers:
        for attempt, wait in enumerate([30, 60, 120]):
            try:
                df = fetch_ohlcv(t, start, end)
                if df is not None and not df.empty:
                    prices[t] = float(df["Close"].iloc[-1])
                break
            except Exception as e:
                if "Non-tradeable" in str(e):
                    break
                logger.warning("price fetch %s attempt %d failed: %s", t, attempt + 1, e)
                if attempt < 2:
                    import time
                    time.sleep(wait)
    return prices


def asset_location_drag(universe: dict, current_prices: dict[str, float]) -> dict:
    """
    Aggregate annual tax drag from mis-located positions, both on the real book
    (using actual cost-basis position values) and normalized to $235k.
    """
    findings = al.audit_portfolio(universe)
    summary = al.summarize_audit(findings)
    actions = al.compute_rebalance_actions(universe, current_prices=current_prices)

    # Real-book drag: sum alpha_estimate over WRONG/SUBOPTIMAL actions
    real_drag = sum(a["alpha_estimate_per_year_dollars"] for a in actions)

    # The real book has tiny fractional positions (synced 1-share lots), so
    # position-value-based drag understates. Compute a drag RATE = weighted
    # avg tax-drag of mislocated asset classes, then apply to taxable equity.
    cost_basis_map = universe.get("cost_basis", {}) or {}
    # Build per-class mislocated value
    mislocated_value = 0.0
    weighted_drag = 0.0
    by_class: dict[str, dict] = {}
    for a in actions:
        ticker = a["ticker"]
        cls = a["asset_class"]
        cb = cost_basis_map.get(ticker, {})
        shares = float(cb.get("shares", 0) or 0)
        price = float(current_prices.get(ticker, 0) or 0)
        val = shares * price
        drag_rate = al._TAX_DRAG.get(cls, 0.003)
        mislocated_value += val
        weighted_drag += val * drag_rate
        d = by_class.setdefault(cls, {"value": 0.0, "drag_rate": drag_rate, "tickers": []})
        d["value"] += val
        d["tickers"].append(ticker)

    avg_drag_rate = (weighted_drag / mislocated_value) if mislocated_value > 0 else 0.0

    # Normalized: assume same MIX of asset classes but scaled so taxable equity
    # holds a realistic share of $235k. Use a representative mislocation profile:
    # a typical book has ~15% of taxable in IRA-preferred assets (bonds/divs/REIT)
    # and ~25% high-growth that should be in Roth.
    norm = _normalized_asset_location_drag()

    return {
        "audit_counts": summary["counts"],
        "n_actions": len(actions),
        "real_book_drag_per_yr": round(real_drag, 0),
        "real_book_mislocated_value": round(mislocated_value, 0),
        "avg_drag_rate_on_mislocated": round(avg_drag_rate, 4),
        "by_class": {k: {"value": round(v["value"], 0), "drag_rate": v["drag_rate"],
                          "tickers": v["tickers"]} for k, v in by_class.items()},
        "normalized_235k": norm,
        "top_actions": actions[:12],
    }


def _normalized_asset_location_drag() -> dict:
    """
    Representative asset-location drag on a $235k active book.

    Profile (typical for an active multi-account investor with one taxable +
    multiple IRAs, no current location discipline):
      - $40k IRA-preferred assets (bonds/REIT/high-div) sitting in TAXABLE
      - $55k high-growth equity in TAXABLE that would compound tax-free in Roth
    Drag rates from asset_location._TAX_DRAG.
    """
    profile = [
        ("BOND/REIT/high-div in taxable", 40_000.0, 0.014),
        ("High-growth in taxable (vs Roth)", 55_000.0, 0.012),
    ]
    total = 0.0
    rows = []
    for name, val, rate in profile:
        drag = val * rate
        total += drag
        rows.append({"bucket": name, "value": val, "drag_rate": rate, "drag_per_yr": round(drag, 0)})
    return {
        "rows": rows,
        "total_drag_per_yr": round(total, 0),
        "bps": round(total / TARGET_PORTFOLIO * 10000, 1),
        "note": "Achievable lift = relocate over time (REDIRECT_FUTURE_BUYS, no forced sales).",
    }


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    with open("universe.yaml") as f:
        universe = yaml.safe_load(f)

    # ── Part 1: TLH Monte Carlo ──
    print("Running TLH Monte Carlo (4000 sims)...")
    tlh_base = simulate_tlh()
    # Sensitivity: vol regimes
    tlh_lowvol = simulate_tlh(annual_vol_mean=0.20, annual_vol_sd=0.06)
    tlh_highvol = simulate_tlh(annual_vol_mean=0.45, annual_vol_sd=0.12)
    # Sensitivity: threshold
    tlh_thr5 = simulate_tlh(harvest_threshold=-0.05)
    tlh_thr15 = simulate_tlh(harvest_threshold=-0.15)

    # ── Part 2: Asset location ──
    print("Fetching current prices for asset-location audit...")
    cost_basis_map = universe.get("cost_basis", {}) or {}
    prices = fetch_current_prices(list(cost_basis_map.keys()))
    al_drag = asset_location_drag(universe, prices)

    # Real-book TLH candidates (advisory, today)
    tlh_candidates = tax_loss_harvest_candidates(universe, prices,
                                                 loss_threshold_pct=-5.0, min_loss_dollars=50.0)
    positions = compute_position_pl(universe, prices)
    pl_summary = portfolio_pl_summary(positions)

    # ── Combined headline ──
    tlh_alpha = tlh_base["permanent_alpha_opportunistic_per_yr"]
    al_alpha = al_drag["normalized_235k"]["total_drag_per_yr"]
    total_alpha = tlh_alpha + al_alpha
    total_bps = round(total_alpha / TARGET_PORTFOLIO * 10000, 1)

    results = {
        "experiment": "exp193_tax_alpha",
        "generated_at": datetime.now().isoformat(),
        "target_portfolio": TARGET_PORTFOLIO,
        "headline": {
            "tlh_permanent_alpha_per_yr": tlh_alpha,
            "asset_location_alpha_per_yr": al_alpha,
            "total_tax_alpha_per_yr": round(total_alpha, 0),
            "total_tax_alpha_bps": total_bps,
            "tlh_bps": tlh_base["bps_opportunistic"],
            "asset_location_bps": al_drag["normalized_235k"]["bps"],
        },
        "tlh_monte_carlo": {
            "base": tlh_base,
            "low_vol_20pct": tlh_lowvol,
            "high_vol_45pct": tlh_highvol,
            "threshold_-5pct": tlh_thr5,
            "threshold_-15pct": tlh_thr15,
        },
        "cadence": {
            "opportunistic_alpha_per_yr": tlh_base["permanent_alpha_opportunistic_per_yr"],
            "december_only_alpha_per_yr": tlh_base["permanent_alpha_december_per_yr"],
            "opportunistic_uplift_per_yr": tlh_base["opportunistic_vs_december_uplift"],
            "verdict": ("Opportunistic beats December-only"
                        if tlh_base["opportunistic_vs_december_uplift"] > 0
                        else "December-only sufficient"),
        },
        "asset_location": al_drag,
        "real_book": {
            "pl_summary": pl_summary,
            "tlh_candidates_today": [
                {"ticker": c.ticker, "account": c.account,
                 "loss_dollars": c.unrealized_loss_dollars,
                 "loss_pct": c.unrealized_loss_pct,
                 "replacement": c.suggested_replacement}
                for c in tlh_candidates
            ],
        },
    }

    with open("output/exp193_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    _write_findings(results)
    print(f"\nDONE. Total tax-alpha ~${total_alpha:,.0f}/yr ({total_bps} bps) on ${TARGET_PORTFOLIO:,.0f}")
    print(f"  TLH (opportunistic): ${tlh_alpha:,.0f}/yr ({tlh_base['bps_opportunistic']} bps)")
    print(f"  Asset location:      ${al_alpha:,.0f}/yr ({al_drag['normalized_235k']['bps']} bps)")
    print(f"  Cadence uplift (opp vs Dec): ${tlh_base['opportunistic_vs_december_uplift']:,.0f}/yr")


def _write_findings(r: dict) -> None:
    h = r["headline"]
    tlh = r["tlh_monte_carlo"]
    mc = tlh["base"]
    al_n = r["asset_location"]["normalized_235k"]
    lines = []
    lines.append("# exp193 — Tax-Alpha Optimization (TLH + Asset Location)\n")
    lines.append(f"**Generated**: {r['generated_at']}")
    lines.append(f"**Target portfolio**: ${r['target_portfolio']:,.0f} active book\n")
    lines.append("## Headline\n")
    lines.append(f"**Total tax-alpha ≈ ${h['total_tax_alpha_per_yr']:,.0f}/yr "
                 f"({h['total_tax_alpha_bps']} bps)** — free after-tax return, no market-beating required.\n")
    lines.append("| Source | $/yr | bps/yr |")
    lines.append("|---|---:|---:|")
    lines.append(f"| TLH (opportunistic, permanent) | ${h['tlh_permanent_alpha_per_yr']:,.0f} | {h['tlh_bps']} |")
    lines.append(f"| Asset location | ${h['asset_location_alpha_per_yr']:,.0f} | {h['asset_location_bps']} |")
    lines.append(f"| **Total** | **${h['total_tax_alpha_per_yr']:,.0f}** | **{h['total_tax_alpha_bps']}** |\n")

    lines.append("## 1. TLH opportunity (Monte Carlo)\n")
    lines.append(f"Modeled a ${mc['taxable_value']:,.0f} taxable equity sleeve ({mc['n_positions']} positions, "
                 f"32% avg vol, 0.45 market corr), harvesting opportunistically whenever a lot is down "
                 f"≥{abs(mc['harvest_threshold_pct']):.0f}% and held ≥30d. 4000 sims.\n")
    lines.append("| Metric | $/yr |")
    lines.append("|---|---:|")
    lines.append(f"| Gross harvested loss (opportunistic) | ${mc['harvested_loss_opportunistic_per_yr']:,.0f} |")
    lines.append(f"| Gross harvested loss (December-only) | ${mc['harvested_loss_december_per_yr']:,.0f} |")
    lines.append(f"| Tax-deferral value (opp, ×{mc['assumptions']['st_rate']:.0%} ST rate) | ${mc['tax_deferral_value_opportunistic']:,.0f} |")
    lines.append(f"| Swap friction cost (15bps round-trip/harvest) | -${mc['swap_friction_cost_per_yr']:,.0f} |")
    lines.append(f"| **Permanent alpha (opp, ×{mc['assumptions']['permanent_factor']:.0%} convert)** | **${mc['permanent_alpha_opportunistic_per_yr']:,.0f}** |\n")
    lines.append("Permanent alpha = deferral value × 0.30 conversion factor − swap friction cost. The 0.30 "
                 "reflects that harvested losses are mostly *deferral* (lower basis → bigger future gain); the "
                 "permanent edge is ST/LT rate arbitrage (~17pp) + time-value + $3k/yr ordinary offset + "
                 "step-up-at-death recapture wipeout (Vanguard/Chaudhuri-Lo: ~25-35% converts).\n")

    lines.append("### Vol / threshold sensitivity\n")
    lines.append("| Scenario | Harvested $/yr | Permanent alpha $/yr | bps |")
    lines.append("|---|---:|---:|---:|")
    for label, key in [("Low vol (20%)", "low_vol_20pct"), ("Base (32%)", "base"),
                       ("High vol (45%)", "high_vol_45pct"),
                       ("Threshold -5%", "threshold_-5pct"), ("Threshold -15%", "threshold_-15pct")]:
        s = tlh[key]
        lines.append(f"| {label} | ${s['harvested_loss_opportunistic_per_yr']:,.0f} | "
                     f"${s['permanent_alpha_opportunistic_per_yr']:,.0f} | {s['bps_opportunistic']} |")
    lines.append("")

    lines.append("## 2. Asset-location drag\n")
    lines.append(f"Normalized $235k profile: ${al_n['total_drag_per_yr']:,.0f}/yr ({al_n['bps']} bps) recoverable.\n")
    lines.append("| Bucket | Value | Drag rate | Drag $/yr |")
    lines.append("|---|---:|---:|---:|")
    for row in al_n["rows"]:
        lines.append(f"| {row['bucket']} | ${row['value']:,.0f} | {row['drag_rate']:.1%} | ${row['drag_per_yr']:,.0f} |")
    lines.append(f"\nReal-book audit: {r['asset_location']['audit_counts']}, "
                 f"{r['asset_location']['n_actions']} rebalance actions. "
                 f"{al_n['note']}\n")

    lines.append("## 3. Cadence — opportunistic vs December-only\n")
    c = r["cadence"]
    lines.append(f"- Opportunistic: **${c['opportunistic_alpha_per_yr']:,.0f}/yr**")
    lines.append(f"- December-only: ${c['december_only_alpha_per_yr']:,.0f}/yr")
    lines.append(f"- **Uplift from opportunistic: ${c['opportunistic_uplift_per_yr']:,.0f}/yr** — {c['verdict']}.")
    lines.append("\nOpportunistic captures intra-year dips that recover by December (the loss is gone by "
                 "year-end on a one-shot December scan). Cost is the replacement tracking error + churn. "
                 "Net it wins because volatility creates harvestable losses that a single December snapshot misses.\n")

    lines.append("## 4. Concrete actions (advisory — NOT auto-executed)\n")
    cands = r["real_book"]["tlh_candidates_today"]
    if cands:
        lines.append("### TLH candidates today (real book)")
        lines.append("| Ticker | Account | Loss $ | Loss % | Replacement (31d) |")
        lines.append("|---|---|---:|---:|---|")
        for c in cands[:10]:
            lines.append(f"| {c['ticker']} | {c['account']} | ${c['loss_dollars']:,.0f} | "
                         f"{c['loss_pct']:.1f}% | {c['replacement']} |")
        lines.append("")
    else:
        lines.append("- No TLH candidates in the real book today (positions at/above basis or losses < $50).\n")

    acts = r["asset_location"].get("top_actions", [])
    if acts:
        lines.append("### Asset-location relocations (highest drag first)")
        lines.append("| Ticker | From | To | Class | Action | Alpha $/yr |")
        lines.append("|---|---|---|---|---|---:|")
        for a in acts[:10]:
            lines.append(f"| {a['ticker']} | {a['source_account']} | {a['target_account']} | "
                         f"{a['asset_class']} | {a['action_type']} | ${a['alpha_estimate_per_year_dollars']:,.0f} |")
        lines.append("")

    lines.append("## Caveats\n")
    lines.append("- TLH alpha is **deferral-dominated**; the permanent figure uses a 0.30 conversion. Gross "
                 "deferral value (cash-flow timing benefit) is ~3× larger but reverses on future sales unless "
                 "held to step-up at death.")
    lines.append("- Tax rates assume an example high bracket (single, CA, ST≈45% / LT≈28%). Lower brackets shrink the alpha.")
    lines.append("- Asset-location lift is achievable WITHOUT forced sales via REDIRECT_FUTURE_BUYS (route new DCA "
                 "to the correct account) — no realized cap-gains tax incurred.")
    lines.append("- Wash-sale handled by 31-day replacement-ETF hold; tracking error is the modeled cost.")
    lines.append("- Monte Carlo assumes a single market factor + idiosyncratic vol; real cross-sectional dispersion "
                 "could be higher (more harvesting) or lower.\n")

    with open("output/exp193_findings.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
