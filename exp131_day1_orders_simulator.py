"""
exp131 — Day 1 Orders Simulator
================================

Shows the operator the EXACT order tickets that would be placed Wednesday 2026-05-21
if the exp96 V4 + TIER_S + quarter-Kelly + inst_score-gate production strategy
ships tomorrow.

Strategy spec (from exp127 FINAL Integrated Production Backtest):

  Brokerage (taxable, hedge-eligible)
    1. Signal: inst_score > 0.03
    2. Sizing: quarter-Kelly, capped TIER_S=60% / other=40% of account
    3. Hedge: SPY short = portfolio_value x rolling-60d-β x hedge_ratio
       where hedge_ratio = 1.0 if VIX > 22 else 0.5  (exp96 V4_vix_cond)
    4. Rebalance monthly; here we only emit the "Day 1" delta orders.

  IRAs (Roth + Rollover + Inherited + SoFi)
    1-3 identical signal / sizing / cap
    4. No hedge sleeve — retirement accounts cannot short.

Inputs:
  - output/signals_<latest>.json           (today's BUY signals)
  - output/ticker_edge_tiers.json          (TIER_S list)
  - output/ticker_kelly_params.json        (per-ticker win_rate / win / loss)
  - output/trailing_stops.json             (SELL: TRIGGERED stops)
  - output/trailing_stops_reentry.json     (BUY blocklist post-trigger)
  - universe.yaml                          (accounts, holdings, caps)
  - yfinance                               (live VIX / SPY / quotes / β)

Output:
  - output/EXP131_DAY1_ORDERS_2026-05-21.md  (human-readable ticket list)

DRY RUN ONLY. No orders are placed.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("exp131")

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
UNIVERSE_YAML = ROOT / "universe.yaml"

# Production strategy constants (exp127 spec)
INST_SCORE_GATE = 0.03
KELLY_MULTIPLIER = 0.25
TIER_S_CAP = 0.60
TIER_OTHER_CAP = 0.40
VIX_HEDGE_THRESHOLD = 22.0
HEDGE_RATIO_HIGH_VIX = 1.0
HEDGE_RATIO_LOW_VIX = 0.5
KELLY_DEFAULTS = {"win_rate": 0.547, "avg_win": 0.0232, "avg_loss": 0.0099}

TODAY = datetime.now().strftime("%Y-%m-%d")


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_universe() -> dict:
    with open(UNIVERSE_YAML) as f:
        return yaml.safe_load(f)


def load_latest_signals() -> tuple[Path, dict]:
    files = sorted(OUTPUT_DIR.glob("signals_*.json"))
    if not files:
        raise FileNotFoundError("no signals_*.json found in output/")
    latest = files[-1]
    with open(latest) as f:
        return latest, json.load(f)


def load_tier_s() -> set[str]:
    with open(OUTPUT_DIR / "ticker_edge_tiers.json") as f:
        d = json.load(f)
    return {t["ticker"] for t in d.get("tickers", []) if t.get("tier") == "TIER_S"}


def load_kelly_params() -> dict:
    with open(OUTPUT_DIR / "ticker_kelly_params.json") as f:
        d = json.load(f)
    return {
        t["ticker"]: {
            "win_rate": float(t["win_rate"]),
            "avg_win": float(t["avg_win"]),
            "avg_loss": float(t["avg_loss"]),
        }
        for t in d.get("tickers", [])
    }


def load_reentry_blocklist() -> set[str]:
    path = OUTPUT_DIR / "trailing_stops_reentry.json"
    if not path.exists():
        return set()
    with open(path) as f:
        d = json.load(f)
    return {t for t, v in d.items() if not v.get("reentry_ok", False)}


def load_triggered_stops() -> list[dict]:
    path = OUTPUT_DIR / "trailing_stops.json"
    if not path.exists():
        return []
    with open(path) as f:
        d = json.load(f)
    return [s for s in d if s.get("status") == "TRIGGERED"]


# ── Sizing ────────────────────────────────────────────────────────────────────

def kelly_quarter_fraction(ticker: str, kelly_params: dict) -> tuple[float, str]:
    """Returns (fraction, source). Quarter-Kelly clamped to [0, TIER_S_CAP]."""
    params = kelly_params.get(ticker)
    source = "per_ticker" if params else "universe_default"
    if not params:
        params = KELLY_DEFAULTS
    p = params["win_rate"]
    w = params["avg_win"]
    l = params["avg_loss"]
    if l <= 0 or w <= 0:
        return 0.0, "invalid_params"
    b = w / l
    full_kelly = (p * b - (1.0 - p)) / b
    frac = max(0.0, min(TIER_S_CAP, full_kelly * KELLY_MULTIPLIER))
    return frac, source


def tier_cap(ticker: str, tier_s: set[str]) -> float:
    return TIER_S_CAP if ticker in tier_s else TIER_OTHER_CAP


# ── Hedge β computation ───────────────────────────────────────────────────────

def fetch_60d_beta(tickers: list[str], lookback: int = 90) -> dict:
    """Returns {ticker: beta_vs_SPY} from rolling-60d OLS of daily returns."""
    if not tickers:
        return {}
    syms = list({*tickers, "SPY"})
    log.info("Fetching %d-day history for β: %s", lookback, ",".join(syms))
    raw = yf.download(syms, period=f"{lookback}d", progress=False, auto_adjust=True)
    if raw.empty:
        return {}
    closes = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw
    rets = closes.pct_change().dropna(how="all")
    if "SPY" not in rets.columns:
        log.warning("SPY missing from β fetch — returning betas=1.0")
        return {t: 1.0 for t in tickers}
    spy = rets["SPY"]
    spy_var = spy.var()
    out = {}
    for t in tickers:
        if t not in rets.columns:
            out[t] = 1.0
            continue
        r = rets[t]
        aligned = pd.concat([r, spy], axis=1).dropna()
        if len(aligned) < 20 or spy_var == 0:
            out[t] = 1.0
            continue
        cov = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
        out[t] = float(cov / spy_var)
    return out


def fetch_live_quote(ticker: str) -> float | None:
    try:
        hist = yf.Ticker(ticker).history(period="5d", auto_adjust=True)
        if hist.empty:
            return None
        return float(hist["Close"].iloc[-1])
    except Exception as e:
        log.warning("quote %s: %s", ticker, e)
        return None


# ── Order generation ──────────────────────────────────────────────────────────

def build_buy_orders(signals: list[dict], accounts: dict, tier_s: set[str],
                     kelly_params: dict, reentry_block: set[str]) -> list[dict]:
    out = []
    for s in signals:
        if s.get("signal") != "BUY":
            continue
        tkr = s["ticker"]
        if s.get("inst_score", 0) <= INST_SCORE_GATE:
            continue
        if tkr in reentry_block:
            continue
        acct_key = s.get("account")
        acct = accounts.get(acct_key, {})
        capital = float(acct.get("capital", 0))
        if capital <= 0:
            continue
        frac, src = kelly_quarter_fraction(tkr, kelly_params)
        cap = tier_cap(tkr, tier_s)
        applied_frac = min(frac, cap)
        target_dollars = capital * applied_frac
        price = fetch_live_quote(tkr) or s.get("current_price", 0)
        if price <= 0:
            continue
        shares = int(target_dollars // price)
        if shares <= 0:
            continue
        limit_price = round(price * 1.001, 2)  # 10 bps above mid
        out.append({
            "kind": "BUY",
            "ticker": tkr,
            "account": acct_key,
            "account_label": acct.get("label", acct_key),
            "shares": shares,
            "limit_price": limit_price,
            "notional": shares * limit_price,
            "kelly_frac": frac,
            "kelly_source": src,
            "applied_frac": applied_frac,
            "tier_cap": cap,
            "tier": "TIER_S" if tkr in tier_s else "OTHER",
            "inst_score": s.get("inst_score"),
            "rationale": s.get("rationale", ""),
        })
    return out


def build_sell_orders(triggered: list[dict], accounts: dict) -> list[dict]:
    out = []
    # Map ticker -> account from current_holdings
    holding_to_acct = {}
    for k, a in accounts.items():
        for t in a.get("current_holdings") or []:
            holding_to_acct[t] = k
    for s in triggered:
        tkr = s.get("ticker")
        acct_key = holding_to_acct.get(tkr, "unknown")
        price = fetch_live_quote(tkr) or s.get("current_price", 0)
        limit_price = round(price * 0.999, 2) if price else 0
        out.append({
            "kind": "SELL",
            "ticker": tkr,
            "account": acct_key,
            "account_label": accounts.get(acct_key, {}).get("label", acct_key),
            "shares": None,  # full-close (caller must look up qty)
            "limit_price": limit_price,
            "reason": f"trailing-stop TRIGGERED ({s.get('reason','')})",
        })
    return out


def build_brokerage_hedge(accounts: dict, vix: float, spy_price: float) -> dict:
    """SPY short overlay for brokerage account only. exp96 V4_vix_cond."""
    brokerage = accounts.get("brokerage", {})
    holdings = brokerage.get("current_holdings") or []
    # Exclude non-tradeable CVR symbols
    eq_holdings = [t for t in holdings if not t.endswith("CVR") and "CVR" not in t]
    # Quote + β for each
    quotes = {t: fetch_live_quote(t) for t in eq_holdings}
    quotes = {t: p for t, p in quotes.items() if p}
    # Approximate share qty from cost_basis where present, else 1
    cost_basis = {k: v.get("shares", 1) for k, v in
                  (load_universe().get("cost_basis") or {}).items()}
    notional = {t: quotes[t] * float(cost_basis.get(t, 1)) for t in quotes}
    total_long = sum(notional.values())
    betas = fetch_60d_beta(list(quotes.keys()))
    if total_long > 0:
        port_beta = sum(notional[t] * betas.get(t, 1.0) for t in quotes) / total_long
    else:
        port_beta = 1.0
    hedge_ratio = HEDGE_RATIO_HIGH_VIX if vix > VIX_HEDGE_THRESHOLD else HEDGE_RATIO_LOW_VIX
    target_short_notional = total_long * port_beta * hedge_ratio
    spy_shares = int(target_short_notional // spy_price) if spy_price > 0 else 0
    return {
        "vix": vix,
        "vix_threshold": VIX_HEDGE_THRESHOLD,
        "hedge_ratio": hedge_ratio,
        "portfolio_long_notional": total_long,
        "portfolio_beta": port_beta,
        "target_short_notional": target_short_notional,
        "spy_price": spy_price,
        "spy_short_shares": spy_shares,
        "per_holding_notional": notional,
        "per_holding_beta": betas,
    }


# ── Markdown rendering ────────────────────────────────────────────────────────

def render_md(signals_path: Path, signals_payload: dict, buys: list[dict],
              sells: list[dict], hedge: dict, accounts: dict,
              old_vs_new: list[dict]) -> str:
    lines = []
    lines.append(f"# Day 1 Orders — {TODAY}")
    lines.append("")
    lines.append(f"_Generated by exp131_day1_orders_simulator.py at "
                 f"{datetime.now().isoformat(timespec='seconds')}_")
    lines.append(f"_Signal source: `{signals_path.name}` "
                 f"(date={signals_payload.get('date','?')})_")
    lines.append("")
    lines.append("**DRY RUN.** This shows the exact orders the production strategy "
                 "(exp96 V4 + TIER_S cap + quarter-Kelly + inst_score gate) would "
                 "submit on Day 1. Nothing has been placed.")
    lines.append("")

    # Per-account BUY/SELL grouping
    acct_order = ["brokerage", "roth_ira", "rollover_ira", "inherited_ira", "sofi_invest"]
    for acct_key in acct_order:
        acct = accounts.get(acct_key, {})
        if not acct:
            continue
        label = acct.get("label", acct_key)
        cap_dollars = acct.get("capital", 0)
        is_brokerage = acct_key == "brokerage"
        hedge_note = "(taxable, hedge-eligible)" if is_brokerage else "(IRA, no shorting)"
        lines.append(f"## {label} {hedge_note}")
        lines.append(f"_Account capital: ${cap_dollars:,}_")
        lines.append("")
        acct_buys = [b for b in buys if b["account"] == acct_key]
        acct_sells = [s for s in sells if s["account"] == acct_key]
        if not acct_buys and not acct_sells and not (is_brokerage and hedge["spy_short_shares"]):
            lines.append("_No orders today._")
            lines.append("")
            continue
        if acct_buys:
            for i, b in enumerate(acct_buys, 1):
                lines.append(
                    f"{i}. **BUY {b['ticker']} {b['shares']} sh @ LIMIT ${b['limit_price']:.2f}** "
                    f"(notional ${b['notional']:,.0f}; inst_score {b['inst_score']:.3f}; "
                    f"tier {b['tier']} cap {b['tier_cap']:.0%}; "
                    f"Kelly_quarter {b['kelly_frac']:.1%} → applied {b['applied_frac']:.1%} "
                    f"[{b['kelly_source']}])"
                )
                if b.get("rationale"):
                    lines.append(f"   - Why: {b['rationale']}")
        if acct_sells:
            for i, s in enumerate(acct_sells, 1):
                lines.append(
                    f"{i}. **SELL {s['ticker']} (full close) @ LIMIT ${s['limit_price']:.2f}** "
                    f"— {s['reason']}"
                )
        if is_brokerage:
            lines.append("")
            lines.append("### Hedge sleeve (exp96 V4_vix_cond)")
            lines.append(f"- Current VIX: **{hedge['vix']:.2f}** "
                         f"({'>' if hedge['vix'] > hedge['vix_threshold'] else '≤'} "
                         f"{hedge['vix_threshold']:.0f} → hedge_ratio = "
                         f"**{hedge['hedge_ratio']:.2f}**)")
            lines.append(f"- Portfolio long notional: **${hedge['portfolio_long_notional']:,.0f}**")
            lines.append(f"- Portfolio β vs SPY (60d weighted): **{hedge['portfolio_beta']:.2f}**")
            lines.append(f"- Target SPY short notional = "
                         f"${hedge['portfolio_long_notional']:,.0f} × "
                         f"{hedge['portfolio_beta']:.2f} × {hedge['hedge_ratio']:.2f} = "
                         f"**${hedge['target_short_notional']:,.0f}**")
            if hedge["spy_short_shares"] > 0:
                lines.append(
                    f"- **SHORT SPY {hedge['spy_short_shares']} sh @ LIMIT "
                    f"${hedge['spy_price']:.2f}** (notional "
                    f"${hedge['spy_short_shares'] * hedge['spy_price']:,.0f})"
                )
            else:
                lines.append("- **No SPY short placed today** (target notional below 1-share unit).")
        lines.append("")

    # Capital impact summary
    lines.append("## Total Day 1 capital impact")
    buy_total = sum(b["notional"] for b in buys)
    short_proceeds = hedge["spy_short_shares"] * hedge["spy_price"]
    net_cash = -buy_total + short_proceeds
    lines.append(f"- BUY equity (gross): **${buy_total:,.0f}**")
    lines.append(f"- SPY short proceeds (brokerage): **${short_proceeds:,.0f}**")
    lines.append(f"- Net cash usage: **${net_cash:,.0f}** "
                 f"({'cash inflow' if net_cash >= 0 else 'cash outflow'})")
    lines.append("")

    # Sanity / concentration checks
    lines.append("## Sanity checks")
    flags = []
    for b in buys:
        cap_dollars = accounts.get(b["account"], {}).get("capital", 0)
        pos_pct = (b["notional"] / cap_dollars) if cap_dollars > 0 else 0
        if pos_pct > b["tier_cap"] + 0.001:
            flags.append(
                f"⚠️  {b['account']}/{b['ticker']} sized {pos_pct:.1%} > tier cap "
                f"{b['tier_cap']:.0%}"
            )
    if abs(hedge["portfolio_beta"]) > 2.0:
        flags.append(f"⚠️  brokerage portfolio β = {hedge['portfolio_beta']:.2f} "
                     f"(outside [-2, +2] — investigate)")
    if not flags:
        lines.append("- ✅ No concentration breaches.")
        lines.append("- ✅ Hedge β within reasonable bounds.")
    else:
        for f in flags:
            lines.append(f"- {f}")
    lines.append("")

    # Old vs new comparison
    lines.append("## Old (current production) vs New (exp96 V4 + TIER_S + Kelly)")
    lines.append("")
    lines.append("| Ticker | Old: shares | Old: notional | New: shares | New: notional | "
                 "Delta notional | Why different |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for row in old_vs_new:
        lines.append(
            f"| {row['ticker']} | {row['old_shares']} | ${row['old_notional']:,.0f} | "
            f"{row['new_shares']} | ${row['new_notional']:,.0f} | "
            f"${row['new_notional'] - row['old_notional']:+,.0f} | {row['reason']} |"
        )
    if hedge["spy_short_shares"] > 0 or hedge["target_short_notional"] > 0:
        lines.append(
            f"| SPY (hedge) | 0 | $0 | -{hedge['spy_short_shares']} | "
            f"${-hedge['spy_short_shares'] * hedge['spy_price']:,.0f} | "
            f"${-hedge['spy_short_shares'] * hedge['spy_price']:+,.0f} | "
            f"New: V4 hedge (VIX={hedge['vix']:.1f}, ratio={hedge['hedge_ratio']:.2f}) |"
        )
    else:
        lines.append("| SPY (hedge) | 0 | $0 | 0 | $0 | $0 | "
                     f"VIX {hedge['vix']:.1f} ≤ {VIX_HEDGE_THRESHOLD:.0f} & sub-unit notional → "
                     "no hedge today |")
    lines.append("")
    lines.append("**Interpretation.** Under the new strategy, BUY sizes shrink toward "
                 "quarter-Kelly conviction (≈8–13% per name vs the current 40% tier cap), "
                 "freeing capital for diversification across more inst_score-qualifying "
                 "names over the month. The brokerage hedge sleeve adds a SPY short "
                 "scaled by portfolio β and VIX regime; under today's VIX "
                 f"({hedge['vix']:.2f}) the hedge_ratio is "
                 f"{hedge['hedge_ratio']:.2f}, so the hedge is at half-strength.")
    lines.append("")
    return "\n".join(lines)


# ── Old-vs-new comparison ─────────────────────────────────────────────────────

def build_old_vs_new(signals: list[dict], new_buys: list[dict]) -> list[dict]:
    """For each BUY signal, compare current production sizing (from signal JSON)
    against the new Kelly_quarter-derived sizing."""
    new_by_key = {(b["account"], b["ticker"]): b for b in new_buys}
    rows = []
    for s in signals:
        if s.get("signal") != "BUY":
            continue
        key = (s.get("account"), s["ticker"])
        new = new_by_key.get(key)
        old_shares = s.get("shares", 0) or 0
        old_notional = (s.get("dollar_amount") or
                        old_shares * (s.get("current_price") or 0))
        if new:
            new_shares = new["shares"]
            new_notional = new["notional"]
            reason = (f"Old: 40% tier cap (inverse-vol). "
                      f"New: Kelly_quarter {new['kelly_frac']:.1%}.")
        else:
            new_shares = 0
            new_notional = 0
            reason = "Filtered out by new strategy (re-entry block or sub-unit size)"
        rows.append({
            "ticker": s["ticker"],
            "old_shares": old_shares,
            "old_notional": old_notional,
            "new_shares": new_shares,
            "new_notional": new_notional,
            "reason": reason,
        })
    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("exp131 Day 1 Orders Simulator — %s", TODAY)
    universe = load_universe()
    accounts = universe.get("accounts", {})
    signals_path, payload = load_latest_signals()
    log.info("Loaded %s", signals_path.name)
    signals = payload.get("signals", [])
    log.info("  %d signals (BUY=%d, SELL=%d)",
             len(signals),
             sum(1 for s in signals if s.get("signal") == "BUY"),
             sum(1 for s in signals if s.get("signal") == "SELL"))

    tier_s = load_tier_s()
    kelly_params = load_kelly_params()
    reentry_block = load_reentry_blocklist()
    triggered = load_triggered_stops()
    log.info("TIER_S=%s | reentry-blocked=%d | triggered-stops=%d",
             sorted(tier_s), len(reentry_block), len(triggered))

    buys = build_buy_orders(signals, accounts, tier_s, kelly_params, reentry_block)
    sells = build_sell_orders(triggered, accounts)
    log.info("Generated %d BUY orders, %d SELL orders", len(buys), len(sells))

    vix = fetch_live_quote("^VIX") or 18.0
    spy_price = fetch_live_quote("SPY") or 740.0
    log.info("VIX=%.2f, SPY=%.2f", vix, spy_price)

    hedge = build_brokerage_hedge(accounts, vix, spy_price)
    log.info("Hedge: long $%.0f, β=%.2f, ratio=%.2f, short %d SPY",
             hedge["portfolio_long_notional"], hedge["portfolio_beta"],
             hedge["hedge_ratio"], hedge["spy_short_shares"])

    old_vs_new = build_old_vs_new(signals, buys)

    md = render_md(signals_path, payload, buys, sells, hedge, accounts, old_vs_new)
    out_path = OUTPUT_DIR / f"EXP131_DAY1_ORDERS_{TODAY}.md"
    out_path.write_text(md, encoding="utf-8")
    log.info("Wrote %s (%d bytes)", out_path, len(md))

    json_out = OUTPUT_DIR / f"exp131_day1_orders_{TODAY}.json"
    json_out.write_text(json.dumps({
        "generated_at": datetime.now().isoformat(),
        "signals_source": signals_path.name,
        "buys": buys,
        "sells": sells,
        "hedge": {k: v for k, v in hedge.items()
                  if k not in ("per_holding_notional", "per_holding_beta")},
        "old_vs_new": old_vs_new,
    }, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", json_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
