"""exp_v14_banded_velocity — Stack v12 banded basket + v13 velocity gate.

Baseline: V8 (81fb7517): TQQQ sleeve=0.55, vix_max=18, decay=3bps/day,
  vix_velocity_gate_enabled=True, mode=max_rise, max_rise=0.5/day,
  30yr CAGR 44.86%, Sharpe 2.71, MaxDD -10.93%, $100k → $9.71B.

Hypothesis:
  v12 found Pareto-Sharpe wins by routing per-VIX-band (TQQQ/UPRO/SSO) but with
  a coarse single-snapshot VIX check. v13 found CAGR breakthrough by adding the
  velocity gate to a single-ticker configuration. v14 stacks BOTH:
    - banded basket determines (ticker, sleeve) per VIX band
    - velocity gate filters all bands: leverage fires only when VIX is also stable/falling
  If VIX is rising fast, no band fires → pure V5 fallback.

  The velocity gate + banded mask conjunction is already wired in strategy_backtest.py
  (line ~1157: band_mask = above_floor & (vix_aligned < vix_ceil) & ... & velocity_ok).

Search space (random sample, biased toward V8 baseline velocity first):
  band1_ticker in ["TQQQ", "UPRO"], band1_vix_max in [10, 12, 14], band1_sleeve in [0.50, 0.55, 0.60]
  band2_ticker in ["UPRO", "QLD"], band2_vix_max in [14, 16], band2_sleeve in [0.45, 0.50, 0.55]
  band3_ticker in ["SSO", "QLD"], band3_vix_max in [17, 18], band3_sleeve in [0.40, 0.50]
  vix_velocity_max_rise_per_day in [0.3, 0.5, 0.7, 1.0]
  (vix_velocity_mode fixed to max_rise, lookback=3 per V8 champion)

Cap: 150 attempts, random sampling with V8-baseline velocity params prioritised first.

Reliability gates (same as v11/v12/v13):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -20%
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from strategy_backtest import BacktestConfig, run_strategy_backtest  # noqa: E402

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp_v14")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v14_banded_velocity_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v14_banded_velocity_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v11/v12/v13)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# ── Universe (same as v5/v9/v10/v11/v12/v13) ──────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V8 backbone — all V5/V6/V7/V8 params baked in ────────────────────────────
BASELINE = {
    "cash_buffer_band_low":  -0.5,
    "cash_buffer_band_mid":  0.0,
    "cash_buffer_band_high": 0.5,
    "inst_threshold":        0.04,
    "position_size_pct":     0.08,
    "position_sizing_mode":  "flat",
    "kelly_fraction":        0.2,
    # V5 trend override
    "trend_override_spy_ma_pct":   0.05,
    "trend_override_vix_max":      16.0,
    "trend_override_relaxed_inst": 0.005,
    # V5 per-ticker momentum
    "per_ticker_momentum_ma_window":    100,
    "per_ticker_momentum_pct":          0.08,
    "per_ticker_momentum_relaxed_inst": 0.005,
    # V7 single-ticker defaults (kept for the single-ticker sleeve fallback; banded overrides)
    "leveraged_etf_ticker":     "TQQQ",
    "leveraged_etf_vix_max":    18.0,
    "leveraged_etf_sleeve_pct": 0.55,
    "leveraged_etf_decay_bps":  3.0,
    # V8 velocity gate defaults
    "vix_velocity_mode":             "max_rise",
    "vix_velocity_lookback_days":    3,
    "vix_velocity_max_rise_per_day": 0.5,  # V8 champion value
}

MAX_ATTEMPTS = 150

# ── Build search grid ─────────────────────────────────────────────────────────
_BAND1_TICKERS  = ["TQQQ", "UPRO"]
_BAND1_VIX_MAX  = [10.0, 12.0, 14.0]
_BAND1_SLEEVES  = [0.50, 0.55, 0.60]
_BAND2_TICKERS  = ["UPRO", "QLD"]
_BAND2_VIX_MAX  = [14.0, 16.0]
_BAND2_SLEEVES  = [0.45, 0.50, 0.55]
_BAND3_TICKERS  = ["SSO", "QLD"]
_BAND3_VIX_MAX  = [17.0, 18.0]
_BAND3_SLEEVES  = [0.40, 0.50]
_MAX_RISE_VALS  = [0.3, 0.5, 0.7, 1.0]  # velocity gate: 0.5 = V8 champion

# Full grid — 2*3*3 * 2*2*3 * 2*2 * 4 = 18*12*4*4 = 3456 total
# We sample 150 randomly, biased toward V8-velocity-first by putting max_rise=0.5 combos first
all_params = []
for b1t in _BAND1_TICKERS:
    for b1v in _BAND1_VIX_MAX:
        for b1s in _BAND1_SLEEVES:
            for b2t in _BAND2_TICKERS:
                for b2v in _BAND2_VIX_MAX:
                    for b2s in _BAND2_SLEEVES:
                        for b3t in _BAND3_TICKERS:
                            for b3v in _BAND3_VIX_MAX:
                                for b3s in _BAND3_SLEEVES:
                                    for mr in _MAX_RISE_VALS:
                                        all_params.append({
                                            "band1_ticker":              b1t,
                                            "band1_vix_max":             b1v,
                                            "band1_sleeve":              b1s,
                                            "band2_ticker":              b2t,
                                            "band2_vix_max":             b2v,
                                            "band2_sleeve":              b2s,
                                            "band3_ticker":              b3t,
                                            "band3_vix_max":             b3v,
                                            "band3_sleeve":              b3s,
                                            "vix_velocity_max_rise_per_day": mr,
                                        })

# Partition: V8-velocity first (max_rise == 0.5), then shuffle rest
v8_vel_first  = [p for p in all_params if p["vix_velocity_max_rise_per_day"] == 0.5]
others        = [p for p in all_params if p["vix_velocity_max_rise_per_day"] != 0.5]
random.seed(42)
random.shuffle(v8_vel_first)
random.shuffle(others)
SEARCH_SPACE = (v8_vel_first + others)[:MAX_ATTEMPTS]


def _config_hash(params: dict) -> str:
    s = json.dumps(params, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def _make_backtest_config(params: dict, window: str, label: str) -> BacktestConfig:
    start, end = WINDOWS[window]
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        initial_capital=100_000.0,
        rebalance_frequency="weekly",
        # Cash buffer — V4 graduated mode
        cash_buffer_enabled=True,
        vix_threshold=18.0,
        cash_buffer_mode="graduated",
        cash_buffer_band_low=float(BASELINE["cash_buffer_band_low"]),
        cash_buffer_band_mid=float(BASELINE["cash_buffer_band_mid"]),
        cash_buffer_band_high=float(BASELINE["cash_buffer_band_high"]),
        # Signal gates
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=float(BASELINE["inst_threshold"]),
        enable_recovery_mode=True,
        # Position sizing
        position_size_pct=float(BASELINE["position_size_pct"]),
        position_sizing_mode=str(BASELINE["position_sizing_mode"]),
        sizing_kelly_multiplier=float(BASELINE["kelly_fraction"]),
        # Costs
        cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0,
        transaction_cost_bps=5.0,
        commission_per_trade=0.0,
        # V5 trend override
        trend_override_enabled=True,
        trend_override_spy_ma_pct=float(BASELINE["trend_override_spy_ma_pct"]),
        trend_override_vix_max=float(BASELINE["trend_override_vix_max"]),
        trend_override_relaxed_inst=float(BASELINE["trend_override_relaxed_inst"]),
        # V5 per-ticker momentum override
        per_ticker_momentum_override_enabled=True,
        per_ticker_momentum_ma_window=int(BASELINE["per_ticker_momentum_ma_window"]),
        per_ticker_momentum_pct=float(BASELINE["per_ticker_momentum_pct"]),
        per_ticker_momentum_relaxed_inst=float(BASELINE["per_ticker_momentum_relaxed_inst"]),
        # V6/V7 single-ticker sleeve (needed; banded mode overrides these when banded=True)
        leveraged_etf_enabled=True,
        leveraged_etf_ticker=str(BASELINE["leveraged_etf_ticker"]),
        leveraged_etf_vix_max=float(BASELINE["leveraged_etf_vix_max"]),
        leveraged_etf_sleeve_pct=float(BASELINE["leveraged_etf_sleeve_pct"]),
        leveraged_etf_decay_bps_per_day=float(BASELINE["leveraged_etf_decay_bps"]),
        # v12: banded basket — ENABLED for v14
        leveraged_etf_banded_enabled=True,
        leveraged_etf_band1_ticker=str(params["band1_ticker"]),
        leveraged_etf_band1_vix_max=float(params["band1_vix_max"]),
        leveraged_etf_band1_sleeve=float(params["band1_sleeve"]),
        leveraged_etf_band2_ticker=str(params["band2_ticker"]),
        leveraged_etf_band2_vix_max=float(params["band2_vix_max"]),
        leveraged_etf_band2_sleeve=float(params["band2_sleeve"]),
        leveraged_etf_band3_ticker=str(params["band3_ticker"]),
        leveraged_etf_band3_vix_max=float(params["band3_vix_max"]),
        leveraged_etf_band3_sleeve=float(params["band3_sleeve"]),
        # V8 velocity gate — ENABLED for v14 (mode fixed to max_rise per V8 champion)
        vix_velocity_gate_enabled=True,
        vix_velocity_mode=str(BASELINE["vix_velocity_mode"]),
        vix_velocity_lookback_days=int(BASELINE["vix_velocity_lookback_days"]),
        vix_velocity_max_rise_per_day=float(params["vix_velocity_max_rise_per_day"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v14_{h}_{window}"
    try:
        cfg = _make_backtest_config(params, window, label)
        result = run_strategy_backtest(cfg)
        m = result.metrics
        return {
            "sharpe":       float(m.get("sharpe", 0.0)),
            "cagr":         float(m.get("cagr", 0.0)),
            "max_drawdown": float(m.get("max_drawdown", 0.0)),
        }
    except Exception as e:
        log.warning("  ERROR %s %s: %s", h, window, e)
        traceback.print_exc()
        return None


def _load_frontier() -> dict:
    if FRONTIER_FILE.exists():
        try:
            return json.loads(FRONTIER_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"survivors": [], "meta": {
        "W6_kill_threshold":       KILL_W6_SHARPE,
        "W3_kill_threshold":       KILL_W3_SHARPE,
        "precovid_kill_threshold": KILL_PRECOVID_SHARPE,
        "30yr_cagr_min":           KILL_30YR_CAGR,
        "30yr_maxdd_min":          KILL_30YR_MAXDD,
        "baseline_hash":           "81fb7517",
        "note": (
            "v14: Banded basket (v12) + VIX velocity gate (V8). "
            "Both already conjunctioned in strategy_backtest.py band_mask (velocity_ok applied per band). "
            "V8 backbone (TQQQ 0.55/18/3bps, max_rise=0.5) + banded routing. "
            "Goal: beat V8 (30yr CAGR 44.86%, Sharpe 2.71, MaxDD -10.93%)."
        ),
    }}


def _save_frontier(frontier: dict) -> None:
    FRONTIER_FILE.write_text(json.dumps(frontier, indent=2), encoding="utf-8")


def _log_attempt(record: dict) -> None:
    with ATTEMPTS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _git_commit_push(msg: str) -> None:
    try:
        subprocess.run(
            ["git", "add",
             "output/exp_v14_banded_velocity_frontier.json",
             "output/exp_v14_banded_velocity_attempts.jsonl"],
            cwd=ROOT, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "commit", "--allow-empty", "-m", msg],
            cwd=ROOT, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "push"],
            cwd=ROOT, check=True, capture_output=True, timeout=60
        )
        log.info("  git push ok: %s", msg)
    except Exception as e:
        log.warning("  git error: %s", e)


def _update_agent_notes(attempts: int, survivors: int, top_cagr: float, top_maxdd: float) -> None:
    entry = (
        f"\n## exp_v14_banded_velocity progress — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"baseline: 81fb7517 (V8 TQQQ 0.55/18/3bps + velocity max_rise=0.5, 30yr CAGR 44.86% MaxDD -10.93%)\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v14_banded_velocity starting ===")
    log.info("Baseline: 81fb7517 (V8) -> 30yr CAGR 44.86%% Sharpe 2.71 MaxDD -10.93%%")
    log.info("V14: banded basket + velocity gate stacked (already conjuncted in strategy_backtest.py)")
    log.info("Kill thresholds: W6>=%.2f W3>=%.2f pre_covid>=%.2f 30yr_cagr>=%.1f%% 30yr_maxdd>=%.0f%%",
             KILL_W6_SHARPE, KILL_W3_SHARPE, KILL_PRECOVID_SHARPE,
             KILL_30YR_CAGR * 100, KILL_30YR_MAXDD * 100)
    log.info("Search space: %d parameter sets (sampled from 3456-cell grid, V8-velocity first)", len(SEARCH_SPACE))

    frontier = _load_frontier()
    survivors = frontier["survivors"]
    n_survivors = len(survivors)

    n_attempts = 0
    seen_hashes: set[str] = set()
    if ATTEMPTS_FILE.exists():
        for line in ATTEMPTS_FILE.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                n_attempts += 1
                seen_hashes.add(rec.get("hash", ""))
            except Exception:
                pass

    log.info("Resuming: %d attempts so far, %d survivors", n_attempts, n_survivors)

    COMMIT_EVERY  = 10
    NOTES_EVERY   = 10

    top_cagr  = max((s["30yr"]["cagr"] for s in survivors), default=0.0)
    top_maxdd = min((s["30yr"]["max_drawdown"] for s in survivors), default=0.0)

    for params in SEARCH_SPACE:
        if n_attempts >= MAX_ATTEMPTS:
            break

        h = _config_hash(params)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        n_attempts += 1
        param_label = (
            f"b1={params['band1_ticker']}@{params['band1_vix_max']:.0f}s{params['band1_sleeve']} "
            f"b2={params['band2_ticker']}@{params['band2_vix_max']:.0f}s{params['band2_sleeve']} "
            f"b3={params['band3_ticker']}@{params['band3_vix_max']:.0f}s{params['band3_sleeve']} "
            f"vel={params['vix_velocity_max_rise_per_day']}"
        )

        attempt_rec = {
            "attempt": n_attempts,
            "hash":    h,
            "params":  params,
            "ts":      datetime.now().isoformat(),
            "outcome": "pending",
            "windows": {},
        }

        log.info("[%d/%d] testing %s: %s", n_attempts, MAX_ATTEMPTS, h, param_label)

        # Gate 1: W6
        w6 = _run_window(params, "W6", h)
        if w6 is None:
            attempt_rec["outcome"] = "error_W6"
            attempt_rec["reliability_gate"] = "ERROR"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["W6"] = w6
        if w6["sharpe"] < KILL_W6_SHARPE:
            log.info("  KILL W6 Sharpe=%.2f < %.2f", w6["sharpe"], KILL_W6_SHARPE)
            attempt_rec["outcome"] = "killed_W6"
            attempt_rec["reliability_gate"] = f"FAIL W6 sharpe={w6['sharpe']:.2f}"
            _log_attempt(attempt_rec)
            if n_attempts % COMMIT_EVERY == 0:
                _git_commit_push(f"exp_v14 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
            continue

        # Gate 2: W3
        w3 = _run_window(params, "W3", h)
        if w3 is None:
            attempt_rec["outcome"] = "error_W3"
            attempt_rec["reliability_gate"] = "ERROR"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["W3"] = w3
        if w3["sharpe"] < KILL_W3_SHARPE:
            log.info("  KILL W3 Sharpe=%.2f < %.2f", w3["sharpe"], KILL_W3_SHARPE)
            attempt_rec["outcome"] = "killed_W3"
            attempt_rec["reliability_gate"] = f"FAIL W3 sharpe={w3['sharpe']:.2f}"
            _log_attempt(attempt_rec)
            if n_attempts % COMMIT_EVERY == 0:
                _git_commit_push(f"exp_v14 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
            continue

        # Gate 3: pre_covid
        pc = _run_window(params, "pre_covid", h)
        if pc is None:
            attempt_rec["outcome"] = "error_precovid"
            attempt_rec["reliability_gate"] = "ERROR"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["pre_covid"] = pc
        if pc["sharpe"] < KILL_PRECOVID_SHARPE:
            log.info("  KILL pre_covid Sharpe=%.2f < %.2f", pc["sharpe"], KILL_PRECOVID_SHARPE)
            attempt_rec["outcome"] = "killed_precovid"
            attempt_rec["reliability_gate"] = f"FAIL pre_covid sharpe={pc['sharpe']:.2f}"
            _log_attempt(attempt_rec)
            continue

        # Gate 4: 30yr (most expensive — only run if all prior pass)
        y30 = _run_window(params, "30yr", h)
        if y30 is None:
            attempt_rec["outcome"] = "error_30yr"
            attempt_rec["reliability_gate"] = "ERROR"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["30yr"] = y30
        cagr_ok = y30["cagr"] >= KILL_30YR_CAGR
        dd_ok   = y30["max_drawdown"] >= KILL_30YR_MAXDD
        if not (cagr_ok and dd_ok):
            log.info("  KILL 30yr CAGR=%.2f%% (need >=%.1f%%) MaxDD=%.1f%% (need >=%.0f%%)",
                     y30["cagr"] * 100, KILL_30YR_CAGR * 100,
                     y30["max_drawdown"] * 100, KILL_30YR_MAXDD * 100)
            attempt_rec["outcome"] = "killed_30yr"
            attempt_rec["reliability_gate"] = (
                f"FAIL 30yr cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            )
            _log_attempt(attempt_rec)
            continue

        # ── SURVIVOR ──────────────────────────────────────────────────────────
        n_survivors += 1
        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
        )

        survivor = {
            "rank":      n_survivors,
            "hash":      h,
            "params":    params,
            "W6":        w6,
            "W3":        w3,
            "pre_covid": pc,
            "30yr":      y30,
            "attempt":   n_attempts,
            "ts":        datetime.now().isoformat(),
        }
        survivors.append(survivor)
        frontier["survivors"] = survivors
        _save_frontier(frontier)
        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        if y30["cagr"] > top_cagr:
            top_cagr = y30["cagr"]
        if y30["max_drawdown"] < top_maxdd:
            top_maxdd = y30["max_drawdown"]

        log.info("  SURVIVOR #%d hash=%s: W6=%.2f W3=%.2f pc=%.2f 30yr_CAGR=%.2f%% MaxDD=%.1f%%",
                 n_survivors, h, w6["sharpe"], w3["sharpe"], pc["sharpe"],
                 y30["cagr"] * 100, y30["max_drawdown"] * 100)
        log.info("    params: %s", json.dumps(params))

        commit_msg = (
            f"exp_v14 survivor {h}: "
            f"CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / "
            f"MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"{params['band1_ticker']}+{params['band2_ticker']}+{params['band3_ticker']} "
            f"vel={params['vix_velocity_max_rise_per_day']}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=== exp_v14 done: %d attempts, %d survivors ===", n_attempts, n_survivors)

    frontier["final_stats"] = {
        "total_attempts":        n_attempts,
        "total_survivors":       n_survivors,
        "attempts_per_survivor": round(n_attempts / max(1, n_survivors), 1),
        "top_30yr_cagr":         top_cagr,
        "top_30yr_maxdd":        top_maxdd,
        "ts_final":              datetime.now().isoformat(),
    }
    _save_frontier(frontier)

    top3 = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[:3]
    log.info("Top-3 survivors by 30yr CAGR:")
    for i, s in enumerate(top3, 1):
        log.info("  #%d hash=%s CAGR=%.2f%% MaxDD=%.1f%% W6=%.2f W3=%.2f pc=%.2f",
                 i, s["hash"], s["30yr"]["cagr"] * 100, s["30yr"]["max_drawdown"] * 100,
                 s["W6"]["sharpe"], s["W3"]["sharpe"], s["pre_covid"]["sharpe"])
        log.info("     params: %s", json.dumps(s["params"]))

    # Compare vs V8 baseline
    if n_survivors == 0:
        verdict = (
            "Zero survivors in %d attempts. Banded+velocity stack too restrictive — "
            "combining the two constraints cuts too many days. Consider (1) raising "
            "velocity max_rise threshold or (2) loosening band3 vix_max to capture "
            "more calm-VIX days." % n_attempts
        )
        beats_v8 = False
    else:
        best = top3[0] if top3 else {}
        beats_v8 = top_cagr > 0.4486 and top_maxdd > -0.1093
        verdict = (
            "%d survivors. Best: %s (30yr CAGR %.2f%% MaxDD %.1f%%). "
            "V8 ref (81fb7517): 30yr CAGR 44.86%% MaxDD -10.93%%. "
            "CAGR delta: %+.2fpp. MaxDD delta: %+.2fpp. "
            "v14 Pareto-beats-V8: %s."
            % (
                n_survivors,
                best.get("hash", "n/a"),
                top_cagr * 100,
                top_maxdd * 100,
                (top_cagr - 0.4486) * 100,
                (top_maxdd - (-0.1093)) * 100,
                "YES" if beats_v8 else "NO",
            )
        )

    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)
    note_entry = (
        f"\n## exp_v14_banded_velocity FINAL — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={n_attempts}, survivors={n_survivors}, "
        f"ratio={n_attempts/max(1,n_survivors):.1f} attempts/survivor, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}%\n"
        f"V8 ref 81fb7517: TQQQ 0.55/18/3bps + max_rise=0.5 — 30yr CAGR 44.86% MaxDD -10.93%\n"
        f"verdict: {verdict}\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(note_entry)

    _git_commit_push(
        f"exp_v14 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"top_cagr={top_cagr*100:.1f}% maxdd={top_maxdd*100:.1f}%"
    )

    log.info("Verdict: %s", verdict)


if __name__ == "__main__":
    main()
