"""exp_v24_tighter_threshold — push position_recent_loss_threshold tighter than V15's -0.010.

Baseline: V15 (08d6c982): same as V14 but threshold=-0.010 (1d only, scale=0.0).
V15: 30yr CAGR 107.91% / Sharpe 4.38 / MaxDD -5.53% / W6 Sharpe 5.89.

Hypothesis: V15's -0.010 was at the bottom of v23's search grid (-0.018 to -0.010).
True optimum may be tighter. Test -0.005 to -0.009 to find where over-filtering kicks in.
Also test lookback=2/3 and scale=0.10/0.25 at tighter thresholds for partial dampening.

V16 candidate: Pareto-superior to V15 (30yr CAGR > 107.91%, Sharpe > 4.38, MaxDD > -5.53%),
or alt: CAGR >= 100% with significantly better MaxDD (>= -4.5%).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import random
import subprocess
import sys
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
log = logging.getLogger("exp_v24")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v24_tighter_threshold_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v24_tighter_threshold_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v13-v23)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# V15 reference (08d6c982)
V15_30YR_CAGR   = 1.0791
V15_30YR_SHARPE = 4.38
V15_30YR_MAXDD  = -0.0553
V15_W6_SHARPE   = 5.89

# V16 candidate thresholds — must beat V15 on all three (Pareto) or alt
V16_PARETO_CAGR   = V15_30YR_CAGR
V16_PARETO_SHARPE = V15_30YR_SHARPE
V16_PARETO_MAXDD  = V15_30YR_MAXDD   # must be >= (less negative or equal)
# Alt: high CAGR with much better MaxDD
V16_ALT_CAGR   = 1.00   # >= 100%
V16_ALT_MAXDD  = -0.045  # significantly safer

# ── Universe (same as v5-v23) ──────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V15 backbone (fixed) ───────────────────────────────────────────────────────
# All V14 fields + threshold=-0.010 (V15 promoted single-knob change)
# SEARCH PARAMS: threshold (tighter), lookback_days, scale
BACKBONE = {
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
    # V7 (V11 uses TQQQ)
    "leveraged_etf_ticker":     "TQQQ",
    "leveraged_etf_vix_max":    18.0,
    "leveraged_etf_sleeve_pct": 0.55,
    "leveraged_etf_decay_bps":  3.0,
    # V10 multi-tf velocity
    "vix_velocity_max_rise_per_day":        0.3,
    "vix_velocity_secondary_lookback_days": 7,
    # V11 VVIX gate
    "vvix_max":                      125.0,
    "vvix_velocity_max_rise_per_day": 1.0,
    "vvix_velocity_lookback_days":    2,
    # V14 adaptive sleeve (same as V15 — single-knob change was threshold only)
    "adaptive_sleeve_min":             0.40,
    "adaptive_sleeve_max":             0.92,
    "adaptive_sleeve_velocity_ceiling": 0.25,
    # tqqq_momentum OFF
    "tqqq_momentum_gate_enabled":  False,
    "tqqq_momentum_ma_window":     50,
    "tqqq_momentum_min_above_pct": -0.05,
}

MAX_ATTEMPTS = 80
RANDOM_SEED  = 24


def _build_search_space() -> list[dict]:
    """Grid over: tighter 1d threshold + lookback_days + scale + control configs."""
    # Primary: tighter thresholds than V15's -0.010 + control points
    rl_1d_thresholds = [-0.005, -0.006, -0.007, -0.008, -0.009, -0.010, -0.012]

    # Lookback: V15 uses 1d; test 2/3 at tighter thresholds
    lookback_days_vals = [1, 2, 3]

    # Scale: V15 uses 0.0 (full disable); test partial dampening at tighter thresholds
    scale_vals = [0.0, 0.10, 0.25]

    # Also include multi-day stacked filters from v23 as controls
    # Best v23 multi-day configs with threshold=-0.010 (to confirm v23 finding)
    multi_day_controls = [
        # Best v23 winner: t1d=-0.010, 3d=off, 5d=off (V15 baseline — already in grid)
        # v23 rank 2: t1d=-0.010, 3d ON -0.03, 5d ON -0.05, any
        {
            "position_recent_loss_threshold": -0.010,
            "position_recent_loss_lookback_days": 1,
            "position_recent_loss_scale": 0.0,
            "position_filter_3d_enabled": True,
            "position_filter_3d_threshold": -0.03,
            "position_filter_5d_enabled": True,
            "position_filter_5d_threshold": -0.05,
            "position_filter_stack_mode": "any",
        },
        # Push: tighter threshold + multi-day stacking
        {
            "position_recent_loss_threshold": -0.007,
            "position_recent_loss_lookback_days": 1,
            "position_recent_loss_scale": 0.0,
            "position_filter_3d_enabled": True,
            "position_filter_3d_threshold": -0.03,
            "position_filter_5d_enabled": True,
            "position_filter_5d_threshold": -0.05,
            "position_filter_stack_mode": "any",
        },
        {
            "position_recent_loss_threshold": -0.006,
            "position_recent_loss_lookback_days": 1,
            "position_recent_loss_scale": 0.0,
            "position_filter_3d_enabled": True,
            "position_filter_3d_threshold": -0.04,
            "position_filter_5d_enabled": True,
            "position_filter_5d_threshold": -0.07,
            "position_filter_stack_mode": "any",
        },
    ]

    space = []
    # Primary grid: single-gate only (no multi-day stacking) — cleanest signal
    for t1d, lb, scale in itertools.product(rl_1d_thresholds, lookback_days_vals, scale_vals):
        space.append({
            "position_recent_loss_threshold": t1d,
            "position_recent_loss_lookback_days": lb,
            "position_recent_loss_scale": scale,
            "position_filter_3d_enabled": False,
            "position_filter_3d_threshold": -0.04,
            "position_filter_5d_enabled": False,
            "position_filter_5d_threshold": -0.07,
            "position_filter_stack_mode": "any",
        })

    # Add multi-day controls
    space.extend(multi_day_controls)

    # Dedup by key tuple
    seen = set()
    deduped = []
    for p in space:
        key_parts = {
            "t1d": p["position_recent_loss_threshold"],
            "lb":  p["position_recent_loss_lookback_days"],
            "sc":  p["position_recent_loss_scale"],
            "en3": p["position_filter_3d_enabled"],
            "t3":  p["position_filter_3d_threshold"] if p["position_filter_3d_enabled"] else None,
            "en5": p["position_filter_5d_enabled"],
            "t5":  p["position_filter_5d_threshold"] if p["position_filter_5d_enabled"] else None,
            "mode": p["position_filter_stack_mode"] if (p["position_filter_3d_enabled"] or p["position_filter_5d_enabled"]) else None,
        }
        key = json.dumps(key_parts, sort_keys=True)
        if key not in seen:
            seen.add(key)
            deduped.append(p)

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(deduped)
    return deduped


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
        cash_buffer_band_low=float(BACKBONE["cash_buffer_band_low"]),
        cash_buffer_band_mid=float(BACKBONE["cash_buffer_band_mid"]),
        cash_buffer_band_high=float(BACKBONE["cash_buffer_band_high"]),
        # Signal gates
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=float(BACKBONE["inst_threshold"]),
        enable_recovery_mode=True,
        # Position sizing
        position_size_pct=float(BACKBONE["position_size_pct"]),
        position_sizing_mode=str(BACKBONE["position_sizing_mode"]),
        sizing_kelly_multiplier=float(BACKBONE["kelly_fraction"]),
        # Costs
        cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0,
        transaction_cost_bps=5.0,
        commission_per_trade=0.0,
        # V5 trend override
        trend_override_enabled=True,
        trend_override_spy_ma_pct=float(BACKBONE["trend_override_spy_ma_pct"]),
        trend_override_vix_max=float(BACKBONE["trend_override_vix_max"]),
        trend_override_relaxed_inst=float(BACKBONE["trend_override_relaxed_inst"]),
        # V5 per-ticker momentum override
        per_ticker_momentum_override_enabled=True,
        per_ticker_momentum_ma_window=int(BACKBONE["per_ticker_momentum_ma_window"]),
        per_ticker_momentum_pct=float(BACKBONE["per_ticker_momentum_pct"]),
        per_ticker_momentum_relaxed_inst=float(BACKBONE["per_ticker_momentum_relaxed_inst"]),
        # V7 single-ticker sleeve (TQQQ)
        leveraged_etf_enabled=True,
        leveraged_etf_ticker=str(BACKBONE["leveraged_etf_ticker"]),
        leveraged_etf_vix_max=float(BACKBONE["leveraged_etf_vix_max"]),
        leveraged_etf_sleeve_pct=float(BACKBONE["leveraged_etf_sleeve_pct"]),
        leveraged_etf_decay_bps_per_day=float(BACKBONE["leveraged_etf_decay_bps"]),
        # V8 VIX velocity gate
        vix_velocity_gate_enabled=True,
        vix_velocity_mode="max_rise",
        vix_velocity_lookback_days=3,
        vix_velocity_max_rise_per_day=float(BACKBONE["vix_velocity_max_rise_per_day"]),
        # V10 multi-timeframe velocity gate
        vix_velocity_multi_timeframe_enabled=True,
        vix_velocity_secondary_lookback_days=int(BACKBONE["vix_velocity_secondary_lookback_days"]),
        # V9/V10 adaptive sleeve — V14 fixed values (unchanged in V15)
        adaptive_sleeve_enabled=True,
        adaptive_sleeve_min=float(BACKBONE["adaptive_sleeve_min"]),
        adaptive_sleeve_max=float(BACKBONE["adaptive_sleeve_max"]),
        adaptive_sleeve_velocity_floor=0.0,
        adaptive_sleeve_velocity_ceiling=float(BACKBONE["adaptive_sleeve_velocity_ceiling"]),
        # V11 VVIX gate
        vvix_gate_enabled=True,
        vvix_max=float(BACKBONE["vvix_max"]),
        vvix_velocity_max_rise_per_day=float(BACKBONE["vvix_velocity_max_rise_per_day"]),
        vvix_velocity_lookback_days=int(BACKBONE["vvix_velocity_lookback_days"]),
        # V14/V15 position_recent_loss gate — SEARCH PARAMS
        position_recent_loss_gate_enabled=True,
        position_recent_loss_lookback_days=int(params["position_recent_loss_lookback_days"]),
        position_recent_loss_threshold=float(params["position_recent_loss_threshold"]),
        position_recent_loss_scale=float(params["position_recent_loss_scale"]),
        # Multi-day stacked gates (from v23) — SEARCH PARAMS (mostly off)
        position_filter_3d_enabled=bool(params["position_filter_3d_enabled"]),
        position_filter_3d_threshold=float(params["position_filter_3d_threshold"]),
        position_filter_5d_enabled=bool(params["position_filter_5d_enabled"]),
        position_filter_5d_threshold=float(params["position_filter_5d_threshold"]),
        position_filter_stack_mode=str(params["position_filter_stack_mode"]),
        # tqqq_momentum OFF
        tqqq_momentum_gate_enabled=bool(BACKBONE["tqqq_momentum_gate_enabled"]),
        tqqq_momentum_ma_window=int(BACKBONE["tqqq_momentum_ma_window"]),
        tqqq_momentum_min_above_pct=float(BACKBONE["tqqq_momentum_min_above_pct"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v24_{h}_{window}"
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
        "baseline_hash":           "08d6c982",
        "v15_30yr_cagr":           V15_30YR_CAGR,
        "v15_30yr_sharpe":         V15_30YR_SHARPE,
        "v15_30yr_maxdd":          V15_30YR_MAXDD,
        "v15_w6_sharpe":           V15_W6_SHARPE,
        "note": (
            "v24: tighter position_recent_loss_threshold below V15's -0.010. "
            "V15 backbone (TQQQ vix_max=18, multi-tf velocity 3d+7d/0.3, "
            "VVIX gate 125/1.0/2, adaptive sleeve 0.40-0.92/vel_ceil=0.25) fixed. "
            "Search: threshold {-0.005..-0.012}, lookback {1/2/3}, scale {0.0/0.10/0.25}. "
            "Goal: V16 candidate (Pareto-superior to V15 or CAGR>=100%+MaxDD>=-4.5%)."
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
             "output/exp_v24_tighter_threshold_frontier.json",
             "output/exp_v24_tighter_threshold_attempts.jsonl"],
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
        f"\n## exp_v24_tighter_threshold progress -- {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"V15 ref 08d6c982: threshold=-0.010 lb=1 scale=0.0, "
        f"30yr CAGR 107.91% Sharpe 4.38 MaxDD -5.53% W6 Sharpe 5.89\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v24_tighter_threshold starting ===")
    log.info("Baseline: 08d6c982 (V15: V14+threshold=-0.010 lb=1 scale=0.0)")
    log.info("V15: 30yr CAGR 107.91%% Sharpe 4.38 MaxDD -5.53%% W6 Sharpe 5.89")
    log.info("Kill thresholds: W6>=%.2f W3>=%.2f pre_covid>=%.2f 30yr_cagr>=%.1f%% 30yr_maxdd>=%.0f%%",
             KILL_W6_SHARPE, KILL_W3_SHARPE, KILL_PRECOVID_SHARPE,
             KILL_30YR_CAGR * 100, KILL_30YR_MAXDD * 100)

    search_space = _build_search_space()
    log.info("Search space: %d parameter sets (shuffled, cap %d)", len(search_space), MAX_ATTEMPTS)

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

    COMMIT_EVERY = 10
    NOTES_EVERY  = 10

    top_cagr  = max((s["30yr"]["cagr"] for s in survivors), default=0.0)
    top_maxdd = min((s["30yr"]["max_drawdown"] for s in survivors), default=0.0)

    def _is_v16_pareto(y30: dict) -> bool:
        return (
            y30["cagr"]             >= V16_PARETO_CAGR
            and y30["sharpe"]       >= V16_PARETO_SHARPE
            and y30["max_drawdown"] >= V16_PARETO_MAXDD
        )

    def _is_v16_alt(y30: dict) -> bool:
        return (
            y30["cagr"]             >= V16_ALT_CAGR
            and y30["max_drawdown"] >= V16_ALT_MAXDD
        )

    for params in search_space:
        if n_attempts >= MAX_ATTEMPTS:
            break

        h = _config_hash(params)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        n_attempts += 1
        param_label = (
            f"t1d={params['position_recent_loss_threshold']:.3f} "
            f"lb={params['position_recent_loss_lookback_days']} "
            f"sc={params['position_recent_loss_scale']:.2f}"
        )
        if params["position_filter_3d_enabled"] or params["position_filter_5d_enabled"]:
            param_label += f" +multi_day"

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
                _git_commit_push(f"exp_v24 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v24 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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

        # Gate 4: 30yr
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
        is_pareto = _is_v16_pareto(y30)
        is_alt    = _is_v16_alt(y30)
        v16_tag = ""
        if is_pareto:
            v16_tag = " [V16_PARETO]"
        elif is_alt:
            v16_tag = " [V16_ALT]"

        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            + v16_tag
        )

        survivor = {
            "rank":       n_survivors,
            "hash":       h,
            "params":     params,
            "W6":         w6,
            "W3":         w3,
            "pre_covid":  pc,
            "30yr":       y30,
            "v16_pareto": is_pareto,
            "v16_alt":    is_alt,
            "ts":         datetime.now().isoformat(),
        }
        survivors.append(survivor)

        if y30["cagr"] > top_cagr:
            top_cagr = y30["cagr"]
        if y30["max_drawdown"] < top_maxdd:
            top_maxdd = y30["max_drawdown"]

        log.info(
            "  SURVIVOR #%d %s: 30yr CAGR=%.2f%% Sharpe=%.2f MaxDD=%.1f%% "
            "W6 Sharpe=%.2f%s",
            n_survivors, h,
            y30["cagr"] * 100, y30["sharpe"],
            y30["max_drawdown"] * 100,
            w6["sharpe"],
            v16_tag,
        )

        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        frontier["survivors"] = survivors
        _save_frontier(frontier)

        # Git commit per survivor
        commit_msg = (
            f"exp_v24 survivor {h}: CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"t1d={params['position_recent_loss_threshold']:.3f} "
            f"lb={params['position_recent_loss_lookback_days']} "
            f"sc={params['position_recent_loss_scale']:.2f}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

        if n_attempts % COMMIT_EVERY == 0 and attempt_rec["outcome"] != "survivor":
            _git_commit_push(f"exp_v24 checkpoint: {n_attempts} attempts, {n_survivors} survivors")

    # Final pass
    frontier["survivors"] = survivors
    _save_frontier(frontier)
    _git_commit_push(
        f"exp_v24 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"top 30yr CAGR {top_cagr*100:.1f}% top MaxDD {top_maxdd*100:.1f}%"
    )
    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    v16_candidates = [s for s in survivors if s.get("v16_pareto") or s.get("v16_alt")]
    log.info("=== DONE: %d attempts, %d survivors, %d V16 candidates ===",
             n_attempts, n_survivors, len(v16_candidates))
    if v16_candidates:
        log.info("Top V16 candidates (by 30yr CAGR):")
        for s in sorted(v16_candidates, key=lambda x: x["30yr"]["cagr"], reverse=True)[:5]:
            log.info(
                "  %s: 30yr CAGR=%.2f%% Sharpe=%.2f MaxDD=%.1f%% W6=%.2f "
                "t1d=%.3f lb=%d sc=%.2f",
                s["hash"], s["30yr"]["cagr"] * 100, s["30yr"]["sharpe"],
                s["30yr"]["max_drawdown"] * 100, s["W6"]["sharpe"],
                s["params"]["position_recent_loss_threshold"],
                s["params"]["position_recent_loss_lookback_days"],
                s["params"]["position_recent_loss_scale"],
            )
    else:
        log.info("No V16 candidates found — V15 may be the local optimum.")
        log.info("Consider v25 with a different lever (e.g. TQQQ momentum gate or sleeve extension).")


if __name__ == "__main__":
    main()
