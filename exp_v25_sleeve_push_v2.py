"""exp_v25_sleeve_push_v2 — push adaptive_sleeve_max above V16's 0.92 ceiling.

Baseline: V16 (6ffd6654): threshold=-0.005, lookback=1, scale=0.0, sleeve_min=0.40,
sleeve_max=0.92, vel_ceiling=0.25.
V16: 30yr CAGR 113.88%, Sharpe 4.58, MaxDD -5.00%, W6 CAGR 361.98%, W6 Sharpe 6.15.

Hypothesis: V16 tightened threshold to -0.005 (fires on 0.5% TQQQ daily drop — 3x more
sensitive than V13's -0.015). This faster safety net may allow higher sleeve_max that was
previously unsafe. Test sleeve_max in [0.92..0.99], also re-test threshold {-0.003,-0.007}
to see if even tighter threshold compensates for higher sleeve exposure.

V17 candidate: Pareto-superior to V16 (30yr CAGR > 113.88%, Sharpe > 4.58, MaxDD > -5.00%).
Alt: CAGR >= 105% with significantly better MaxDD (>= -4.0%).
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
log = logging.getLogger("exp_v25")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v25_sleeve_push_v2_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v25_sleeve_push_v2_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v13-v24)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# V16 reference (6ffd6654)
V16_30YR_CAGR   = 1.1388
V16_30YR_SHARPE = 4.58
V16_30YR_MAXDD  = -0.0500
V16_W6_SHARPE   = 6.15

# V17 candidate thresholds
V17_PARETO_CAGR   = V16_30YR_CAGR
V17_PARETO_SHARPE = V16_30YR_SHARPE
V17_PARETO_MAXDD  = V16_30YR_MAXDD   # must be >= (less negative or equal)
# Alt: high CAGR with much better MaxDD
V17_ALT_CAGR   = 1.05   # >= 105%
V17_ALT_MAXDD  = -0.040  # significantly safer

# ── Universe (same as v5-v24) ──────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V16 backbone (fixed) ───────────────────────────────────────────────────────
# All V15 fields + threshold=-0.005 (V16 promoted single-knob change)
# SEARCH PARAMS: sleeve_max, sleeve_min, vel_ceiling, threshold (re-test for safety)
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
    # V7 (TQQQ sleeve)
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
    # V16 position loss gate (fixed — lookback=1, scale=0.0)
    "position_recent_loss_lookback_days": 1,
    "position_recent_loss_scale":         0.0,
    # tqqq_momentum OFF
    "tqqq_momentum_gate_enabled":  False,
    "tqqq_momentum_ma_window":     50,
    "tqqq_momentum_min_above_pct": -0.05,
}

MAX_ATTEMPTS = 100
RANDOM_SEED  = 25


def _build_search_space() -> list[dict]:
    """Grid over: sleeve_max, sleeve_min, vel_ceiling, threshold."""
    sleeve_max_vals     = [0.92, 0.94, 0.95, 0.97, 0.99]
    sleeve_min_vals     = [0.35, 0.40, 0.45]
    vel_ceiling_vals    = [0.20, 0.25, 0.30]
    threshold_vals      = [-0.003, -0.005, -0.007]

    space = []
    for smax, smin, vc, t1d in itertools.product(
        sleeve_max_vals, sleeve_min_vals, vel_ceiling_vals, threshold_vals
    ):
        if smin >= smax:
            continue
        space.append({
            "adaptive_sleeve_max":              smax,
            "adaptive_sleeve_min":              smin,
            "adaptive_sleeve_velocity_ceiling": vc,
            "position_recent_loss_threshold":   t1d,
        })

    # Dedup by key tuple
    seen = set()
    deduped = []
    for p in space:
        key = json.dumps(p, sort_keys=True)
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
        # V9/V10 adaptive sleeve — SEARCH PARAMS
        adaptive_sleeve_enabled=True,
        adaptive_sleeve_min=float(params["adaptive_sleeve_min"]),
        adaptive_sleeve_max=float(params["adaptive_sleeve_max"]),
        adaptive_sleeve_velocity_floor=0.0,
        adaptive_sleeve_velocity_ceiling=float(params["adaptive_sleeve_velocity_ceiling"]),
        # V11 VVIX gate
        vvix_gate_enabled=True,
        vvix_max=float(BACKBONE["vvix_max"]),
        vvix_velocity_max_rise_per_day=float(BACKBONE["vvix_velocity_max_rise_per_day"]),
        vvix_velocity_lookback_days=int(BACKBONE["vvix_velocity_lookback_days"]),
        # V16 position_recent_loss gate — threshold is SEARCH PARAM; lookback+scale fixed
        position_recent_loss_gate_enabled=True,
        position_recent_loss_lookback_days=int(BACKBONE["position_recent_loss_lookback_days"]),
        position_recent_loss_threshold=float(params["position_recent_loss_threshold"]),
        position_recent_loss_scale=float(BACKBONE["position_recent_loss_scale"]),
        # Multi-day stacked gates OFF (not needed for this search)
        position_filter_3d_enabled=False,
        position_filter_3d_threshold=-0.04,
        position_filter_5d_enabled=False,
        position_filter_5d_threshold=-0.07,
        position_filter_stack_mode="any",
        # tqqq_momentum OFF
        tqqq_momentum_gate_enabled=bool(BACKBONE["tqqq_momentum_gate_enabled"]),
        tqqq_momentum_ma_window=int(BACKBONE["tqqq_momentum_ma_window"]),
        tqqq_momentum_min_above_pct=float(BACKBONE["tqqq_momentum_min_above_pct"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v25_{h}_{window}"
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
        "baseline_hash":           "6ffd6654",
        "v16_30yr_cagr":           V16_30YR_CAGR,
        "v16_30yr_sharpe":         V16_30YR_SHARPE,
        "v16_30yr_maxdd":          V16_30YR_MAXDD,
        "v16_w6_sharpe":           V16_W6_SHARPE,
        "note": (
            "v25: push adaptive_sleeve_max above V16's 0.92 ceiling. "
            "V16 backbone (TQQQ vix_max=18, multi-tf velocity 3d+7d/0.3, "
            "VVIX gate 125/1.0/2, threshold=-0.005 lb=1 scale=0.0) fixed. "
            "Search: sleeve_max {0.92/0.94/0.95/0.97/0.99}, "
            "sleeve_min {0.35/0.40/0.45}, vel_ceiling {0.20/0.25/0.30}, "
            "threshold {-0.003/-0.005/-0.007}. "
            "Goal: V17 candidate (Pareto-superior to V16 or CAGR>=105%+MaxDD>=-4.0%)."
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
             "output/exp_v25_sleeve_push_v2_frontier.json",
             "output/exp_v25_sleeve_push_v2_attempts.jsonl"],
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
        f"\n## exp_v25_sleeve_push_v2 progress -- {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"V16 ref 6ffd6654: threshold=-0.005 lb=1 scale=0.0 sleeve_max=0.92, "
        f"30yr CAGR 113.88% Sharpe 4.58 MaxDD -5.00% W6 Sharpe 6.15\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v25_sleeve_push_v2 starting ===")
    log.info("Baseline: 6ffd6654 (V16: V15+threshold=-0.005 lb=1 scale=0.0)")
    log.info("V16: 30yr CAGR 113.88%% Sharpe 4.58 MaxDD -5.00%% W6 Sharpe 6.15")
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

    def _is_v17_pareto(y30: dict) -> bool:
        return (
            y30["cagr"]             >= V17_PARETO_CAGR
            and y30["sharpe"]       >= V17_PARETO_SHARPE
            and y30["max_drawdown"] >= V17_PARETO_MAXDD
        )

    def _is_v17_alt(y30: dict) -> bool:
        return (
            y30["cagr"]             >= V17_ALT_CAGR
            and y30["max_drawdown"] >= V17_ALT_MAXDD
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
            f"smax={params['adaptive_sleeve_max']:.2f} "
            f"smin={params['adaptive_sleeve_min']:.2f} "
            f"vc={params['adaptive_sleeve_velocity_ceiling']:.2f} "
            f"t1d={params['position_recent_loss_threshold']:.3f}"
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
                _git_commit_push(f"exp_v25 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v25 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
        is_pareto = _is_v17_pareto(y30)
        is_alt    = _is_v17_alt(y30)
        v17_tag = ""
        if is_pareto:
            v17_tag = " [V17_PARETO]"
        elif is_alt:
            v17_tag = " [V17_ALT]"

        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            + v17_tag
        )

        survivor = {
            "rank":      n_survivors,
            "hash":      h,
            "params":    params,
            "W6":        w6,
            "W3":        w3,
            "pre_covid": pc,
            "30yr":      y30,
            "v17_pareto": is_pareto,
            "v17_alt":    is_alt,
            "ts":        datetime.now().isoformat(),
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
            v17_tag,
        )

        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        frontier["survivors"] = survivors
        _save_frontier(frontier)

        # Git commit per survivor
        commit_msg = (
            f"exp_v25 survivor {h}: CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"smax={params['adaptive_sleeve_max']:.2f} "
            f"t1d={params['position_recent_loss_threshold']:.3f}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

        if n_attempts % COMMIT_EVERY == 0 and attempt_rec["outcome"] != "survivor":
            _git_commit_push(f"exp_v25 checkpoint: {n_attempts} attempts, {n_survivors} survivors")

    # Final pass
    frontier["survivors"] = survivors
    _save_frontier(frontier)
    _git_commit_push(
        f"exp_v25 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"top 30yr CAGR {top_cagr*100:.1f}% top MaxDD {top_maxdd*100:.1f}%"
    )
    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    v17_candidates = [s for s in survivors if s.get("v17_pareto") or s.get("v17_alt")]
    log.info("=== DONE: %d attempts, %d survivors, %d V17 candidates ===",
             n_attempts, n_survivors, len(v17_candidates))
    if v17_candidates:
        log.info("Top V17 candidates (by 30yr CAGR):")
        for s in sorted(v17_candidates, key=lambda x: x["30yr"]["cagr"], reverse=True)[:5]:
            log.info(
                "  %s: 30yr CAGR=%.2f%% Sharpe=%.2f MaxDD=%.1f%% W6=%.2f "
                "smax=%.2f smin=%.2f vc=%.2f t1d=%.3f",
                s["hash"], s["30yr"]["cagr"] * 100, s["30yr"]["sharpe"],
                s["30yr"]["max_drawdown"] * 100, s["W6"]["sharpe"],
                s["params"]["adaptive_sleeve_max"],
                s["params"]["adaptive_sleeve_min"],
                s["params"]["adaptive_sleeve_velocity_ceiling"],
                s["params"]["position_recent_loss_threshold"],
            )
    else:
        log.info("No V17 candidates found — V16 may be the local optimum for this lever.")
        log.info("Consider v26 with a different lever (e.g. TQQQ momentum gate or VVIX tightening).")


if __name__ == "__main__":
    main()
