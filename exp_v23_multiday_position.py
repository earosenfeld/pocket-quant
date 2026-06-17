"""exp_v23_multiday_position — multi-day position filter stack on V14 base.

Baseline: V14 default (090ae621): adaptive sleeve 0.40-0.92/vel_ceil=0.25,
position_recent_loss lookback=1, threshold=-0.015, scale=0.0 (full disable).
V14: 30yr CAGR 101.95% / Sharpe 4.17 / MaxDD -5.53% / W6 Sharpe 5.79.

Hypothesis: V14's 1-day filter catches yesterday's TQQQ drop. Slower-developing
weakness (e.g. TQQQ -1%/day × 3d = -3% cumulative) may pass the 1d gate since
no single day broke -1.5%. Adding 3d/5d complementary gates catches this slow
attrition while preserving the fast 1d gate for crash days.

Configuration modes:
  - 1d only (V14): position_filter_3d_enabled=False, position_filter_5d_enabled=False
  - 1d + 3d: 3d gate stacked, any-mode OR
  - 1d + 5d: 5d gate stacked
  - 1d + 3d + 5d: all three stacked
  - "all" mode (AND): all enabled gates must trigger together to disable
  - Also re-test tighter 1d thresholds: -0.010, -0.012, -0.015, -0.018

Reliability gates (same as v13-v22):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -20%

V15 candidate: Pareto-superior to V14 on all three (30yr CAGR > 101.95%,
Sharpe > 4.17, MaxDD > -5.53%), or alt: better MaxDD with CAGR >= 95%.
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
log = logging.getLogger("exp_v23")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v23_multiday_position_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v23_multiday_position_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v13-v22)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# V14 reference (090ae621)
V14_30YR_CAGR   = 1.0195
V14_30YR_SHARPE = 4.17
V14_30YR_MAXDD  = -0.0553
V14_W6_SHARPE   = 5.79

# V15 candidate thresholds
V15_PARETO_CAGR   = V14_30YR_CAGR
V15_PARETO_SHARPE = V14_30YR_SHARPE
V15_PARETO_MAXDD  = V14_30YR_MAXDD   # must be >= (less negative or equal)
# Alt: better MaxDD with high CAGR
V15_ALT_CAGR   = 0.95
V15_ALT_MAXDD  = -0.045   # tighter MaxDD target

# ── Universe (same as v5-v22) ──────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V14 backbone (fixed) ───────────────────────────────────────────────────────
# All V11 fields + adaptive sleeve 0.40-0.92/vel_ceil=0.25 + position_recent_loss
# lookback=1/thresh=-0.015/scale=0.0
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
    # V14 adaptive sleeve
    "adaptive_sleeve_min":             0.40,
    "adaptive_sleeve_max":             0.92,
    "adaptive_sleeve_velocity_ceiling": 0.25,
    # V14 position_recent_loss (1d gate, scale=0.0 full disable)
    "position_recent_loss_lookback_days": 1,
    "position_recent_loss_scale":         0.0,
    # tqqq_momentum OFF (not part of V14)
    "tqqq_momentum_gate_enabled":  False,
    "tqqq_momentum_ma_window":     50,
    "tqqq_momentum_min_above_pct": -0.05,
}

MAX_ATTEMPTS = 100
RANDOM_SEED  = 23


def _build_search_space() -> list[dict]:
    """Grid over: 1d threshold tightening + 3d/5d gate enable/threshold/stack_mode."""
    # Re-test 1d threshold sensitivity around V14's -0.015
    rl_1d_thresholds = [-0.010, -0.012, -0.015, -0.018]

    # 3d gate
    en_3d_vals   = [False, True]
    thr_3d_vals  = [-0.02, -0.03, -0.04, -0.05, -0.07]

    # 5d gate
    en_5d_vals   = [False, True]
    thr_5d_vals  = [-0.03, -0.05, -0.07, -0.10]

    # Stack mode only relevant when ≥ 1 extra gate is enabled
    stack_modes = ["any", "all"]

    space = []
    for t1d in rl_1d_thresholds:
        for en3, t3 in itertools.product(en_3d_vals, thr_3d_vals):
            for en5, t5 in itertools.product(en_5d_vals, thr_5d_vals):
                for mode in stack_modes:
                    # Skip: both extra gates off AND mode sweep is redundant
                    if not en3 and not en5 and mode == "all":
                        continue  # mode irrelevant when no extra gates
                    # Skip degenerate: 5d threshold looser than 3d when both enabled
                    if en3 and en5 and t5 > t3:
                        continue  # 5d should be at least as strict
                    space.append({
                        "position_recent_loss_threshold": t1d,
                        "position_filter_3d_enabled":     en3,
                        "position_filter_3d_threshold":   t3,
                        "position_filter_5d_enabled":     en5,
                        "position_filter_5d_threshold":   t5,
                        "position_filter_stack_mode":     mode,
                    })

    # Dedup (dict keys can differ only in irrelevant fields when gates disabled)
    seen = set()
    deduped = []
    for p in space:
        key_parts = {
            "t1d": p["position_recent_loss_threshold"],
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
        # V9/V10 adaptive sleeve — V14 fixed values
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
        # V14 position_recent_loss gate — 1d threshold is SEARCH PARAM
        position_recent_loss_gate_enabled=True,
        position_recent_loss_lookback_days=int(BACKBONE["position_recent_loss_lookback_days"]),
        position_recent_loss_threshold=float(params["position_recent_loss_threshold"]),
        position_recent_loss_scale=float(BACKBONE["position_recent_loss_scale"]),
        # V23 multi-day stacked gates — SEARCH PARAMS
        position_filter_3d_enabled=bool(params["position_filter_3d_enabled"]),
        position_filter_3d_threshold=float(params["position_filter_3d_threshold"]),
        position_filter_5d_enabled=bool(params["position_filter_5d_enabled"]),
        position_filter_5d_threshold=float(params["position_filter_5d_threshold"]),
        position_filter_stack_mode=str(params["position_filter_stack_mode"]),
        # tqqq_momentum OFF (not part of V14)
        tqqq_momentum_gate_enabled=bool(BACKBONE["tqqq_momentum_gate_enabled"]),
        tqqq_momentum_ma_window=int(BACKBONE["tqqq_momentum_ma_window"]),
        tqqq_momentum_min_above_pct=float(BACKBONE["tqqq_momentum_min_above_pct"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v23_{h}_{window}"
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
        "baseline_hash":           "090ae621",
        "v14_30yr_cagr":           V14_30YR_CAGR,
        "v14_30yr_sharpe":         V14_30YR_SHARPE,
        "v14_30yr_maxdd":          V14_30YR_MAXDD,
        "v14_w6_sharpe":           V14_W6_SHARPE,
        "note": (
            "v23: multi-day position filter stack on V14 base. "
            "V14 backbone (TQQQ vix_max=18, multi-tf velocity 3d+7d/0.3, "
            "VVIX gate 125/1.0/2, adaptive sleeve 0.40-0.92/vel_ceil=0.25, "
            "position_recent_loss lb=1/thresh=-0.015/scale=0.0) fixed. "
            "Search: 1d threshold {-0.010..-0.018}, 3d gate {off/on} × {-0.02..-0.07}, "
            "5d gate {off/on} × {-0.03..-0.10}, stack_mode {any/all}. "
            "Goal: V15 candidate (Pareto-superior to V14 or better MaxDD with CAGR>=95%)."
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
             "output/exp_v23_multiday_position_frontier.json",
             "output/exp_v23_multiday_position_attempts.jsonl"],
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
        f"\n## exp_v23_multiday_position progress -- {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"V14 ref 090ae621: TQQQ/vvix/multi_tf/adaptive 0.40-0.92/pos_loss lb=1 thresh=-0.015 scale=0.0, "
        f"30yr CAGR 101.95% Sharpe 4.17 MaxDD -5.53% W6 Sharpe 5.79\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v23_multiday_position starting ===")
    log.info("Baseline: 090ae621 (V14: V11+adaptive 0.40-0.92+pos_loss lb=1/thresh=-0.015/scale=0.0)")
    log.info("V14: 30yr CAGR 101.95%% Sharpe 4.17 MaxDD -5.53%% W6 Sharpe 5.79")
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

    def _is_v15_pareto(y30: dict) -> bool:
        return (
            y30["cagr"]             >= V15_PARETO_CAGR
            and y30["sharpe"]       >= V15_PARETO_SHARPE
            and y30["max_drawdown"] >= V15_PARETO_MAXDD
        )

    def _is_v15_alt(y30: dict) -> bool:
        return (
            y30["cagr"]             >= V15_ALT_CAGR
            and y30["max_drawdown"] >= V15_ALT_MAXDD
        )

    for params in search_space:
        if n_attempts >= MAX_ATTEMPTS:
            break

        h = _config_hash(params)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        n_attempts += 1
        en3  = params["position_filter_3d_enabled"]
        en5  = params["position_filter_5d_enabled"]
        mode = params["position_filter_stack_mode"]
        param_label = (
            f"t1d={params['position_recent_loss_threshold']:.3f} "
            f"3d={'ON' if en3 else 'off'}"
            + (f"/{params['position_filter_3d_threshold']:.2f}" if en3 else "")
            + f" 5d={'ON' if en5 else 'off'}"
            + (f"/{params['position_filter_5d_threshold']:.2f}" if en5 else "")
            + f" mode={mode}"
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
                _git_commit_push(f"exp_v23 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v23 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
        is_pareto = _is_v15_pareto(y30)
        is_alt    = _is_v15_alt(y30)
        is_v15    = is_pareto or is_alt
        v15_tag = ""
        if is_pareto:
            v15_tag = " [V15_PARETO]"
        elif is_alt:
            v15_tag = " [V15_ALT]"

        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            + v15_tag
        )

        survivor = {
            "rank":       n_survivors,
            "hash":       h,
            "params":     params,
            "W6":         w6,
            "W3":         w3,
            "pre_covid":  pc,
            "30yr":       y30,
            "v15_pareto": is_pareto,
            "v15_alt":    is_alt,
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
            v15_tag,
        )

        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        frontier["survivors"] = survivors
        _save_frontier(frontier)

        # Git commit per survivor
        en3_label  = f"3d:{params['position_filter_3d_threshold']:.2f}" if params["position_filter_3d_enabled"] else "3d:off"
        en5_label  = f"5d:{params['position_filter_5d_threshold']:.2f}" if params["position_filter_5d_enabled"] else "5d:off"
        commit_msg = (
            f"exp_v23 survivor {h}: CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"t1d={params['position_recent_loss_threshold']:.3f} {en3_label} {en5_label}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

        if n_attempts % COMMIT_EVERY == 0 and attempt_rec["outcome"] != "survivor":
            _git_commit_push(f"exp_v23 checkpoint: {n_attempts} attempts, {n_survivors} survivors")

    # Final pass
    frontier["survivors"] = survivors
    _save_frontier(frontier)
    _git_commit_push(
        f"exp_v23 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"top 30yr CAGR {top_cagr*100:.1f}% top MaxDD {top_maxdd*100:.1f}%"
    )
    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    v15_candidates = [s for s in survivors if s.get("v15_pareto") or s.get("v15_alt")]
    log.info("=== DONE: %d attempts, %d survivors, %d V15 candidates ===",
             n_attempts, n_survivors, len(v15_candidates))
    if v15_candidates:
        log.info("Top V15 candidates (by 30yr CAGR):")
        for s in sorted(v15_candidates, key=lambda x: x["30yr"]["cagr"], reverse=True)[:5]:
            log.info(
                "  %s: 30yr CAGR=%.2f%% Sharpe=%.2f MaxDD=%.1f%% W6=%.2f "
                "t1d=%.3f 3d=%s 5d=%s mode=%s",
                s["hash"], s["30yr"]["cagr"] * 100, s["30yr"]["sharpe"],
                s["30yr"]["max_drawdown"] * 100, s["W6"]["sharpe"],
                s["params"]["position_recent_loss_threshold"],
                f"ON/{s['params']['position_filter_3d_threshold']:.2f}" if s["params"]["position_filter_3d_enabled"] else "off",
                f"ON/{s['params']['position_filter_5d_threshold']:.2f}" if s["params"]["position_filter_5d_enabled"] else "off",
                s["params"]["position_filter_stack_mode"],
            )


if __name__ == "__main__":
    main()
