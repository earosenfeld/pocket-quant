"""exp_v22_sleeve_push — push adaptive_sleeve_max above 0.85 on V13 base.

Baseline: V13 default (03edda0e): V11 backbone + position_recent_loss lookback=1,
threshold=-0.02, scale=0.25.
V13: 30yr CAGR 84.79% / Sharpe 3.87 / MaxDD -6.29% / W6 Sharpe 5.21.

Hypothesis: V13's position_recent_loss filter is a SECOND safety layer independent
of VIX/VVIX gates. This lets us safely push adaptive_sleeve_max above the 0.85
ceiling set in V10/V11 (when that ceiling was set, position-loss filter did not exist).
The filter catches bad TQQQ days before they accumulate, de-risking higher leverage
on the remaining fire days.

Search space (cap 100 attempts, shuffled):
  adaptive_sleeve_max in [0.80, 0.85, 0.90, 0.92, 0.95]
  adaptive_sleeve_min in [0.30, 0.35, 0.40, 0.45]
  adaptive_sleeve_velocity_ceiling in [0.15, 0.20, 0.25, 0.30]
  position_recent_loss_scale in [0.0, 0.25, 0.4]
  position_recent_loss_threshold in [-0.015, -0.02, -0.025, -0.03]
  (position_recent_loss_lookback_days fixed at 1 — V13 winner)

Reliability gates (same as v13-v21):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -20%

V14 candidate: Pareto-superior to V13 on all three (30yr CAGR > 84.79%, Sharpe > 3.87,
MaxDD > -6.29%), or alt: 30yr CAGR >= 82% AND MaxDD >= -10%.

Back-compat: adaptive_sleeve_max=0.85 + scale=0.25 + threshold=-0.02 reproduces V13.
"""
from __future__ import annotations

import hashlib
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
log = logging.getLogger("exp_v22")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v22_sleeve_push_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v22_sleeve_push_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v13-v21)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# V13 reference (03edda0e)
V13_30YR_CAGR   = 0.8479
V13_30YR_SHARPE = 3.87
V13_30YR_MAXDD  = -0.0629
V13_W6_SHARPE   = 5.21

# V14 candidate thresholds
V14_PARETO_CAGR   = V13_30YR_CAGR
V14_PARETO_SHARPE = V13_30YR_SHARPE
V14_PARETO_MAXDD  = V13_30YR_MAXDD   # must be >= (less negative or equal)
# Alt: high CAGR with acceptable MaxDD
V14_ALT_CAGR   = 0.82
V14_ALT_MAXDD  = -0.10   # MaxDD must be >= -10%

# ── Universe (same as v5-v21) ──────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V13 backbone (fixed) ───────────────────────────────────────────────────────
# All V11 fields + position_recent_loss lookback=1, scale=0.25, threshold=-0.02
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
    # V13 position_recent_loss fixed params (lookback=1 is the winner)
    "position_recent_loss_lookback_days": 1,
    # tqqq_momentum OFF (not part of V13)
    "tqqq_momentum_gate_enabled":     False,
    "tqqq_momentum_ma_window":        50,
    "tqqq_momentum_min_above_pct":    -0.05,
}

MAX_ATTEMPTS = 100
RANDOM_SEED  = 22


def _build_search_space() -> list[dict]:
    """Full grid over sleeve params + position_recent_loss dampening."""
    sleeve_maxes  = [0.80, 0.85, 0.90, 0.92, 0.95]
    sleeve_mins   = [0.30, 0.35, 0.40, 0.45]
    vel_ceilings  = [0.15, 0.20, 0.25, 0.30]
    rl_scales     = [0.0, 0.25, 0.4]
    rl_thresholds = [-0.015, -0.02, -0.025, -0.03]

    space = []
    for slv_max in sleeve_maxes:
        for slv_min in sleeve_mins:
            if slv_min >= slv_max:
                continue  # degenerate
            for vel_ceil in vel_ceilings:
                for rl_scale in rl_scales:
                    for rl_thresh in rl_thresholds:
                        space.append({
                            "adaptive_sleeve_max":             slv_max,
                            "adaptive_sleeve_min":             slv_min,
                            "adaptive_sleeve_velocity_ceiling": vel_ceil,
                            "position_recent_loss_scale":      rl_scale,
                            "position_recent_loss_threshold":  rl_thresh,
                        })

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(space)
    return space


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
        # V12/V13 position_recent_loss gate — SEARCH PARAMS (scale + threshold)
        position_recent_loss_gate_enabled=True,
        position_recent_loss_lookback_days=int(BACKBONE["position_recent_loss_lookback_days"]),
        position_recent_loss_threshold=float(params["position_recent_loss_threshold"]),
        position_recent_loss_scale=float(params["position_recent_loss_scale"]),
        # tqqq_momentum OFF (not part of V13)
        tqqq_momentum_gate_enabled=bool(BACKBONE["tqqq_momentum_gate_enabled"]),
        tqqq_momentum_ma_window=int(BACKBONE["tqqq_momentum_ma_window"]),
        tqqq_momentum_min_above_pct=float(BACKBONE["tqqq_momentum_min_above_pct"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v22_{h}_{window}"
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
        "baseline_hash":           "03edda0e",
        "v13_30yr_cagr":           V13_30YR_CAGR,
        "v13_30yr_sharpe":         V13_30YR_SHARPE,
        "v13_30yr_maxdd":          V13_30YR_MAXDD,
        "v13_w6_sharpe":           V13_W6_SHARPE,
        "note": (
            "v22: push adaptive_sleeve_max above 0.85 on V13 base. "
            "V13 backbone (TQQQ vix_max=18, multi-tf velocity 3d+7d/0.3, "
            "VVIX gate 125/1.0/2, position_recent_loss lookback=1/thresh=-0.02/scale=0.25) fixed. "
            "Search: sleeve_max {0.80..0.95}, sleeve_min {0.30..0.45}, "
            "vel_ceiling {0.15..0.30}, rl_scale {0.0/0.25/0.4}, rl_thresh {-0.015..-0.03}. "
            "Goal: V14 candidate (Pareto-superior to V13 or CAGR>=82% with MaxDD>=-10%)."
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
             "output/exp_v22_sleeve_push_frontier.json",
             "output/exp_v22_sleeve_push_attempts.jsonl"],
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
        f"\n## exp_v22_sleeve_push progress -- {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"V13 ref 03edda0e: TQQQ/vvix/multi_tf/adaptive 0.35-0.85/pos_loss lb=1 thresh=-0.02 scale=0.25, "
        f"30yr CAGR 84.79% Sharpe 3.87 MaxDD -6.29% W6 Sharpe 5.21\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v22_sleeve_push starting ===")
    log.info("Baseline: 03edda0e (V13: V11 + position_recent_loss lb=1/thresh=-0.02/scale=0.25)")
    log.info("V13: 30yr CAGR 84.79%% Sharpe 3.87 MaxDD -6.29%% W6 Sharpe 5.21")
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

    def _is_v14_pareto(y30: dict, w6: dict) -> bool:
        return (
            y30["cagr"]         >= V14_PARETO_CAGR
            and y30["sharpe"]   >= V14_PARETO_SHARPE
            and y30["max_drawdown"] >= V14_PARETO_MAXDD
        )

    def _is_v14_alt(y30: dict) -> bool:
        return (
            y30["cagr"] >= V14_ALT_CAGR
            and y30["max_drawdown"] >= V14_ALT_MAXDD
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
            f"slv_max={params['adaptive_sleeve_max']:.2f} "
            f"slv_min={params['adaptive_sleeve_min']:.2f} "
            f"vel_ceil={params['adaptive_sleeve_velocity_ceiling']:.2f} "
            f"rl_scale={params['position_recent_loss_scale']:.2f} "
            f"rl_thresh={params['position_recent_loss_threshold']:.3f}"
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
                _git_commit_push(f"exp_v22 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v22 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
        is_pareto = _is_v14_pareto(y30, w6)
        is_alt    = _is_v14_alt(y30)
        is_v14    = is_pareto or is_alt
        v14_tag = ""
        if is_pareto:
            v14_tag = " [V14_PARETO]"
        elif is_alt:
            v14_tag = " [V14_ALT]"

        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            + v14_tag
        )

        survivor = {
            "rank":       n_survivors,
            "hash":       h,
            "params":     params,
            "W6":         w6,
            "W3":         w3,
            "pre_covid":  pc,
            "30yr":       y30,
            "v14_pareto": is_pareto,
            "v14_alt":    is_alt,
            "ts":         datetime.now().isoformat(),
        }
        survivors.append(survivor)

        if y30["cagr"] > top_cagr:
            top_cagr = y30["cagr"]
        if y30["max_drawdown"] < top_maxdd:
            top_maxdd = y30["max_drawdown"]

        log.info(
            "  SURVIVOR #%d %s: 30yr CAGR=%.2f%% Sharpe=%.2f MaxDD=%.1f%% "
            "W6 Sharpe=%.2f slv_max=%.2f%s",
            n_survivors, h,
            y30["cagr"] * 100, y30["sharpe"],
            y30["max_drawdown"] * 100,
            w6["sharpe"],
            params["adaptive_sleeve_max"],
            v14_tag,
        )

        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        frontier["survivors"] = survivors
        _save_frontier(frontier)

        # Git commit per survivor
        commit_msg = (
            f"exp_v22 survivor {h}: CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"slv_max={params['adaptive_sleeve_max']:.2f}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

        if n_attempts % COMMIT_EVERY == 0 and attempt_rec["outcome"] != "survivor":
            _git_commit_push(f"exp_v22 checkpoint: {n_attempts} attempts, {n_survivors} survivors")

    # Final pass
    frontier["survivors"] = survivors
    _save_frontier(frontier)
    _git_commit_push(
        f"exp_v22 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"top 30yr CAGR {top_cagr*100:.1f}% top MaxDD {top_maxdd*100:.1f}%"
    )
    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    v14_candidates = [s for s in survivors if s.get("v14_pareto") or s.get("v14_alt")]
    log.info("=== DONE: %d attempts, %d survivors, %d V14 candidates ===",
             n_attempts, n_survivors, len(v14_candidates))
    if v14_candidates:
        log.info("Top V14 candidates (by 30yr CAGR):")
        for s in sorted(v14_candidates, key=lambda x: x["30yr"]["cagr"], reverse=True)[:5]:
            log.info(
                "  %s: 30yr CAGR=%.2f%% Sharpe=%.2f MaxDD=%.1f%% W6=%.2f slv_max=%.2f",
                s["hash"], s["30yr"]["cagr"] * 100, s["30yr"]["sharpe"],
                s["30yr"]["max_drawdown"] * 100, s["W6"]["sharpe"],
                s["params"]["adaptive_sleeve_max"],
            )
    else:
        log.info("No V14 candidates found -- sleeve_max above 0.85 may not clear V13 Pareto bar with current filters.")


if __name__ == "__main__":
    main()
