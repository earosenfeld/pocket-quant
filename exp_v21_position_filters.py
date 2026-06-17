"""exp_v21_position_filters — position-level TQQQ filters on top of V11.

Baseline: V11 default (991b25cd): VVIX gate added on top of V10.
V11 30yr CAGR 77.55% / Sharpe 3.51 / MaxDD -10.63% / W6 Sharpe 4.42.

Hypothesis: All prior gates (VIX, VVIX, velocity) filter MARKET-WIDE signals.
A separate question: how is the leveraged POSITION ITSELF doing?
If TQQQ dropped 5% in the past 3 days (sector/tech selling), levering up into that
weakness is exactly the wrong time, even if VIX is still calm.

Two position-level filters (both default OFF, back-compat):

A. position_recent_loss_gate: if TQQQ cumulative return over past N days < threshold,
   scale sleeve down by position_recent_loss_scale. Adapts to short-term TQQQ weakness
   without eliminating exposure entirely.

B. tqqq_momentum_gate: only allow leverage when TQQQ price >= own M-day MA * (1 + tol).
   Classic trend-following filter on the leveraged instrument itself.

Search space (100 attempts):
  MODE: position_only / momentum_only / both
  position_recent_loss_lookback_days in [1, 2, 3, 5, 7]
  position_recent_loss_threshold in [-0.02, -0.03, -0.05, -0.07]
  position_recent_loss_scale in [0.0, 0.25, 0.5, 0.75]
  tqqq_momentum_ma_window in [20, 50, 100, 200]
  tqqq_momentum_min_above_pct in [-0.10, -0.05, 0.0, 0.05]

Reliability gates (same as v13-v20):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -20%

V22 candidate threshold:
  Pareto-superior to V11 (30yr CAGR >= 77.55% AND Sharpe >= 3.51 AND MaxDD >= -10.63%)
  OR risk-improvement: CAGR >= 60% with materially lower MaxDD (>= -9.5%) or Sharpe >= 3.80

Back-compat: both gates OFF reproduces V11 exactly.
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
log = logging.getLogger("exp_v21")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v21_position_filters_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v21_position_filters_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v13-v20)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# V11 reference
V11_30YR_CAGR   = 0.7755
V11_30YR_SHARPE = 3.51
V11_30YR_MAXDD  = -0.1063
V11_W6_SHARPE   = 4.42

# V22 candidate thresholds
V22_PARETO_CAGR   = V11_30YR_CAGR
V22_PARETO_SHARPE = V11_30YR_SHARPE
V22_PARETO_MAXDD  = V11_30YR_MAXDD
V22_ALT_CAGR      = 0.60
V22_ALT_MAXDD     = -0.095   # meaningfully better MaxDD
V22_ALT_SHARPE    = 3.80

# ── Universe (same as v5-v20) ──────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V11 default backbone ───────────────────────────────────────────────────────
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
    # V7 single-ticker (V11 uses TQQQ)
    "leveraged_etf_ticker":     "TQQQ",
    "leveraged_etf_vix_max":    18.0,
    "leveraged_etf_sleeve_pct": 0.55,
    "leveraged_etf_decay_bps":  3.0,
    # V10 velocity + adaptive sleeve
    "vix_velocity_max_rise_per_day":        0.3,
    "vix_velocity_secondary_lookback_days": 7,
    "adaptive_sleeve_min":              0.35,
    "adaptive_sleeve_max":              0.85,
    "adaptive_sleeve_velocity_ceiling": 0.2,
    # V11 VVIX gate defaults
    "vvix_max":                      125.0,
    "vvix_velocity_max_rise_per_day": 1.0,
    "vvix_velocity_lookback_days":    2,
}

MAX_ATTEMPTS = 100
RANDOM_SEED  = 21


def _build_search_space() -> list[dict]:
    """Build search space: three modes × grid of position-filter params, shuffled."""
    # position_only configs
    pos_lookbacks  = [1, 2, 3, 5, 7]
    pos_thresholds = [-0.02, -0.03, -0.05, -0.07]
    pos_scales     = [0.0, 0.25, 0.5, 0.75]

    # momentum_only configs
    mom_windows    = [20, 50, 100, 200]
    mom_above_pcts = [-0.10, -0.05, 0.0, 0.05]

    space = []

    # Mode A: position_recent_loss only
    for lb in pos_lookbacks:
        for thresh in pos_thresholds:
            for scale in pos_scales:
                space.append({
                    "mode": "position_only",
                    "position_recent_loss_gate_enabled": True,
                    "position_recent_loss_lookback_days": lb,
                    "position_recent_loss_threshold": thresh,
                    "position_recent_loss_scale": scale,
                    "tqqq_momentum_gate_enabled": False,
                    "tqqq_momentum_ma_window": 50,
                    "tqqq_momentum_min_above_pct": -0.05,
                })

    # Mode B: tqqq_momentum only
    for mw in mom_windows:
        for above in mom_above_pcts:
            space.append({
                "mode": "momentum_only",
                "position_recent_loss_gate_enabled": False,
                "position_recent_loss_lookback_days": 3,
                "position_recent_loss_threshold": -0.03,
                "position_recent_loss_scale": 0.5,
                "tqqq_momentum_gate_enabled": True,
                "tqqq_momentum_ma_window": mw,
                "tqqq_momentum_min_above_pct": above,
            })

    # Mode C: both enabled — top combos sampled to stay under cap
    # Use promising configs from the individual modes
    for lb in [2, 3, 5]:
        for thresh in [-0.03, -0.05]:
            for scale in [0.25, 0.5]:
                for mw in [50, 100]:
                    for above in [-0.05, 0.0]:
                        space.append({
                            "mode": "both",
                            "position_recent_loss_gate_enabled": True,
                            "position_recent_loss_lookback_days": lb,
                            "position_recent_loss_threshold": thresh,
                            "position_recent_loss_scale": scale,
                            "tqqq_momentum_gate_enabled": True,
                            "tqqq_momentum_ma_window": mw,
                            "tqqq_momentum_min_above_pct": above,
                        })

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(space)
    return space


def _config_hash(params: dict) -> str:
    canonical = {k: v for k, v in params.items() if k != "mode"}
    s = json.dumps(canonical, sort_keys=True)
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
        # V7 single-ticker sleeve (V11 uses TQQQ)
        leveraged_etf_enabled=True,
        leveraged_etf_ticker=str(BASELINE["leveraged_etf_ticker"]),
        leveraged_etf_vix_max=float(BASELINE["leveraged_etf_vix_max"]),
        leveraged_etf_sleeve_pct=float(BASELINE["leveraged_etf_sleeve_pct"]),
        leveraged_etf_decay_bps_per_day=float(BASELINE["leveraged_etf_decay_bps"]),
        # V8 VIX velocity gate
        vix_velocity_gate_enabled=True,
        vix_velocity_mode="max_rise",
        vix_velocity_lookback_days=3,
        vix_velocity_max_rise_per_day=float(BASELINE["vix_velocity_max_rise_per_day"]),
        # V10 multi-timeframe velocity gate
        vix_velocity_multi_timeframe_enabled=True,
        vix_velocity_secondary_lookback_days=int(BASELINE["vix_velocity_secondary_lookback_days"]),
        # V9 adaptive sleeve
        adaptive_sleeve_enabled=True,
        adaptive_sleeve_min=float(BASELINE["adaptive_sleeve_min"]),
        adaptive_sleeve_max=float(BASELINE["adaptive_sleeve_max"]),
        adaptive_sleeve_velocity_floor=0.0,
        adaptive_sleeve_velocity_ceiling=float(BASELINE["adaptive_sleeve_velocity_ceiling"]),
        # V11 VVIX gate
        vvix_gate_enabled=True,
        vvix_max=float(BASELINE["vvix_max"]),
        vvix_velocity_max_rise_per_day=float(BASELINE["vvix_velocity_max_rise_per_day"]),
        vvix_velocity_lookback_days=int(BASELINE["vvix_velocity_lookback_days"]),
        # V21 position-level filters (search params)
        position_recent_loss_gate_enabled=bool(params["position_recent_loss_gate_enabled"]),
        position_recent_loss_lookback_days=int(params["position_recent_loss_lookback_days"]),
        position_recent_loss_threshold=float(params["position_recent_loss_threshold"]),
        position_recent_loss_scale=float(params["position_recent_loss_scale"]),
        tqqq_momentum_gate_enabled=bool(params["tqqq_momentum_gate_enabled"]),
        tqqq_momentum_ma_window=int(params["tqqq_momentum_ma_window"]),
        tqqq_momentum_min_above_pct=float(params["tqqq_momentum_min_above_pct"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v21_{h}_{window}"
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
        "baseline_hash":           "991b25cd",
        "v11_30yr_cagr":           V11_30YR_CAGR,
        "v11_30yr_sharpe":         V11_30YR_SHARPE,
        "v11_30yr_maxdd":          V11_30YR_MAXDD,
        "v11_w6_sharpe":           V11_W6_SHARPE,
        "note": (
            "v21: position-level TQQQ filters on top of V11. "
            "V11 backbone (TQQQ vix_max=18, multi-tf velocity 3d+7d/0.3, "
            "adaptive sleeve 0.35-0.85, VVIX gate 125/1.0/2, 3bps/day) unchanged. "
            "New: position_recent_loss_gate (sleeve scaling on TQQQ weakness) + "
            "tqqq_momentum_gate (block when TQQQ below own MA). "
            "Goal: Pareto-superior to V11 (30yr CAGR 77.55%, Sharpe 3.51, MaxDD -10.63%)."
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
             "output/exp_v21_position_filters_frontier.json",
             "output/exp_v21_position_filters_attempts.jsonl"],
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
        f"\n## exp_v21_position_filters progress — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"V11 ref 991b25cd: TQQQ 0.55/18/multi_tf/adaptive/VVIX, "
        f"30yr CAGR 77.55% Sharpe 3.51 MaxDD -10.63% W6 Sharpe 4.42\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v21_position_filters starting ===")
    log.info("Baseline: 991b25cd (V11 TQQQ 0.55/18/multi_tf/adaptive/VVIX gate)")
    log.info("V11: 30yr CAGR 77.55%% Sharpe 3.51 MaxDD -10.63%% W6 Sharpe 4.42")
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

    def _is_v22_pareto(w6: dict, y30: dict) -> bool:
        return (
            y30["cagr"] >= V22_PARETO_CAGR
            and w6["sharpe"] >= V11_W6_SHARPE
            and y30["max_drawdown"] >= V22_PARETO_MAXDD
        )

    def _is_v22_alt(w6: dict, w3: dict, y30: dict) -> bool:
        return (
            y30["cagr"] >= V22_ALT_CAGR
            and (
                y30["max_drawdown"] >= V22_ALT_MAXDD
                or w6["sharpe"] >= V22_ALT_SHARPE
            )
        )

    for params in search_space:
        if n_attempts >= MAX_ATTEMPTS:
            break

        h = _config_hash(params)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        n_attempts += 1
        mode = params.get("mode", "unknown")
        if params["position_recent_loss_gate_enabled"]:
            param_label = (
                f"mode={mode} "
                f"rl_lb={params['position_recent_loss_lookback_days']} "
                f"rl_thr={params['position_recent_loss_threshold']:.2f} "
                f"rl_scale={params['position_recent_loss_scale']:.2f}"
            )
        else:
            param_label = (
                f"mode={mode} "
                f"mom_win={params['tqqq_momentum_ma_window']} "
                f"mom_above={params['tqqq_momentum_min_above_pct']:.2f}"
            )
        if params["tqqq_momentum_gate_enabled"] and params["position_recent_loss_gate_enabled"]:
            param_label += (
                f" mom_win={params['tqqq_momentum_ma_window']} "
                f"mom_above={params['tqqq_momentum_min_above_pct']:.2f}"
            )

        attempt_rec = {
            "attempt": n_attempts,
            "hash":    h,
            "params":  params,
            "ts":      datetime.now().isoformat(),
            "outcome": "pending",
            "windows": {},
        }

        log.info("[%d/%d] testing %s: %s",
                 n_attempts, MAX_ATTEMPTS, h, param_label)

        # Gate 1: W6 (cheapest, most discriminating first)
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
                _git_commit_push(f"exp_v21 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v21 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
        is_v22_pareto = _is_v22_pareto(w6, y30)
        is_v22_alt    = _is_v22_alt(w6, w3, y30)
        is_v22        = is_v22_pareto or is_v22_alt
        v22_tag = ""
        if is_v22_pareto:
            v22_tag = " [V22_PARETO]"
        elif is_v22_alt:
            v22_tag = " [V22_ALT]"

        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            + v22_tag
        )

        survivor = {
            "rank":         n_survivors,
            "hash":         h,
            "params":       params,
            "W6":           w6,
            "W3":           w3,
            "pre_covid":    pc,
            "30yr":         y30,
            "v22_pareto":   is_v22_pareto,
            "v22_alt":      is_v22_alt,
            "ts":           datetime.now().isoformat(),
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
            w6["sharpe"], v22_tag,
        )

        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        frontier["survivors"] = survivors
        _save_frontier(frontier)

        # Git commit per survivor
        commit_msg = (
            f"exp_v21 survivor {h}: CAGR {y30['cagr']*100:.1f}% / Sharpe {w6['sharpe']:.2f} (W6)"
            f" / MaxDD {y30['max_drawdown']*100:.1f}% / mode={mode}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

        if n_attempts % COMMIT_EVERY == 0 and attempt_rec["outcome"] != "survivor":
            _git_commit_push(f"exp_v21 checkpoint: {n_attempts} attempts, {n_survivors} survivors")

    # Final pass
    frontier["survivors"] = survivors
    _save_frontier(frontier)
    _git_commit_push(
        f"exp_v21 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"top 30yr CAGR {top_cagr*100:.1f}% top MaxDD {top_maxdd*100:.1f}%"
    )
    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    v22_candidates = [s for s in survivors if s.get("v22_pareto") or s.get("v22_alt")]
    log.info("=== DONE: %d attempts, %d survivors, %d V22 candidates ===",
             n_attempts, n_survivors, len(v22_candidates))
    if v22_candidates:
        log.info("Top V22 candidates:")
        for s in sorted(v22_candidates, key=lambda x: x["30yr"]["cagr"], reverse=True)[:5]:
            log.info(
                "  %s: 30yr CAGR=%.2f%% Sharpe=%.2f MaxDD=%.1f%% W6=%.2f mode=%s",
                s["hash"], s["30yr"]["cagr"] * 100, s["30yr"]["sharpe"],
                s["30yr"]["max_drawdown"] * 100, s["W6"]["sharpe"],
                s["params"].get("mode", "?"),
            )
    else:
        log.info("No V22 candidates found — position-level filters may over-filter or under-improve.")


if __name__ == "__main__":
    main()
