"""Experiment promotion-protocol harness (STRATEGY_AUDIT_2026-06-11, T3.3).

After the V6→V16 look-ahead invalidation, EVERY future strategy lever must clear
the same honest bar before it can be promoted. This module is the single shared
entry point that enforces the non-negotiable parts of that bar so individual
`exp_v*` scripts can't silently drop them.

ALL future `exp_v*` frontier scripts MUST evaluate candidates through
`run_protocol_eval(...)` rather than calling `run_strategy_backtest` directly.
It guarantees, per evaluation:

  1. Overlay signals are LAGGED >= 1 day (no same-day look-ahead) — the bug that
     invalidated V6→V16. `overlay_signal_lag_days` is forced to >= `min_lag`.
  2. Full turnover costs + strict_data are ON, so a silently-skipped data fetch
     raises instead of changing the config out from under you.
  3. Deflated Sharpe is computed with `n_trials` = the TOTAL number of configs
     tried in the lever family (cumulative across experiments, NOT per run). Pass
     it honestly; understating it understates the multiple-testing penalty.

`evaluate_candidate(...)` additionally applies the full promotion decision rule
(walk-forward confirm + DSR>0 + asset-swap + MaxDD/Sharpe floors) so a script can
ask one question — "is this a CANDIDATE?" — and get a defensible yes/no.

The remaining protocol gates that this module cannot enforce in code:
  - Walk-forward across >= 3 non-overlapping segments, config frozen per segment
    (provide them via `walk_forward_segments`; `evaluate_candidate` checks them).
  - Pseudo-OOS asset swap (provide `asset_swap`; checked).
  - FINAL gate: >= 1 month of live paper-tracking before any production default
    changes. This is operational and cannot be automated — never flip a default
    on backtest evidence alone.
"""
from __future__ import annotations

from typing import Optional

# Standard reporting windows (mirror _truth_table.py).
STANDARD_WINDOWS = {
    "30yr":      ("1995-01-01", "2025-12-31"),
    "post_2010": ("2010-01-01", "2025-12-31"),
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
}

# Non-overlapping walk-forward segments (select on the first two, confirm on the
# third). Used by `evaluate_candidate` for the walk-forward gate.
#
# FIX (2026-07-11, found via exp_lambdarank_gate.py): the previous boundaries were
# inclusive-inclusive on every join (e.g. "...-2015-12-31" / "2015-01-01-...."),
# so all of calendar year 2020 fell in BOTH wf_2015_2020 and wf_2020_2025. Any
# walk-forward reusing this dict for ML train/test splitting trained on part of
# its own test window; even for non-ML rule-based candidates it meant the
# "held-back" confirm segment shared a full year with a selection segment.
# `exp_lambdarank_gate.py` proved this materially inflated a candidate's headline
# numbers (5d precision 40.8%->31.1%, Sharpe 2.18->1.00 once fixed). Segments are
# now strictly non-overlapping (each ends 12-31 of the year before the next
# starts).
STANDARD_WF_SEGMENTS = {
    "wf_2010_2015": ("2010-01-01", "2014-12-31"),
    "wf_2015_2020": ("2015-01-01", "2019-12-31"),
    "wf_2020_2025": ("2020-01-01", "2025-12-31"),
}


def run_protocol_eval(
    config_overrides: dict,
    windows: dict,
    n_trials: int,
    *,
    base: Optional[dict] = None,
    min_lag: int = 1,
    strict_data: bool = True,
) -> dict:
    """Run one config across `windows`, enforcing lag/cost/strict_data + DSR.

    Args:
        config_overrides: strategy params for the candidate (the lever under test).
        windows: {name: (start_date, end_date)}.
        n_trials: TOTAL configs tried in this lever's family (cumulative). Feeds
            the deflated-Sharpe multiple-testing penalty. Be honest — this is the
            whole point of the protocol.
        base: shared base params (e.g. the V5 signal layer). Merged under overrides.
        min_lag: minimum overlay lag (>= 1). Forced up if the override asks for less.
        strict_data: when True (default), a gate-input fetch failure raises rather
            than silently no-op'ing the lever.

    Returns:
        {window_name: {cagr, sharpe_raw, sharpe_excess, max_drawdown, dsr, error?}}.
        `dsr` is the dict from backtest_stats.deflated_sharpe (engine computes it
        in-run via _add_dsr_pbo using dsr_n_trials=n_trials); dsr["p_value"] < 0.05
        and dsr["dsr_z"] > 0 indicate the edge survives the multiple-testing bar.
    """
    from strategy_backtest import BacktestConfig, run_strategy_backtest

    base = base or {}
    out: dict = {}
    for name, (s, e) in windows.items():
        merged = {**base, **config_overrides}
        req_lag = int(merged.get("overlay_signal_lag_days", min_lag))
        merged["overlay_signal_lag_days"] = max(min_lag, req_lag)
        merged["strict_data"] = bool(strict_data)
        merged["dsr_n_trials"] = int(n_trials)
        try:
            cfg = BacktestConfig(start_date=s, end_date=e, **merged)
            r = run_strategy_backtest(cfg)
            m = r.metrics
            out[name] = {
                "cagr": float(m.get("cagr", 0.0)),
                "sharpe_raw": float(m.get("sharpe_raw", 0.0)),
                "sharpe_excess": float(m.get("sharpe", 0.0)),
                "max_drawdown": float(m.get("max_drawdown", 0.0)),
                "dsr": m.get("dsr"),
            }
        except Exception as ex:  # strict_data raises here on a silent-skip attempt
            out[name] = {"error": str(ex)}
    return out


def evaluate_candidate(
    config_overrides: dict,
    n_trials: int,
    *,
    base: Optional[dict] = None,
    primary_window: str = "30yr",
    baseline_30yr_excess_sharpe: float = 0.12,
    baseline_30yr_maxdd: float = -0.1904,
    walk_forward_segments: Optional[dict] = None,
    asset_swap: Optional[tuple] = None,
) -> dict:
    """Apply the full promotion decision rule and return a verdict dict.

    A config is a CANDIDATE only if ALL hold on the corrected (lagged, costed,
    strict) measurement:
      (a) deflated Sharpe survives — dsr_z > 0 on the primary window with the
          honest cumulative n_trials,
      (b) walk-forward confirmation — select on the first two segments, the third
          (confirmation) segment must keep excess Sharpe > 0,
      (c) 30yr MaxDD no worse than the V5-lagged baseline (default -19.04%),
      (d) 30yr excess Sharpe strictly greater than the V5-lagged baseline (0.12),
      (e) pseudo-OOS asset swap — same params on a different leveraged ETF keep
          excess Sharpe > 0 on the primary window.

    `walk_forward_segments` defaults to STANDARD_WF_SEGMENTS; `asset_swap` is a
    (config_key, swapped_asset) pair, e.g. ("vol_target_sleeve_asset", "QLD").
    Even a PASS does NOT authorize changing production defaults — gate (f), >= 1
    month live paper-tracking, is operational and outside this function.
    """
    wf = walk_forward_segments or STANDARD_WF_SEGMENTS
    report = run_protocol_eval(config_overrides, STANDARD_WINDOWS, n_trials, base=base)
    prim = report.get(primary_window, {})

    reasons: list[str] = []
    dsr = prim.get("dsr") if isinstance(prim, dict) else None
    dsr_ok = bool(dsr) and float(dsr.get("dsr_z", -1)) > 0.0
    if not dsr_ok:
        reasons.append("DSR not > 0 on primary window")

    maxdd = float(prim.get("max_drawdown", -1.0))
    maxdd_ok = maxdd >= baseline_30yr_maxdd
    if not maxdd_ok:
        reasons.append(f"MaxDD {maxdd:.4f} worse than baseline {baseline_30yr_maxdd:.4f}")

    exc = float(prim.get("sharpe_excess", -1.0))
    sharpe_ok = exc > baseline_30yr_excess_sharpe
    if not sharpe_ok:
        reasons.append(f"excess Sharpe {exc:.3f} <= baseline {baseline_30yr_excess_sharpe:.3f}")

    wf_report = run_protocol_eval(config_overrides, wf, n_trials, base=base)
    seg_names = list(wf.keys())
    confirm = wf_report.get(seg_names[-1], {})
    wf_ok = float(confirm.get("sharpe_excess", -1.0)) > 0.0
    if not wf_ok:
        reasons.append("walk-forward confirmation segment excess Sharpe <= 0")

    swap_report = None
    swap_ok = True
    if asset_swap is not None:
        key, swapped = asset_swap
        swap_cfg = {**config_overrides, key: swapped}
        swap_report = run_protocol_eval(swap_cfg, {primary_window: STANDARD_WINDOWS[primary_window]},
                                        n_trials, base=base)
        swap_prim = swap_report.get(primary_window, {})
        swap_ok = float(swap_prim.get("sharpe_excess", -1.0)) > 0.0
        if not swap_ok:
            reasons.append(f"asset swap → {swapped} excess Sharpe <= 0")

    is_candidate = dsr_ok and maxdd_ok and sharpe_ok and wf_ok and swap_ok
    return {
        "is_candidate": is_candidate,
        "reasons": reasons,
        "report": report,
        "walk_forward": wf_report,
        "asset_swap": swap_report,
    }
