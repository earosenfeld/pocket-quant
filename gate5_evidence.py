"""
gate5_evidence.py — Gate-5 decision-packet number cruncher for the two
active paper-tracks (momentum 25/75 blend, universe expansion +7 tickers).

Read-only: loads output/momentum_blend_paper_track.json and
output/universe_expansion_paper_track.json, computes cumulative return /
annualized Sharpe / MaxDD for the tracked sleeve vs its V5 baseline and vs
SPY, over the live window recorded so far. Universe-expansion dead period
(2026-07-07..07-13, add_scores_invalid=True / frozen 100000.0 NAV, see
output/universe_track_deadscore_findings.md) is excluded from that track's
stats. Does not touch any config or live gate — evidence only.
"""
import json
import math
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent / "output"


def _nav_returns(navs):
    rets = []
    for a, b in zip(navs[:-1], navs[1:]):
        if a and a > 0:
            rets.append(b / a - 1.0)
    return rets


def _stats(navs):
    if len(navs) < 2:
        return {"cum_return_pct": 0.0, "sharpe_annualized": None, "max_dd_pct": 0.0, "n_days": len(navs)}
    rets = _nav_returns(navs)
    cum = navs[-1] / navs[0] - 1.0
    mean_r = sum(rets) / len(rets) if rets else 0.0
    if len(rets) > 1:
        var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        std_r = math.sqrt(var)
    else:
        std_r = 0.0
    sharpe = (mean_r / std_r * math.sqrt(252)) if std_r > 0 else None
    peak = navs[0]
    max_dd = 0.0
    for v in navs:
        peak = max(peak, v)
        dd = (v / peak - 1.0) if peak > 0 else 0.0
        max_dd = min(max_dd, dd)
    return {
        "cum_return_pct": round(cum * 100, 3),
        "sharpe_annualized": round(sharpe, 3) if sharpe is not None else None,
        "max_dd_pct": round(max_dd * 100, 3),
        "n_days": len(navs),
        "n_return_obs": len(rets),
    }


def momentum_track():
    records = json.loads((OUTPUT_DIR / "momentum_blend_paper_track.json").read_text())
    blend = [r["blend_nav"] for r in records]
    v5 = [r["v5_only_nav"] for r in records]
    spy = [r["spy_nav"] for r in records]
    dates = [r["date"] for r in records]
    return {
        "window": [dates[0], dates[-1]],
        "n_records": len(records),
        "blend": _stats(blend),
        "v5_baseline": _stats(v5),
        "spy": _stats(spy),
    }


def universe_track():
    records = json.loads((OUTPUT_DIR / "universe_expansion_paper_track.json").read_text())
    valid = [r for r in records if not r.get("add_scores_invalid")]
    dead = [r for r in records if r.get("add_scores_invalid")]
    expanded = [r["expanded_nav"] for r in valid]
    baseline = [r["baseline_nav"] for r in valid]
    spy = [r["spy_nav"] for r in valid]
    dates = [r["date"] for r in valid]
    return {
        "window_valid": [dates[0], dates[-1]] if dates else None,
        "n_records_total": len(records),
        "n_records_dead_excluded": len(dead),
        "dead_dates": [r["date"] for r in dead],
        "n_records_valid": len(valid),
        "expanded": _stats(expanded),
        "baseline": _stats(baseline),
        "spy": _stats(spy),
    }


if __name__ == "__main__":
    out = {"momentum_blend": momentum_track(), "universe_expansion": universe_track()}
    print(json.dumps(out, indent=2))
