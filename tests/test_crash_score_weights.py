"""Verify crash_risk_breakdown weights sum to 1.0 (exp163 reconfirmation)."""

import re
from pathlib import Path


_MH_PATH = Path(__file__).parent.parent / "market_health.py"
_ZERO_INDICATORS = {
    "fed_net_liquidity",
    "real_yield_10y",
    "cc_delinquency",
    "auto_delinquency",
    "move_index",
}


def _parsed_weights() -> dict[str, float]:
    src = _MH_PATH.read_text(encoding="utf-8")
    # Match lines like:  "name":   {"score": ..., "weight": 0.17, "signal": ...},
    pat = re.compile(
        r'"(?P<name>[a-z0-9_]+)"\s*:\s*\{\s*"score"[^}]*"weight"\s*:\s*(?P<w>[0-9.]+)'
    )
    out: dict[str, float] = {}
    for m in pat.finditer(src):
        out[m.group("name")] = float(m.group("w"))
    return out


def test_weights_sum_to_one():
    w = _parsed_weights()
    assert w, "no weight entries parsed from market_health.py"
    total = sum(w.values())
    assert abs(total - 1.0) < 1e-9, f"weights sum to {total}, expected 1.0"


def test_real_yield_and_auto_delinquency_zeroed():
    # exp163 (2026-05-27): safer subset of exp161 drops — these two are
    # robust HURTS on ≥2/3 crash horizons.
    w = _parsed_weights()
    assert w.get("real_yield_10y") == 0.0
    assert w.get("auto_delinquency") == 0.0


def test_other_drop_candidates_not_zeroed_without_evidence():
    # exp163 verdict: do NOT drop fed_net_liquidity / margin_debt / jobless_claims
    # bundle-wide — they flip sign across horizons. (fed_net_liquidity is
    # already at 0 from the long-history refit, which is a separate decision.)
    w = _parsed_weights()
    assert w.get("margin_debt", 0.0) > 0.0, "margin_debt is critical at 18mo/-20% (exp163)"
    assert w.get("jobless_claims", 0.0) > 0.0, "jobless_claims kept per exp163"
