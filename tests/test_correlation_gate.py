"""Tests for correlation_gate.py — threshold logic, ranking, edges."""

from __future__ import annotations

import math
import random

import pytest

from correlation_gate import (
    DEFAULT_THRESHOLD,
    apply_to_routing,
    compute_marginal_correlation,
    evaluate,
    suggest_alternatives,
    would_breach_threshold,
    _pairwise_corr,
)


# -- helpers -----------------------------------------------------------------


def _series(seed: int, n: int = 80, scale: float = 0.01) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0.0, scale) for _ in range(n)]


def _scaled_copy(base: list[float], factor: float = 1.0) -> list[float]:
    return [x * factor for x in base]


def _build_returns(base_seed: int = 1) -> dict[str, list[float]]:
    """Returns map with predictable correlation structure:
      AAA, BBB, CCC — all scaled copies of one series (corr ~ 1.0)
      DDD           — independent
      EEE           — independent
    """
    base = _series(base_seed)
    return {
        "AAA": base,
        "BBB": _scaled_copy(base, 1.0),
        "CCC": _scaled_copy(base, 0.95),
        "DDD": _series(base_seed + 100),
        "EEE": _series(base_seed + 200),
    }


# -- math sanity -------------------------------------------------------------


def test_pairwise_corr_identity():
    s = _series(7)
    assert _pairwise_corr(s, s) == pytest.approx(1.0, abs=1e-9)


def test_pairwise_corr_returns_none_for_short_input():
    assert _pairwise_corr([1.0, 2.0], [1.0, 2.0]) is None


def test_pairwise_corr_zero_variance_returns_none():
    flat = [0.5] * 30
    other = _series(3)
    assert _pairwise_corr(flat, other) is None


# -- compute_marginal_correlation -------------------------------------------


def test_marginal_correlation_high_when_holdings_are_clones():
    rm = _build_returns()
    avg = compute_marginal_correlation("AAA", ["BBB", "CCC"], returns_map=rm)
    assert avg > 0.9


def test_marginal_correlation_low_when_holdings_independent():
    rm = _build_returns()
    avg = compute_marginal_correlation("AAA", ["DDD", "EEE"], returns_map=rm)
    assert abs(avg) < 0.4    # finite-sample noise around zero


def test_marginal_correlation_empty_holdings_returns_zero():
    rm = _build_returns()
    assert compute_marginal_correlation("AAA", [], returns_map=rm) == 0.0


def test_marginal_correlation_excludes_self_from_holdings():
    rm = _build_returns()
    # If candidate equals only holding, should fall through to zero (no peers).
    assert compute_marginal_correlation("AAA", ["AAA"], returns_map=rm) == 0.0


def test_marginal_correlation_missing_candidate_returns_zero():
    rm = _build_returns()
    # candidate ZZZ has no returns data
    assert compute_marginal_correlation("ZZZ", ["AAA", "BBB"], returns_map=rm) == 0.0


# -- threshold logic ---------------------------------------------------------


def test_would_breach_true_above_threshold():
    rm = _build_returns()
    assert would_breach_threshold("AAA", ["BBB"], threshold=0.7, returns_map=rm) is True


def test_would_breach_false_below_threshold():
    rm = _build_returns()
    assert would_breach_threshold("DDD", ["EEE"], threshold=0.7, returns_map=rm) is False


# -- suggest_alternatives ----------------------------------------------------


def test_suggest_alternatives_ranks_low_corr_first():
    rm = _build_returns()
    # holdings = {AAA, BBB} (clones). Universe includes CCC (clone), DDD/EEE (indep).
    alts = suggest_alternatives(
        "AAA", buy_universe=["BBB", "CCC", "DDD", "EEE"],
        current_holdings=["AAA", "BBB"], threshold=0.7, returns_map=rm,
    )
    tickers = [a["ticker"] for a in alts]
    assert "CCC" not in tickers    # CCC is a clone too, should breach threshold
    # DDD + EEE both qualify; ranking should be ascending by avg_corr
    assert tickers, "expected at least one alternative"
    corrs = [a["avg_corr"] for a in alts]
    assert corrs == sorted(corrs)


def test_suggest_alternatives_excludes_holdings_and_candidate():
    rm = _build_returns()
    alts = suggest_alternatives(
        "AAA", buy_universe=["AAA", "BBB", "DDD"],
        current_holdings=["BBB"], threshold=0.7, returns_map=rm,
    )
    tickers = {a["ticker"] for a in alts}
    assert "AAA" not in tickers
    assert "BBB" not in tickers


def test_suggest_alternatives_empty_universe_returns_empty():
    rm = _build_returns()
    assert suggest_alternatives(
        "AAA", buy_universe=[], current_holdings=["BBB"], returns_map=rm,
    ) == []


# -- evaluate (one-shot) -----------------------------------------------------


def test_evaluate_breach_with_alternatives():
    rm = _build_returns()
    check = evaluate(
        "AAA", current_holdings=["BBB"],
        buy_universe=["DDD", "EEE"], threshold=0.7, returns_map=rm,
    )
    assert check.breach is True
    assert check.n_holdings_compared == 1
    assert check.alternatives, "expected suggestions when breached"


def test_evaluate_no_breach_no_alternatives_computed():
    rm = _build_returns()
    check = evaluate(
        "DDD", current_holdings=["EEE"],
        buy_universe=["AAA", "BBB"], threshold=0.7, returns_map=rm,
    )
    assert check.breach is False
    assert check.alternatives == []


def test_evaluate_empty_holdings_edge_case():
    rm = _build_returns()
    check = evaluate(
        "AAA", current_holdings=[],
        buy_universe=["BBB"], threshold=0.7, returns_map=rm,
    )
    assert check.breach is False
    assert check.avg_corr == 0.0
    assert check.n_holdings_compared == 0


# -- apply_to_routing --------------------------------------------------------


class _StubSig:
    def __init__(self, ticker: str, signal: str = "BUY"):
        self.ticker = ticker
        self.signal = signal


def test_apply_to_routing_attaches_check_and_warning(monkeypatch):
    rm = _build_returns()

    # Avoid network calls — stub _load_returns to return our deterministic map.
    import correlation_gate as cg
    monkeypatch.setattr(cg, "_load_returns", lambda tickers, lookback=120: rm)

    routing = {
        ("AAA", "roth"): {"primary_account": "roth", "warnings": []},
    }
    holdings = {"roth": {"tickers": ["BBB"]}}
    sigs = [_StubSig("AAA"), _StubSig("DDD")]

    apply_to_routing(routing, buy_signals=sigs,
                     holdings_per_account=holdings, threshold=0.7)
    rec = routing[("AAA", "roth")]
    check = rec["correlation_check"]
    assert check["breach"] is True
    assert check["avg_corr"] >= 0.7
    assert any("correlation gate" in w for w in rec["warnings"])


def test_apply_to_routing_noop_on_empty_map():
    assert apply_to_routing({}, buy_signals=[], holdings_per_account={}) == {}
