"""
Tests for Dashboard UX v2 helper functions.
Only tests pure-Python helpers that have no Streamlit or heavy-dep imports.
Extracted via AST so sys.modules is never polluted.
"""
import ast
import textwrap
import pytest
from pathlib import Path

_DASH_PATH = Path(__file__).parent.parent / "signal_dashboard.py"


def _extract_function(src: str, tree: ast.AST, fn_name: str) -> str | None:
    """Return source text of the named top-level function, or None."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return ast.get_source_segment(src, node)
    return None


def _load_rank_hero_items():
    """
    Exec _rank_hero_items in a clean namespace.
    The function is pure Python (no imports, no Streamlit).
    """
    src = _DASH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    snippet = _extract_function(src, tree, "_rank_hero_items")
    assert snippet, "_rank_hero_items not found in signal_dashboard.py"
    ns: dict = {}
    exec(compile(textwrap.dedent(snippet), _DASH_PATH.name, "exec"), ns)  # noqa: S102
    return ns["_rank_hero_items"]


_rank_hero_items = _load_rank_hero_items()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRankHeroItems:
    def _ts(self, ticker, status="TRIGGERED", cur=95.0, stop=100.0):
        return {"ticker": ticker, "status": status,
                "current_price": cur, "stop_price": stop}

    def _triage(self, ticker, reason="ML signals exit"):
        return {"ticker": ticker, "reasons": [reason]}

    def _dd(self, ticker, severity="MAJOR", summary="Major drawdown"):
        return {"ticker": ticker, "severity": severity, "summary": summary}

    def _buy(self, ticker, label="HIGH conviction BUY candidate"):
        return {"ticker": ticker, "label": label}

    def test_returns_exactly_three_items(self):
        result = _rank_hero_items([], [], [], [])
        assert len(result) == 3

    def test_all_placeholder_when_no_urgency(self):
        result = _rank_hero_items([], [], [], [])
        assert all(r["type"] == "nominal" for r in result)

    def test_triggered_stop_highest_priority(self):
        result = _rank_hero_items(
            [self._ts("AAPL")],
            [self._triage("MSFT")],
            [self._dd("GOOG")],
            [self._buy("AMZN")],
        )
        assert result[0]["type"] == "triggered_stop"
        assert result[0]["ticker"] == "AAPL"

    def test_thesis_break_above_drawdown(self):
        result = _rank_hero_items([], [self._triage("MSFT")], [self._dd("GOOG")], [])
        assert result[0]["type"] == "thesis_break"
        assert result[1]["type"] == "major_drawdown"

    def test_high_conviction_buy_lowest_priority(self):
        result = _rank_hero_items([], [], [], [self._buy("NVDA"), self._buy("AMD")])
        assert result[0]["type"] == "high_conviction_buy"
        assert result[0]["ticker"] == "NVDA"
        assert result[1]["type"] == "high_conviction_buy"
        assert result[2]["type"] == "nominal"

    def test_deduplicates_by_ticker(self):
        result = _rank_hero_items([self._ts("AAPL"), self._ts("AAPL")], [], [], [])
        tickers = [r["ticker"] for r in result if r["ticker"]]
        assert tickers.count("AAPL") == 1

    def test_cap_at_max_items(self):
        ts = [self._ts(f"T{i}") for i in range(10)]
        result = _rank_hero_items(ts, [], [], [], max_items=3)
        assert len(result) == 3

    def test_custom_max_items(self):
        result = _rank_hero_items([self._ts("AAPL"), self._ts("MSFT")], [], [], [], max_items=5)
        assert len(result) == 5
        assert result[2]["type"] == "nominal"

    def test_non_triggered_stop_not_included(self):
        result = _rank_hero_items([self._ts("AAPL", status="WATCH")], [], [], [])
        assert all(r["type"] != "triggered_stop" for r in result)

    def test_non_major_drawdown_not_included(self):
        result = _rank_hero_items([], [], [self._dd("GOOG", severity="MODERATE")], [])
        assert all(r["type"] != "major_drawdown" for r in result)
