"""Tests for social_demo.py — verifies key functions exist and synthetic data is valid."""
import importlib
import sys
from unittest.mock import MagicMock

import pytest


def _load_module():
    """Import social_demo with Streamlit mocked out."""
    # Mock streamlit before import
    st_mock = MagicMock()
    st_mock.set_page_config = MagicMock()
    st_mock.markdown = MagicMock()
    st_mock.plotly_chart = MagicMock()
    st_mock.button = MagicMock(return_value=False)
    st_mock.columns = MagicMock(return_value=[MagicMock() for _ in range(5)])
    st_mock.empty = MagicMock(return_value=MagicMock())
    st_mock.session_state = {}
    st_mock.rerun = MagicMock()

    components_mock = MagicMock()
    sys.modules.setdefault("streamlit", st_mock)
    sys.modules.setdefault("streamlit.components", MagicMock())
    sys.modules.setdefault("streamlit.components.v1", components_mock)

    if "social_demo" in sys.modules:
        del sys.modules["social_demo"]

    return importlib.import_module("social_demo")


@pytest.fixture(scope="module")
def mod():
    return _load_module()


# ── Module-level constants ────────────────────────────────────────────────────

def test_layers_defined(mod):
    assert isinstance(mod._LAYERS, list)
    assert len(mod._LAYERS) == 5


def test_layer_colors_defined(mod):
    assert set(mod._LAYER_COLORS.keys()) == set(mod._LAYERS)


def test_tier_counts_defined(mod):
    assert len(mod._TIER_COUNTS) == 5
    labels = [t[0] for t in mod._TIER_COUNTS]
    assert set(labels) == {"S", "A", "B", "C", "D"}


def test_tier_s_tickers_defined(mod):
    assert len(mod._TIER_S_TICKERS) == 5
    for t in mod._TIER_S_TICKERS:
        assert "ticker" in t
        assert "hit_rate" in t
        assert t["ticker"].startswith("DEMO_")


def test_demo_candidates_defined(mod):
    assert len(mod._DEMO_CANDIDATES) == 3
    for c in mod._DEMO_CANDIDATES:
        assert "ticker" in c
        assert "scores" in c
        assert c["ticker"].startswith("DEMO_")
        assert set(c["scores"].keys()) == set(mod._LAYERS)


def test_demo_shap_bars(mod):
    bars = mod._DEMO_SHAP
    assert len(bars) == 5
    positives = [b for b in bars if b["value"] > 0]
    negatives = [b for b in bars if b["value"] < 0]
    assert len(positives) > 0
    assert len(negatives) > 0


# ── Synthetic data helpers ────────────────────────────────────────────────────

def test_backtest_equity_shape(mod):
    eq = mod._backtest_equity()
    assert len(eq) == 157  # 156 weekly returns + 1 initial
    assert eq[0] == 100_000.0
    assert all(v > 0 for v in eq)


def test_backtest_equity_grows(mod):
    eq = mod._backtest_equity()
    assert eq[-1] > 100_000  # net positive over 3yr


def test_composite_all_layers(mod):
    c = mod._DEMO_CANDIDATES[0]
    score = mod._composite(c, set(mod._LAYERS))
    assert 0.0 <= score <= 1.0


def test_composite_empty_layers(mod):
    c = mod._DEMO_CANDIDATES[0]
    score = mod._composite(c, set())
    assert score == 0.0


def test_composite_single_layer(mod):
    c = mod._DEMO_CANDIDATES[0]
    score = mod._composite(c, {"Smart Money"})
    assert score == pytest.approx(c["scores"]["Smart Money"])


def test_composite_ranking_full(mod):
    """NVDA should rank first with all layers active (highest scores)."""
    ranked = sorted(
        mod._DEMO_CANDIDATES,
        key=lambda c: -mod._composite(c, set(mod._LAYERS)),
    )
    assert ranked[0]["ticker"] == "DEMO_NVDA"


def test_composite_ranking_quality_only(mod):
    """With only Quality active, AMZN (0.90) should rank first."""
    ranked = sorted(
        mod._DEMO_CANDIDATES,
        key=lambda c: -mod._composite(c, {"Quality"}),
    )
    assert ranked[0]["ticker"] == "DEMO_AMZN"


# ── Scene renderer functions exist ────────────────────────────────────────────

def test_scene_renderers_exist(mod):
    for name in [
        "render_scene_1_hook",
        "render_scene_2_gauge",
        "render_scene_3_radar",
        "render_scene_4_toggles",
        "render_scene_5_backtest",
        "render_scene_6_explain",
        "render_scene_7_tiers",
        "render_scene_8_outro",
    ]:
        assert callable(getattr(mod, name, None)), f"{name} not callable"


def test_main_exists(mod):
    assert callable(getattr(mod, "main", None))
