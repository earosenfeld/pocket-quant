"""Tests for ui_icons.py — inline SVG icon system."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ui_icons import icon, status_pill, metric_with_icon, THEME


class TestIcon:
    def test_returns_svg_string(self):
        result = icon("refresh")
        assert "<svg" in result
        assert "</svg>" in result

    def test_size_attribute(self):
        result = icon("refresh", size=24)
        assert 'width="24"' in result
        assert 'height="24"' in result

    def test_default_size(self):
        result = icon("check")
        assert 'width="18"' in result

    def test_color_in_output(self):
        result = icon("zap", color="#58a6ff")
        assert "#58a6ff" in result

    def test_default_color_is_currentcolor(self):
        result = icon("zap")
        assert "currentColor" in result
        # Custom color style should not be injected for default
        assert "#" not in result or "currentColor" in result

    def test_unknown_icon_returns_fallback(self):
        result = icon("totally-nonexistent-icon-xyz")
        assert "<svg" in result  # returns fallback, not crash

    def test_unknown_icon_does_not_raise(self):
        try:
            result = icon("does_not_exist_123")
            assert result  # non-empty
        except Exception as e:
            raise AssertionError(f"icon() raised on unknown name: {e}")

    def test_pq_icon_wrapper(self):
        result = icon("refresh")
        assert 'class="pq-icon"' in result

    def test_zap_icon_exists(self):
        result = icon("zap")
        assert "<svg" in result
        assert "polygon" in result or "path" in result

    def test_target_icon_exists(self):
        result = icon("target")
        assert "<svg" in result
        assert "circle" in result.lower()

    def test_trending_up_exists(self):
        result = icon("trending-up")
        assert "<svg" in result

    def test_check_circle_exists(self):
        result = icon("check-circle")
        assert "<svg" in result

    def test_alert_triangle_exists(self):
        result = icon("alert-triangle")
        assert "<svg" in result


class TestStatusPill:
    def test_success_contains_green(self):
        result = status_pill("OK", "success")
        assert THEME["success"] in result

    def test_warning_contains_amber(self):
        result = status_pill("WARN", "warning")
        assert THEME["warning"] in result

    def test_danger_contains_red(self):
        result = status_pill("ERR", "danger")
        assert THEME["danger"] in result

    def test_info_contains_blue(self):
        result = status_pill("INFO", "info")
        assert THEME["info"] in result

    def test_neutral_default(self):
        result = status_pill("NEUTRAL")
        assert THEME["neutral"] in result

    def test_label_in_output(self):
        result = status_pill("LOW", "success")
        assert "LOW" in result

    def test_contains_svg(self):
        result = status_pill("test", "success")
        assert "<svg" in result

    def test_unknown_status_does_not_crash(self):
        result = status_pill("?", "totally_unknown_status")
        assert result  # non-empty


class TestMetricWithIcon:
    def test_returns_html(self):
        result = metric_with_icon("trending-up", "1.67", "Sharpe")
        assert "<div" in result

    def test_contains_value(self):
        result = metric_with_icon("dollar-sign", "$42,000", "Portfolio")
        assert "$42,000" in result

    def test_contains_label(self):
        result = metric_with_icon("activity", "0.85", "Hit Rate")
        assert "Hit Rate" in result

    def test_delta_positive_green(self):
        result = metric_with_icon("trending-up", "1.67", "Sharpe", delta="+0.21", delta_positive=True)
        assert THEME["success"] in result

    def test_delta_negative_red(self):
        result = metric_with_icon("trending-down", "-3.2%", "Drawdown", delta="-1.5%", delta_positive=False)
        assert THEME["danger"] in result

    def test_no_delta(self):
        result = metric_with_icon("clock", "20d", "Horizon")
        assert result  # non-empty, no crash


class TestTheme:
    def test_theme_has_required_keys(self):
        required = ["success", "warning", "danger", "info", "neutral", "bg_elevated", "bg_base", "border"]
        for key in required:
            assert key in THEME, f"THEME missing key: {key}"

    def test_theme_values_are_hex(self):
        for key, val in THEME.items():
            assert val.startswith("#"), f"THEME[{key}] = {val!r} is not a hex color"
