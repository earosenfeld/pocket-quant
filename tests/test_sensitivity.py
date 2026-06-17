"""Tests for sensitivity analysis module."""

import numpy as np
import pytest

from sensitivity import single_param_sweep


class TestSensitivity:
    def test_single_param_sweep(self, sample_features):
        n = len(sample_features)
        predictions = np.random.uniform(0.4, 0.7, n)
        result = single_param_sweep(
            sample_features, predictions,
            param_name="threshold",
            param_range=[0.50, 0.55, 0.60],
        )
        assert len(result) == 3
        assert "sharpe" in result.columns
        assert "total_return" in result.columns
        assert "max_drawdown" in result.columns
