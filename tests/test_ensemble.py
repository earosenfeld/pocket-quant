"""Tests for ensemble module."""

import numpy as np
import pytest

from ensemble import train_random_forest, _split_data, _get_feature_cols


class TestEnsembleHelpers:
    def test_split_data(self, sample_features):
        feature_cols = _get_feature_cols(sample_features)
        # _split_data returns 7 values since winsorization bounds were added (V2 sprint, 443cc02)
        X_train, X_test, y_train, y_test, scaler, _wlo, _whi = _split_data(
            sample_features, feature_cols, test_fraction=0.2,
        )

        total = len(sample_features)
        assert len(X_train) + len(X_test) == total
        assert len(y_train) + len(y_test) == total
        assert X_train.shape[1] == len(feature_cols)

        # Scaler should have been fit. RobustScaler (replaced MinMaxScaler in V2 sprint) uses center_/scale_
        assert hasattr(scaler, "center_") or hasattr(scaler, "scale_") or hasattr(scaler, "data_min_")

    def test_feature_cols_exclude_cluster(self, sample_features):
        from clustering import fit_regime_clusters, append_cluster_features
        result = fit_regime_clusters(sample_features, n_clusters=3)
        enriched = append_cluster_features(sample_features, result)

        feature_cols = _get_feature_cols(enriched)
        assert "Cluster" not in feature_cols
        assert "Regime" not in feature_cols


class TestRandomForest:
    def test_train_rf(self, sample_features):
        feature_cols = _get_feature_cols(sample_features)
        X_train, X_test, y_train, y_test, _, _wlo, _whi = _split_data(
            sample_features, feature_cols, 0.2,
        )

        result = train_random_forest(X_train, X_test, y_train, y_test)
        assert result.name == "Random Forest"
        assert 0 <= result.cv_score <= 1
        assert 0 <= result.test_accuracy <= 1
        assert result.feature_importance is not None
        assert len(result.feature_importance) == X_train.shape[1]
        assert len(result.predictions) == len(X_test)
