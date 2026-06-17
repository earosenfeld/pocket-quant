"""Tests for clustering module."""

import numpy as np
import pytest

from clustering import fit_regime_clusters, append_cluster_features


class TestClustering:
    def test_cluster_count(self, sample_features):
        result = fit_regime_clusters(sample_features, n_clusters=5)
        assert len(np.unique(result.labels)) <= 5

    def test_labels_length(self, sample_features):
        result = fit_regime_clusters(sample_features, n_clusters=5)
        assert len(result.labels) == len(sample_features)

    def test_pca_coords_shape(self, sample_features):
        result = fit_regime_clusters(sample_features, n_clusters=5)
        assert result.pca_coords.shape == (len(sample_features), 2)

    def test_determinism(self, sample_features):
        r1 = fit_regime_clusters(sample_features, n_clusters=3, random_state=42)
        r2 = fit_regime_clusters(sample_features, n_clusters=3, random_state=42)
        np.testing.assert_array_equal(r1.labels, r2.labels)

    def test_append_cluster_features(self, sample_features):
        result = fit_regime_clusters(sample_features, n_clusters=3)
        enriched = append_cluster_features(sample_features, result)
        assert "Cluster" in enriched.columns
        assert "Regime" in enriched.columns
        assert len(enriched) == len(sample_features)

    def test_regime_map_keys(self, sample_features):
        result = fit_regime_clusters(sample_features, n_clusters=5)
        assert len(result.regime_map) == 5
        for key in result.regime_map:
            assert isinstance(result.regime_map[key], str)

    def test_different_cluster_counts(self, sample_features):
        for k in [2, 3, 4, 5, 7]:
            result = fit_regime_clusters(sample_features, n_clusters=k)
            assert len(np.unique(result.labels)) <= k
