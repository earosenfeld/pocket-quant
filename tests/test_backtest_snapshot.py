"""Tests for backtest_config_snapshot.py."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from strategy_backtest import BacktestConfig
from backtest_config_snapshot import (
    capture_run_metadata,
    save_snapshot,
    validate_replay,
    _get_git_info,
    _get_package_version,
)


def _minimal_config(**overrides) -> BacktestConfig:
    defaults = dict(
        start_date="2024-01-01",
        end_date="2024-12-31",
        universe=["AAPL", "MSFT"],
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


class TestCaptureRunMetadata:
    def test_required_fields_present(self):
        meta = capture_run_metadata(_minimal_config())
        assert "timestamp_utc" in meta
        assert "hostname" in meta
        assert "python_version" in meta
        assert "package_versions" in meta
        assert "git" in meta
        assert "config" in meta

    def test_config_serialized_completely(self):
        cfg = _minimal_config(max_positions=8, position_size_pct=0.05)
        meta = capture_run_metadata(cfg)
        assert meta["config"]["max_positions"] == 8
        assert meta["config"]["position_size_pct"] == 0.05
        assert meta["config"]["universe"] == ["AAPL", "MSFT"]

    def test_package_versions_captured(self):
        meta = capture_run_metadata(_minimal_config())
        versions = meta["package_versions"]
        for pkg in ("pandas", "numpy", "scikit-learn", "yfinance"):
            assert pkg in versions
            assert versions[pkg] != ""

    def test_python_version_matches_runtime(self):
        meta = capture_run_metadata(_minimal_config())
        assert sys.version in meta["python_version"] or meta["python_version"] == sys.version

    def test_git_fields_present(self):
        meta = capture_run_metadata(_minimal_config())
        git = meta["git"]
        assert "commit" in git
        assert "branch" in git
        assert "dirty" in git

    def test_git_commit_is_hex_or_none(self):
        git = _get_git_info()
        if git["commit"] is not None:
            assert len(git["commit"]) == 40
            int(git["commit"], 16)  # raises ValueError if not hex


class TestSaveSnapshot:
    def test_roundtrip(self, tmp_path):
        results = tmp_path / "run_results.json"
        results.write_text("{}")
        cfg = _minimal_config()
        meta = capture_run_metadata(cfg)
        meta_path = save_snapshot(meta, results)

        assert meta_path.exists()
        assert meta_path.name == "run_results_meta.json"
        loaded = json.loads(meta_path.read_text())
        assert loaded["config"]["start_date"] == "2024-01-01"

    def test_meta_path_naming(self, tmp_path):
        path = tmp_path / "backtest_2024-01-01.json"
        path.write_text("{}")
        out = save_snapshot({"x": 1}, path)
        assert out.name == "backtest_2024-01-01_meta.json"


class TestValidateReplay:
    def test_matching_snapshot_validates(self, tmp_path):
        meta = capture_run_metadata(_minimal_config())
        snap = tmp_path / "snap_meta.json"
        snap.write_text(json.dumps(meta))
        assert validate_replay(snap) is True

    def test_version_mismatch_fails(self, tmp_path):
        meta = capture_run_metadata(_minimal_config())
        meta["package_versions"]["pandas"] = "0.0.0.dev0"
        snap = tmp_path / "snap_meta.json"
        snap.write_text(json.dumps(meta))
        assert validate_replay(snap) is False

    def test_missing_file_returns_false(self, tmp_path):
        assert validate_replay(tmp_path / "nonexistent_meta.json") is False

    def test_unknown_version_skipped(self, tmp_path):
        meta = capture_run_metadata(_minimal_config())
        for k in meta["package_versions"]:
            meta["package_versions"][k] = "unknown"
        snap = tmp_path / "snap_meta.json"
        snap.write_text(json.dumps(meta))
        assert validate_replay(snap) is True

    def test_bad_git_commit_fails(self, tmp_path):
        meta = capture_run_metadata(_minimal_config())
        meta["package_versions"] = {}
        meta["git"]["commit"] = "0" * 40
        snap = tmp_path / "snap_meta.json"
        snap.write_text(json.dumps(meta))
        assert validate_replay(snap) is False
