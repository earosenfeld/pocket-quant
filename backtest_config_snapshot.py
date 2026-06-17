"""
Reproducibility metadata capture for backtest runs.

Captures the full BacktestConfig, environment versions, git state, and host
info alongside every backtest result so runs can be audited and replayed.
"""

import json
import socket
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _get_package_version(package: str) -> str:
    try:
        from importlib.metadata import version
        return version(package)
    except Exception:
        return "unknown"


def _get_git_info() -> dict:
    result = {"commit": None, "branch": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if commit.returncode == 0:
            result["commit"] = commit.stdout.strip()

        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if branch.returncode == 0:
            result["branch"] = branch.stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        if status.returncode == 0:
            result["dirty"] = len(status.stdout.strip()) > 0
    except Exception:
        pass
    return result


def capture_run_metadata(config) -> dict:
    """Return a dict with full config + env + git + host + timestamp."""
    git = _get_git_info()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "python_version": sys.version,
        "package_versions": {
            pkg: _get_package_version(pkg)
            for pkg in ("pandas", "numpy", "scikit-learn", "yfinance")
        },
        "git": git,
        "config": asdict(config),
    }


def save_snapshot(metadata: dict, results_path: str | Path) -> Path:
    """Write metadata as <results>_meta.json alongside the results file."""
    results_path = Path(results_path)
    meta_path = results_path.with_name(results_path.stem + "_meta.json")
    meta_path.write_text(json.dumps(metadata, indent=2, default=str))
    return meta_path


def validate_replay(snapshot_path: str | Path) -> bool:
    """
    Check whether the current environment can replay a saved snapshot.

    Returns True only if all package versions match and the git commit exists
    locally. A version mismatch or missing commit returns False.
    """
    snapshot_path = Path(snapshot_path)
    try:
        meta = json.loads(snapshot_path.read_text())
    except Exception:
        return False

    saved_versions: dict = meta.get("package_versions", {})
    for pkg, saved_ver in saved_versions.items():
        if saved_ver == "unknown":
            continue
        current = _get_package_version(pkg)
        if current != saved_ver:
            return False

    saved_commit = meta.get("git", {}).get("commit")
    if saved_commit:
        try:
            result = subprocess.run(
                ["git", "cat-file", "-t", saved_commit],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                return False
        except Exception:
            return False

    return True


def with_snapshot(results_path_arg: str = "results_path"):
    """
    Decorator that auto-captures metadata and saves a _meta.json beside results.

    The decorated function must accept a BacktestConfig as its first positional
    arg and a path via the keyword named by results_path_arg.

    Usage:
        @with_snapshot()
        def run_my_backtest(config: BacktestConfig, results_path="output/run.json"):
            ...
    """
    import functools

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            config = args[0] if args else None
            path = kwargs.get(results_path_arg)
            result = fn(*args, **kwargs)
            if config is not None and path is not None:
                meta = capture_run_metadata(config)
                save_snapshot(meta, path)
            return result
        return wrapper
    return decorator
