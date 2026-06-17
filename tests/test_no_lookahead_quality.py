"""
Regression tests ensuring strategy_backtest.py never imports multi_factor or
calls yfinance.Ticker.info / .fast_info.

If this test fails, strategy_backtest has been wired to read current-state
fundamentals which would leak future info into historical backtests. See
output/pit_quality_audit.md before fixing.
"""

import ast
import importlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
BACKTEST_SRC = ROOT / "strategy_backtest.py"


# ---------------------------------------------------------------------------
# AST-level checks (static — fast, no side effects)
# ---------------------------------------------------------------------------

def _parse_backtest() -> ast.Module:
    return ast.parse(BACKTEST_SRC.read_text(encoding="utf-8"))


def test_no_multi_factor_import_in_ast():
    """strategy_backtest.py must not statically import multi_factor."""
    tree = _parse_backtest()
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "multi_factor" or alias.name.startswith("multi_factor."):
                    violations.append(f"import {alias.name} at line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and (
                node.module == "multi_factor" or node.module.startswith("multi_factor.")
            ):
                violations.append(
                    f"from {node.module} import ... at line {node.lineno}"
                )
    assert not violations, (
        "strategy_backtest.py must not import multi_factor. "
        f"Found: {violations}"
    )


def test_no_yfinance_info_call_in_ast():
    """strategy_backtest.py must not call yfinance.Ticker(...).info or .fast_info."""
    tree = _parse_backtest()
    violations = []
    for node in ast.walk(tree):
        # Detect attribute access: anything.info or anything.fast_info
        if isinstance(node, ast.Attribute) and node.attr in ("info", "fast_info"):
            # Check if the value chain involves 'yfinance' or 'yf'
            src = ast.unparse(node)
            if "yfinance" in src or src.startswith("yf.") or ".Ticker(" in src:
                violations.append(f"Suspicious .{node.attr} access at line {node.lineno}: {src}")
    assert not violations, (
        "strategy_backtest.py must not call yfinance.Ticker.info or .fast_info. "
        f"Found: {violations}"
    )


# ---------------------------------------------------------------------------
# Runtime-level checks (import + co_names inspection)
# ---------------------------------------------------------------------------

def _import_strategy_backtest():
    """Import strategy_backtest fresh, isolated from any prior import."""
    mod_name = "strategy_backtest"
    # Remove cached copy so we get a clean import
    sys.modules.pop(mod_name, None)
    sys.modules.pop("multi_factor", None)
    spec = importlib.util.spec_from_file_location(mod_name, BACKTEST_SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_no_multi_factor_in_co_names():
    """No function in strategy_backtest should reference 'multi_factor' in its bytecode."""
    mod = _import_strategy_backtest()
    violations = []
    for name, obj in inspect.getmembers(mod):
        if inspect.isfunction(obj):
            co_names = getattr(obj.__code__, "co_names", ())
            if "multi_factor" in co_names:
                violations.append(f"{name}: references 'multi_factor' in co_names")
            # Also check closures / nested functions via co_consts (function names)
            co_consts = getattr(obj.__code__, "co_consts", ())
            for const in co_consts:
                if hasattr(const, "co_names") and "multi_factor" in const.co_names:
                    violations.append(
                        f"{name}: nested code object references 'multi_factor'"
                    )
    assert not violations, (
        "strategy_backtest functions reference multi_factor symbols. "
        f"Violations: {violations}"
    )


def test_multi_factor_not_imported_at_module_level():
    """After importing strategy_backtest, multi_factor must not appear in its namespace."""
    mod = _import_strategy_backtest()
    assert not hasattr(mod, "multi_factor"), (
        "strategy_backtest imported multi_factor into its namespace"
    )
