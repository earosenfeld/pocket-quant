"""
Parameter sensitivity analysis for trading strategy optimization.

Sweeps key parameters (threshold, stop-loss, take-profit, position size)
and evaluates strategy performance across combinations. Generates heatmaps
and identifies optimal parameter regions.
"""

import logging
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import run_backtest, BacktestResult

logger = logging.getLogger(__name__)


@dataclass
class SensitivityResult:
    """Container for parameter sweep results."""

    param1_name: str
    param1_values: list[float]
    param2_name: str
    param2_values: list[float]
    sharpe_grid: np.ndarray
    return_grid: np.ndarray
    drawdown_grid: np.ndarray
    win_rate_grid: np.ndarray
    trade_count_grid: np.ndarray
    best_params: dict
    all_results: list[dict]


def sweep_parameters(
    df: pd.DataFrame,
    predictions: np.ndarray,
    param1_name: str = "threshold",
    param1_range: Optional[list[float]] = None,
    param2_name: str = "stop_loss",
    param2_range: Optional[list[float]] = None,
    initial_capital: float = 100_000.0,
    fixed_params: Optional[dict] = None,
) -> SensitivityResult:
    """Run backtests across a grid of two parameter values.

    Args:
        df: Feature DataFrame.
        predictions: Model prediction probabilities.
        param1_name: First parameter to sweep ('threshold', 'stop_loss',
                     'take_profit', 'max_position_pct', 'commission').
        param1_range: Values to sweep for param1.
        param2_name: Second parameter to sweep.
        param2_range: Values to sweep for param2.
        initial_capital: Starting capital.
        fixed_params: Fixed values for non-swept parameters.

    Returns:
        SensitivityResult with grids of metrics across parameter space.
    """
    defaults = {
        "threshold": [0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.68, 0.70],
        "stop_loss": [None, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20],
        "take_profit": [None, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30],
        "max_position_pct": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
        "commission": [0.0, 0.0005, 0.001, 0.002, 0.005],
        "trailing_stop": [None, 0.02, 0.03, 0.05, 0.07, 0.10],
    }

    p1_values = param1_range or defaults.get(param1_name, [])
    p2_values = param2_range or defaults.get(param2_name, [])

    if not p1_values or not p2_values:
        raise ValueError(f"No default range for param: {param1_name} or {param2_name}")

    fixed = fixed_params or {}
    n1, n2 = len(p1_values), len(p2_values)

    sharpe_grid = np.zeros((n1, n2))
    return_grid = np.zeros((n1, n2))
    drawdown_grid = np.zeros((n1, n2))
    win_rate_grid = np.zeros((n1, n2))
    trade_count_grid = np.zeros((n1, n2))
    all_results = []

    total = n1 * n2
    logger.info("Running %d backtests (%s × %s)", total, param1_name, param2_name)

    best_sharpe = -np.inf
    best_params = {}

    for i, p1 in enumerate(p1_values):
        for j, p2 in enumerate(p2_values):
            kwargs = {
                "initial_capital": initial_capital,
                "confidence_threshold": fixed.get("threshold", 0.55),
                "commission": fixed.get("commission", 0.001),
                "stop_loss": fixed.get("stop_loss", None),
                "take_profit": fixed.get("take_profit", None),
                "trailing_stop": fixed.get("trailing_stop", None),
                "max_position_pct": fixed.get("max_position_pct", 0.25),
            }

            # Map parameter names to backtest kwargs
            param_map = {
                "threshold": "confidence_threshold",
                "stop_loss": "stop_loss",
                "take_profit": "take_profit",
                "max_position_pct": "max_position_pct",
                "commission": "commission",
                "trailing_stop": "trailing_stop",
            }

            kwargs[param_map.get(param1_name, param1_name)] = p1
            kwargs[param_map.get(param2_name, param2_name)] = p2

            try:
                result = run_backtest(df, predictions, **kwargs)
                sharpe_grid[i, j] = result.sharpe_ratio
                return_grid[i, j] = result.total_return
                drawdown_grid[i, j] = result.max_drawdown
                win_rate_grid[i, j] = result.win_rate
                trade_count_grid[i, j] = result.total_trades

                all_results.append({
                    param1_name: p1,
                    param2_name: p2,
                    "sharpe": result.sharpe_ratio,
                    "return": result.total_return,
                    "drawdown": result.max_drawdown,
                    "win_rate": result.win_rate,
                    "trades": result.total_trades,
                    "profit_factor": result.profit_factor,
                })

                if result.sharpe_ratio > best_sharpe:
                    best_sharpe = result.sharpe_ratio
                    best_params = {
                        param1_name: p1,
                        param2_name: p2,
                        "sharpe": result.sharpe_ratio,
                        "return": result.total_return,
                        "drawdown": result.max_drawdown,
                    }

            except Exception as e:
                logger.warning("Backtest failed for %s=%s, %s=%s: %s",
                             param1_name, p1, param2_name, p2, e)
                sharpe_grid[i, j] = np.nan
                return_grid[i, j] = np.nan
                drawdown_grid[i, j] = np.nan

    logger.info("Best params: %s", best_params)

    return SensitivityResult(
        param1_name=param1_name,
        param1_values=p1_values,
        param2_name=param2_name,
        param2_values=p2_values,
        sharpe_grid=sharpe_grid,
        return_grid=return_grid,
        drawdown_grid=drawdown_grid,
        win_rate_grid=win_rate_grid,
        trade_count_grid=trade_count_grid,
        best_params=best_params,
        all_results=all_results,
    )


def single_param_sweep(
    df: pd.DataFrame,
    predictions: np.ndarray,
    param_name: str,
    param_range: Optional[list[float]] = None,
    initial_capital: float = 100_000.0,
    fixed_params: Optional[dict] = None,
) -> pd.DataFrame:
    """Sweep a single parameter and return metrics as a DataFrame.

    Args:
        df: Feature DataFrame.
        predictions: Model predictions.
        param_name: Parameter to sweep.
        param_range: Values to test.
        initial_capital: Starting capital.
        fixed_params: Fixed backtest parameters.

    Returns:
        DataFrame with columns: param_value, sharpe, return, drawdown, etc.
    """
    defaults = {
        "threshold": np.arange(0.50, 0.72, 0.02).tolist(),
        "stop_loss": [None, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20],
        "take_profit": [None, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30],
    }

    values = param_range or defaults.get(param_name, [])
    fixed = fixed_params or {}

    param_map = {
        "threshold": "confidence_threshold",
        "stop_loss": "stop_loss",
        "take_profit": "take_profit",
        "max_position_pct": "max_position_pct",
        "commission": "commission",
        "trailing_stop": "trailing_stop",
    }

    rows = []
    for val in values:
        kwargs = {
            "initial_capital": initial_capital,
            "confidence_threshold": fixed.get("threshold", 0.55),
            "commission": fixed.get("commission", 0.001),
            "stop_loss": fixed.get("stop_loss", None),
            "take_profit": fixed.get("take_profit", None),
            "trailing_stop": fixed.get("trailing_stop", None),
            "max_position_pct": fixed.get("max_position_pct", 0.25),
        }
        kwargs[param_map.get(param_name, param_name)] = val

        try:
            result = run_backtest(df, predictions, **kwargs)
            rows.append({
                param_name: val if val is not None else "None",
                "sharpe": result.sharpe_ratio,
                "total_return": result.total_return,
                "max_drawdown": result.max_drawdown,
                "win_rate": result.win_rate,
                "trades": result.total_trades,
                "profit_factor": result.profit_factor,
                "sortino": result.sortino_ratio,
                "exposure": result.exposure_pct,
            })
        except Exception:
            pass

    return pd.DataFrame(rows)


def plot_sensitivity_heatmap(
    result: SensitivityResult,
    metric: str = "sharpe",
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot a heatmap of a metric across the parameter grid.

    Args:
        result: SensitivityResult from sweep_parameters.
        metric: 'sharpe', 'return', 'drawdown', 'win_rate', or 'trades'.
        title: Plot title.
        save_path: Save path for the figure.
    """
    grid_map = {
        "sharpe": result.sharpe_grid,
        "return": result.return_grid,
        "drawdown": result.drawdown_grid,
        "win_rate": result.win_rate_grid,
        "trades": result.trade_count_grid,
    }

    grid = grid_map.get(metric, result.sharpe_grid)
    cmap = "RdYlGn" if metric != "drawdown" else "RdYlGn_r"

    fig, ax = plt.subplots(figsize=(10, 8))

    p1_labels = [str(v) if v is not None else "None" for v in result.param1_values]
    p2_labels = [str(v) if v is not None else "None" for v in result.param2_values]

    im = ax.imshow(grid, cmap=cmap, aspect="auto")

    ax.set_xticks(range(len(p2_labels)))
    ax.set_xticklabels(p2_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(p1_labels)))
    ax.set_yticklabels(p1_labels)

    ax.set_xlabel(result.param2_name)
    ax.set_ylabel(result.param1_name)

    # Annotate cells
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            val = grid[i, j]
            if not np.isnan(val):
                fmt = ".2%" if metric in ("return", "drawdown", "win_rate") else ".2f"
                if metric == "trades":
                    fmt = ".0f"
                text = f"{val:{fmt}}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7,
                       color="black" if abs(val) < np.nanmax(np.abs(grid)) * 0.7 else "white")

    plt.colorbar(im, ax=ax, label=metric.replace("_", " ").title())
    ax.set_title(title or f"Sensitivity: {metric.title()} vs {result.param1_name} × {result.param2_name}")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def print_sensitivity_summary(result: SensitivityResult) -> None:
    """Print sensitivity analysis summary."""
    print("\n" + "=" * 70)
    print("PARAMETER SENSITIVITY ANALYSIS")
    print("=" * 70)
    print(f"  Swept: {result.param1_name} ({len(result.param1_values)} values)")
    print(f"         {result.param2_name} ({len(result.param2_values)} values)")
    print(f"  Total backtests: {len(result.all_results)}")
    print()

    if result.best_params:
        bp = result.best_params
        print(f"  Best Parameters:")
        print(f"    {result.param1_name}: {bp[result.param1_name]}")
        print(f"    {result.param2_name}: {bp[result.param2_name]}")
        print(f"    Sharpe: {bp['sharpe']:.3f}")
        print(f"    Return: {bp['return']:+.2%}")
        print(f"    Max DD: {bp['drawdown']:.2%}")

    # Top 5 configs
    sorted_results = sorted(result.all_results, key=lambda x: x["sharpe"], reverse=True)[:5]
    print("\n  Top 5 Configurations (by Sharpe):")
    for i, r in enumerate(sorted_results, 1):
        print(f"    {i}. {result.param1_name}={r[result.param1_name]}, "
              f"{result.param2_name}={r[result.param2_name]} → "
              f"Sharpe={r['sharpe']:.3f}, Return={r['return']:+.1%}, "
              f"DD={r['drawdown']:.1%}")

    print("=" * 70)
