#!/usr/bin/env python3
"""
ML Stock Trading Engine — CLI Entry Point

Full pipeline: fetch data → compute features → cluster regimes →
train models (single or ensemble) → backtest strategy → generate report.

Usage:
    python main.py --ticker AAPL --start 2020-01-01 --end 2024-01-01
    python main.py --ticker MSFT --ensemble --monte-carlo
    python main.py --ticker TSLA --stop-loss 0.05 --take-profit 0.10
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from data_pipeline import build_feature_matrix, get_feature_columns
from clustering import (
    fit_regime_clusters,
    append_cluster_features,
    plot_clusters,
    print_regime_summary,
)
from model import train_model, predict, print_model_summary
from ensemble import train_ensemble, predict_ensemble, print_ensemble_summary
from backtest import (
    run_backtest,
    plot_backtest,
    print_backtest_report,
    monte_carlo_simulation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ML Stock Trading Engine — Neural network-driven trading strategy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python main.py --ticker AAPL --start 2020-01-01 --end 2024-01-01
  python main.py --ticker TSLA --ensemble --save-plots
  python main.py --ticker MSFT --stop-loss 0.05 --take-profit 0.10 --monte-carlo
  python main.py --config config.yaml
        """,
    )

    # Config file
    parser.add_argument("--config", type=str, help="YAML config file (overrides CLI args)")

    # Data parameters
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock ticker symbol (default: AAPL)")
    parser.add_argument("--start", type=str, default="2020-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default="2024-01-01", help="End date YYYY-MM-DD")
    parser.add_argument("--no-cache", action="store_true", help="Disable data caching")

    # Clustering parameters
    parser.add_argument("--clusters", type=int, default=5, help="Number of regime clusters (default: 5)")

    # Model parameters
    parser.add_argument("--ensemble", action="store_true", help="Use ensemble of models (RF + XGBoost + NN + LSTM)")
    parser.add_argument("--models", nargs="+", default=None, help="Ensemble models to use: rf xgb dense lstm")
    parser.add_argument("--n-iter", type=int, default=50, help="Hyperparameter search iterations (default: 50)")
    parser.add_argument("--cv-folds", type=int, default=3, help="TimeSeriesSplit CV folds (default: 3)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (default: 100)")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Test set fraction (default: 0.2)")

    # Backtest parameters
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital (default: 100000)")
    parser.add_argument("--threshold", type=float, default=0.55, help="Confidence threshold (default: 0.55)")
    parser.add_argument("--commission", type=float, default=0.001, help="Commission rate (default: 0.001)")
    parser.add_argument("--stop-loss", type=float, default=None, help="Stop-loss fraction (e.g., 0.05)")
    parser.add_argument("--take-profit", type=float, default=None, help="Take-profit fraction (e.g., 0.10)")
    parser.add_argument("--trailing-stop", type=float, default=None, help="Trailing stop fraction")

    # Analysis
    parser.add_argument("--monte-carlo", action="store_true", help="Run Monte Carlo simulation")
    parser.add_argument("--mc-sims", type=int, default=1000, help="Monte Carlo simulations (default: 1000)")
    parser.add_argument("--stat-tests", action="store_true", help="Run statistical validation after backtest")

    # Recommender
    parser.add_argument("--recommend", type=float, default=None, metavar="AMOUNT",
                        help="Run investment recommender with this dollar amount (e.g., 10000)")
    parser.add_argument("--universe", type=str, default="AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA",
                        help="Comma-separated tickers for recommendation (default: AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA)")
    parser.add_argument("--risk-tolerance", type=str, default="moderate",
                        choices=["conservative", "moderate", "aggressive"],
                        help="Risk tolerance for recommender (default: moderate)")

    # Output
    parser.add_argument("--save-plots", action="store_true", help="Save plots to outputs/")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--save-results", action="store_true", help="Save results to JSON")
    parser.add_argument("--verbose", "-v", action="count", default=0, help="Increase verbosity")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> int:
    args = parse_args()

    # Load YAML config if provided
    if args.config:
        config = load_config(args.config)
        for key, value in config.items():
            key_attr = key.replace("-", "_")
            if hasattr(args, key_attr):
                setattr(args, key_attr, value)

    # Configure logging
    log_level = logging.WARNING
    if args.verbose >= 2:
        log_level = logging.DEBUG
    elif args.verbose >= 1:
        log_level = logging.INFO

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    np.random.seed(args.seed)

    # ── Recommender mode (separate flow) ──────────────────────────
    if args.recommend is not None:
        from recommender import generate_recommendation

        tickers = [t.strip().upper() for t in args.universe.split(",") if t.strip()]
        generate_recommendation(
            capital=args.recommend,
            tickers=tickers,
            risk_tolerance=args.risk_tolerance,
            start=args.start,
            end=args.end,
            epochs=args.epochs,
        )
        return 0

    print(f"\n{'=' * 70}")
    print(f"  ML STOCK TRADING ENGINE")
    print(f"  Ticker: {args.ticker} | {args.start} to {args.end}")
    mode = "Ensemble" if args.ensemble else "Single Model"
    risk = []
    if args.stop_loss:
        risk.append(f"SL={args.stop_loss:.0%}")
    if args.take_profit:
        risk.append(f"TP={args.take_profit:.0%}")
    if args.trailing_stop:
        risk.append(f"TS={args.trailing_stop:.0%}")
    risk_str = f" | Risk: {', '.join(risk)}" if risk else ""
    print(f"  Mode: {mode}{risk_str}")
    print(f"{'=' * 70}")

    t_start = time.time()

    # ── Step 1: Data Pipeline ──────────────────────────────────────
    print("\n[1/5] Fetching data and computing features...")
    try:
        df = build_feature_matrix(args.ticker, args.start, args.end, use_cache=not args.no_cache)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 1

    feature_cols = get_feature_columns(df)
    print(f"      {len(df)} trading days, {len(feature_cols)} features computed")

    # ── Step 2: Clustering ─────────────────────────────────────────
    print(f"\n[2/5] Discovering market regimes ({args.clusters} clusters)...")
    cluster_result = fit_regime_clusters(df, n_clusters=args.clusters, random_state=args.seed)
    df = append_cluster_features(df, cluster_result)
    print_regime_summary(df, cluster_result)

    if args.save_plots:
        plot_clusters(
            cluster_result,
            title=f"{args.ticker} Market Regimes (PCA)",
            save_path=str(Path(args.output_dir) / "clusters.png"),
        )
        print(f"      Cluster plot saved to {args.output_dir}/clusters.png")
    else:
        plot_clusters(cluster_result, title=f"{args.ticker} Market Regimes (PCA)")

    # ── Step 3: Train Model(s) ─────────────────────────────────────
    if args.ensemble:
        models_list = args.models or ["rf", "xgb", "dense", "lstm"]
        print(f"\n[3/5] Training ensemble ({', '.join(models_list)})...")
        print("      This may take several minutes...")

        ensemble_result = train_ensemble(
            df,
            test_fraction=args.test_fraction,
            models=models_list,
            epochs=args.epochs,
            random_state=args.seed,
        )
        print_ensemble_summary(ensemble_result)

        print("\n[4/5] Generating ensemble predictions...")
        predictions = predict_ensemble(ensemble_result, df)
    else:
        print(f"\n[3/5] Training neural network ({args.n_iter} configs, {args.cv_folds}-fold CV)...")
        print("      This may take a few minutes...")

        trained = train_model(
            df,
            test_fraction=args.test_fraction,
            n_iter=args.n_iter,
            cv_folds=args.cv_folds,
            epochs=args.epochs,
            random_state=args.seed,
            verbose=max(0, args.verbose - 1),
        )
        print_model_summary(trained)

        print("\n[4/5] Generating predictions...")
        predictions = predict(trained, df)

    bullish = np.sum(predictions > args.threshold)
    print(f"      {bullish}/{len(predictions)} days predicted bullish (>{args.threshold:.0%} confidence)")

    # ── Step 5: Backtest ───────────────────────────────────────────
    print(f"\n[5/5] Running backtest (${args.capital:,.0f} initial capital)...")
    result = run_backtest(
        df,
        predictions,
        initial_capital=args.capital,
        confidence_threshold=args.threshold,
        commission=args.commission,
        stop_loss=args.stop_loss,
        take_profit=args.take_profit,
        trailing_stop=args.trailing_stop,
    )

    mc_results = None
    if args.monte_carlo:
        print(f"      Running Monte Carlo simulation ({args.mc_sims} paths)...")
        mc_results = monte_carlo_simulation(result, n_simulations=args.mc_sims, random_state=args.seed)

    print_backtest_report(result, mc_results)

    # ── Statistical Tests ─────────────────────────────────────────
    if args.stat_tests:
        from statistical_tests import run_all_tests, print_statistical_report

        print("\nRunning statistical validation...")
        stat_results = run_all_tests(result, df, benchmark_ticker="SPY")
        print_statistical_report(stat_results)

    if args.save_plots:
        plot_backtest(
            result,
            title=f"{args.ticker} Strategy vs Buy-and-Hold",
            save_path=str(Path(args.output_dir) / "backtest.png"),
            mc_results=mc_results,
        )
        print(f"      Backtest plot saved to {args.output_dir}/backtest.png")
    else:
        plot_backtest(result, title=f"{args.ticker} Strategy vs Buy-and-Hold", mc_results=mc_results)

    # ── Save results ───────────────────────────────────────────────
    if args.save_results:
        results_path = Path(args.output_dir) / "results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_data = {
            "ticker": args.ticker,
            "start": args.start,
            "end": args.end,
            "mode": "ensemble" if args.ensemble else "single",
            "total_return": result.total_return,
            "annualized_return": result.annualized_return,
            "benchmark_return": result.benchmark_return,
            "sharpe_ratio": result.sharpe_ratio,
            "sortino_ratio": result.sortino_ratio,
            "calmar_ratio": result.calmar_ratio,
            "max_drawdown": result.max_drawdown,
            "win_rate": result.win_rate,
            "total_trades": result.total_trades,
            "profit_factor": result.profit_factor,
            "exposure": result.exposure_pct,
        }
        with open(results_path, "w") as f:
            json.dump(results_data, f, indent=2)
        print(f"      Results saved to {results_path}")

    elapsed = time.time() - t_start
    print(f"\nPipeline complete in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
