"""
Investment recommendation engine.

Answers: "I have $X — what should I invest in?" by running the full
ML pipeline per ticker, scoring results, and computing position-level
allocations with stop-loss/take-profit levels and confidence ratings.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from backtest import BacktestResult

logger = logging.getLogger(__name__)


class RiskTolerance(Enum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


class Confidence(Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    AVOID = "AVOID"


# Risk tolerance profiles: kelly_fraction_multiplier, max_position_pct, cash_reserve_pct
RISK_PROFILES = {
    RiskTolerance.CONSERVATIVE: {
        "kelly_mult": 0.25,  # quarter-Kelly
        "max_position": 0.15,
        "cash_reserve": 0.20,
    },
    RiskTolerance.MODERATE: {
        "kelly_mult": 0.50,  # half-Kelly
        "max_position": 0.25,
        "cash_reserve": 0.10,
    },
    RiskTolerance.AGGRESSIVE: {
        "kelly_mult": 0.75,  # three-quarter-Kelly
        "max_position": 0.40,
        "cash_reserve": 0.05,
    },
}


@dataclass
class TickerAnalysis:
    """Per-ticker analysis results."""

    ticker: str
    composite_score: float
    sharpe_ratio: float
    win_rate: float
    profit_factor: float
    total_return: float
    max_drawdown: float
    total_trades: int
    stat_significant: bool  # alpha significance
    sharpe_ci_excludes_zero: bool
    confidence: Confidence
    current_price: float
    atr: float  # Average True Range for stop/TP levels
    suggested_weight: float = 0.0


@dataclass
class PositionRecommendation:
    """Per-ticker position recommendation."""

    ticker: str
    shares: int
    dollar_amount: float
    entry_price: float
    stop_loss_price: float
    take_profit_price: float
    confidence: Confidence
    weight_pct: float
    rationale: str


@dataclass
class InvestmentRecommendation:
    """Full investment recommendation output."""

    capital: float
    risk_tolerance: RiskTolerance
    positions: list[PositionRecommendation]
    cash_reserve: float
    total_invested: float
    total_tickers_analyzed: int
    total_tickers_recommended: int
    risk_summary: str
    warnings: list[str] = field(default_factory=list)


def analyze_ticker(
    ticker: str,
    start: str = "2020-01-01",
    end: str = "2024-01-01",
    use_ensemble: bool = True,
    epochs: int = 50,
) -> Optional[TickerAnalysis]:
    """Run full pipeline for one ticker and return analysis.

    Args:
        ticker: Stock ticker symbol.
        start: Start date.
        end: End date.
        use_ensemble: Use ensemble model (vs single NN).
        epochs: Training epochs.

    Returns:
        TickerAnalysis or None if pipeline fails.
    """
    from data_pipeline import build_feature_matrix
    from clustering import fit_regime_clusters, append_cluster_features
    from ensemble import train_ensemble, predict_ensemble
    from backtest import run_backtest

    try:
        logger.info("Analyzing %s...", ticker)

        # Data pipeline
        df = build_feature_matrix(ticker, start, end)

        # Clustering
        cluster_result = fit_regime_clusters(df, n_clusters=5)
        df = append_cluster_features(df, cluster_result)

        # Train ensemble
        ensemble_result = train_ensemble(
            df,
            models=["rf", "xgb", "dense"],
            epochs=epochs,
            test_fraction=0.2,
        )
        predictions = predict_ensemble(ensemble_result, df)

        # Backtest
        result = run_backtest(
            df, predictions,
            initial_capital=100_000,
            stop_loss=0.05,
            take_profit=0.10,
        )

        # Statistical tests
        stat_significant = False
        sharpe_ci_ok = False
        try:
            from statistical_tests import test_alpha_significance, bootstrap_sharpe_ci
            from data_pipeline import fetch_ohlcv

            bench_df = fetch_ohlcv("SPY", start, end)
            bench_returns = bench_df["Close"].pct_change().dropna().values
            alpha_result = test_alpha_significance(result.daily_returns, bench_returns)
            stat_significant = alpha_result.is_significant

            sharpe_result = bootstrap_sharpe_ci(result.daily_returns, n_bootstrap=2000)
            sharpe_ci_ok = sharpe_result.excludes_zero
        except Exception as e:
            logger.warning("Stat tests failed for %s: %s", ticker, e)

        # Current price and ATR
        current_price = float(df["Close"].iloc[-1])
        atr = float(df["ATR_14"].iloc[-1]) if "ATR_14" in df.columns else current_price * 0.02

        # Confidence classification
        confidence = _classify_confidence(
            result.sharpe_ratio, stat_significant, result.win_rate,
        )

        # Composite score
        composite = _compute_composite_score(
            result.sharpe_ratio, result.win_rate,
            stat_significant, result.profit_factor,
        )

        return TickerAnalysis(
            ticker=ticker,
            composite_score=composite,
            sharpe_ratio=result.sharpe_ratio,
            win_rate=result.win_rate,
            profit_factor=result.profit_factor,
            total_return=result.total_return,
            max_drawdown=result.max_drawdown,
            total_trades=result.total_trades,
            stat_significant=stat_significant,
            sharpe_ci_excludes_zero=sharpe_ci_ok,
            confidence=confidence,
            current_price=current_price,
            atr=atr,
        )

    except Exception as e:
        logger.error("Failed to analyze %s: %s", ticker, e)
        return None


def analyze_universe(
    tickers: list[str],
    start: str = "2020-01-01",
    end: str = "2024-01-01",
    epochs: int = 50,
) -> list[TickerAnalysis]:
    """Run analyze_ticker for each ticker in the universe.

    Args:
        tickers: List of ticker symbols.
        start: Start date.
        end: End date.
        epochs: Training epochs per ticker.

    Returns:
        List of TickerAnalysis (excludes failed tickers).
    """
    analyses = []
    for i, ticker in enumerate(tickers):
        print(f"  [{i + 1}/{len(tickers)}] Analyzing {ticker}...")
        result = analyze_ticker(ticker, start, end, epochs=epochs)
        if result is not None:
            analyses.append(result)
        else:
            print(f"  [{i + 1}/{len(tickers)}] {ticker} — analysis failed, skipping")
    return analyses


def compute_allocation(
    analyses: list[TickerAnalysis],
    capital: float,
    risk_tolerance: RiskTolerance = RiskTolerance.MODERATE,
) -> InvestmentRecommendation:
    """Score, rank, and allocate capital across analyzed tickers.

    Scoring: 0.4*Sharpe + 0.3*win_rate + 0.2*stat_significance + 0.1*profit_factor
    Position sizing: Kelly-based, scaled by risk tolerance.
    Stop/TP: ATR-based (stop = entry - 2*ATR, TP = entry + 3*ATR).

    Args:
        analyses: List of TickerAnalysis from analyze_universe.
        capital: Total investment capital.
        risk_tolerance: Risk profile.

    Returns:
        InvestmentRecommendation with positions and summary.
    """
    profile = RISK_PROFILES[risk_tolerance]
    cash_reserve_pct = profile["cash_reserve"]
    max_position_pct = profile["max_position"]
    kelly_mult = profile["kelly_mult"]

    investable = capital * (1 - cash_reserve_pct)
    cash_reserve = capital * cash_reserve_pct

    warnings = []

    # Filter out AVOID tickers
    eligible = [a for a in analyses if a.confidence != Confidence.AVOID]
    avoided = [a for a in analyses if a.confidence == Confidence.AVOID]

    if avoided:
        warnings.append(
            f"Excluded {len(avoided)} ticker(s) rated AVOID: "
            + ", ".join(a.ticker for a in avoided)
        )

    if not eligible:
        return InvestmentRecommendation(
            capital=capital,
            risk_tolerance=risk_tolerance,
            positions=[],
            cash_reserve=capital,
            total_invested=0.0,
            total_tickers_analyzed=len(analyses),
            total_tickers_recommended=0,
            risk_summary="No tickers met minimum criteria for investment.",
            warnings=warnings + ["All tickers were rated AVOID."],
        )

    # Sort by composite score descending
    eligible.sort(key=lambda a: a.composite_score, reverse=True)

    # Compute raw weights from composite scores
    total_score = sum(a.composite_score for a in eligible)
    if total_score <= 0:
        total_score = 1.0

    for a in eligible:
        raw_weight = a.composite_score / total_score
        # Cap at max position
        a.suggested_weight = min(raw_weight, max_position_pct)

    # Normalize weights to sum to 1
    total_weight = sum(a.suggested_weight for a in eligible)
    if total_weight > 0:
        for a in eligible:
            a.suggested_weight /= total_weight

    # ATR multipliers by risk tolerance
    atr_stop_mult = {
        RiskTolerance.CONSERVATIVE: 1.5,
        RiskTolerance.MODERATE: 2.0,
        RiskTolerance.AGGRESSIVE: 2.5,
    }[risk_tolerance]
    atr_tp_mult = {
        RiskTolerance.CONSERVATIVE: 2.0,
        RiskTolerance.MODERATE: 3.0,
        RiskTolerance.AGGRESSIVE: 4.0,
    }[risk_tolerance]

    # Build positions
    positions = []
    total_invested = 0.0

    for a in eligible:
        dollar_amount = investable * a.suggested_weight

        # Kelly-based adjustment
        if a.win_rate > 0 and a.profit_factor > 0:
            wl_ratio = a.profit_factor  # approximate
            kelly_f = max(0, (a.win_rate * wl_ratio - (1 - a.win_rate)) / wl_ratio)
            kelly_adjusted = kelly_f * kelly_mult
            # Blend: 70% score-based + 30% Kelly-based
            kelly_dollars = investable * kelly_adjusted
            dollar_amount = 0.7 * dollar_amount + 0.3 * kelly_dollars

        # Cap at max position
        dollar_amount = min(dollar_amount, investable * max_position_pct)
        dollar_amount = min(dollar_amount, investable - total_invested)

        if dollar_amount < 100:  # minimum position size
            continue

        shares = int(dollar_amount / a.current_price)
        if shares < 1:
            continue

        actual_amount = shares * a.current_price
        stop_loss_price = a.current_price - atr_stop_mult * a.atr
        take_profit_price = a.current_price + atr_tp_mult * a.atr

        rationale = _build_rationale(a)

        positions.append(PositionRecommendation(
            ticker=a.ticker,
            shares=shares,
            dollar_amount=actual_amount,
            entry_price=a.current_price,
            stop_loss_price=max(0, stop_loss_price),
            take_profit_price=take_profit_price,
            confidence=a.confidence,
            weight_pct=actual_amount / capital,
            rationale=rationale,
        ))

        total_invested += actual_amount

    cash_reserve = capital - total_invested

    # Risk summary
    if not positions:
        risk_summary = "No positions recommended."
    else:
        avg_sharpe = np.mean([a.sharpe_ratio for a in eligible[:len(positions)]])
        max_dd = max(a.max_drawdown for a in eligible[:len(positions)])
        high_conf = sum(1 for p in positions if p.confidence == Confidence.HIGH)
        risk_summary = (
            f"{len(positions)} positions | "
            f"Avg Sharpe: {avg_sharpe:.2f} | "
            f"Worst DD: {max_dd:.1%} | "
            f"{high_conf} HIGH confidence | "
            f"Cash: {cash_reserve / capital:.0%}"
        )

    if len(positions) == 1:
        warnings.append("Only 1 position — concentrated risk. Consider diversifying.")
    if any(p.weight_pct > 0.30 for p in positions):
        warnings.append("One or more positions exceed 30% of capital.")

    return InvestmentRecommendation(
        capital=capital,
        risk_tolerance=risk_tolerance,
        positions=positions,
        cash_reserve=cash_reserve,
        total_invested=total_invested,
        total_tickers_analyzed=len(analyses),
        total_tickers_recommended=len(positions),
        risk_summary=risk_summary,
        warnings=warnings,
    )


def generate_recommendation(
    capital: float,
    tickers: list[str],
    risk_tolerance: str = "moderate",
    start: str = "2020-01-01",
    end: str = "2024-01-01",
    epochs: int = 50,
) -> InvestmentRecommendation:
    """Full orchestrator: analyze universe and generate recommendations.

    Args:
        capital: Investment capital in dollars.
        tickers: List of ticker symbols.
        risk_tolerance: 'conservative', 'moderate', or 'aggressive'.
        start: Start date.
        end: End date.
        epochs: Training epochs per ticker.

    Returns:
        InvestmentRecommendation with full position details.
    """
    rt = RiskTolerance(risk_tolerance.lower())

    print(f"\n{'=' * 70}")
    print(f"  INVESTMENT RECOMMENDER")
    print(f"  Capital: ${capital:,.0f} | Risk: {rt.value} | Tickers: {len(tickers)}")
    print(f"{'=' * 70}\n")

    print("Analyzing ticker universe...")
    analyses = analyze_universe(tickers, start, end, epochs=epochs)

    print(f"\nComputing allocation ({rt.value} profile)...")
    recommendation = compute_allocation(analyses, capital, rt)

    print_recommendation(recommendation)
    return recommendation


def print_recommendation(rec: InvestmentRecommendation) -> None:
    """Print formatted investment recommendation."""
    print(f"\n{'=' * 70}")
    print("INVESTMENT RECOMMENDATION")
    print(f"{'=' * 70}")
    print(f"  Capital:       ${rec.capital:,.0f}")
    print(f"  Risk Profile:  {rec.risk_tolerance.value}")
    print(f"  Analyzed:      {rec.total_tickers_analyzed} tickers")
    print(f"  Recommended:   {rec.total_tickers_recommended} positions")
    print(f"  Summary:       {rec.risk_summary}")

    if rec.positions:
        print(f"\n  {'─' * 66}")
        print(f"  {'Ticker':<8} {'Shares':>6} {'Amount':>10} {'Entry':>8} "
              f"{'Stop':>8} {'Target':>8} {'Conf':<8} {'Wt%':>5}")
        print(f"  {'─' * 66}")

        for p in rec.positions:
            print(
                f"  {p.ticker:<8} {p.shares:>6} ${p.dollar_amount:>9,.0f} "
                f"${p.entry_price:>7.2f} ${p.stop_loss_price:>7.2f} "
                f"${p.take_profit_price:>7.2f} {p.confidence.value:<8} "
                f"{p.weight_pct:>4.0%}"
            )

        print(f"  {'─' * 66}")
        print(f"  Total Invested: ${rec.total_invested:>12,.0f} ({rec.total_invested / rec.capital:.0%})")
        print(f"  Cash Reserve:   ${rec.cash_reserve:>12,.0f} ({rec.cash_reserve / rec.capital:.0%})")

        # Position rationales
        print(f"\n  Rationale:")
        for p in rec.positions:
            print(f"    {p.ticker}: {p.rationale}")

    if rec.warnings:
        print(f"\n  Warnings:")
        for w in rec.warnings:
            print(f"    - {w}")

    print(f"\n  DISCLAIMER: This is not financial advice. Past backtest")
    print(f"  performance does not guarantee future results. Always do")
    print(f"  your own research and consider consulting a financial advisor.")
    print(f"{'=' * 70}")


def _classify_confidence(
    sharpe: float,
    stat_significant: bool,
    win_rate: float,
) -> Confidence:
    """Classify ticker confidence level."""
    if sharpe > 0.8 and stat_significant and win_rate > 0.55:
        return Confidence.HIGH
    elif sharpe > 0.4 or (sharpe > 0 and win_rate > 0.52):
        return Confidence.MEDIUM
    elif sharpe > 0:
        return Confidence.LOW
    else:
        return Confidence.AVOID


def _compute_composite_score(
    sharpe: float,
    win_rate: float,
    stat_significant: bool,
    profit_factor: float,
) -> float:
    """Compute composite score for ranking tickers.

    Weights: 0.4*Sharpe + 0.3*win_rate + 0.2*stat_sig + 0.1*profit_factor
    """
    # Normalize Sharpe to 0-1 range (cap at 3.0)
    sharpe_norm = max(0, min(sharpe / 3.0, 1.0))
    # Win rate already 0-1
    wr_norm = max(0, min(win_rate, 1.0))
    # Stat significance: binary
    sig_norm = 1.0 if stat_significant else 0.0
    # Profit factor normalized (cap at 3.0)
    pf_norm = max(0, min(profit_factor / 3.0, 1.0)) if profit_factor != float("inf") else 1.0

    return 0.4 * sharpe_norm + 0.3 * wr_norm + 0.2 * sig_norm + 0.1 * pf_norm


def _build_rationale(a: TickerAnalysis) -> str:
    """Build human-readable rationale for a ticker recommendation."""
    parts = []
    if a.sharpe_ratio > 0.8:
        parts.append(f"strong risk-adjusted returns (Sharpe {a.sharpe_ratio:.2f})")
    elif a.sharpe_ratio > 0.4:
        parts.append(f"moderate risk-adjusted returns (Sharpe {a.sharpe_ratio:.2f})")
    else:
        parts.append(f"Sharpe {a.sharpe_ratio:.2f}")

    if a.stat_significant:
        parts.append("statistically significant alpha")

    if a.win_rate > 0.55:
        parts.append(f"win rate {a.win_rate:.0%}")
    elif a.win_rate > 0.50:
        parts.append(f"win rate {a.win_rate:.0%} (borderline)")

    if a.profit_factor > 1.5:
        parts.append(f"PF {a.profit_factor:.2f}")

    return "; ".join(parts) if parts else "marginal edge"
