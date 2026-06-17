"""
Statistical validation for backtested trading strategies.

Tests whether backtest results are statistically significant or just
noise/luck. Includes alpha significance (Newey-West HAC), bootstrap
Sharpe ratio confidence intervals, win rate binomial tests, returns
distribution analysis, and regime-conditioned performance.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from backtest import BacktestResult

logger = logging.getLogger(__name__)


@dataclass
class AlphaTestResult:
    """Result of alpha significance test."""

    alpha_annualized: float
    t_stat: float
    p_value: float
    is_significant: bool  # p < 0.05


@dataclass
class SharpeBootstrapResult:
    """Result of bootstrap Sharpe ratio confidence interval."""

    sharpe_point: float
    ci_lower: float
    ci_upper: float
    ci_level: float
    excludes_zero: bool
    n_bootstrap: int


@dataclass
class WinRateTestResult:
    """Result of binomial win rate test."""

    win_rate: float
    n_wins: int
    n_total: int
    p_value: float
    is_significant: bool


@dataclass
class DistributionAnalysis:
    """Return distribution characteristics."""

    mean_daily: float
    std_daily: float
    skewness: float
    kurtosis: float  # excess kurtosis
    jarque_bera_stat: float
    jarque_bera_p: float
    is_normal: bool  # JB p > 0.05
    var_5pct: float  # Value at Risk (5th percentile)
    cvar_5pct: float  # Conditional VaR (expected shortfall)


@dataclass
class RegimePerformance:
    """Performance breakdown by market regime."""

    regime_name: str
    n_days: int
    mean_return: float
    sharpe: float
    max_drawdown: float
    win_rate: float


@dataclass
class WalkForwardOOSStats:
    """Aggregated walk-forward out-of-sample statistics."""

    n_windows: int
    mean_oos_sharpe: float
    std_oos_sharpe: float
    mean_oos_return: float
    sharpe_consistency: float  # fraction of windows with Sharpe > 0
    per_window_sharpe: list[float]
    per_window_return: list[float]


@dataclass
class StatisticalTestResults:
    """Container for all statistical test outputs."""

    alpha_test: Optional[AlphaTestResult] = None
    sharpe_bootstrap: Optional[SharpeBootstrapResult] = None
    win_rate_test: Optional[WinRateTestResult] = None
    distribution: Optional[DistributionAnalysis] = None
    regime_performance: list[RegimePerformance] = field(default_factory=list)
    walk_forward_oos: Optional[WalkForwardOOSStats] = None


def test_alpha_significance(
    daily_returns: np.ndarray,
    benchmark_returns: np.ndarray,
) -> AlphaTestResult:
    """Test if strategy alpha is statistically different from zero.

    Uses OLS regression with Newey-West HAC standard errors to account
    for autocorrelation and heteroscedasticity in returns.

    Args:
        daily_returns: Strategy daily returns.
        benchmark_returns: Benchmark daily returns (same length).

    Returns:
        AlphaTestResult with alpha, t-stat, p-value, significance flag.
    """
    import statsmodels.api as sm

    # Align lengths
    n = min(len(daily_returns), len(benchmark_returns))
    y = np.asarray(daily_returns[:n], dtype=np.float64)
    x = np.asarray(benchmark_returns[:n], dtype=np.float64)

    # OLS: strategy_return = alpha + beta * benchmark_return + epsilon
    X = sm.add_constant(x)
    model = sm.OLS(y, X)

    # Newey-West HAC with automatic lag selection (Bartlett kernel)
    max_lags = max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    result = model.fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})

    alpha_daily = result.params[0]
    alpha_annual = alpha_daily * 252
    t_stat = result.tvalues[0]
    p_value = result.pvalues[0]

    return AlphaTestResult(
        alpha_annualized=float(alpha_annual),
        t_stat=float(t_stat),
        p_value=float(p_value),
        is_significant=bool(p_value < 0.05),
    )


def bootstrap_sharpe_ci(
    daily_returns: np.ndarray,
    n_bootstrap: int = 5000,
    ci: float = 0.95,
    block_size: int = 22,
    random_state: int = 42,
) -> SharpeBootstrapResult:
    """Compute Sharpe ratio confidence interval via circular block bootstrap.

    Uses overlapping blocks of `block_size` trading days to preserve
    autocorrelation structure in returns.

    Args:
        daily_returns: Strategy daily returns.
        n_bootstrap: Number of bootstrap replications.
        ci: Confidence level (e.g., 0.95 for 95% CI).
        block_size: Block size in trading days (default 22 ~ 1 month).
        random_state: Random seed.

    Returns:
        SharpeBootstrapResult with point estimate and CI bounds.
    """
    rng = np.random.RandomState(random_state)
    returns = np.asarray(daily_returns, dtype=np.float64)
    n = len(returns)

    if n < block_size:
        block_size = max(1, n // 2)

    # Point estimate
    sharpe_point = _annualized_sharpe(returns)

    # Circular block bootstrap
    n_blocks = int(np.ceil(n / block_size))
    bootstrap_sharpes = np.zeros(n_bootstrap)

    for i in range(n_bootstrap):
        # Sample random block start indices (circular)
        starts = rng.randint(0, n, size=n_blocks)
        sampled = np.concatenate([
            np.take(returns, range(s, s + block_size), mode="wrap")
            for s in starts
        ])[:n]
        bootstrap_sharpes[i] = _annualized_sharpe(sampled)

    alpha = (1 - ci) / 2
    ci_lower = float(np.percentile(bootstrap_sharpes, alpha * 100))
    ci_upper = float(np.percentile(bootstrap_sharpes, (1 - alpha) * 100))

    return SharpeBootstrapResult(
        sharpe_point=float(sharpe_point),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        ci_level=ci,
        excludes_zero=ci_lower > 0 or ci_upper < 0,
        n_bootstrap=n_bootstrap,
    )


def test_win_rate(n_wins: int, n_total: int) -> WinRateTestResult:
    """Test if win rate is statistically above 50% via binomial test.

    Args:
        n_wins: Number of winning trades.
        n_total: Total number of trades.

    Returns:
        WinRateTestResult with p-value and significance flag.
    """
    if n_total == 0:
        return WinRateTestResult(
            win_rate=0.0, n_wins=0, n_total=0,
            p_value=1.0, is_significant=False,
        )

    win_rate = n_wins / n_total
    # One-sided test: H0: p <= 0.5, H1: p > 0.5
    binom_result = stats.binomtest(n_wins, n_total, 0.5, alternative="greater")
    p_value = binom_result.pvalue

    return WinRateTestResult(
        win_rate=float(win_rate),
        n_wins=n_wins,
        n_total=n_total,
        p_value=float(p_value),
        is_significant=p_value < 0.05,
    )


def analyze_returns_distribution(daily_returns: np.ndarray) -> DistributionAnalysis:
    """Analyze the distribution of daily returns.

    Computes normality test (Jarque-Bera), skewness, kurtosis, and
    tail risk measures (VaR, CVaR at 5%).

    Args:
        daily_returns: Strategy daily returns.

    Returns:
        DistributionAnalysis with all distribution characteristics.
    """
    returns = np.asarray(daily_returns, dtype=np.float64)
    returns = returns[~np.isnan(returns)]

    mean = float(np.mean(returns))
    std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    skew = float(stats.skew(returns))
    kurt = float(stats.kurtosis(returns))  # excess kurtosis

    # Jarque-Bera normality test
    if len(returns) >= 8:
        jb_stat, jb_p = stats.jarque_bera(returns)
    else:
        jb_stat, jb_p = 0.0, 1.0

    # Value at Risk (5th percentile)
    var_5 = float(np.percentile(returns, 5))
    # Conditional VaR (Expected Shortfall): mean of returns below VaR
    tail = returns[returns <= var_5]
    cvar_5 = float(np.mean(tail)) if len(tail) > 0 else var_5

    return DistributionAnalysis(
        mean_daily=mean,
        std_daily=std,
        skewness=skew,
        kurtosis=kurt,
        jarque_bera_stat=float(jb_stat),
        jarque_bera_p=float(jb_p),
        is_normal=jb_p > 0.05,
        var_5pct=var_5,
        cvar_5pct=cvar_5,
    )


def compute_regime_performance(
    backtest_result: BacktestResult,
    df: pd.DataFrame,
) -> list[RegimePerformance]:
    """Break down strategy performance by market regime.

    Args:
        backtest_result: BacktestResult from backtesting.
        df: DataFrame with 'Regime' and 'Cluster' columns from clustering.

    Returns:
        List of RegimePerformance, one per regime.
    """
    if "Regime" not in df.columns:
        logger.warning("No 'Regime' column found — skipping regime performance")
        return []

    daily_returns = pd.Series(
        backtest_result.daily_returns,
        index=backtest_result.dates[1:],
    )
    portfolio_values = pd.Series(
        backtest_result.portfolio_values,
        index=backtest_result.dates,
    )

    results = []
    for regime_name in sorted(df["Regime"].unique()):
        mask = df["Regime"] == regime_name
        regime_dates = df.index[mask]

        # Filter daily returns to regime dates
        regime_returns = daily_returns.reindex(regime_dates).dropna()
        regime_portfolio = portfolio_values.reindex(regime_dates).dropna()

        if len(regime_returns) < 5:
            continue

        sharpe = _annualized_sharpe(regime_returns.values)

        # Max drawdown within regime
        if len(regime_portfolio) > 1:
            peak = np.maximum.accumulate(regime_portfolio.values)
            dd = (peak - regime_portfolio.values) / (peak + 1e-10)
            max_dd = float(np.max(dd))
        else:
            max_dd = 0.0

        # Win rate (fraction of positive return days in regime)
        win_rate = float((regime_returns > 0).mean())

        results.append(RegimePerformance(
            regime_name=regime_name,
            n_days=int(mask.sum()),
            mean_return=float(regime_returns.mean()) * 252,
            sharpe=sharpe,
            max_drawdown=max_dd,
            win_rate=win_rate,
        ))

    return results


def walk_forward_oos_statistics(
    wf_results: list[BacktestResult],
) -> WalkForwardOOSStats:
    """Aggregate walk-forward out-of-sample statistics.

    Args:
        wf_results: List of BacktestResult from walk_forward_backtest.

    Returns:
        WalkForwardOOSStats with aggregate OOS metrics.
    """
    sharpes = [r.sharpe_ratio for r in wf_results]
    returns = [r.total_return for r in wf_results]

    n = len(sharpes)
    consistency = sum(1 for s in sharpes if s > 0) / max(n, 1)

    return WalkForwardOOSStats(
        n_windows=n,
        mean_oos_sharpe=float(np.mean(sharpes)),
        std_oos_sharpe=float(np.std(sharpes)),
        mean_oos_return=float(np.mean(returns)),
        sharpe_consistency=float(consistency),
        per_window_sharpe=sharpes,
        per_window_return=returns,
    )


def run_all_tests(
    backtest_result: BacktestResult,
    df: pd.DataFrame,
    benchmark_ticker: str = "SPY",
    n_bootstrap: int = 5000,
) -> StatisticalTestResults:
    """Run all statistical tests on backtest results.

    Orchestrator that runs alpha significance, Sharpe bootstrap CI,
    win rate binomial test, returns distribution analysis, and regime
    performance breakdown.

    Args:
        backtest_result: BacktestResult from backtesting.
        df: Full feature DataFrame (with Regime column from clustering).
        benchmark_ticker: Benchmark for alpha test.
        n_bootstrap: Bootstrap replications for Sharpe CI.

    Returns:
        StatisticalTestResults containing all test outputs.
    """
    from data_pipeline import fetch_ohlcv

    results = StatisticalTestResults()
    daily_returns = backtest_result.daily_returns

    # 1. Alpha significance test
    try:
        start = str(backtest_result.dates[0].date())
        end = str(backtest_result.dates[-1].date())
        bench_df = fetch_ohlcv(benchmark_ticker, start, end)
        bench_returns = bench_df["Close"].pct_change().dropna().values
        results.alpha_test = test_alpha_significance(daily_returns, bench_returns)
    except Exception as e:
        logger.warning("Alpha test failed: %s", e)

    # 2. Bootstrap Sharpe CI
    try:
        results.sharpe_bootstrap = bootstrap_sharpe_ci(
            daily_returns, n_bootstrap=n_bootstrap,
        )
    except Exception as e:
        logger.warning("Sharpe bootstrap failed: %s", e)

    # 3. Win rate binomial test
    sell_trades = [t for t in backtest_result.trades if t["type"] == "SELL"]
    n_wins = sum(1 for t in sell_trades if t.get("pnl", 0) > 0)
    n_total = len(sell_trades)
    results.win_rate_test = test_win_rate(n_wins, n_total)

    # 4. Returns distribution analysis
    results.distribution = analyze_returns_distribution(daily_returns)

    # 5. Regime performance breakdown
    results.regime_performance = compute_regime_performance(backtest_result, df)

    return results


def print_statistical_report(results: StatisticalTestResults) -> None:
    """Print formatted statistical validation report."""
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"

    def verdict(passed: bool) -> str:
        return f"[{PASS}]" if passed else f"[{FAIL}]"

    print("\n" + "=" * 70)
    print("STATISTICAL VALIDATION REPORT")
    print("=" * 70)

    # Alpha test
    if results.alpha_test:
        at = results.alpha_test
        v = verdict(at.is_significant)
        print(f"\n  Alpha Significance Test (Newey-West HAC)")
        print(f"    Alpha (ann.):     {at.alpha_annualized:+.2%}")
        print(f"    t-statistic:      {at.t_stat:.3f}")
        print(f"    p-value:          {at.p_value:.4f}")
        print(f"    Significant:      {v}")

    # Sharpe bootstrap
    if results.sharpe_bootstrap:
        sb = results.sharpe_bootstrap
        v = verdict(sb.excludes_zero)
        print(f"\n  Sharpe Ratio Bootstrap ({sb.ci_level:.0%} CI, n={sb.n_bootstrap})")
        print(f"    Point estimate:   {sb.sharpe_point:.3f}")
        print(f"    CI:               [{sb.ci_lower:.3f}, {sb.ci_upper:.3f}]")
        print(f"    Excludes zero:    {v}")

    # Win rate test
    if results.win_rate_test:
        wt = results.win_rate_test
        v = verdict(wt.is_significant)
        print(f"\n  Win Rate Binomial Test (H0: p <= 50%)")
        print(f"    Win rate:         {wt.win_rate:.2%} ({wt.n_wins}/{wt.n_total})")
        print(f"    p-value:          {wt.p_value:.4f}")
        print(f"    Significant:      {v}")

    # Distribution analysis
    if results.distribution:
        d = results.distribution
        normality = "[{0}]".format(PASS if d.is_normal else WARN)
        print(f"\n  Returns Distribution Analysis")
        print(f"    Mean (daily):     {d.mean_daily:.6f}")
        print(f"    Std (daily):      {d.std_daily:.6f}")
        print(f"    Skewness:         {d.skewness:.3f}")
        print(f"    Excess Kurtosis:  {d.kurtosis:.3f}")
        print(f"    Jarque-Bera p:    {d.jarque_bera_p:.4f}")
        print(f"    Normal:           {normality}")
        print(f"    VaR (5%):         {d.var_5pct:.4%}")
        print(f"    CVaR (5%):        {d.cvar_5pct:.4%}")

    # Regime performance
    if results.regime_performance:
        print(f"\n  Performance by Market Regime")
        print(f"    {'Regime':<28} {'Days':>5} {'Sharpe':>8} {'Return':>10} {'MaxDD':>8} {'WinRate':>8}")
        print(f"    {'-' * 68}")
        for rp in results.regime_performance:
            print(
                f"    {rp.regime_name:<28} {rp.n_days:>5} "
                f"{rp.sharpe:>8.3f} {rp.mean_return:>+9.2%} "
                f"{rp.max_drawdown:>8.2%} {rp.win_rate:>7.1%}"
            )

    # Walk-forward OOS
    if results.walk_forward_oos:
        wf = results.walk_forward_oos
        v = verdict(wf.sharpe_consistency >= 0.6)
        print(f"\n  Walk-Forward Out-of-Sample ({wf.n_windows} windows)")
        print(f"    Mean OOS Sharpe:  {wf.mean_oos_sharpe:.3f} +/- {wf.std_oos_sharpe:.3f}")
        print(f"    Mean OOS Return:  {wf.mean_oos_return:+.2%}")
        print(f"    Consistency:      {wf.sharpe_consistency:.0%} windows Sharpe > 0  {v}")

    # Overall summary
    print(f"\n  {'─' * 50}")
    n_pass = 0
    n_tests = 0
    if results.alpha_test:
        n_tests += 1
        n_pass += results.alpha_test.is_significant
    if results.sharpe_bootstrap:
        n_tests += 1
        n_pass += results.sharpe_bootstrap.excludes_zero
    if results.win_rate_test and results.win_rate_test.n_total > 0:
        n_tests += 1
        n_pass += results.win_rate_test.is_significant
    print(f"  Overall: {n_pass}/{n_tests} significance tests passed")
    print("=" * 70)


def _annualized_sharpe(daily_returns: np.ndarray) -> float:
    """Compute annualized Sharpe ratio."""
    if len(daily_returns) < 2:
        return 0.0
    std = np.std(daily_returns)
    if std < 1e-10:
        return 0.0
    return float(np.mean(daily_returns) / std * np.sqrt(252))
