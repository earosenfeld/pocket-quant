"""
ML Stock Trading Engine — Interactive Web Dashboard

Streamlit-based UI for the full trading pipeline:
  - Ticker/date selection
  - Real-time data fetching and feature visualization
  - Market regime clustering with interactive PCA plots
  - Model training with progress tracking
  - Backtesting with interactive equity curves
  - Monte Carlo analysis
  - Trade log with filtering

Run: streamlit run dashboard.py
"""

import warnings
warnings.filterwarnings("ignore")

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import logging
import time
from io import StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

from data_pipeline import build_feature_matrix, get_feature_columns, fetch_ohlcv
from clustering import fit_regime_clusters, append_cluster_features
from model import train_model, predict
from ensemble import train_ensemble, predict_ensemble
from backtest import run_backtest, monte_carlo_simulation
from sensitivity import sweep_parameters, single_param_sweep
from portfolio import analyze_portfolio, efficient_frontier
from analytics import compare_to_benchmark, compute_trade_analytics, compute_rolling_metrics

logger = logging.getLogger(__name__)

# ── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Stock Trading Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 10px;
        padding: 20px;
        border: 1px solid #0f3460;
    }
    .stMetric > div {
        background-color: #0e1117;
        border-radius: 8px;
        padding: 10px;
        border: 1px solid #262730;
    }
    .block-container { padding-top: 1rem; }
    h1 { color: #e0e0e0; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #262730;
        border-radius: 4px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)


def main():
    # ── Sidebar ──────────────────────────────────────────────────
    with st.sidebar:
        st.title("ML Trading Engine")
        st.markdown("---")

        st.header("Data Settings")
        ticker = st.text_input("Ticker Symbol", value="AAPL").upper()
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", value=pd.Timestamp("2020-01-01"))
        with col2:
            end_date = st.date_input("End Date", value=pd.Timestamp("2024-01-01"))

        st.markdown("---")
        st.header("Model Settings")
        use_ensemble = st.checkbox("Use Ensemble", value=True)

        if use_ensemble:
            available_models = st.multiselect(
                "Models",
                ["rf", "xgb", "dense", "lstm"],
                default=["rf", "xgb", "dense"],
            )
        else:
            n_iter = st.slider("Hyperparam Iterations", 5, 100, 20)
            cv_folds = st.slider("CV Folds", 2, 5, 3)

        epochs = st.slider("Training Epochs", 10, 200, 50)
        test_fraction = st.slider("Test Fraction", 0.1, 0.4, 0.2)
        n_clusters = st.slider("Regime Clusters", 2, 8, 5)

        st.markdown("---")
        st.header("Backtest Settings")
        initial_capital = st.number_input("Initial Capital ($)", value=100_000, step=10_000)
        threshold = st.slider("Confidence Threshold", 0.50, 0.70, 0.55)
        commission = st.number_input("Commission Rate", value=0.001, format="%.4f")

        st.subheader("Risk Management")
        use_stop_loss = st.checkbox("Stop Loss", value=True)
        stop_loss = st.slider("Stop Loss %", 1, 20, 5, disabled=not use_stop_loss) / 100 if use_stop_loss else None

        use_take_profit = st.checkbox("Take Profit", value=True)
        take_profit = st.slider("Take Profit %", 2, 50, 10, disabled=not use_take_profit) / 100 if use_take_profit else None

        use_trailing = st.checkbox("Trailing Stop")
        trailing_stop = st.slider("Trailing Stop %", 1, 15, 3, disabled=not use_trailing) / 100 if use_trailing else None

        run_mc = st.checkbox("Monte Carlo Simulation", value=False)
        mc_sims = st.slider("MC Simulations", 100, 5000, 1000, disabled=not run_mc) if run_mc else 1000

        st.markdown("---")
        run_button = st.button("Run Pipeline", type="primary", use_container_width=True)

    # ── Main Content ─────────────────────────────────────────────
    st.title(f"📈 {ticker} Trading Analysis")

    if not run_button and "result" not in st.session_state:
        st.info("Configure parameters in the sidebar and click **Run Pipeline** to start.")
        _show_quick_preview(ticker, str(start_date), str(end_date))
        return

    if run_button:
        _run_pipeline(
            ticker=ticker,
            start=str(start_date),
            end=str(end_date),
            use_ensemble=use_ensemble,
            models=available_models if use_ensemble else None,
            n_iter=n_iter if not use_ensemble else 20,
            cv_folds=cv_folds if not use_ensemble else 3,
            epochs=epochs,
            test_fraction=test_fraction,
            n_clusters=n_clusters,
            initial_capital=initial_capital,
            threshold=threshold,
            commission=commission,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trailing_stop=trailing_stop,
            run_mc=run_mc,
            mc_sims=mc_sims,
        )

    # Display cached results
    if "result" in st.session_state:
        _display_results()


def _show_quick_preview(ticker: str, start: str, end: str):
    """Show a quick price chart before running the pipeline."""
    try:
        with st.spinner("Loading price data..."):
            raw = fetch_ohlcv(ticker, start, end)
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=raw.index, open=raw["Open"], high=raw["High"],
            low=raw["Low"], close=raw["Close"], name=ticker,
        ))
        fig.update_layout(
            title=f"{ticker} Price Chart",
            yaxis_title="Price ($)",
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not load preview: {e}")


def _run_pipeline(
    ticker, start, end, use_ensemble, models, n_iter, cv_folds,
    epochs, test_fraction, n_clusters, initial_capital, threshold,
    commission, stop_loss, take_profit, trailing_stop, run_mc, mc_sims,
):
    """Execute the full ML pipeline with progress tracking."""
    progress = st.progress(0, text="Starting pipeline...")

    # Step 1: Data
    progress.progress(5, text="Fetching data and computing features...")
    try:
        df = build_feature_matrix(ticker, start, end)
    except ValueError as e:
        st.error(f"Data fetch failed: {e}")
        return

    st.session_state["df"] = df
    st.session_state["ticker"] = ticker
    feature_cols = get_feature_columns(df)
    progress.progress(20, text=f"Computed {len(feature_cols)} features for {len(df)} days")

    # Step 2: Clustering
    progress.progress(25, text="Discovering market regimes...")
    cluster_result = fit_regime_clusters(df, n_clusters=n_clusters)
    df = append_cluster_features(df, cluster_result)
    st.session_state["df"] = df
    st.session_state["cluster_result"] = cluster_result
    progress.progress(35, text="Clustering complete")

    # Step 3: Train
    if use_ensemble:
        progress.progress(40, text=f"Training ensemble ({', '.join(models)})...")
        ensemble_result = train_ensemble(
            df, test_fraction=test_fraction,
            models=models, epochs=epochs,
        )
        st.session_state["ensemble_result"] = ensemble_result
        progress.progress(70, text="Ensemble training complete")

        progress.progress(75, text="Generating predictions...")
        predictions = predict_ensemble(ensemble_result, df)
    else:
        progress.progress(40, text=f"Training neural network ({n_iter} configs)...")
        trained = train_model(
            df, test_fraction=test_fraction,
            n_iter=n_iter, cv_folds=cv_folds, epochs=epochs,
        )
        st.session_state["trained_model"] = trained
        progress.progress(70, text="Training complete")

        progress.progress(75, text="Generating predictions...")
        predictions = predict(trained, df)

    st.session_state["predictions"] = predictions
    progress.progress(80, text="Running backtest...")

    # Step 4: Backtest
    result = run_backtest(
        df, predictions,
        initial_capital=initial_capital,
        confidence_threshold=threshold,
        commission=commission,
        stop_loss=stop_loss,
        take_profit=take_profit,
        trailing_stop=trailing_stop,
    )
    st.session_state["result"] = result

    # Step 5: Monte Carlo
    mc_results = None
    if run_mc:
        progress.progress(90, text=f"Running Monte Carlo ({mc_sims} simulations)...")
        mc_results = monte_carlo_simulation(result, n_simulations=mc_sims)
        st.session_state["mc_results"] = mc_results

    progress.progress(100, text="Pipeline complete!")
    time.sleep(0.5)
    progress.empty()


def _display_results():
    """Render all results in tabs."""
    df = st.session_state["df"]
    ticker = st.session_state["ticker"]
    result = st.session_state["result"]
    predictions = st.session_state["predictions"]
    cluster_result = st.session_state.get("cluster_result")
    mc_results = st.session_state.get("mc_results")
    ensemble_result = st.session_state.get("ensemble_result")
    trained_model = st.session_state.get("trained_model")

    # ── Top Metrics ──────────────────────────────────────────────
    cols = st.columns(6)
    cols[0].metric("Total Return", f"{result.total_return:+.1%}",
                   delta=f"{result.total_return - result.benchmark_return:+.1%} vs B&H")
    cols[1].metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}")
    cols[2].metric("Max Drawdown", f"{result.max_drawdown:.1%}")
    cols[3].metric("Win Rate", f"{result.win_rate:.1%}")
    cols[4].metric("Total Trades", str(result.total_trades))
    cols[5].metric("Profit Factor", f"{result.profit_factor:.2f}")

    # ── Tabs ─────────────────────────────────────────────────────
    tabs = st.tabs([
        "📊 Backtest", "📉 Price & Features", "🎯 Regimes", "🤖 Models",
        "📈 Signal Analysis", "🎛 Sensitivity", "🎲 Monte Carlo",
        "📊 Analytics", "💼 Portfolio", "📋 Trade Log",
        "🧪 Statistical Tests", "💰 Recommendations",
    ])

    with tabs[0]:
        _plot_backtest_tab(result, ticker)
    with tabs[1]:
        _plot_features_tab(df, ticker)
    with tabs[2]:
        _plot_regimes_tab(df, cluster_result, ticker)
    with tabs[3]:
        _plot_models_tab(predictions, df, ensemble_result, trained_model)
    with tabs[4]:
        _plot_signal_analysis_tab(predictions, df, result)
    with tabs[5]:
        _plot_sensitivity_tab(df, predictions)
    with tabs[6]:
        _plot_monte_carlo_tab(mc_results, result)
    with tabs[7]:
        _plot_analytics_tab(result, ticker)
    with tabs[8]:
        _plot_portfolio_tab(ticker)
    with tabs[9]:
        _plot_trade_log_tab(result)
    with tabs[10]:
        _plot_statistical_tests_tab(result, df)
    with tabs[11]:
        _plot_recommendations_tab()


def _plot_backtest_tab(result, ticker):
    """Render the backtest equity curve and metrics."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.05,
    )

    # Equity curves
    fig.add_trace(go.Scatter(
        x=result.dates, y=result.portfolio_values,
        name="ML Strategy", line=dict(color="#2196F3", width=2),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=result.dates, y=result.benchmark_values,
        name="Buy & Hold", line=dict(color="#9E9E9E", width=1, dash="dash"),
    ), row=1, col=1)

    # Drawdown
    peak = np.maximum.accumulate(result.portfolio_values)
    drawdown_pct = (peak - result.portfolio_values) / (peak + 1e-10) * 100

    fig.add_trace(go.Scatter(
        x=result.dates, y=drawdown_pct,
        fill="tozeroy", name="Drawdown",
        line=dict(color="red", width=0.5),
        fillcolor="rgba(255,0,0,0.2)",
    ), row=2, col=1)

    # Trade markers
    buys = [t for t in result.trades if t["type"] == "BUY"]
    sells = [t for t in result.trades if t["type"] == "SELL"]

    if buys:
        buy_dates = [t["date"] for t in buys]
        buy_vals = []
        for d in buy_dates:
            idx = np.searchsorted(result.dates, d)
            if idx < len(result.portfolio_values):
                buy_vals.append(result.portfolio_values[idx])
        if buy_vals:
            fig.add_trace(go.Scatter(
                x=buy_dates[:len(buy_vals)], y=buy_vals,
                mode="markers", name="Buy",
                marker=dict(symbol="triangle-up", size=8, color="green"),
            ), row=1, col=1)

    if sells:
        for t in sells:
            idx = np.searchsorted(result.dates, t["date"])
            if idx < len(result.portfolio_values):
                color = {"STOP_LOSS": "red", "TAKE_PROFIT": "gold",
                         "TRAILING_STOP": "orange", "SIGNAL": "magenta"}.get(t.get("reason", ""), "red")
                fig.add_trace(go.Scatter(
                    x=[t["date"]], y=[result.portfolio_values[idx]],
                    mode="markers", showlegend=False,
                    marker=dict(symbol="triangle-down", size=8, color=color),
                ), row=1, col=1)

    fig.update_layout(
        title=f"{ticker} — Strategy vs Buy-and-Hold",
        template="plotly_dark",
        height=650,
        yaxis_title="Portfolio Value ($)",
        yaxis2_title="Drawdown (%)",
        yaxis2_autorange="reversed",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Extended metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Annualized Return", f"{result.annualized_return:+.1%}")
    col2.metric("Sortino Ratio", f"{result.sortino_ratio:.2f}")
    col3.metric("Calmar Ratio", f"{result.calmar_ratio:.2f}")
    col4.metric("Market Exposure", f"{result.exposure_pct:.1%}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg Win", f"${result.avg_win:,.0f}")
    col2.metric("Avg Loss", f"${result.avg_loss:,.0f}")
    col3.metric("Max Consec Wins", str(result.max_consecutive_wins))
    col4.metric("Max Consec Losses", str(result.max_consecutive_losses))


def _plot_features_tab(df, ticker):
    """Render price chart and feature exploration."""
    # Candlestick with volume
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.5, 0.25, 0.25],
        vertical_spacing=0.03,
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
    ), row=1, col=1)

    # Bollinger Bands
    if "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Upper"], name="BB Upper",
            line=dict(color="rgba(150,150,150,0.3)", width=1),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Lower"], name="BB Lower",
            line=dict(color="rgba(150,150,150,0.3)", width=1),
            fill="tonexty", fillcolor="rgba(150,150,150,0.05)",
        ), row=1, col=1)

    # SMAs
    for sma, color in [("SMA_20", "#FFA726"), ("SMA_50", "#42A5F5")]:
        if sma in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[sma], name=sma,
                line=dict(color=color, width=1),
            ), row=1, col=1)

    # RSI
    if "RSI_14" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["RSI_14"], name="RSI",
            line=dict(color="#AB47BC", width=1),
        ), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    # Volume
    colors = ["green" if c >= o else "red" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color=colors, opacity=0.5,
    ), row=3, col=1)

    fig.update_layout(
        title=f"{ticker} — Price, RSI, Volume",
        template="plotly_dark",
        height=800,
        xaxis_rangeslider_visible=False,
        showlegend=True,
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="Volume", row=3, col=1)

    st.plotly_chart(fig, use_container_width=True)

    # Feature correlation heatmap
    st.subheader("Feature Correlation Matrix")
    feature_cols = get_feature_columns(df)
    numeric_cols = [c for c in feature_cols if c not in ("Cluster", "Regime")]
    corr = df[numeric_cols].corr()

    fig_corr = go.Figure(data=go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu_r", zmid=0,
        text=np.round(corr.values, 2), texttemplate="%{text}",
        textfont=dict(size=7),
    ))
    fig_corr.update_layout(
        template="plotly_dark", height=700,
        title="Feature Correlations",
    )
    st.plotly_chart(fig_corr, use_container_width=True)


def _plot_regimes_tab(df, cluster_result, ticker):
    """Render regime clustering visualization."""
    if cluster_result is None:
        st.info("No clustering results available.")
        return

    col1, col2 = st.columns(2)

    with col1:
        # PCA scatter
        fig_pca = go.Figure()
        for label in np.unique(cluster_result.labels):
            mask = cluster_result.labels == label
            regime_name = cluster_result.regime_map.get(label, f"Cluster {label}")
            fig_pca.add_trace(go.Scatter(
                x=cluster_result.pca_coords[mask, 0],
                y=cluster_result.pca_coords[mask, 1],
                mode="markers", name=f"{label}: {regime_name}",
                marker=dict(size=5, opacity=0.6),
            ))

        # Centroids
        centers_pca = cluster_result.pca.transform(cluster_result.centers)
        fig_pca.add_trace(go.Scatter(
            x=centers_pca[:, 0], y=centers_pca[:, 1],
            mode="markers", name="Centroids",
            marker=dict(size=12, color="white", symbol="x", line=dict(width=2)),
        ))

        explained = cluster_result.pca.explained_variance_ratio_
        fig_pca.update_layout(
            title="Market Regimes (PCA)",
            xaxis_title=f"PC1 ({explained[0]:.1%})",
            yaxis_title=f"PC2 ({explained[1]:.1%})",
            template="plotly_dark",
            height=500,
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with col2:
        # Regime distribution pie chart
        regime_counts = pd.Series(cluster_result.labels).value_counts().sort_index()
        labels = [cluster_result.regime_map.get(i, f"Cluster {i}") for i in regime_counts.index]
        fig_pie = go.Figure(data=go.Pie(labels=labels, values=regime_counts.values, hole=0.4))
        fig_pie.update_layout(
            title="Regime Distribution",
            template="plotly_dark",
            height=500,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Price colored by regime
    fig_timeline = go.Figure()
    for label in np.unique(cluster_result.labels):
        mask = cluster_result.labels == label
        regime_name = cluster_result.regime_map.get(label, f"Cluster {label}")
        df_masked = df.iloc[mask]
        fig_timeline.add_trace(go.Scatter(
            x=df_masked.index, y=df_masked["Close"],
            mode="markers", name=regime_name,
            marker=dict(size=4, opacity=0.7),
        ))

    fig_timeline.update_layout(
        title=f"{ticker} Price Colored by Market Regime",
        yaxis_title="Close Price ($)",
        template="plotly_dark",
        height=400,
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

    # Regime statistics table
    st.subheader("Regime Statistics")
    regime_stats = []
    for cid in sorted(cluster_result.regime_map.keys()):
        mask = cluster_result.labels == cid
        cd = df.iloc[mask]
        regime_stats.append({
            "Cluster": cid,
            "Regime": cluster_result.regime_map[cid],
            "Days": mask.sum(),
            "Avg Return": f"{cd['Return'].mean():.4%}",
            "Avg RSI": f"{cd['RSI_14'].mean():.1f}" if "RSI_14" in cd else "N/A",
            "Avg ATR": f"{cd['ATR_14'].mean():.2f}" if "ATR_14" in cd else "N/A",
            "Avg ADX": f"{cd['ADX_14'].mean():.1f}" if "ADX_14" in cd else "N/A",
        })
    st.dataframe(pd.DataFrame(regime_stats), use_container_width=True)


def _plot_models_tab(predictions, df, ensemble_result, trained_model):
    """Render model performance and prediction analysis."""
    col1, col2 = st.columns(2)

    with col1:
        # Prediction distribution
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x=predictions, nbinsx=50, name="P(Up)",
            marker_color="#2196F3", opacity=0.7,
        ))
        fig_dist.add_vline(x=0.55, line_dash="dash", line_color="red",
                          annotation_text="Threshold")
        fig_dist.update_layout(
            title="Prediction Distribution",
            xaxis_title="P(Up)", yaxis_title="Count",
            template="plotly_dark", height=400,
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with col2:
        # Prediction over time
        fig_time = go.Figure()
        fig_time.add_trace(go.Scatter(
            x=df.index, y=predictions,
            mode="lines", name="P(Up)",
            line=dict(color="#2196F3", width=1),
        ))
        fig_time.add_hline(y=0.55, line_dash="dash", line_color="red")
        fig_time.add_hline(y=0.5, line_dash="dot", line_color="gray")
        fig_time.update_layout(
            title="Prediction Confidence Over Time",
            yaxis_title="P(Up)",
            template="plotly_dark", height=400,
        )
        st.plotly_chart(fig_time, use_container_width=True)

    # Ensemble model comparison
    if ensemble_result:
        st.subheader("Ensemble Model Comparison")
        model_data = []
        for r, w in zip(ensemble_result.model_results, ensemble_result.weights):
            model_data.append({
                "Model": r.name,
                "Weight": f"{w:.3f}",
                "CV Score": f"{r.cv_score:.4f}",
                "Train Acc": f"{r.train_accuracy:.4f}",
                "Test Acc": f"{r.test_accuracy:.4f}",
            })
        st.dataframe(pd.DataFrame(model_data), use_container_width=True)

        # Feature importance (for tree-based models)
        for r in ensemble_result.model_results:
            if r.feature_importance is not None:
                st.subheader(f"{r.name} — Feature Importance (Top 15)")
                importance = pd.Series(
                    r.feature_importance,
                    index=ensemble_result.feature_columns,
                ).nlargest(15)

                fig_imp = go.Figure(go.Bar(
                    x=importance.values[::-1],
                    y=importance.index[::-1],
                    orientation="h",
                    marker_color="#2196F3",
                ))
                fig_imp.update_layout(
                    template="plotly_dark", height=400,
                    xaxis_title="Importance",
                )
                st.plotly_chart(fig_imp, use_container_width=True)

    elif trained_model:
        st.subheader("Neural Network Performance")
        col1, col2, col3 = st.columns(3)
        col1.metric("CV Accuracy", f"{trained_model.cv_score:.4f}")
        col2.metric("Train Accuracy", f"{trained_model.train_accuracy:.4f}")
        col3.metric("Test Accuracy", f"{trained_model.test_accuracy:.4f}")


def _plot_monte_carlo_tab(mc_results, result):
    """Render Monte Carlo simulation results."""
    if mc_results is None:
        st.info("Monte Carlo simulation was not run. Enable it in the sidebar.")
        return

    st.subheader(f"Monte Carlo Analysis ({mc_results['simulations']} simulations)")

    # Metrics
    fr = mc_results["final_return"]
    dd = mc_results["max_drawdown"]
    sh = mc_results["sharpe"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Median Return", f"{fr['median']:+.1%}",
                delta=f"P5: {fr['p5']:+.1%} | P95: {fr['p95']:+.1%}")
    col2.metric("Median Max DD", f"{dd['median']:.1%}",
                delta=f"P95: {dd['p95']:.1%}")
    col3.metric("Median Sharpe", f"{sh['median']:.2f}",
                delta=f"P5: {sh['p5']:.2f} | P95: {sh['p95']:.2f}")

    # Equity curve fan
    if "equity_curves" in mc_results:
        fig_mc = go.Figure()
        curves = mc_results["equity_curves"]
        for i, curve in enumerate(curves[:100]):
            fig_mc.add_trace(go.Scatter(
                x=list(range(len(curve))), y=curve,
                mode="lines", showlegend=False,
                line=dict(color="rgba(33,150,243,0.05)", width=0.5),
            ))

        # Add actual strategy
        actual_equity = result.portfolio_values / result.portfolio_values[0]
        fig_mc.add_trace(go.Scatter(
            x=list(range(len(actual_equity))), y=actual_equity,
            mode="lines", name="Actual Strategy",
            line=dict(color="yellow", width=2),
        ))

        fig_mc.add_hline(y=1.0, line_dash="dash", line_color="white")

        fig_mc.update_layout(
            title="Monte Carlo Equity Curves",
            xaxis_title="Trading Days",
            yaxis_title="Cumulative Return (x)",
            template="plotly_dark",
            height=500,
        )
        st.plotly_chart(fig_mc, use_container_width=True)

    # Return distribution
    col1, col2 = st.columns(2)
    with col1:
        fig_ret = go.Figure()
        # Simulate return distribution from percentiles
        returns_approx = np.linspace(fr["p5"], fr["p95"], 100)
        fig_ret.add_trace(go.Histogram(
            x=returns_approx, nbinsx=30,
            marker_color="#2196F3", opacity=0.7, name="Simulated Returns",
        ))
        fig_ret.add_vline(x=result.total_return, line_dash="solid", line_color="yellow",
                         annotation_text="Actual")
        fig_ret.update_layout(
            title="Return Distribution",
            xaxis_title="Total Return",
            template="plotly_dark", height=350,
        )
        st.plotly_chart(fig_ret, use_container_width=True)

    with col2:
        # Probability of profit
        prob_profit = (fr["mean"] > 0)
        prob_beat_bh = (fr["mean"] > result.benchmark_return)
        st.markdown(f"""
        ### Key Probabilities
        - **Positive Return**: {"Yes" if prob_profit else "No"} (mean: {fr['mean']:+.1%})
        - **Beat Benchmark**: {"Yes" if prob_beat_bh else "No"}
        - **5th Percentile**: {fr['p5']:+.1%}
        - **95th Percentile**: {fr['p95']:+.1%}
        - **Interquartile Range**: {fr['p25']:+.1%} to {fr['p75']:+.1%}
        """)


def _plot_trade_log_tab(result):
    """Render filterable trade log."""
    trades = result.trades
    if not trades:
        st.info("No trades were executed.")
        return

    trades_df = pd.DataFrame(trades)

    # Filters
    col1, col2 = st.columns(2)
    with col1:
        trade_type = st.selectbox("Trade Type", ["All", "BUY", "SELL"])
    with col2:
        if "reason" in trades_df.columns:
            reasons = ["All"] + list(trades_df["reason"].dropna().unique())
            reason_filter = st.selectbox("Exit Reason", reasons)
        else:
            reason_filter = "All"

    filtered = trades_df.copy()
    if trade_type != "All":
        filtered = filtered[filtered["type"] == trade_type]
    if reason_filter != "All" and "reason" in filtered.columns:
        filtered = filtered[filtered["reason"] == reason_filter]

    # Format columns
    display_cols = [c for c in filtered.columns if c != "kelly_f"]
    st.dataframe(
        filtered[display_cols].style.format({
            "price": "${:,.2f}",
            "value": "${:,.2f}",
            "pnl": "${:+,.2f}",
            "shares": "{:.2f}",
            "confidence": "{:.3f}",
            "return_pct": "{:+.2%}",
        }, na_rep="—"),
        use_container_width=True,
        height=500,
    )

    # Trade summary
    sells = filtered[filtered["type"] == "SELL"]
    if not sells.empty and "pnl" in sells.columns:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Winning Trades", str((sells["pnl"] > 0).sum()))
        col2.metric("Losing Trades", str((sells["pnl"] <= 0).sum()))
        col3.metric("Total P&L", f"${sells['pnl'].sum():+,.2f}")
        col4.metric("Avg P&L", f"${sells['pnl'].mean():+,.2f}")


def _plot_signal_analysis_tab(predictions, df, result):
    """Render signal analysis: confusion matrix, calibration, precision/recall."""
    from sklearn.metrics import confusion_matrix, classification_report

    st.subheader("Signal Analysis")

    threshold = 0.55
    y_true = df["Target"].values
    y_pred = (predictions > threshold).astype(int)

    col1, col2 = st.columns(2)

    with col1:
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        labels = ["Down (0)", "Up (1)"]
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm, x=labels, y=labels,
            colorscale="Blues",
            text=cm, texttemplate="%{text}",
            textfont=dict(size=18),
        ))
        fig_cm.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted", yaxis_title="Actual",
            template="plotly_dark", height=400,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        # Classification report
        report = classification_report(y_true, y_pred, target_names=["Down", "Up"], output_dict=True)
        report_df = pd.DataFrame(report).T
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

    with col2:
        # Calibration plot (reliability diagram)
        st.subheader("Prediction Calibration")
        n_bins = 10
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_true_probs = []
        bin_pred_probs = []
        bin_counts = []

        for i in range(n_bins):
            mask = (predictions >= bin_edges[i]) & (predictions < bin_edges[i + 1])
            if mask.sum() > 0:
                bin_true_probs.append(y_true[mask].mean())
                bin_pred_probs.append(predictions[mask].mean())
                bin_counts.append(mask.sum())
            else:
                bin_true_probs.append(np.nan)
                bin_pred_probs.append(np.nan)
                bin_counts.append(0)

        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(
            x=bin_pred_probs, y=bin_true_probs,
            mode="markers+lines", name="Model",
            marker=dict(size=10, color="#2196F3"),
        ))
        fig_cal.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines", name="Perfect",
            line=dict(dash="dash", color="gray"),
        ))
        fig_cal.update_layout(
            title="Reliability Diagram",
            xaxis_title="Predicted Probability",
            yaxis_title="Observed Frequency",
            template="plotly_dark", height=400,
        )
        st.plotly_chart(fig_cal, use_container_width=True)

        # Bin counts
        fig_bins = go.Figure(go.Bar(
            x=[f"{c:.2f}" for c in bin_centers], y=bin_counts,
            marker_color="#2196F3", opacity=0.7,
        ))
        fig_bins.update_layout(
            title="Prediction Bin Distribution",
            xaxis_title="Predicted P(Up) Bin", yaxis_title="Count",
            template="plotly_dark", height=250,
        )
        st.plotly_chart(fig_bins, use_container_width=True)

    # Signal frequency over time
    st.subheader("Signal Frequency Over Time")
    signal_series = pd.Series(y_pred, index=df.index)
    rolling_signal = signal_series.rolling(20).mean()

    fig_freq = go.Figure()
    fig_freq.add_trace(go.Scatter(
        x=df.index, y=rolling_signal,
        mode="lines", name="20-day Signal Rate",
        line=dict(color="#FFA726", width=1.5),
    ))
    fig_freq.add_hline(y=0.5, line_dash="dash", line_color="gray")
    fig_freq.update_layout(
        title="Rolling 20-Day Bullish Signal Rate",
        yaxis_title="Fraction Bullish",
        template="plotly_dark", height=350,
    )
    st.plotly_chart(fig_freq, use_container_width=True)

    # Prediction vs actual return scatter
    st.subheader("Prediction vs Next-Day Return")
    next_returns = df["Return"].shift(-1).dropna()
    min_len = min(len(predictions), len(next_returns))
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=predictions[:min_len], y=next_returns.values[:min_len],
        mode="markers",
        marker=dict(size=3, color="#2196F3", opacity=0.3),
    ))
    fig_scatter.add_vline(x=0.55, line_dash="dash", line_color="red")
    fig_scatter.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_scatter.update_layout(
        xaxis_title="P(Up)", yaxis_title="Next-Day Return",
        template="plotly_dark", height=400,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


def _plot_sensitivity_tab(df, predictions):
    """Render parameter sensitivity analysis."""
    st.subheader("Parameter Sensitivity Analysis")
    st.markdown("Sweep two parameters to find optimal configurations.")

    col1, col2 = st.columns(2)
    with col1:
        param1 = st.selectbox("Parameter 1", ["threshold", "stop_loss", "take_profit", "max_position_pct"], index=0)
    with col2:
        param2 = st.selectbox("Parameter 2", ["stop_loss", "threshold", "take_profit", "max_position_pct"], index=0)

    if param1 == param2:
        st.warning("Select two different parameters.")
        return

    if st.button("Run Sensitivity Sweep", type="primary"):
        with st.spinner("Running parameter sweep..."):
            sens_result = sweep_parameters(df, predictions, param1_name=param1, param2_name=param2)

        st.session_state["sensitivity_result"] = sens_result

    if "sensitivity_result" in st.session_state:
        sens = st.session_state["sensitivity_result"]

        # Display best params
        if sens.best_params:
            bp = sens.best_params
            cols = st.columns(4)
            cols[0].metric(f"Best {sens.param1_name}", str(bp[sens.param1_name]))
            cols[1].metric(f"Best {sens.param2_name}", str(bp[sens.param2_name]))
            cols[2].metric("Best Sharpe", f"{bp['sharpe']:.3f}")
            cols[3].metric("Best Return", f"{bp['return']:+.1%}")

        # Heatmaps
        for metric, grid, cmap in [
            ("Sharpe Ratio", sens.sharpe_grid, "RdYlGn"),
            ("Total Return", sens.return_grid, "RdYlGn"),
            ("Max Drawdown", sens.drawdown_grid, "RdYlGn_r"),
            ("Win Rate", sens.win_rate_grid, "RdYlGn"),
        ]:
            p1_labels = [str(v) if v is not None else "None" for v in sens.param1_values]
            p2_labels = [str(v) if v is not None else "None" for v in sens.param2_values]

            fig_heat = go.Figure(data=go.Heatmap(
                z=grid, x=p2_labels, y=p1_labels,
                colorscale=cmap,
                text=np.round(grid, 3), texttemplate="%{text}",
                textfont=dict(size=9),
            ))
            fig_heat.update_layout(
                title=f"{metric}: {sens.param1_name} vs {sens.param2_name}",
                xaxis_title=sens.param2_name,
                yaxis_title=sens.param1_name,
                template="plotly_dark",
                height=400,
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        # Results table
        st.subheader("All Configurations (sorted by Sharpe)")
        results_df = pd.DataFrame(sens.all_results)
        results_df = results_df.sort_values("sharpe", ascending=False)
        st.dataframe(results_df.style.format({
            "sharpe": "{:.3f}",
            "return": "{:+.2%}",
            "drawdown": "{:.2%}",
            "win_rate": "{:.2%}",
            "profit_factor": "{:.2f}",
        }), use_container_width=True, height=400)


def _plot_analytics_tab(result, ticker):
    """Render advanced trade analytics and benchmark comparison."""
    st.subheader("Advanced Analytics")

    # Benchmark comparison
    st.markdown("### Benchmark Comparison")
    bench_ticker = st.selectbox("Benchmark", ["SPY", "QQQ", "IWM", "DIA"], index=0)

    if st.button("Compare to Benchmark"):
        with st.spinner(f"Fetching {bench_ticker} data..."):
            try:
                comp = compare_to_benchmark(result, benchmark_ticker=bench_ticker)
                st.session_state["benchmark_comp"] = comp
            except Exception as e:
                st.error(f"Benchmark comparison failed: {e}")

    if "benchmark_comp" in st.session_state:
        comp = st.session_state["benchmark_comp"]

        cols = st.columns(6)
        cols[0].metric("Alpha (ann.)", f"{comp.alpha:+.2%}")
        cols[1].metric("Beta", f"{comp.beta:.3f}")
        cols[2].metric("Info Ratio", f"{comp.information_ratio:.3f}")
        cols[3].metric("Tracking Error", f"{comp.tracking_error:.2%}")
        cols[4].metric("Up Capture", f"{comp.up_capture:.0f}%")
        cols[5].metric("Down Capture", f"{comp.down_capture:.0f}%")

        col1, col2 = st.columns(2)
        with col1:
            fig_ab = go.Figure()
            fig_ab.add_trace(go.Scatter(
                x=comp.rolling_alpha.index, y=comp.rolling_alpha,
                mode="lines", name="Rolling Alpha",
                line=dict(color="#4CAF50", width=1.5),
            ))
            fig_ab.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_ab.update_layout(
                title="Rolling Alpha (annualized, 63-day)",
                yaxis_title="Alpha",
                template="plotly_dark", height=350,
            )
            st.plotly_chart(fig_ab, use_container_width=True)

        with col2:
            fig_beta = go.Figure()
            fig_beta.add_trace(go.Scatter(
                x=comp.rolling_beta.index, y=comp.rolling_beta,
                mode="lines", name="Rolling Beta",
                line=dict(color="#FF9800", width=1.5),
            ))
            fig_beta.add_hline(y=1.0, line_dash="dash", line_color="gray")
            fig_beta.update_layout(
                title="Rolling Beta (63-day)",
                yaxis_title="Beta",
                template="plotly_dark", height=350,
            )
            st.plotly_chart(fig_beta, use_container_width=True)

    # Rolling metrics
    st.markdown("### Rolling Performance")
    rolling = compute_rolling_metrics(result, window=63)

    fig_rolling = make_subplots(rows=3, cols=1, shared_xaxes=True,
                                 vertical_spacing=0.05,
                                 subplot_titles=["Rolling Return (ann.)", "Rolling Vol (ann.)", "Rolling Sharpe"])

    fig_rolling.add_trace(go.Scatter(
        x=rolling.index, y=rolling["Rolling Return (ann.)"],
        mode="lines", line=dict(color="#2196F3", width=1),
    ), row=1, col=1)
    fig_rolling.add_trace(go.Scatter(
        x=rolling.index, y=rolling["Rolling Vol (ann.)"],
        mode="lines", line=dict(color="#FF5722", width=1),
    ), row=2, col=1)
    fig_rolling.add_trace(go.Scatter(
        x=rolling.index, y=rolling["Rolling Sharpe"],
        mode="lines", line=dict(color="#4CAF50", width=1),
    ), row=3, col=1)
    fig_rolling.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
    fig_rolling.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)

    fig_rolling.update_layout(template="plotly_dark", height=600, showlegend=False)
    st.plotly_chart(fig_rolling, use_container_width=True)

    # Trade analytics
    st.markdown("### Trade Analytics")
    analytics = compute_trade_analytics(result)

    col1, col2 = st.columns(2)

    with col1:
        # Day-of-week returns
        dow = analytics.day_of_week_returns
        fig_dow = go.Figure(go.Bar(
            x=dow.index, y=dow["mean"] * 100,
            marker_color=["green" if v > 0 else "red" for v in dow["mean"]],
        ))
        fig_dow.update_layout(
            title="Average Return by Day of Week",
            yaxis_title="Mean Return (%)",
            template="plotly_dark", height=350,
        )
        st.plotly_chart(fig_dow, use_container_width=True)

    with col2:
        # Holding period distribution
        if len(analytics.holding_periods) > 0:
            fig_hold = go.Figure(go.Histogram(
                x=analytics.holding_periods, nbinsx=20,
                marker_color="#2196F3", opacity=0.7,
            ))
            fig_hold.update_layout(
                title="Holding Period Distribution",
                xaxis_title="Days", yaxis_title="Count",
                template="plotly_dark", height=350,
            )
            st.plotly_chart(fig_hold, use_container_width=True)

    # Seasonality heatmap
    if not analytics.seasonality_heatmap.empty:
        fig_season = go.Figure(data=go.Heatmap(
            z=analytics.seasonality_heatmap.values * 100,
            x=analytics.seasonality_heatmap.columns,
            y=analytics.seasonality_heatmap.index,
            colorscale="RdYlGn",
            text=np.round(analytics.seasonality_heatmap.values * 100, 1),
            texttemplate="%{text}%",
        ))
        fig_season.update_layout(
            title="Monthly Return Seasonality (%)",
            template="plotly_dark", height=350,
        )
        st.plotly_chart(fig_season, use_container_width=True)

    # Cumulative P&L by trade
    if len(analytics.cumulative_pnl) > 0:
        fig_cpnl = go.Figure()
        fig_cpnl.add_trace(go.Scatter(
            x=list(range(1, len(analytics.cumulative_pnl) + 1)),
            y=analytics.cumulative_pnl,
            mode="lines+markers",
            line=dict(color="#2196F3", width=1.5),
            marker=dict(
                size=6,
                color=["green" if r > 0 else "red" for r in analytics.trade_returns],
            ),
        ))
        fig_cpnl.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_cpnl.update_layout(
            title="Cumulative P&L by Trade",
            xaxis_title="Trade #", yaxis_title="Cumulative P&L ($)",
            template="plotly_dark", height=400,
        )
        st.plotly_chart(fig_cpnl, use_container_width=True)

    # Streak timeline
    if analytics.streak_data:
        st.subheader("Win/Loss Streaks")
        streak_df = pd.DataFrame(analytics.streak_data)
        st.dataframe(streak_df.style.format({
            "total_pnl": "${:+,.2f}",
        }), use_container_width=True)


def _plot_portfolio_tab(ticker):
    """Render multi-ticker portfolio analysis."""
    st.subheader("Portfolio Analysis")
    st.markdown("Analyze multiple tickers together with mean-variance optimization.")

    tickers_input = st.text_input(
        "Tickers (comma-separated)",
        value=f"{ticker}, MSFT, GOOGL, AMZN, META",
    )
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

    if len(tickers) < 2:
        st.warning("Enter at least 2 tickers.")
        return

    col1, col2 = st.columns(2)
    with col1:
        opt_method = st.selectbox("Optimization", ["max_sharpe", "min_variance", "equal_weight"])
    with col2:
        port_start = st.text_input("Start Date", value="2020-01-01")

    if st.button("Analyze Portfolio", type="primary"):
        with st.spinner("Fetching data and optimizing portfolio..."):
            try:
                analysis = analyze_portfolio(tickers, port_start, "2024-01-01", method=opt_method)
                st.session_state["portfolio_analysis"] = analysis

                # Efficient frontier
                ef_vols, ef_rets, ef_weights = efficient_frontier(analysis.returns, n_points=50)
                st.session_state["ef_data"] = (ef_vols, ef_rets)
            except Exception as e:
                st.error(f"Portfolio analysis failed: {e}")
                return

    if "portfolio_analysis" in st.session_state:
        analysis = st.session_state["portfolio_analysis"]

        # Metrics
        cols = st.columns(3)
        cols[0].metric("Expected Return", f"{analysis.expected_return:+.1%}")
        cols[1].metric("Expected Volatility", f"{analysis.expected_volatility:.1%}")
        cols[2].metric("Portfolio Sharpe", f"{analysis.sharpe_ratio:.2f}")

        col1, col2 = st.columns(2)

        with col1:
            # Optimal weights pie chart
            fig_weights = go.Figure(data=go.Pie(
                labels=analysis.tickers,
                values=analysis.optimal_weights,
                hole=0.4,
            ))
            fig_weights.update_layout(
                title="Optimal Portfolio Weights",
                template="plotly_dark", height=400,
            )
            st.plotly_chart(fig_weights, use_container_width=True)

        with col2:
            # Correlation heatmap
            fig_corr = go.Figure(data=go.Heatmap(
                z=analysis.correlation.values,
                x=analysis.correlation.columns,
                y=analysis.correlation.index,
                colorscale="RdBu_r", zmid=0,
                text=np.round(analysis.correlation.values, 2),
                texttemplate="%{text}",
            ))
            fig_corr.update_layout(
                title="Correlation Matrix",
                template="plotly_dark", height=400,
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        # Efficient frontier
        if "ef_data" in st.session_state:
            ef_vols, ef_rets = st.session_state["ef_data"]
            fig_ef = go.Figure()
            fig_ef.add_trace(go.Scatter(
                x=ef_vols * 100, y=ef_rets * 100,
                mode="lines", name="Efficient Frontier",
                line=dict(color="#2196F3", width=2),
            ))
            fig_ef.add_trace(go.Scatter(
                x=[analysis.expected_volatility * 100],
                y=[analysis.expected_return * 100],
                mode="markers", name="Optimal Portfolio",
                marker=dict(size=15, color="gold", symbol="star"),
            ))
            fig_ef.update_layout(
                title="Efficient Frontier",
                xaxis_title="Annualized Volatility (%)",
                yaxis_title="Annualized Return (%)",
                template="plotly_dark", height=450,
            )
            st.plotly_chart(fig_ef, use_container_width=True)

        # Relative strength
        st.subheader("Relative Strength Rankings")
        st.dataframe(analysis.relative_strength.style.format("{:.1f}"), use_container_width=True)

        # Beta
        st.subheader(f"Beta (vs {analysis.tickers[0]})")
        beta_df = analysis.beta.to_frame("Beta")
        fig_beta = go.Figure(go.Bar(
            x=beta_df.index, y=beta_df["Beta"],
            marker_color="#2196F3",
        ))
        fig_beta.add_hline(y=1.0, line_dash="dash", line_color="gray")
        fig_beta.update_layout(
            template="plotly_dark", height=350,
            yaxis_title="Beta",
        )
        st.plotly_chart(fig_beta, use_container_width=True)


def _plot_statistical_tests_tab(result, df):
    """Render statistical validation results."""
    st.subheader("Statistical Validation")
    st.markdown("Test whether backtest results are statistically significant or just noise.")

    if st.button("Run Statistical Tests", type="primary", key="stat_tests_btn"):
        with st.spinner("Running statistical tests..."):
            try:
                from statistical_tests import run_all_tests
                stat_results = run_all_tests(result, df, benchmark_ticker="SPY")
                st.session_state["stat_results"] = stat_results
            except Exception as e:
                st.error(f"Statistical tests failed: {e}")
                return

    if "stat_results" not in st.session_state:
        st.info("Click **Run Statistical Tests** to validate your backtest results.")
        return

    stats_r = st.session_state["stat_results"]

    # Alpha test
    if stats_r.alpha_test:
        at = stats_r.alpha_test
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Alpha (ann.)", f"{at.alpha_annualized:+.2%}")
        col2.metric("t-statistic", f"{at.t_stat:.3f}")
        col3.metric("p-value", f"{at.p_value:.4f}")
        status = "Significant" if at.is_significant else "Not Significant"
        col4.metric("Alpha Test", status, delta="PASS" if at.is_significant else "FAIL",
                    delta_color="normal" if at.is_significant else "inverse")

    # Sharpe bootstrap CI
    if stats_r.sharpe_bootstrap:
        sb = stats_r.sharpe_bootstrap
        st.markdown("### Sharpe Ratio Confidence Interval")

        col1, col2, col3 = st.columns(3)
        col1.metric("Sharpe Point Estimate", f"{sb.sharpe_point:.3f}")
        col2.metric(f"{sb.ci_level:.0%} CI", f"[{sb.ci_lower:.3f}, {sb.ci_upper:.3f}]")
        status = "Excludes Zero" if sb.excludes_zero else "Includes Zero"
        col3.metric("CI Test", status, delta="PASS" if sb.excludes_zero else "FAIL",
                    delta_color="normal" if sb.excludes_zero else "inverse")

        # Sharpe CI visualization
        fig_ci = go.Figure()
        fig_ci.add_trace(go.Bar(
            x=["Sharpe Ratio"], y=[sb.sharpe_point],
            error_y=dict(
                type="data",
                symmetric=False,
                array=[sb.ci_upper - sb.sharpe_point],
                arrayminus=[sb.sharpe_point - sb.ci_lower],
            ),
            marker_color="#2196F3",
            width=0.4,
        ))
        fig_ci.add_hline(y=0, line_dash="dash", line_color="red",
                        annotation_text="Zero (no edge)")
        fig_ci.update_layout(
            title=f"Sharpe Ratio with {sb.ci_level:.0%} CI (n={sb.n_bootstrap} bootstrap)",
            yaxis_title="Sharpe Ratio",
            template="plotly_dark", height=350,
        )
        st.plotly_chart(fig_ci, use_container_width=True)

    # Win rate test
    if stats_r.win_rate_test and stats_r.win_rate_test.n_total > 0:
        wt = stats_r.win_rate_test
        st.markdown("### Win Rate Binomial Test")
        col1, col2, col3 = st.columns(3)
        col1.metric("Win Rate", f"{wt.win_rate:.2%} ({wt.n_wins}/{wt.n_total})")
        col2.metric("p-value", f"{wt.p_value:.4f}")
        status = "Significant" if wt.is_significant else "Not Significant"
        col3.metric("Win Rate Test", status, delta="PASS" if wt.is_significant else "FAIL",
                    delta_color="normal" if wt.is_significant else "inverse")

    # Distribution analysis
    if stats_r.distribution:
        d = stats_r.distribution
        st.markdown("### Returns Distribution")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Skewness", f"{d.skewness:.3f}")
        col2.metric("Excess Kurtosis", f"{d.kurtosis:.3f}")
        col3.metric("VaR (5%)", f"{d.var_5pct:.4%}")
        col4.metric("CVaR (5%)", f"{d.cvar_5pct:.4%}")

        # Return distribution histogram
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x=result.daily_returns, nbinsx=80,
            marker_color="#2196F3", opacity=0.7, name="Daily Returns",
        ))
        fig_dist.add_vline(x=d.var_5pct, line_dash="dash", line_color="red",
                          annotation_text="VaR 5%")
        fig_dist.add_vline(x=0, line_dash="dot", line_color="gray")
        normality = "Normal" if d.is_normal else "Non-Normal"
        fig_dist.update_layout(
            title=f"Daily Return Distribution (JB p={d.jarque_bera_p:.4f} → {normality})",
            xaxis_title="Daily Return",
            yaxis_title="Count",
            template="plotly_dark", height=350,
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    # Regime performance
    if stats_r.regime_performance:
        st.markdown("### Performance by Market Regime")
        regime_data = []
        for rp in stats_r.regime_performance:
            regime_data.append({
                "Regime": rp.regime_name,
                "Days": rp.n_days,
                "Sharpe": rp.sharpe,
                "Ann. Return": rp.mean_return,
                "Max DD": rp.max_drawdown,
                "Win Rate": rp.win_rate,
            })
        regime_df = pd.DataFrame(regime_data)

        st.dataframe(
            regime_df.style.format({
                "Sharpe": "{:.3f}",
                "Ann. Return": "{:+.2%}",
                "Max DD": "{:.2%}",
                "Win Rate": "{:.1%}",
            }),
            use_container_width=True,
        )

        # Regime Sharpe bar chart
        fig_regime = go.Figure(go.Bar(
            x=[rp.regime_name for rp in stats_r.regime_performance],
            y=[rp.sharpe for rp in stats_r.regime_performance],
            marker_color=["green" if rp.sharpe > 0 else "red"
                         for rp in stats_r.regime_performance],
        ))
        fig_regime.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_regime.update_layout(
            title="Sharpe Ratio by Market Regime",
            yaxis_title="Sharpe Ratio",
            template="plotly_dark", height=350,
        )
        st.plotly_chart(fig_regime, use_container_width=True)

    # Overall summary
    st.markdown("### Summary")
    n_pass = 0
    n_tests = 0
    checks = []
    if stats_r.alpha_test:
        n_tests += 1
        passed = stats_r.alpha_test.is_significant
        n_pass += passed
        checks.append(("Alpha Significance", passed))
    if stats_r.sharpe_bootstrap:
        n_tests += 1
        passed = stats_r.sharpe_bootstrap.excludes_zero
        n_pass += passed
        checks.append(("Sharpe CI Excludes Zero", passed))
    if stats_r.win_rate_test and stats_r.win_rate_test.n_total > 0:
        n_tests += 1
        passed = stats_r.win_rate_test.is_significant
        n_pass += passed
        checks.append(("Win Rate > 50%", passed))

    for name, passed in checks:
        icon = "+" if passed else "-"
        st.markdown(f"- **{name}**: {'PASS' if passed else 'FAIL'}")

    st.markdown(f"**Overall: {n_pass}/{n_tests} tests passed**")


def _plot_recommendations_tab():
    """Render investment recommendation interface."""
    st.subheader("Investment Recommender")
    st.markdown("Get specific position recommendations based on ML analysis.")

    col1, col2 = st.columns(2)
    with col1:
        rec_capital = st.number_input(
            "Investment Capital ($)", value=10_000, step=1_000,
            min_value=1_000, key="rec_capital",
        )
    with col2:
        rec_risk = st.selectbox(
            "Risk Tolerance",
            ["conservative", "moderate", "aggressive"],
            index=1, key="rec_risk",
        )

    rec_tickers = st.text_input(
        "Ticker Universe (comma-separated)",
        value="AAPL, MSFT, GOOGL, AMZN, NVDA",
        key="rec_tickers",
    )

    col1, col2 = st.columns(2)
    with col1:
        rec_start = st.text_input("Start Date", value="2020-01-01", key="rec_start")
    with col2:
        rec_end = st.text_input("End Date", value="2024-01-01", key="rec_end")

    if st.button("Generate Recommendations", type="primary", key="rec_btn"):
        tickers = [t.strip().upper() for t in rec_tickers.split(",") if t.strip()]
        if len(tickers) < 1:
            st.warning("Enter at least 1 ticker.")
            return

        progress = st.progress(0, text="Starting analysis...")
        analyses = []

        for i, ticker in enumerate(tickers):
            progress.progress(
                int((i / len(tickers)) * 90),
                text=f"Analyzing {ticker} ({i + 1}/{len(tickers)})...",
            )
            try:
                from recommender import analyze_ticker
                result = analyze_ticker(ticker, rec_start, rec_end, epochs=30)
                if result is not None:
                    analyses.append(result)
            except Exception as e:
                st.warning(f"Failed to analyze {ticker}: {e}")

        progress.progress(95, text="Computing allocation...")

        if not analyses:
            st.error("All ticker analyses failed.")
            progress.empty()
            return

        from recommender import compute_allocation, RiskTolerance
        rec = compute_allocation(analyses, rec_capital, RiskTolerance(rec_risk))
        st.session_state["recommendation"] = rec
        st.session_state["rec_analyses"] = analyses
        progress.progress(100, text="Done!")
        time.sleep(0.3)
        progress.empty()

    if "recommendation" not in st.session_state:
        st.info("Configure parameters above and click **Generate Recommendations**.")
        return

    rec = st.session_state["recommendation"]
    analyses = st.session_state.get("rec_analyses", [])

    # Summary metrics
    cols = st.columns(4)
    cols[0].metric("Positions", str(rec.total_tickers_recommended))
    cols[1].metric("Invested", f"${rec.total_invested:,.0f}")
    cols[2].metric("Cash Reserve", f"${rec.cash_reserve:,.0f}")
    cols[3].metric("Risk Profile", rec.risk_tolerance.value.title())

    if rec.positions:
        # Position table
        st.markdown("### Recommended Positions")
        pos_data = []
        for p in rec.positions:
            pos_data.append({
                "Ticker": p.ticker,
                "Shares": p.shares,
                "Amount": p.dollar_amount,
                "Entry": p.entry_price,
                "Stop Loss": p.stop_loss_price,
                "Take Profit": p.take_profit_price,
                "Confidence": p.confidence.value,
                "Weight": p.weight_pct,
            })
        pos_df = pd.DataFrame(pos_data)

        st.dataframe(
            pos_df.style.format({
                "Amount": "${:,.0f}",
                "Entry": "${:.2f}",
                "Stop Loss": "${:.2f}",
                "Take Profit": "${:.2f}",
                "Weight": "{:.1%}",
            }),
            use_container_width=True,
        )

        col1, col2 = st.columns(2)

        with col1:
            # Allocation pie chart
            labels = [p.ticker for p in rec.positions] + ["Cash"]
            values = [p.dollar_amount for p in rec.positions] + [rec.cash_reserve]
            colors = []
            for p in rec.positions:
                if p.confidence.value == "HIGH":
                    colors.append("#4CAF50")
                elif p.confidence.value == "MEDIUM":
                    colors.append("#FFC107")
                elif p.confidence.value == "LOW":
                    colors.append("#FF9800")
                else:
                    colors.append("#F44336")
            colors.append("#9E9E9E")  # Cash

            fig_alloc = go.Figure(data=go.Pie(
                labels=labels, values=values, hole=0.4,
                marker=dict(colors=colors),
            ))
            fig_alloc.update_layout(
                title="Portfolio Allocation",
                template="plotly_dark", height=400,
            )
            st.plotly_chart(fig_alloc, use_container_width=True)

        with col2:
            # Confidence breakdown
            conf_counts = {}
            for p in rec.positions:
                c = p.confidence.value
                conf_counts[c] = conf_counts.get(c, 0) + 1
            fig_conf = go.Figure(go.Bar(
                x=list(conf_counts.keys()),
                y=list(conf_counts.values()),
                marker_color=["#4CAF50" if c == "HIGH" else "#FFC107" if c == "MEDIUM"
                              else "#FF9800" if c == "LOW" else "#F44336"
                              for c in conf_counts.keys()],
            ))
            fig_conf.update_layout(
                title="Confidence Distribution",
                yaxis_title="Count",
                template="plotly_dark", height=400,
            )
            st.plotly_chart(fig_conf, use_container_width=True)

        # Rationale
        st.markdown("### Position Rationale")
        for p in rec.positions:
            st.markdown(f"- **{p.ticker}** ({p.confidence.value}): {p.rationale}")

    # Ticker analysis details
    if analyses:
        st.markdown("### Ticker Analysis Details")
        detail_data = []
        for a in analyses:
            detail_data.append({
                "Ticker": a.ticker,
                "Score": a.composite_score,
                "Sharpe": a.sharpe_ratio,
                "Win Rate": a.win_rate,
                "Profit Factor": a.profit_factor,
                "Total Return": a.total_return,
                "Max DD": a.max_drawdown,
                "Trades": a.total_trades,
                "Stat Sig": "Yes" if a.stat_significant else "No",
                "Confidence": a.confidence.value,
            })
        detail_df = pd.DataFrame(detail_data).sort_values("Score", ascending=False)

        st.dataframe(
            detail_df.style.format({
                "Score": "{:.3f}",
                "Sharpe": "{:.3f}",
                "Win Rate": "{:.2%}",
                "Profit Factor": "{:.2f}",
                "Total Return": "{:+.2%}",
                "Max DD": "{:.2%}",
            }),
            use_container_width=True,
        )

    # Warnings
    if rec.warnings:
        st.markdown("### Warnings")
        for w in rec.warnings:
            st.warning(w)

    st.markdown("---")
    st.caption(
        "DISCLAIMER: This is not financial advice. Past backtest performance "
        "does not guarantee future results. Always do your own research."
    )


if __name__ == "__main__":
    main()
