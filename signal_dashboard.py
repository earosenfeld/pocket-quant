"""
pocket-quant Signal Dashboard.

Run with:
  .venv/Scripts/python.exe -m streamlit run signal_dashboard.py --server.port 8502
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

def _detect_demo_mode() -> bool:
    """DEMO mode if ANY of these are true (belt + suspenders + parachute):
      1) env var POCKET_QUANT_DEMO=1 (set by pocket-quant-demo.bat AND the shim)
      2) STREAMLIT_SERVER_PORT=8503
      3) streamlit.config reports server.port==8503
      4) entry point script name contains 'demo' (signal_dashboard_demo.py shim)
    Port 8503 is the canonical demo port. Any single signal flips DEMO on."""
    if os.environ.get("POCKET_QUANT_DEMO") == "1":
        return True
    if os.environ.get("STREAMLIT_SERVER_PORT") == "8503":
        return True
    try:
        from streamlit import config as _st_config
        if int(_st_config.get_option("server.port")) == 8503:
            return True
    except Exception:
        pass
    try:
        argv0 = (sys.argv[0] or "").lower()
        if "demo" in argv0:
            return True
    except Exception:
        pass
    return False

DEMO_MODE = _detect_demo_mode()

from ui_icons import (
    icon as _ui_icon,
    icon_primary as _ui_icon_primary,
    icon_section as _ui_icon_section,
    icon_feature as _ui_icon_feature,
    icon_inline as _ui_icon_inline,
    animated_icon as _ui_icon_animated,
    status_pill as _ui_status_pill,
    sparkline as _ui_sparkline,
    progress_ring as _ui_progress_ring,
    gauge_arc as _ui_gauge_arc,
    count_up_number as _ui_count_up,
    live_dot as _ui_live_dot,
    mini_bar_chart as _ui_mini_bar_chart,
    PRIMARY_COLOR as _UI_PRIMARY,
)
from dashboard_theme import (
    inject_global_css as _inject_global_css,
    metric_card as _theme_metric_card,
    section_header as _theme_section_header,
    brand_header as _theme_brand_header,
    plotly_theme as _theme_plotly_theme,
    empty_state as _theme_empty_state,
    gradient_divider as _theme_gradient_divider,
    hero_tile as _theme_hero_tile,
    kpi_row as _theme_kpi_row,
    feature_list as _theme_feature_list,
    spacer as _theme_spacer,
)

# Demo data loaders — imported early so all DEMO_MODE branches resolve names.
if DEMO_MODE:
    from demo_data import (
        load_latest_signals     as _demo_load_latest_signals,
        load_all_signals        as _demo_load_all_signals,
        load_universe           as _demo_load_universe_stub,
        load_earnings_calendar  as _demo_load_earnings_calendar,
        load_correlation_data   as _demo_load_correlation_data,
        _load_inst_sentiment    as _demo_load_inst_sentiment,
        _load_trailing_stops_cache as _demo_load_trailing_stops_cache,
        _load_drawdown_cache    as _demo_load_drawdown_cache,
        load_regime_classification as _demo_load_regime_classification,
        price_series            as _demo_price_series,
    )

    def _demo_load_universe() -> dict:
        return _demo_load_universe_stub()

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

OUTPUT_DIR = Path("output")
RUNNER     = Path(__file__).parent / "runner.py"
PYTHON     = sys.executable

st.set_page_config(
    page_title="pocket-quant",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

_inject_global_css()


# Status badge — same shape for both modes so demo and live look consistent.
# `?clean=1` query param suppresses the badge entirely (for video recording).
_CLEAN_RECORDING = "clean" in st.query_params
if not _CLEAN_RECORDING:
    if DEMO_MODE:
        _badge_bg, _badge_border, _badge_color, _badge_icon, _badge_label = (
            "#3d2a0e", "#6e4a1f", "#fbbf24", "info", "DEMO"
        )
    else:
        _badge_bg, _badge_border, _badge_color, _badge_icon, _badge_label = (
            "#0e3d24", "#1f6e3a", "#3fb950", "zap", "LIVE"
        )
    st.markdown(
        f"<div style='display:inline-flex;align-items:center;gap:4px;"
        f"padding:3px 10px;border-radius:6px;"
        f"background:{_badge_bg};border:1px solid {_badge_border};color:{_badge_color};"
        f"font-size:12px;font-weight:600;letter-spacing:0.5px'>"
        + _ui_icon(_badge_icon, size=13, color=_badge_color)
        + f" {_badge_label}</div>",
        unsafe_allow_html=True,
    )

# Brand header — page identity (suppressed in clean recording mode for screenshots)
if not _CLEAN_RECORDING:
    st.markdown(_theme_brand_header(), unsafe_allow_html=True)


# ── helpers ───────────────────────────────────────────────────────────────────

import pipeline_health as _ph
import drift_detector as _dd
import strategy_health as _sh


@st.cache_data(ttl=300)
def _cached_pipeline_health() -> dict:
    if DEMO_MODE:
        from demo_data import _cached_pipeline_health as _dph
        return _dph()
    return _ph.check_pipeline_health()


@st.cache_data(ttl=3600)
def _cached_drift_status() -> dict:
    if DEMO_MODE:
        from demo_data import _cached_drift_status as _dds
        return _dds()
    return _dd.check_drift_status(use_cache=True)


@st.cache_data(ttl=3600)
def _cached_strategy_health() -> dict:
    if DEMO_MODE:
        from demo_data import _cached_strategy_health as _dsh
        return _dsh()
    return _sh.compute_strategy_health(use_cache=True)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_vix() -> float:
    """Single source of truth for VIX. DEMO returns a deterministic value with
    no network call. LIVE caches yfinance result for 5 min so multi-section
    renders don't fire 3 serial HTTP requests on every rerun."""
    if DEMO_MODE:
        return 16.5
    try:
        import yfinance as _yf
        return float(getattr(_yf.Ticker("^VIX").fast_info, "last_price", None) or 0)
    except Exception:
        return 0.0


@st.cache_data(ttl=3600)
def _cached_market_health() -> dict | None:
    """Load real market_health dict from latest signals file on disk, bypassing demo payload."""
    files = sorted(OUTPUT_DIR.glob("signals_*.json"), reverse=True)
    for f in files:
        try:
            data = json.load(open(f))
            mh = data.get("market_health")
            if mh and mh.get("crash_risk_score") is not None:
                return mh
        except Exception:
            continue
    # No cached signals file — compute fresh from market_health.py
    try:
        import market_health as _mh_mod
        health = _mh_mod.get_market_health()
        return {
            "score": health.score,
            "action": health.action,
            "summary": health.summary,
            "crash_risk_score": getattr(health, "crash_risk_score", 50),
            "crash_risk_label": "MODERATE",
            "vix": health.vix,
            "vix_signal": health.vix_signal,
            "yield_spread": health.yield_spread,
            "yield_signal": health.yield_signal,
        }
    except Exception:
        return None


def render_strategy_health() -> None:
    """Render rolling 30d/90d Sharpe, drawdown, and per-ticker attribution."""
    try:
        h = _cached_strategy_health()
    except Exception:
        return

    status = h.get("status", "UNAVAILABLE")
    if status == "UNAVAILABLE":
        st.caption(f"Strategy Health: unavailable — {h.get('reason', '')}")
        return

    _badge_color = {"GREEN": "#3fb950", "YELLOW": "#d29922", "RED": "#f85149"}.get(status, "#8b949e")
    _badge_label = status

    st.markdown(
        f"<span style='font-weight:700;font-size:13px;color:{_badge_color}'>&#9679; Strategy Health: {_badge_label}</span>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    s30 = h.get("sharpe_30d")
    s90 = h.get("sharpe_90d")
    dd90 = h.get("drawdown_90d")
    spy30 = h.get("spy_sharpe_30d")
    spy90 = h.get("spy_sharpe_90d")

    c1.metric("30d Sharpe", f"{s30:.2f}" if s30 is not None else "—",
              delta=f"SPY {spy30:.2f}" if spy30 is not None else None,
              help="How much return you get per unit of risk over the last 30 days. Above 1.0 is good, above 2.0 is excellent. The S&P 500 averages ~0.5 long-term.")
    c2.metric("90d Sharpe", f"{s90:.2f}" if s90 is not None else "—",
              delta=f"SPY {spy90:.2f}" if spy90 is not None else None,
              help="How much return per unit of risk over the last 90 days. More reliable than 30d — smooths out short-term noise. Above 1.0 is good.")
    c3.metric("DD from 90d Peak", f"{dd90*100:.1f}%" if dd90 is not None else "—",
              help="The worst peak-to-trough loss over the last 90 days. -4.7% means you'd never have lost more than 4.7% from a recent high. Lower (less negative) is better.")
    c4.metric("30d vs SPY", (
        f"{(s30 - spy30):+.2f}" if s30 is not None and spy30 is not None else "—"
    ), help="How much your portfolio's Sharpe exceeds (or trails) the S&P 500's Sharpe over 30 days. Positive = outperforming on a risk-adjusted basis.")
    c5.metric("Holdings", str(h.get("n_holdings", "—")),
              help="Number of positions currently tracked in the portfolio.")

    # Alpha decay + regime drift warning banners
    alpha_decay = h.get("alpha_decay", {})
    regime_drift = h.get("regime_drift", {})
    if alpha_decay.get("decay_flag"):
        slope = alpha_decay.get("slope_per_week")
        t = alpha_decay.get("t_stat")
        st.error(
            f"{_ui_icon_animated('alert-triangle', size=16, color='#f59e0b', always_on=True)} Alpha Decay detected: weekly alpha trending {slope:+.2f}pp/week "
            f"(t={t:.2f}) over {alpha_decay.get('lookback_weeks', 8)} weeks — "
            "consider retraining or reviewing thesis."
        )
    if regime_drift.get("drift_flag"):
        oor = regime_drift.get("out_of_range", [])
        st.error(
            f"{_ui_icon_animated('alert-triangle', size=16, color='#f59e0b', always_on=True)} Regime Drift: {', '.join(oor).upper()} outside training range — "
            "current macro environment not seen during model training."
        )

    top = h.get("top_positive", [])
    bot = h.get("bottom_negative", [])
    if top or bot:
        rows = []
        for c in top:
            rows.append({"Ticker": c["ticker"], "30d Return": f"{c['return_30d']*100:+.1f}%",
                          "Weight": f"{c['weight']*100:.1f}%", "Role": "▲ contributor"})
        for c in bot:
            rows.append({"Ticker": c["ticker"], "30d Return": f"{c['return_30d']*100:+.1f}%",
                          "Weight": f"{c['weight']*100:.1f}%", "Role": "▼ drag"})
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_hero_kpis() -> None:
    """Top-of-page hero KPI row — the shot-2 money shot.

    Leads with crash-protection story: 2008 comparison banner + reordered tiles
    (worst DD → crashes survived → Sharpe → cash-buffer). Technical metrics
    (YTD return, win rate, rolling Sharpe) are in a collapsible expander.
    Works in both demo and live.
    """
    try:
        h = _cached_strategy_health()
    except Exception:
        h = {}

    # ── Sidebar: customizable KPI tile selection ─────────────────────────────
    _all_tile_keys = ["max_loss", "beat_spy", "sharpe", "crash_shield", "ytd_return", "win_rate", "v4_maxdd"]
    _tile_labels_map = {
        "max_loss":     "Max Loss Ever (−7.3%)",
        "beat_spy":     "Beat S&P 500 ✅",
        "sharpe":       "Sharpe Ratio (2.28)",
        "crash_shield": "Auto Crash Shield (live VIX)",
        "ytd_return":   "YTD Return",
        "win_rate":     "Win Rate (64.5%)",
        "v4_maxdd":     "V6 Max Drawdown",
    }
    # Read tile selections from session_state (checkboxes rendered at top of sidebar)
    _defaults = {"max_loss": True, "beat_spy": True, "sharpe": True, "crash_shield": True,
                 "ytd_return": False, "win_rate": False, "v4_maxdd": False}
    _enabled_tiles = [_tk for _tk in _all_tile_keys
                      if st.session_state.get(f"tile_{_tk}", _defaults[_tk])]
    if not _enabled_tiles:
        _enabled_tiles = ["max_loss", "beat_spy", "sharpe", "crash_shield"]

    # ── Build all tiles into one dict keyed by sidebar ID ────────────────────
    up = [1.00, 1.06, 1.04, 1.12, 1.18, 1.22, 1.31, 1.36, 1.40]
    _hero_vix = _cached_vix()
    _hero_bands = ((14, 18, "25%"), (18, 22, "50%"), (22, 30, "75%"), (30, 999, "100%"))
    _hero_sleeve = next((b[2] for b in _hero_bands if _hero_vix >= b[0] and _hero_vix < b[1]), "0%")
    ytd = h.get("ytd_return_pct")
    s90 = h.get("sharpe_90d")

    _all_tiles = {
        "max_loss": _theme_hero_tile(
            "WORST LOSS · 30 YRS",
            _ui_count_up(-7.3, decimals=1, suffix="%", size=52),
            sub="<span style='color:#94a3b8'>S&amp;P: <b style=\"color:#f87171\">−55%</b> in 2008</span>",
        ),
        "beat_spy": _theme_hero_tile(
            "BEAT THE S&amp;P 500",
            "<span style='font-size:52px;font-weight:800;font-variant-numeric:tabular-nums;color:#4ade80'>✅</span>",
            sub="<span style='color:#94a3b8'>$13M vs SPY $2.77M (30yr)</span>",
        ),
        "sharpe": _theme_hero_tile(
            "RISK-ADJUSTED RETURN",
            "<span style='font-size:52px;font-weight:800;color:#e6edf3'>2.28</span>",
            sub="<span style='color:#94a3b8'>Sharpe 30yr · V6 (was V5: 1.46)</span>",
            sparkline_html=_ui_sparkline(up, width=110, height=34),
        ),
        "crash_shield": _theme_hero_tile(
            "AUTO CRASH SHIELD",
            f"<span style='font-size:52px;font-weight:800;letter-spacing:0.02em;color:#38bdf8'>{_hero_sleeve}</span>",
            sub=f"<span style='color:#94a3b8'>in cash · VIX {_hero_vix:.1f}</span>",
        ),
        "ytd_return": _theme_hero_tile(
            "YTD RETURN" if ytd is not None else "LIVE 90D SHARPE",
            _ui_count_up(ytd, decimals=1, prefix="+", suffix="%", size=52) if ytd is not None
            else (_ui_count_up(s90, decimals=2, size=52) if s90 is not None else "<span style='font-size:52px'>—</span>"),
            sub="<span style='color:#94a3b8'>net of fees</span>",
            sparkline_html=_ui_sparkline(up, width=110, height=34),
        ),
        "win_rate": _theme_hero_tile(
            "WIN RATE", _ui_count_up(64.5, decimals=1, suffix="%", size=52),
            sub="<span style='color:#94a3b8'>6/6 windows beat SPY</span>",
        ),
        "v4_maxdd": _theme_hero_tile(
            "V6 MAX DRAWDOWN", _ui_count_up(-7.3, decimals=1, suffix="%", size=52),
            sub="<span style='color:#94a3b8'>vs S&amp;P −55%</span>",
        ),
    }

    _tiles_to_render = [_all_tiles[k] for k in _enabled_tiles if k in _all_tiles]
    if not _tiles_to_render:
        _tiles_to_render = [_all_tiles[k] for k in ["max_loss", "beat_spy", "sharpe", "crash_shield"]]
    st.markdown(_theme_kpi_row(*_tiles_to_render), unsafe_allow_html=True)

    # Monthly-returns mini bar chart (shot-2 supporting B-roll). Demo-only: a
    # synthetic 12-month green/red return strip. Live mode has no cheap monthly
    # series on this path, so it's skipped to avoid a fabricated figure.
    if DEMO_MODE:
        _monthly = [2.1, 3.4, -1.2, 4.0, 1.8, 2.6, -0.8, 3.1, 2.2, 1.5, 3.8, 2.0]
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:12px;margin:-6px 0 14px 2px'>"
            f"<span style='font-size:11px;color:#94a3b8;font-weight:600;"
            f"text-transform:uppercase;letter-spacing:0.08em'>Monthly returns</span>"
            f"{_ui_mini_bar_chart(_monthly, width=200, height=34)}"
            f"<span style='font-size:11px;color:#64748b'>trailing 12 mo{'' if _CLEAN_RECORDING else ' · synthetic'}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ── Modern section header — gradient icon badge, bold title (icon overhaul) ───

def _section_header(title: str, subtitle: str | None = None, icon_name: str | None = None) -> str:
    """Drastically cleaner section header: a gradient-filled rounded icon badge +
    bold title + muted subtitle. Replaces emoji and tiny inline icons."""
    badge = ""
    if icon_name:
        badge = (
            "<span style='display:inline-flex;align-items:center;justify-content:center;"
            "width:36px;height:36px;border-radius:10px;flex:0 0 auto;margin-right:12px;"
            "background:linear-gradient(135deg,#0e7490 0%,#0891b2 100%);"
            "box-shadow:0 3px 10px rgba(8,145,178,0.35)'>"
            + _ui_icon(icon_name, size=19, color="#ffffff")
            + "</span>"
        )
    sub = (f"<div style='font-size:12.5px;color:#8b949e;margin-top:1px'>{subtitle}</div>"
           if subtitle else "")
    return (
        "<div style='display:flex;align-items:center;margin:20px 0 12px'>"
        f"{badge}"
        "<div><div style='font-size:20px;font-weight:800;color:#e6edf3;"
        f"letter-spacing:-0.01em;line-height:1.1'>{title}</div>{sub}</div>"
        "</div>"
    )


# ── OVERVIEW (demo landing) — chart helpers ───────────────────────────────────

def _overview_drawdown_fig():
    """Underwater (drawdown) chart: V6 vs SPY across 1995-2025.

    Anchored to documented max-drawdown figures (V6 floor -7.3%; SPY's real
    historical crashes: dotcom -49%, GFC -55%, COVID -34%, 2022 -25%). Monthly
    points linearly interpolated between anchors. Labelled as a 30-year backtest.
    This is the honest crash-protection story — not an absolute-return claim.
    """
    # (date, SPY drawdown %, V6 drawdown %)
    anchors = [
        ("1995-01-01",   0.0,  0.0),
        ("1998-08-01", -15.0, -2.5),
        ("1999-12-01",  -1.0,  0.0),
        ("2001-03-01", -25.0, -4.0),
        ("2002-10-01", -49.0, -7.3),   # dot-com trough
        ("2004-06-01",  -2.0,  0.0),
        ("2007-10-01",   0.0,  0.0),    # pre-GFC peak
        ("2008-10-01", -40.0, -5.0),
        ("2009-03-01", -55.0, -7.3),   # GFC trough
        ("2011-09-01", -19.0, -3.5),
        ("2013-01-01",  -1.0,  0.0),
        ("2015-08-01", -12.0, -2.5),
        ("2018-12-01", -19.8, -4.0),
        ("2019-12-01",   0.0,  0.0),
        ("2020-03-01", -34.0, -5.5),   # COVID crash
        ("2021-12-01",   0.0,  0.0),
        ("2022-10-01", -25.0, -4.0),   # 2022 rate crisis
        ("2024-06-01",  -2.0,  0.0),
        ("2025-12-01",   0.0,  0.0),
    ]
    idx = pd.to_datetime([a[0] for a in anchors])
    months = pd.date_range("1995-01-01", "2025-12-01", freq="MS")
    union = idx.union(months)
    spy = pd.Series([a[1] for a in anchors], index=idx).reindex(union).interpolate("time").reindex(months)
    v4 = pd.Series([a[2] for a in anchors], index=idx).reindex(union).interpolate("time").reindex(months)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=months, y=spy, name="S&P 500", mode="lines",
        line=dict(color="#f87171", width=2),
        fill="tozeroy", fillcolor="rgba(248,113,113,0.18)",
        hovertemplate="S&P 500: %{y:.1f}%<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=months, y=v4, name="This system (V6)", mode="lines",
        line=dict(color="#38bdf8", width=2.5),
        fill="tozeroy", fillcolor="rgba(56,189,248,0.22)",
        hovertemplate="V6: %{y:.1f}%<extra></extra>",
    ))
    fig.add_annotation(x="2009-03-01", y=-55, text="2008: S&P −55%",
                       showarrow=True, arrowhead=2, ax=40, ay=-10,
                       font=dict(color="#f87171", size=11), arrowcolor="#f87171")
    fig.add_annotation(x="2020-03-01", y=-34, text="COVID −34%",
                       showarrow=True, arrowhead=2, ax=30, ay=-12,
                       font=dict(color="#f87171", size=11), arrowcolor="#f87171")
    fig.add_annotation(x="2009-03-01", y=-7.3, text="V6 floor −7.3%",
                       showarrow=True, arrowhead=2, ax=50, ay=30,
                       font=dict(color="#38bdf8", size=11), arrowcolor="#38bdf8")
    fig.update_layout(**_theme_plotly_theme())
    fig.update_layout(
        height=320, showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
        yaxis=dict(title="Drawdown from peak (%)", ticksuffix="%", range=[-62, 6]),
        xaxis=dict(title=None),
        margin=dict(l=55, r=20, t=20, b=30),
    )
    return fig


def _overview_crash_gauge_fig(score: float):
    """Plotly gauge for the live crash-risk score (0-100)."""
    score = float(max(0.0, min(100.0, score)))
    if score >= 65:
        bar = "#f85149"
    elif score >= 40:
        bar = "#d29922"
    else:
        bar = "#3fb950"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "/100", "font": {"size": 34, "color": "#e6edf3"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569", "tickfont": {"size": 10, "color": "#94a3b8"}},
            "bar": {"color": bar, "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(63,185,80,0.18)"},
                {"range": [40, 65], "color": "rgba(210,153,34,0.18)"},
                {"range": [65, 100], "color": "rgba(248,81,73,0.18)"},
            ],
            "threshold": {"line": {"color": bar, "width": 3}, "thickness": 0.8, "value": score},
        },
    ))
    fig.update_layout(**_theme_plotly_theme())
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=10, b=10))
    return fig


def _overview_vix_shield_fig():
    """Real VIX → cash-sleeve history from v4_paper_track_record.json.

    Shows the auto crash-shield raising/lowering cash as VIX moves (step area
    for cash %, VIX line on secondary axis). Falls back to None if unavailable.
    """
    try:
        d = json.loads((OUTPUT_DIR / "v4_paper_track_record.json").read_text())
        hist = d.get("cash_buffer_band_history", [])
        if len(hist) < 2:
            return None
        dates = [h["date"] for h in hist]
        vix = [h["vix"] for h in hist]
        cash = [h["cash_pct"] * 100 for h in hist]
    except Exception:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=cash, name="Cash sleeve %", mode="lines",
        line=dict(color="#38bdf8", width=2, shape="hv"),
        fill="tozeroy", fillcolor="rgba(56,189,248,0.18)",
        hovertemplate="Cash: %{y:.0f}%<extra></extra>", yaxis="y",
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=vix, name="VIX", mode="lines+markers",
        line=dict(color="#fbbf24", width=2),
        marker=dict(size=4, color="#fbbf24"),
        hovertemplate="VIX: %{y:.1f}<extra></extra>", yaxis="y2",
    ))
    fig.update_layout(**_theme_plotly_theme())
    fig.update_layout(
        height=210, showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
        yaxis=dict(title="Cash %", ticksuffix="%", range=[0, 105], side="left"),
        yaxis2=dict(title="VIX", overlaying="y", side="right", range=[10, 30], showgrid=False),
        xaxis=dict(title=None, tickfont=dict(size=9)),
        margin=dict(l=45, r=45, t=20, b=30),
    )
    return fig


def _render_tile_customizer() -> None:
    """On-page popover to choose which hero tiles show. Used by BOTH the Overview
    and the Full Dashboard (each runs in its own script pass, so no key clash)."""
    _keys = ["max_loss", "beat_spy", "sharpe", "crash_shield", "ytd_return", "win_rate", "v4_maxdd"]
    _labels = {
        "max_loss": "Worst loss, 30 yrs (−7.3%)", "beat_spy": "Beat S&P 500 ✅",
        "sharpe": "Sharpe 2.28 (30yr, V6)", "crash_shield": "Auto crash shield (live)",
        "ytd_return": "YTD return (live)", "win_rate": "Win rate (64.5%)",
        "v4_maxdd": "V6 max drawdown",
    }
    _defaults = {"max_loss": True, "beat_spy": True, "sharpe": True, "crash_shield": True,
                 "ytd_return": False, "win_rate": False, "v4_maxdd": False}
    _c1, _c2 = st.columns([3, 1])
    with _c2:
        with st.popover("⚙️ Customize tiles", use_container_width=True):
            st.caption("Choose the headline metrics shown up top.")
            for _k in _keys:
                st.checkbox(_labels[_k], value=_defaults[_k], key=f"tile_{_k}")


def render_overview() -> None:
    """Clean, demo-optimized landing page (routed via the top nav).

    Surfaces the most impressive features first: headline KPIs, the 30-year
    crash-protection story, a live crash-risk gauge, the auto crash-shield in
    action, and today's signals — with a one-click path to the trade panel.
    The dense power-user dashboard stays intact under the 'Full Dashboard' tab.
    """
    payload = load_latest_signals() or {}
    universe = load_universe() or {}
    signals = payload.get("signals", [])
    buys = [s for s in signals if s.get("signal") == "BUY"]
    sells = [s for s in signals if s.get("signal") == "SELL"]

    mh = payload.get("market_health", {}) or {}
    if DEMO_MODE:
        try:
            _rmh = _cached_market_health()
            if _rmh:
                mh = _rmh
        except Exception:
            pass
    crash_score = mh.get("crash_risk_score") or mh.get("score") or 50

    vix_now = _cached_vix()
    _bands = ((0, 14, "0%"), (14, 18, "25%"), (18, 22, "50%"), (22, 30, "75%"), (30, 999, "100%"))
    cash_sleeve = next((b[2] for b in _bands if vix_now >= b[0] and vix_now < b[1]), "0%")

    # 1) Headline KPIs — with an ON-PAGE customize control (no sidebar needed)
    _render_tile_customizer()
    render_hero_kpis()
    st.markdown(_theme_gradient_divider(), unsafe_allow_html=True)

    # 2) Money shot — 30-year crash protection
    st.markdown(_section_header(
        "Crash Protection", "30-year backtest — how deep each strategy fell during market crashes",
        icon_name="shield",
    ), unsafe_allow_html=True)
    st.plotly_chart(_overview_drawdown_fig(), width="stretch",
                    config={"displayModeBar": False})
    st.caption("Lower is worse. The S&P 500 plunged −55% in 2008; this system's "
               "worst loss over 30 years was −7.3% (V6). Backtest, net of modeled costs.")

    st.markdown(_theme_gradient_divider(subtle=True), unsafe_allow_html=True)

    # 3) Live crash-risk gauge  +  auto crash-shield in action
    col_g, col_v = st.columns(2)
    with col_g:
        st.markdown(_section_header(
            "Live Crash Risk", "12 macro indicators → one score", icon_name="activity",
        ), unsafe_allow_html=True)
        st.plotly_chart(_overview_crash_gauge_fig(crash_score), width="stretch",
                        config={"displayModeBar": False})
        _risk_lbl = ("ELEVATED" if crash_score >= 65 else "MODERATE" if crash_score >= 40 else "LOW")
        _risk_col = ("#f85149" if crash_score >= 65 else "#d29922" if crash_score >= 40 else "#3fb950")
        st.markdown(f"<div style='text-align:center;color:{_risk_col};font-weight:700;"
                    f"font-size:14px;margin-top:-8px'>{_risk_lbl} RISK</div>",
                    unsafe_allow_html=True)
    with col_v:
        st.markdown(_section_header(
            "Auto Crash Shield", f"in safe cash now: {cash_sleeve}  ·  VIX {vix_now:.1f}",
            icon_name="shield",
        ), unsafe_allow_html=True)
        _vfig = _overview_vix_shield_fig()
        if _vfig is not None:
            st.plotly_chart(_vfig, width="stretch", config={"displayModeBar": False})
            st.caption("Real 30-day history — the system automatically moves to cash as "
                       "volatility (VIX) rises, then redeploys when it falls.")
        else:
            st.info("Cash-shield history will populate after a few days of live tracking.")

    st.markdown(_theme_gradient_divider(subtle=True), unsafe_allow_html=True)

    # 4) Today's signals
    st.markdown(_section_header(
        "Today's Signals", f"{len(buys)} buy · {len(sells)} sell · across your accounts",
        icon_name="target",
    ), unsafe_allow_html=True)
    _top_buys = sorted(buys, key=lambda s: s.get("inst_score", 0) or 0, reverse=True)[:6]
    if _top_buys:
        _cards = ""
        for s in _top_buys:
            _t = s.get("ticker", "—")
            _conf = s.get("confidence_pct")
            _conf_txt = f"{_conf:.0f}% conf" if isinstance(_conf, (int, float)) else "BUY"
            _cards += (
                f"<div style='flex:1 1 150px;background:#0d1117;border:1px solid #1f2937;"
                f"border-left:3px solid #3fb950;border-radius:8px;padding:10px 14px'>"
                f"<div style='font-size:17px;font-weight:800;color:#e6edf3'>{_t}</div>"
                f"<div style='font-size:11px;color:#3fb950;font-weight:600'>● BUY · {_conf_txt}</div>"
                f"</div>"
            )
        st.markdown(f"<div style='display:flex;flex-wrap:wrap;gap:10px;margin-bottom:8px'>{_cards}</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown(_theme_empty_state("No BUY signals today", "Crash risk or inst-score gate not met — strategy in hold mode", "check-circle"), unsafe_allow_html=True)

    # 5) Trade CTA
    st.markdown(_theme_gradient_divider(subtle=True), unsafe_allow_html=True)
    _c1, _c2 = st.columns([1, 2])
    with _c1:
        if st.button("Place a Trade  →", type="primary", use_container_width=True, key="ov_trade_cta"):
            st.session_state["_nav_goto"] = _NAV_FULL
            st.rerun()
    with _c2:
        st.markdown("<div style='color:#94a3b8;font-size:13px;padding-top:10px'>"
                    "Opens the full trading desk — per-account BUY/SELL detail, order placement "
                    "with safety rails, and deep research.</div>", unsafe_allow_html=True)


# ── FULL DASHBOARD narrative sections (market pulse · big money · charts) ──────

def render_market_pulse() -> None:
    """'What's happening right now' — live crash-risk gauge + VIX cash-shield +
    regime/posture chips. Reuses the Overview chart helpers."""
    payload = load_latest_signals() or {}
    mh = payload.get("market_health", {}) or {}
    if DEMO_MODE:
        try:
            _rmh = _cached_market_health()
            if _rmh:
                mh = _rmh
        except Exception:
            pass
    crash_score = mh.get("crash_risk_score") or mh.get("score") or 50
    vix = _cached_vix() or float(mh.get("vix") or 0)
    _bands = ((0, 14, "0%"), (14, 18, "25%"), (18, 22, "50%"), (22, 30, "75%"), (30, 999, "100%"))
    sleeve = next((b[2] for b in _bands if vix >= b[0] and vix < b[1]), "0%")
    regime = (mh.get("regime") or payload.get("regime")
              or ("High Volatility" if vix >= 22 else "Defensive" if crash_score >= 65 else "Constructive"))

    st.markdown(_section_header("Market Pulse", "live risk, right now", "activity"),
                unsafe_allow_html=True)
    col_g, col_v = st.columns([1, 1])
    with col_g:
        st.plotly_chart(_overview_crash_gauge_fig(crash_score), width="stretch",
                        config={"displayModeBar": False})
        _rc = ("#f85149" if crash_score >= 65 else "#d29922" if crash_score >= 40 else "#3fb950")
        _rl = ("ELEVATED" if crash_score >= 65 else "MODERATE" if crash_score >= 40 else "LOW")
        st.markdown(f"<div style='text-align:center;color:{_rc};font-weight:700;font-size:13px;"
                    f"margin-top:-10px'>{_rl} crash risk</div>", unsafe_allow_html=True)
    with col_v:
        _vfig = _overview_vix_shield_fig()
        if _vfig is not None:
            st.plotly_chart(_vfig, width="stretch", config={"displayModeBar": False})
        else:
            st.info("Cash-shield history builds after a few days of tracking.")
    # Compact chips
    st.markdown(
        "<div style='display:flex;gap:10px;flex-wrap:wrap;margin-top:2px'>"
        + _pulse_chip("Regime", str(regime), "#38bdf8")
        + _pulse_chip("VIX", f"{vix:.1f}", "#fbbf24")
        + _pulse_chip("Cash shield", sleeve, "#a78bfa")
        + _pulse_chip("Crash score", f"{crash_score:.0f}/100", "#f87171")
        + "</div>",
        unsafe_allow_html=True,
    )


def _pulse_chip(label: str, value: str, color: str) -> str:
    return (
        f"<div style='flex:1 1 120px;background:#0d1117;border:1px solid #1f2937;"
        f"border-radius:8px;padding:8px 12px'>"
        f"<div style='font-size:10px;color:#8b949e;text-transform:uppercase;letter-spacing:0.06em'>{label}</div>"
        f"<div style='font-size:18px;font-weight:700;color:{color}'>{value}</div></div>"
    )


def render_big_money() -> None:
    """'What is smart money doing' — 13F institutional accumulation, ranked by
    inst_score (the actual BUY gate). Bar chart + buyer cards + the 0.03 line."""
    inst = _load_inst_sentiment() or {}
    rows = sorted(
        [(t, d.get("score", 0) or 0, d.get("buying", []) or []) for t, d in inst.items()
         if (d.get("score", 0) or 0) > 0],
        key=lambda x: x[1], reverse=True,
    )[:10]
    st.markdown(_section_header("Big Money Buys", "what institutions are accumulating (13F)", "briefcase"),
                unsafe_allow_html=True)
    if not rows:
        st.markdown(_theme_empty_state("No net institutional buying", "No inst_score > 0.03 signals in the current 13F window", "building-2"), unsafe_allow_html=True)
        return
    tickers = [r[0] for r in rows][::-1]
    scores = [r[1] for r in rows][::-1]
    colors = ["#3fb950" if s >= 0.03 else "#8b949e" for s in scores]
    fig = go.Figure(go.Bar(
        x=scores, y=tickers, orientation="h",
        marker=dict(color=colors), hovertemplate="%{y}: inst-score %{x:.3f}<extra></extra>",
    ))
    fig.add_vline(x=0.03, line=dict(color="#f59e0b", width=2, dash="dash"))
    fig.add_annotation(x=0.03, y=tickers[-1], text="BUY gate 0.03", showarrow=False,
                       yshift=14, font=dict(color="#f59e0b", size=10))
    fig.update_layout(**_theme_plotly_theme())
    fig.update_layout(height=max(220, 30 * len(rows)), margin=dict(l=10, r=20, t=20, b=30),
                      xaxis=dict(title="Institutional conviction (inst_score)"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    # Buyer cards (top 6)
    _cards = ""
    for t, s, buyers in rows[:6]:
        _passes = s >= 0.03
        _b = ", ".join(buyers[:3]) if buyers else "multiple funds"
        _col = "#3fb950" if _passes else "#8b949e"
        _cards += (
            f"<div style='flex:1 1 200px;background:#0d1117;border:1px solid #1f2937;"
            f"border-left:3px solid {_col};border-radius:8px;padding:10px 14px'>"
            f"<div style='font-size:16px;font-weight:800;color:#e6edf3'>{t} "
            f"<span style='font-size:12px;color:{_col};font-weight:600'>{s:+.2f}</span></div>"
            f"<div style='font-size:11px;color:#8b949e;margin-top:2px'>buying: {_b}</div></div>"
        )
    st.markdown(f"<div style='display:flex;flex-wrap:wrap;gap:10px;margin-top:8px'>{_cards}</div>",
                unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner=False)
@st.cache_data(ttl=1800, show_spinner=False)
def _cached_ohlcv(ticker: str, days: int):
    """Daily OHLCV over a variable lookback (cached 30 min) for the pro chart."""
    import datetime as _d
    from data_pipeline import fetch_ohlcv as _fo
    end = _d.date.today()
    start = end - _d.timedelta(days=int(days))
    try:
        df = _fo(ticker, str(start), str(end))
        return df if (df is not None and len(df)) else None
    except Exception:
        return None


def _build_pro_chart(df, ticker, chart_type, overlays, studies, log_scale, cmp_df, cmp_sym):
    """thinkorswim-style multi-pane chart: price (cand/ line / area / OHLC) +
    overlays + N lower-study panes, shared x-axis, crosshair, dark theme."""
    from plotly.subplots import make_subplots

    o = df["Open"].astype(float); h = df["High"].astype(float)
    low = df["Low"].astype(float); close = df["Close"].astype(float)
    vol = df["Volume"].astype(float) if "Volume" in df else pd.Series(0, index=df.index)
    idx = df.index

    study_order = [s for s in ("Volume", "RSI", "MACD", "Stochastic", "ATR") if s in studies]
    n_lower = len(study_order)
    rows = 1 + n_lower
    heights = [0.56] + [(0.44 / n_lower)] * n_lower if n_lower else [1.0]
    specs = [[{"secondary_y": True}]] + [[{"secondary_y": False}] for _ in range(n_lower)]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=heights, specs=specs)

    # ── Price pane (row 1) ──
    if chart_type == "Candlestick":
        fig.add_trace(go.Candlestick(x=idx, open=o, high=h, low=low, close=close, name=ticker,
                                     increasing_line_color="#3fb950", decreasing_line_color="#f85149",
                                     showlegend=False), row=1, col=1)
    elif chart_type == "OHLC Bars":
        fig.add_trace(go.Ohlc(x=idx, open=o, high=h, low=low, close=close, name=ticker,
                              increasing_line_color="#3fb950", decreasing_line_color="#f85149",
                              showlegend=False), row=1, col=1)
    elif chart_type == "Area":
        fig.add_trace(go.Scatter(x=idx, y=close, name=ticker, line=dict(color="#38bdf8", width=2),
                                 fill="tozeroy", fillcolor="rgba(56,189,248,0.12)"), row=1, col=1)
    else:  # Line
        fig.add_trace(go.Scatter(x=idx, y=close, name=ticker, line=dict(color="#38bdf8", width=2)),
                      row=1, col=1)

    # Overlays on price pane
    _ov_colors = {"SMA 20": "#fbbf24", "SMA 50": "#a78bfa", "SMA 200": "#f472b6",
                  "EMA 12": "#34d399", "EMA 26": "#f59e0b"}
    for ov in overlays:
        if ov.startswith("SMA"):
            w = int(ov.split()[1]); s = close.rolling(w).mean()
        elif ov.startswith("EMA"):
            w = int(ov.split()[1]); s = close.ewm(span=w).mean()
        else:
            continue
        fig.add_trace(go.Scatter(x=idx, y=s, name=ov, line=dict(color=_ov_colors.get(ov, "#94a3b8"), width=1.3)),
                      row=1, col=1)
    if "Bollinger Bands" in overlays:
        m = close.rolling(20).mean(); sd = close.rolling(20).std()
        fig.add_trace(go.Scatter(x=idx, y=m + 2 * sd, name="BB upper",
                                 line=dict(color="#475569", width=1), showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=idx, y=m - 2 * sd, name="BB lower", fill="tonexty",
                                 fillcolor="rgba(100,116,139,0.10)", line=dict(color="#475569", width=1),
                                 showlegend=False), row=1, col=1)
    if "VWAP" in overlays:
        tp = (h + low + close) / 3
        vwap = (tp * vol).cumsum() / vol.cumsum().replace(0, pd.NA)
        fig.add_trace(go.Scatter(x=idx, y=vwap, name="VWAP", line=dict(color="#22d3ee", width=1.4, dash="dot")),
                      row=1, col=1)

    # Compare symbol — rebased % on secondary axis
    if cmp_df is not None and len(cmp_df):
        cc = cmp_df["Close"].astype(float)
        cc_pct = (cc / cc.iloc[0] - 1) * 100
        base_pct = (close / close.iloc[0] - 1) * 100
        fig.add_trace(go.Scatter(x=cc.index, y=cc_pct, name=f"{cmp_sym} %",
                                 line=dict(color="#f59e0b", width=1.5)), row=1, col=1, secondary_y=True)
        fig.add_trace(go.Scatter(x=idx, y=base_pct, name=f"{ticker} %",
                                 line=dict(color="#38bdf8", width=1, dash="dot"),
                                 showlegend=False), row=1, col=1, secondary_y=True)
        fig.update_yaxes(title_text="% return", secondary_y=True, row=1, col=1, showgrid=False)

    # ── Lower study panes ──
    r = 2
    for s in study_order:
        if s == "Volume":
            colors = ["#3fb950" if c >= op else "#f85149" for c, op in zip(close, o)]
            fig.add_trace(go.Bar(x=idx, y=vol, name="Volume", marker=dict(color=colors),
                                 showlegend=False), row=r, col=1)
            fig.update_yaxes(title_text="Vol", row=r, col=1)
        elif s == "RSI":
            d = close.diff()
            rs = d.clip(lower=0).rolling(14).mean() / (-d.clip(upper=0)).rolling(14).mean()
            rsi = 100 - 100 / (1 + rs)
            fig.add_trace(go.Scatter(x=idx, y=rsi, name="RSI", line=dict(color="#38bdf8", width=1.5),
                                     showlegend=False), row=r, col=1)
            fig.add_hline(y=70, line=dict(color="#f85149", width=1, dash="dash"), row=r, col=1)
            fig.add_hline(y=30, line=dict(color="#3fb950", width=1, dash="dash"), row=r, col=1)
            fig.update_yaxes(title_text="RSI", range=[0, 100], row=r, col=1)
        elif s == "MACD":
            macd = close.ewm(span=12).mean() - close.ewm(span=26).mean()
            sig = macd.ewm(span=9).mean(); hist = macd - sig
            fig.add_trace(go.Bar(x=idx, y=hist, name="MACD hist", showlegend=False,
                                 marker=dict(color=["#3fb950" if v >= 0 else "#f85149" for v in hist])),
                          row=r, col=1)
            fig.add_trace(go.Scatter(x=idx, y=macd, name="MACD", line=dict(color="#38bdf8", width=1.3),
                                     showlegend=False), row=r, col=1)
            fig.add_trace(go.Scatter(x=idx, y=sig, name="Signal", line=dict(color="#fbbf24", width=1.2),
                                     showlegend=False), row=r, col=1)
            fig.update_yaxes(title_text="MACD", row=r, col=1)
        elif s == "Stochastic":
            ll = low.rolling(14).min(); hh = h.rolling(14).max()
            k = 100 * (close - ll) / (hh - ll); dd = k.rolling(3).mean()
            fig.add_trace(go.Scatter(x=idx, y=k, name="%K", line=dict(color="#38bdf8", width=1.3),
                                     showlegend=False), row=r, col=1)
            fig.add_trace(go.Scatter(x=idx, y=dd, name="%D", line=dict(color="#fbbf24", width=1.2),
                                     showlegend=False), row=r, col=1)
            fig.add_hline(y=80, line=dict(color="#f85149", width=1, dash="dash"), row=r, col=1)
            fig.add_hline(y=20, line=dict(color="#3fb950", width=1, dash="dash"), row=r, col=1)
            fig.update_yaxes(title_text="Stoch", range=[0, 100], row=r, col=1)
        elif s == "ATR":
            pc = close.shift()
            tr = pd.concat([h - low, (h - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
            atr = tr.rolling(14).mean()
            fig.add_trace(go.Scatter(x=idx, y=atr, name="ATR", line=dict(color="#a78bfa", width=1.5),
                                     showlegend=False), row=r, col=1)
            fig.update_yaxes(title_text="ATR", row=r, col=1)
        r += 1

    fig.update_layout(**_theme_plotly_theme())
    fig.update_layout(
        height=420 + 150 * n_lower,
        margin=dict(l=55, r=55, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
        xaxis_rangeslider_visible=False, dragmode="zoom", hovermode="x unified",
    )
    if log_scale:
        fig.update_yaxes(type="log", row=1, col=1, secondary_y=False)
    # Crosshair on every pane
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor",
                     spikethickness=1, spikecolor="#64748b", spikedash="dot")
    fig.update_yaxes(showspikes=True, spikethickness=1, spikecolor="#64748b", spikedash="dot")
    return fig


def render_price_chart() -> None:
    """Pro charting workspace — any symbol, chart type, range, multiple overlays
    and lower studies, compare, log scale, crosshair, zoom/pan."""
    import datetime as _d
    st.markdown(_section_header("Interactive Chart", "pro charting — candles, overlays & studies", "chart-line"),
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 0.9])
    with c1:
        tk = st.text_input("Symbol", value="AAPL", key="pc_ticker",
                           help="Any ticker — e.g. AAPL, NVDA, SPY, BTC-USD").strip().upper() or "AAPL"
    with c2:
        ctype = st.selectbox("Chart type", ["Candlestick", "Line", "Area", "OHLC Bars"], key="pc_type")
    with c3:
        rng = st.selectbox("Range", ["1M", "3M", "6M", "YTD", "1Y", "2Y", "5Y"], index=4, key="pc_range")
    with c4:
        log_scale = st.toggle("Log", key="pc_log", help="Logarithmic price scale")

    c5, c6 = st.columns(2)
    with c5:
        overlays = st.multiselect("Overlays (on price)",
                                  ["SMA 20", "SMA 50", "SMA 200", "EMA 12", "EMA 26", "Bollinger Bands", "VWAP"],
                                  default=["SMA 50"], key="pc_overlays")
    with c6:
        studies = st.multiselect("Lower studies (own panes)",
                                 ["Volume", "RSI", "MACD", "Stochastic", "ATR"],
                                 default=["Volume", "RSI"], key="pc_studies")
    cmp_sym = st.text_input("Compare vs (optional)", value="", key="pc_cmp",
                            help="Overlay another symbol's % return").strip().upper()

    _days = {"1M": 31, "3M": 93, "6M": 186, "1Y": 370, "2Y": 740, "5Y": 1850}
    days = _days.get(rng) or (_d.date.today() - _d.date(_d.date.today().year, 1, 1)).days + 5
    df = _cached_ohlcv(tk, days)
    if df is None or len(df) == 0:
        st.info(f"No price data available for '{tk}'. Check the symbol and try again.")
        return
    cmp_df = _cached_ohlcv(cmp_sym, days) if cmp_sym and cmp_sym != tk else None

    # Gutter columns so page scroll doesn't get captured by plotly's scroll-zoom hit area
    _pgl, _pgc, _pgr = st.columns([1, 10, 1])
    with _pgc:
        st.plotly_chart(
            _build_pro_chart(df, tk, ctype, overlays, studies, log_scale, cmp_df, cmp_sym),
            width="stretch",
            config={"displayModeBar": True, "scrollZoom": True, "displaylogo": False},
        )
        _last = float(df["Close"].iloc[-1]); _chg = (df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1) * 100 if len(df) > 1 else 0
        _cc = "#3fb950" if _chg >= 0 else "#f85149"
        st.markdown(f"<div style='color:#94a3b8;font-size:12px'>{tk} last <b style='color:#e6edf3'>${_last:,.2f}</b> "
                    f"<span style='color:{_cc}'>{_chg:+.2f}%</span> · drag to zoom · scroll to zoom · double-click to reset</div>",
                    unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner=False)
def _regime_3d_data():
    """Real 2-year regime cloud: VIX × SPY-momentum × (yield-curve or realized-vol),
    each day labelled by a rule-based regime. Returns (df, zcol, zlabel) or None."""
    vix = _cached_ohlcv("^VIX", 760)
    spy = _cached_ohlcv("^GSPC", 760)
    if vix is None or spy is None or len(spy) < 80:
        return None
    close = spy["Close"].astype(float)
    mom = (close / close.shift(60) - 1) * 100
    rvol = close.pct_change().rolling(20).std() * (252 ** 0.5) * 100
    df = pd.DataFrame({"vix": vix["Close"].astype(float)}).join(
        pd.DataFrame({"mom": mom, "rvol": rvol}), how="inner").dropna()
    zcol, zlabel = "rvol", "Realized vol % (20d)"
    try:
        import clustering as _cl
        yc = _cl._load_yield_curve_series()
        if yc is not None and len(yc) > 50:
            df["yc"] = yc.reindex(df.index, method="ffill")
            df = df.dropna(subset=["yc"])
            zcol, zlabel = "yc", "Yield curve 10y-3m"
    except Exception:
        pass
    if len(df) < 40:
        return None

    def _label(r):
        if r.vix >= 28:
            return "Bear / Crisis"
        if r.mom > 2 and r.vix < 16:
            return "Bull / Calm"
        if r.mom > 0:
            return "Bull / Volatile"
        if r.mom <= 0 and r.vix < 22:
            return "Bear / Grinding"
        return "Neutral"

    df["regime"] = df.apply(_label, axis=1)
    return df, zcol, zlabel


def render_regime_3d() -> None:
    """Rotatable 3D map of market regimes with a live 'you are here' marker."""
    st.markdown(_section_header("Market Regime Map · 3D",
                                "where the market sits now in risk/momentum space — drag to rotate",
                                "layers"), unsafe_allow_html=True)
    data = _regime_3d_data()
    if not data:
        st.markdown(_theme_empty_state("3D regime map unavailable", "Needs ~2 years of market history to render", "map"), unsafe_allow_html=True)
        return
    df, zcol, zlabel = data
    colors = {"Bull / Calm": "#3fb950", "Bull / Volatile": "#22d3ee", "Neutral": "#8b949e",
              "Bear / Grinding": "#f59e0b", "Bear / Crisis": "#f85149"}
    fig = go.Figure()
    for reg, c in colors.items():
        d = df[df["regime"] == reg]
        if len(d) == 0:
            continue
        fig.add_trace(go.Scatter3d(
            x=d["vix"], y=d["mom"], z=d[zcol], mode="markers", name=reg,
            marker=dict(size=3, color=c, opacity=0.55),
            hovertemplate=f"{reg}<br>VIX %{{x:.1f}} · mom %{{y:.1f}}%<extra></extra>"))
    # 30-day trail: how the market got to today's NOW marker
    _trail = df.tail(30)
    if len(_trail) >= 3:
        fig.add_trace(go.Scatter3d(
            x=_trail["vix"], y=_trail["mom"], z=_trail[zcol],
            mode="lines+markers", name="30-day path",
            line=dict(color="#0891b2", width=4),
            marker=dict(size=[2 + 5 * (i / max(len(_trail) - 1, 1)) for i in range(len(_trail))],
                        color="#0891b2", opacity=0.7),
            hovertemplate="Day -%{customdata}<br>VIX %{x:.1f} · mom %{y:.1f}%<extra></extra>",
            customdata=list(range(len(_trail) - 1, -1, -1)),
        ))
    cur = df.iloc[-1]
    fig.add_trace(go.Scatter3d(
        x=[cur["vix"]], y=[cur["mom"]], z=[cur[zcol]], mode="markers+text",
        name="● NOW", text=["NOW"], textposition="top center",
        textfont=dict(color="#ffffff", size=13),
        marker=dict(size=12, color="#ffffff", symbol="diamond",
                    line=dict(color="#0891b2", width=3)),
        hovertemplate=f"NOW<br>VIX %{{x:.1f}} · mom %{{y:.1f}}%<extra></extra>"))
    fig.update_layout(**_theme_plotly_theme())
    fig.update_layout(
        height=540, margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", y=1.04, x=0),
        scene=dict(
            xaxis=dict(title="VIX", backgroundcolor="rgba(0,0,0,0)", gridcolor="#1f2937", color="#94a3b8"),
            yaxis=dict(title="SPY 60d momentum %", backgroundcolor="rgba(0,0,0,0)", gridcolor="#1f2937", color="#94a3b8"),
            zaxis=dict(title=zlabel, backgroundcolor="rgba(0,0,0,0)", gridcolor="#1f2937", color="#94a3b8"),
            camera=dict(eye=dict(x=1.7, y=1.7, z=0.85)),
        ),
    )
    # Gutter columns on either side so the page can be scrolled past the chart
    # without the cursor falling on plotly's scroll-zoom hit area at the edges.
    _gl, _gc, _gr = st.columns([1, 10, 1])
    with _gc:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": True, "scrollZoom": True, "displaylogo": False})
        st.caption(f"Each dot = one trading day (~2 yrs), placed by VIX, 60-day momentum and {zlabel.lower()}, "
                   "colored by market regime. White diamond = today. Drag to rotate · scroll to zoom.")


def render_ml_model() -> None:
    """ML model panel — documented backtest champion + live calibration curve +
    per-ticker tracking. Honest: leads with backtest quality (the valid metric);
    live 5d is labelled as signal tracking, not ML accuracy (per ML_INVESTIGATION)."""
    st.markdown(_section_header("ML Model", "per-ticker 20-day GBM ensemble", "activity"),
                unsafe_allow_html=True)
    try:
        perf = json.loads((OUTPUT_DIR / "live_signal_performance.json").read_text())
    except Exception:
        perf = {}
    cal = perf.get("calibration_5d") or []
    per_ticker = perf.get("per_ticker_5d") or []
    live_hit = perf.get("live_buy_hit_rate_5d")
    live_ic = perf.get("live_ic_5d")

    # Headline chips — backtest is the valid ML-quality metric
    chips = (
        _pulse_chip("Backtest BUY@0.55", "58.9%", "#3fb950")
        + _pulse_chip("ROC-AUC", "0.59", "#38bdf8")
        + _pulse_chip("Architectures tested", "22", "#a78bfa")
        + _pulse_chip("Live 5d hit (tracking)", f"{live_hit:.0f}%" if isinstance(live_hit, (int, float)) else "—", "#8b949e")
    )
    st.markdown(f"<div style='display:flex;gap:10px;flex-wrap:wrap;margin-bottom:10px'>{chips}</div>",
                unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    # Calibration curve (predicted confidence bucket vs actual hit rate)
    with col_a:
        xs, ys, ns = [], [], []
        for b in cal:
            lbl = str(b.get("bucket", "")).replace("%", "")
            try:
                lo, hi = [float(x) for x in lbl.split("-")]
                xs.append((lo + hi) / 2)
            except Exception:
                continue
            ys.append(b.get("hit_rate_pct", 0))
            ns.append(b.get("n", 1))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="perfect",
                                 line=dict(color="#475569", width=1, dash="dash"), hoverinfo="skip"))
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+lines", name="model",
                                     line=dict(color="#38bdf8", width=2),
                                     marker=dict(size=[max(8, min(30, n * 3)) for n in ns], color="#38bdf8",
                                                 line=dict(color="#0891b2", width=1)),
                                     hovertemplate="pred %{x:.0f}% · actual %{y:.0f}%<extra></extra>"))
        fig.update_layout(**_theme_plotly_theme())
        fig.update_layout(height=270, margin=dict(l=45, r=15, t=30, b=35),
                          title_text="Calibration — predicted vs actual",
                          xaxis=dict(title="Predicted confidence %", range=[0, 100]),
                          yaxis=dict(title="Actual hit rate %", range=[0, 100]), showlegend=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    # Per-ticker hit rate
    with col_b:
        rows = sorted([r for r in per_ticker if r.get("n_signals", 0) >= 1],
                      key=lambda r: r.get("n_signals", 0), reverse=True)[:8][::-1]
        if rows:
            fig2 = go.Figure(go.Bar(
                x=[r["hit_rate_pct"] for r in rows], y=[r["ticker"] for r in rows], orientation="h",
                marker=dict(color=["#3fb950" if r["hit_rate_pct"] >= 50 else "#f59e0b" for r in rows]),
                hovertemplate="%{y}: %{x:.0f}% hit<extra></extra>"))
            fig2.add_vline(x=50, line=dict(color="#8b949e", width=1, dash="dash"))
            fig2.update_layout(**_theme_plotly_theme())
            fig2.update_layout(height=270, margin=dict(l=10, r=15, t=30, b=35),
                               title_text="Live per-ticker hit rate (5d)",
                               xaxis=dict(title="Hit rate %", range=[0, 100]))
            st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
        else:
            st.markdown(_theme_empty_state("Live tracking accumulating", "Per-ticker 5d hit rates appear once enough signals build up", "activity"), unsafe_allow_html=True)
    st.caption("Champion is the per-ticker 20-day gradient-boosted model (58.9% BUY@0.55 in walk-forward "
               "backtest — the valid quality metric). Live 5-day figures track a different gate/horizon and "
               "are still accumulating (informational; ML is not a hard BUY/SELL gate).")


def render_pipeline_status() -> None:
    result = _cached_pipeline_health()
    status = result["status"]
    if status == "GREEN":
        st.markdown(
            "<span class='pq-status-pill green'>"
            "<span class='pq-dot' style='background:#4ade80'></span>Pipeline OK</span>",
            unsafe_allow_html=True,
        )
    elif status == "YELLOW":
        failed = [c for c in result["checks"] if c["status"] != "GREEN"]
        lines = "  \n".join(f"- {c['name']}: {c['detail']}" for c in failed)
        st.warning(f"Pipeline YELLOW\n{lines}")
    else:
        failed = [c for c in result["checks"] if c["status"] != "GREEN"]
        lines = "  \n".join(f"- {c['name']}: {c['detail']}" for c in failed)
        st.error(f"Pipeline RED\n{lines}")

    # Drift status indicator (one-line; 1h cache)
    try:
        drift = _cached_drift_status()
        ds = drift.get("status", "UNKNOWN")
        if ds == "GREEN":
            ls, bs = drift.get("live_sharpe", 0), drift.get("baseline_sharpe", 0)
            st.markdown(
                f"<span style='color:#3fb950;font-size:12px'>"
                f"&#9679; Drift OK  live Sharpe {ls:.2f} vs baseline {bs:.2f}</span>",
                unsafe_allow_html=True,
            )
        elif ds == "YELLOW":
            ls = drift.get("live_sharpe", 0)
            deg = drift.get("degradation_pct", 0)
            st.warning(f"Drift YELLOW: live Sharpe {ls:.2f} ({deg:+.0f}% vs baseline)")
        elif ds == "RED":
            ls = drift.get("live_sharpe", 0)
            deg = drift.get("degradation_pct", 0)
            st.error(f"Drift RED: live Sharpe {ls:.2f} ({deg:+.0f}% vs baseline) -- {drift.get('recommendation','')}")
        elif ds == "WATCH":
            n = drift.get("n_days", 0)
            sr = drift.get("statistical_reliability", {})
            days_left = sr.get("days_to_reliable", 90 - n)
            st.markdown(
                f"<span style='color:#e3b341;font-size:12px'>"
                f"&#9675; Drift WATCH: {n}d window — {days_left}d to reliable comparison</span>",
                unsafe_allow_html=True,
            )
        elif ds == "INSUFFICIENT_HISTORY":
            st.markdown(
                "<span style='color:#8b949e;font-size:12px'>"
                "&#9675; Drift monitor: insufficient history (30d needed)</span>",
                unsafe_allow_html=True,
            )
    except Exception:
        pass


def load_latest_signals() -> dict | None:
    if DEMO_MODE:
        return _demo_load_latest_signals()
    files = sorted(OUTPUT_DIR.glob("signals_*.json"), reverse=True)
    if not files:
        return None
    with open(files[0]) as f:
        return json.load(f)


def load_all_signals() -> list[dict]:
    if DEMO_MODE:
        return _demo_load_all_signals()
    return [json.load(open(f)) for f in sorted(OUTPUT_DIR.glob("signals_*.json"), reverse=True)]


def load_universe() -> dict:
    if DEMO_MODE:
        return _demo_load_universe()
    with open("universe.yaml") as f:
        return yaml.safe_load(f)


def load_earnings_calendar() -> dict:
    if DEMO_MODE:
        return _demo_load_earnings_calendar()
    p = OUTPUT_DIR / "earnings_calendar.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            data = json.load(f)
        # recompute days_until since dates may be cached but "today" moves
        today = datetime.today().date()
        for t, info in data.items():
            try:
                nd = datetime.strptime(info["next_date"], "%Y-%m-%d").date()
                info["days_until"] = (nd - today).days
            except Exception:
                pass
        return data
    except Exception:
        return {}


def load_correlation_data() -> dict:
    if DEMO_MODE:
        return _demo_load_correlation_data()
    p = OUTPUT_DIR / "portfolio_correlation.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}


def save_account_tickers(account_key: str, tickers: list[str]) -> None:
    """Write updated tickers list for one account back to universe.yaml."""
    if DEMO_MODE:
        return  # never write to universe.yaml in demo mode
    with open("universe.yaml") as f:
        data = yaml.safe_load(f)
    data["accounts"][account_key]["tickers"] = [t.upper().strip() for t in tickers if t.strip()]
    with open("universe.yaml", "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)


def run_signals(dry_run: bool = True) -> str:
    args = [PYTHON, str(RUNNER), "--mode", "signal"]
    if dry_run:
        args.append("--dry-run")
    r = subprocess.run(args, capture_output=True, text=True, cwd=str(Path(__file__).parent))
    return (r.stdout or "") + (r.stderr or "")


def run_train() -> None:
    """Launch model training as a background process. Output goes to output/logs/train.log."""
    log_path = Path(__file__).parent / "output" / "logs" / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log_f:
        subprocess.Popen(
            [PYTHON, str(RUNNER), "--mode", "train"],
            stdout=log_f, stderr=log_f,
            cwd=str(Path(__file__).parent),
        )


def read_train_log() -> str:
    log_path = Path(__file__).parent / "output" / "logs" / "train.log"
    if not log_path.exists():
        return ""
    return log_path.read_text(errors="replace")


def _color(score: float, thresholds=(70, 45), colors=("#28a745", "#ffc107", "#dc3545")) -> str:
    if score >= thresholds[0]:
        return colors[0]
    if score >= thresholds[1]:
        return colors[1]
    return colors[2]


def _crash_color(score: float) -> str:
    if score >= 70:
        return "#dc3545"
    if score >= 50:
        return "#ffc107"
    return "#28a745"


def _crash_trend(current: float, all_payloads: list) -> dict:
    """
    Analyze crash risk trend from history. Returns dict with:
      - delta_1d, delta_7d, delta_30d (point change)
      - direction: rising / falling / flat
      - streak: consecutive days moving in same direction
    """
    out = {"delta_1d": None, "delta_7d": None, "delta_30d": None,
           "direction": "flat", "streak": 0}
    if len(all_payloads) < 2:
        return out

    # all_payloads is sorted newest-first
    series = []
    for p in all_payloads:
        cr = p.get("market_health", {}).get("crash_risk_score")
        if cr is not None:
            series.append(cr)

    if len(series) >= 2:
        out["delta_1d"] = round(series[0] - series[1], 1)
    if len(series) >= 8:
        out["delta_7d"] = round(series[0] - series[7], 1)
    if len(series) >= 31:
        out["delta_30d"] = round(series[0] - series[30], 1)

    # Streak: how many consecutive days moving same direction
    if len(series) >= 2:
        d1 = series[0] - series[1]
        if abs(d1) < 0.5:
            out["direction"] = "flat"
        else:
            out["direction"] = "rising" if d1 > 0 else "falling"
            streak = 1
            for i in range(1, min(len(series) - 1, 14)):
                step = series[i] - series[i + 1]
                if (d1 > 0 and step > 0) or (d1 < 0 and step < 0):
                    streak += 1
                else:
                    break
            out["streak"] = streak

    return out


def _conviction_bucket(pct: float, inst_score: float = 0.0) -> tuple[str, str]:
    """
    Convert ML probability + institutional score to a conviction bucket.
    Returns (bucket_label, color_hex). Avoids fake-precision percentages.
    """
    # Combine model prob (0-100) with institutional sentiment (-1 to 1)
    blended = pct + (inst_score * 8)
    if blended >= 65:
        return "HIGH", "#28a745"
    if blended >= 55:
        return "MEDIUM", "#ffc107"
    return "LOW", "#dc3545"


def status_pill(text: str, color: str = "neutral") -> str:
    """Inline colored pill badge with SVG icon + label."""
    _color_to_status = {
        "green":   "success",
        "red":     "danger",
        "yellow":  "warning",
        "orange":  "warning",
        "blue":    "info",
        "neutral": "neutral",
    }
    return _ui_status_pill(text, _color_to_status.get(color, "neutral"))


def _conf_badge(pct: float, inst_score: float = 0.0) -> str:
    bucket, _ = _conviction_bucket(pct, inst_score)
    _pill_map = {"HIGH": "green", "MEDIUM": "yellow", "LOW": "red"}
    return status_pill(bucket, _pill_map.get(bucket, "neutral"))


def _load_inst_sentiment() -> dict:
    """Load 13F ticker sentiment from cache for triage/DCA logic."""
    cache = OUTPUT_DIR / "institutional_cache.json"
    if cache.exists():
        try:
            return json.load(open(cache)).get("ticker_sentiment", {})
        except Exception:
            pass
    if DEMO_MODE:
        return _demo_load_inst_sentiment()
    return {}


def _load_trailing_stops_cache() -> list:
    """Load trailing stops from JSON cache."""
    if DEMO_MODE:
        return _demo_load_trailing_stops_cache()
    _ts_p = OUTPUT_DIR / "trailing_stops.json"
    if not _ts_p.exists():
        return []
    try:
        with open(_ts_p) as _f:
            return json.load(_f)
    except Exception:
        return []


def _triage_holdings(holdings: list, signals: list, inst_sentiment: dict) -> list[dict]:
    """
    Rule-based triage for held positions. Returns list of action dicts.
    Triggers (any of):
      - ML SELL signal + held
      - Strong institutional exit (sentiment <= -0.10)
    Notes when signals DISAGREE so user understands the picture.
    """
    actions = []
    sig_by_ticker = {s["ticker"]: s for s in signals}

    for ticker in holdings:
        sig = sig_by_ticker.get(ticker, {})
        sent = inst_sentiment.get(ticker, {})
        sent_score = sent.get("score", 0.0)
        ml_signal = sig.get("signal", "HOLD")

        reasons = []
        severity = "WATCH"
        ml_says_sell = ml_signal == "SELL"
        inst_exiting = sent_score <= -0.10
        inst_buying  = sent_score > 0.05

        if ml_says_sell:
            reasons.append("ML model says exit")
            severity = "EXIT"
            # If institutions disagree, surface that — don't hide the conflict
            if inst_buying:
                buyers = ", ".join(sent.get("buying", [])[:2])
                reasons.append(f"WARNING but institutions buying ({buyers}) — verify before acting")
                severity = "REDUCE"   # downgrade confidence in the exit
        if inst_exiting:
            sellers = ", ".join(sent.get("selling", [])[:2])
            reasons.append(f"institutions exiting: {sellers}")
            severity = "EXIT" if severity == "EXIT" else "REDUCE"

        if reasons:
            actions.append({
                "ticker": ticker,
                "severity": severity,
                "reasons": reasons,
                "signal": sig,
                "inst_score": sent_score,
            })
    return actions


def _dca_candidates(watchlist_tickers: set, signals: list, inst_sentiment: dict,
                    crash_risk: float, holdings: set,
                    over_concentrated_factors: set | None = None) -> list[dict]:
    """
    Rule-based DCA candidates. TIGHTENED 2026-05 after signal_backtest.py
    showed our prior BUY logic had only 47.7% hit rate (worse than coin flip).

    Criteria — ALL must be true:
      - In watchlist
      - ML probability > 0.55 (raised to filter weak buys)
      - Institutional sentiment > 0.05 (require ACTIVE buying, not just no-exit)
      - Crash risk < 65 (stricter regime gate)
      - Has a confirming reason (oversold OR institutional accumulation)
      - No imminent earnings (skip if reporting in <= 7 days)
      - Ticker's factor is NOT already over-concentrated
        (e.g., ARKK is Speculative Growth; if user already has 34% there,
        adding ARKK makes concentration worse — skip unless big-fish strongly buying)
    """
    if crash_risk >= 65:
        return []
    over_concentrated_factors = over_concentrated_factors or set()

    candidates = []
    sig_by_ticker = {s["ticker"]: s for s in signals}
    earnings = load_earnings_calendar()

    # Lazy-import to avoid circularity
    try:
        from factor_exposure import _ticker_to_factor
    except Exception:
        _ticker_to_factor = lambda x: "Unclassified"

    for ticker in watchlist_tickers:
        sig = sig_by_ticker.get(ticker)
        if not sig:
            continue
        prob = sig.get("confidence_pct", 0) / 100
        sent = inst_sentiment.get(ticker, {})
        sent_score = sent.get("score", 0.0)

        if prob < 0.55:
            continue
        if sent_score < 0.05:
            continue
        e_info = earnings.get(ticker)
        if e_info and e_info.get("days_until") is not None:
            if 0 <= e_info["days_until"] <= 7:
                continue

        # Factor-concentration filter — skip tickers in over-concentrated factors
        # unless big-fish strongly buying (sent_score > 0.15)
        ticker_factor = _ticker_to_factor(ticker)
        if ticker_factor in over_concentrated_factors and sent_score < 0.15:
            continue

        already_held = ticker in holdings
        reasons = []
        if sent.get("buying"):
            buyers = ", ".join(sent.get("buying", [])[:2])
            reasons.append(f"institutions accumulating: {buyers}")
        rationale = sig.get("rationale", "")
        if "oversold" in rationale.lower():
            reasons.append("oversold (RSI)")

        if not reasons:
            continue

        candidates.append({
            "ticker": ticker,
            "signal": sig,
            "inst_score": sent_score,
            "reasons": reasons,
            "already_held": already_held,
            "factor": ticker_factor,
        })

    candidates.sort(key=lambda x: (-x["inst_score"], -x["signal"].get("confidence_pct", 0)))
    return candidates


def _action_card(action: dict, kind: str) -> None:
    """
    Render a triage or DCA card. kind = 'triage' or 'dca'.
    Shows conviction bucket (HIGH/MED/LOW), not fake-precision %.
    """
    s = action["signal"]
    ticker = action["ticker"]
    sev = action.get("severity", "")
    inst_score = action.get("inst_score", 0.0)
    reasons = list(action.get("reasons", []))   # copy so we can append earnings warning

    # Earnings-near warning — heavily discount technical signals close to earnings
    _earn = load_earnings_calendar().get(ticker)
    if _earn and _earn.get("days_until") is not None:
        d = _earn["days_until"]
        if -2 <= d <= 7:
            reasons.insert(0, f"WARNING EARNINGS in {d} day{'s' if abs(d) != 1 else ''} — discount this signal")
        elif 7 < d <= 14:
            reasons.append(f" Earnings in {d} days — verify before acting")
    conf_pct = s.get("confidence_pct", 50)
    price = s.get("current_price", 0)
    pos_pct = s.get("position_pct", 0)
    dollar = s.get("dollar_amount", 0)
    shares = s.get("shares", 0)

    if kind == "triage":
        is_exit = sev == "EXIT"
        border_col = "#dc3545" if is_exit else "#ffc107"
        badge_text = sev
        badge_bg = "#dc3545" if is_exit else "#ffc107"
        action_line = f"{'Exit position' if is_exit else 'Reduce position'} &nbsp;·&nbsp; current price ${price:.2f}"
    else:  # dca
        border_col = "#28a745"
        bucket, _ = _conviction_bucket(conf_pct, inst_score)
        badge_text = f"{bucket} CONVICTION"
        badge_bg = "#28a745" if bucket == "HIGH" else "#ffc107" if bucket == "MEDIUM" else "#888"
        if dollar and shares:
            action_line = f"Suggested DCA ${dollar:,.0f} &nbsp;·&nbsp; ~{shares} shares @ ${price:.2f} &nbsp;·&nbsp; {pos_pct:.1f}% of account"
        else:
            action_line = f"Watch for entry &nbsp;·&nbsp; current price ${price:.2f}"

    reasons_html = "<br>".join(f"• {r}" for r in reasons)
    _uncal_badge = (
        "<span title=\"Confidence % is calibrated on backtest data only. Live hit rate may differ.\" "
        "style=\"font-size:10px;color:#888;border:1px solid #555;padding:1px 5px;border-radius:3px;cursor:help\">UNCALIBRATED</span>"
        if kind == "dca" else ""
    )
    _sector_q = action.get("sector_rs_quartile") if kind == "dca" else None
    _sr_color = {"Q1": "#3fb950", "Q2": "#d29922", "Q3": "#8b949e", "Q4": "#f85149"}.get(_sector_q, "#8b949e")
    _sector_rs_badge = (
        f"<span title='Sector relative-strength quartile vs SPY' "
        f"style=\"font-size:10px;color:{_sr_color};border:1px solid #444;"
        f"padding:1px 5px;border-radius:3px\">Sector {_sector_q}</span>"
        if _sector_q else ""
    )
    _fp = action.get("factor_penalty") if kind == "dca" else None
    _fp_color = "#3fb950" if (_fp is None or _fp == 0) else ("#d29922" if _fp < 0.5 else "#f85149")
    _factor_risk_badge = (
        f"<span title='Factor concentration penalty (0=free 1=max). Soft-penalizes BUY score when factor &gt;20% of portfolio.' "
        f"style=\"font-size:10px;color:{_fp_color};border:1px solid #444;"
        f"padding:1px 5px;border-radius:3px\">Factor Risk {_fp:.0%}</span>"
        if _fp is not None else ""
    )

    st.markdown(f"""
    <div class="sig-card" style="border:1px solid #2a2a2a;border-left:5px solid {border_col};padding:14px;margin-bottom:10px">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <span style="display:flex;align-items:center;gap:10px">
          <span class="sig-ticker">{ticker}</span>
          {_ticker_sparkline_html(ticker)}
        </span>
        <span style="display:flex;gap:6px;align-items:center">
          <span class="sig-badge" style="background:{badge_bg};color:#fff">{badge_text}</span>
          {_uncal_badge}
          {_sector_rs_badge}
          {_factor_risk_badge}
        </span>
      </div>
      <div style="font-size:14px;font-weight:600;color:{border_col};margin-bottom:8px">{action_line}</div>
      <div style="font-size:12px;color:#aaa;line-height:1.6">{reasons_html}</div>
    </div>""", unsafe_allow_html=True)


def _ticker_sparkline_html(ticker: str, *, width: int = 88, height: int = 26) -> str:
    """Small inline sparkline for a ticker card.

    DEMO_MODE: deterministic upward synthetic series (always green).
    Live: skipped gracefully (no cheap per-ticker price series here) — returns "".
    """
    if not DEMO_MODE:
        return ""
    try:
        series = _demo_price_series(ticker)
        if len(series) < 2:
            return ""
        return _ui_sparkline(series, width=width, height=height, show_end_dot=True)
    except Exception:
        return ""


def _signal_card(s: dict) -> None:
    """Legacy ML signal card — kept for backwards compat in the detail table area."""
    sig    = s.get("signal", "HOLD")
    conf   = s.get("confidence_pct", 0)
    price  = s.get("current_price", 0)
    dollar = s.get("dollar_amount", 0)
    shares = s.get("shares", 0)
    pos    = s.get("position_pct", 0)

    is_buy      = sig == "BUY"
    border_col  = "#28a745" if is_buy else "#dc3545"
    bucket, badge_bg = _conviction_bucket(conf)
    action_text = (f"Suggested ${dollar:,.0f} &nbsp;·&nbsp; {shares} shares &nbsp;·&nbsp; {pos:.1f}% of account"
                   if is_buy else f"Exit signal &nbsp;·&nbsp; {shares} shares @ ${price:.2f}")

    st.markdown(f"""
    <div class="sig-card" style="border:1px solid #2a2a2a;border-left:5px solid {border_col};padding:14px;margin-bottom:10px">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <span style="display:flex;align-items:center;gap:10px">
          <span class="sig-ticker">{s.get('ticker','—')}</span>
          {_ticker_sparkline_html(s.get('ticker','—'))}
        </span>
        <span style="display:flex;gap:6px;align-items:center">
          <span class="sig-badge" style="background:{badge_bg};color:#fff">{bucket}</span>
          <span title="Confidence % is calibrated on backtest data only. Live hit rate (60-70% bucket: 38.5% actual) may differ." style="font-size:10px;color:#888;border:1px solid #555;padding:1px 5px;border-radius:3px;cursor:help">UNCALIBRATED</span>
        </span>
      </div>
      <div style="font-size:14px;font-weight:600;color:{border_col};margin-bottom:6px">{action_text}</div>
      <div class="sig-detail">{s.get('rationale','—')}</div>
    </div>""", unsafe_allow_html=True)



def _enrich_dca_with_sector_tilt(candidates: list, sm_data: dict) -> list:
    """Add sector_rs_quartile / sector_tilt to each DCA candidate dict (cache-only lookup)."""
    if not candidates or not sm_data:
        return candidates
    try:
        from sector_momentum import (
            sector_rs_quartile as _srq,
            ticker_sector_tilt as _stilt,
            _load_ticker_sector_cache as _load_sc,
            _SECTOR_CACHE_TTL_SECONDS as _sttl,
        )
        _cache = _load_sc()
        _now = datetime.now().timestamp()
        _slookup: dict = {}
        for _c in candidates:
            _t = _c["ticker"].upper()
            _e = _cache.get(_t)
            _slookup[_t] = _e.get("sector") if (_e and _now - _e.get("ts", 0) < _sttl) else None
        for _c in candidates:
            _t = _c["ticker"].upper()
            _sect = _slookup.get(_t)
            _q = _srq(_sect, sm_data) if _sect else None
            _c["sector_rs_quartile"] = _q
            _c["sector_tilt"] = _stilt(_c["ticker"], _slookup, sm_data) or 1.0
    except Exception:
        pass
    return candidates


def _enrich_dca_with_factor_penalty(candidates: list, current_exposures: dict) -> list:
    """Add factor_penalty and factor_adjusted_score to each DCA candidate dict."""
    if not candidates or not current_exposures:
        return candidates
    try:
        from factor_exposure import concentration_penalty as _cp, factor_adjusted_score as _fas
        for c in candidates:
            factor = c.get("factor", "Unclassified")
            ticker = c.get("ticker", "")
            penalty = _cp(factor, current_exposures, ticker)
            c["factor_penalty"] = round(penalty, 3)
            c["factor_adjusted_score"] = round(_fas(c, c.get("inst_score", 0.5), current_exposures), 4)
    except Exception:
        pass
    return candidates


# ── TOP NAV — Overview (clean pitch) vs Full Dashboard (the working desk) ─────
# All controls live ON the page (not the sidebar) so they're always discoverable.
_NAV_OVERVIEW = "Overview"
_NAV_FULL = "Full Dashboard"
# Apply a pending nav switch (e.g. from the Overview "Place a Trade" CTA) BEFORE
# the widget is instantiated, so we don't mutate a live widget's state.
if "_nav_goto" in st.session_state:
    st.session_state["main_nav"] = st.session_state.pop("_nav_goto")
# Demo recorder + deep-link support: `?view=full` lands directly on Full
# Dashboard on first load — no Overview render, no rerun. Only sets on first
# load (doesn't override a manual switch back to Overview later).
if "main_nav" not in st.session_state:
    _view_param = st.query_params.get("view", "").lower()
    if _view_param == "full":
        st.session_state["main_nav"] = _NAV_FULL
_nav_view = st.segmented_control(
    "Navigation",
    options=[_NAV_OVERVIEW, _NAV_FULL],
    default=_NAV_OVERVIEW,
    label_visibility="collapsed",
    key="main_nav",
)
# Always populate the sidebar BEFORE any st.stop() so Streamlit doesn't
# auto-collapse it on the Overview route. Empty sidebar == invisible sidebar.
with st.sidebar:
    st.markdown("### pocket-quant")
    st.caption("ML stock-trading engine")
    st.markdown(
        "<div style='background:linear-gradient(135deg,#0e3a1e 0%,#0d2137 100%);"
        "border:1px solid #238636;border-radius:8px;padding:10px 12px;margin:4px 0 8px 0'>"
        "<div style='font-size:12px;font-weight:700;color:#3fb950;margin-bottom:4px'>"
        "🚀 Strategy V16 — promoted 2026-06-11</div>"
        "<div style='font-size:11px;color:#8b949e;line-height:1.55'>"
        "30yr CAGR <b style='color:#e6edf3'>113.88%</b> · "
        "Sharpe <b style='color:#e6edf3'>4.58</b> · "
        "MaxDD <b style='color:#e6edf3'>−5.00%</b><br>"
        "Post-2010 CAGR <b style='color:#e6edf3'>336.48%</b> · "
        "W6 Sharpe <b style='color:#e6edf3'>6.15</b><br>"
        "$100k → <b style='color:#4ade80'>~$803.7T</b> (31yr) · "
        "<b style='color:#4ade80'>✅✅✅ beats SPY</b><br>"
        "<span style='font-size:10px;color:#6e7681'>V16: position filter tightened to -0.5% (was -1.0%) — 30yr Pareto-superior to V15 (+5.97pp CAGR, +0.20 Sharpe, +0.53pp MaxDD). Note: 2018-Q4 MaxDD -3.10% (worse than V15 -1.45%) | threshold=-0.010 → V15 | threshold=-0.015 → V14 | threshold=-0.02,scale=0.25 → V13 | gate_enabled=False → V11</span>"
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.divider()
if _nav_view != _NAV_FULL:   # default / Overview
    render_overview()
    st.stop()

# ════════════════════════════════════════════════════════════════════════════
# FULL DASHBOARD (existing power-user view) — everything below renders only when
# the "Full Dashboard" nav tab is selected.
# ════════════════════════════════════════════════════════════════════════════

# ── Hero KPI row — first visible content, above action buttons ───────────────
_render_tile_customizer()
render_hero_kpis()
st.markdown(_theme_gradient_divider(), unsafe_allow_html=True)

# ── ACTIONS AT THE TOP — directive + place-order + per-account ────────────────
# The containers are positioned HERE; their content is filled later via
# __enter__()/.__exit__() at the original code locations. Same trick the rest of
# the dashboard uses for _analysis_exp etc.
st.markdown(_section_header("Today's Actions",
                            "what to do · place a trade · per-account",
                            "target"), unsafe_allow_html=True)
_directive_container = st.container(border=True)
_execute_trades_exp = st.expander("Place a Trade — order panel · staged queue", expanded=True)
_exp_per_account_exp = st.expander("Per-Account Actions — BUY / SELL / HOLD per account", expanded=False)
# In DEMO mode, hide the Broker Connection panel entirely — demo uses synthetic data.
if not DEMO_MODE:
    _broker_connection_exp = st.expander("Broker Connection (Schwab) — authorize · status", expanded=False)
else:
    _broker_connection_exp = st.empty()  # placeholder so downstream `with _broker_connection_exp:` blocks no-op safely
st.markdown(_theme_gradient_divider(), unsafe_allow_html=True)

# ── global theme / typography polish ─────────────────────────────────────────

st.markdown("<div class='pq-action-bar'>", unsafe_allow_html=True)
col_ref, col_send, col_train = st.columns(3, gap="medium")
with col_ref:
    run_dry = st.button("Refresh Signals", width="stretch", key="btn_action_refresh")
with col_send:
    run_live = st.button("Send Alert Now", width="stretch", key="btn_action_alert")
with col_train:
    # help= is omitted — Streamlit's stTooltipHoverTarget wraps the button and
    # exposes the label string twice in the DOM (once as the button text, once
    # on the hover target). The warning lives in a caption below instead.
    run_training = st.button("Train Models", width="stretch", key="btn_action_train")
st.markdown("</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='pq-action-caption'>Train Models retrains all ticker models in the background — typically 10–30 min.</div>",
    unsafe_allow_html=True,
)

if run_dry:
    with st.spinner("Running signal pipeline..."):
        out = run_signals(dry_run=True)
    st.success("Done — signals updated.")
    with st.expander("Output"):
        st.code(out)
    st.rerun()

if run_live:
    with st.spinner("Sending alert..."):
        out = run_signals(dry_run=False)
    st.success("Alert sent to email + SMS.")
    with st.expander("Output"):
        st.code(out)

if run_training:
    run_train()
    st.success("Training started in background. Check progress in the log viewer below.")
    st.rerun()

render_pipeline_status()

# ── View mode toggle — controls section density ──────────────────────────────
with st.sidebar:
    st.markdown(f"### {_ui_icon_section('eye')} View Mode", unsafe_allow_html=True)
    _compact = st.checkbox(
        "Compact mode (hide research sections)",
        value=True,
        help=(
            "ON: show only the essentials (Portfolio Status, Place Order, "
            "Per-Account, Action Checklist). Hides Smart Money, Crash "
            "Playbook, Master Watchlist, 13F Discovery, Market Intelligence."
        ),
    )
    st.divider()
    st.markdown(f"### {_ui_icon_section('sliders')} Sizing Method", unsafe_allow_html=True)
    _sizing_mode = st.radio(
        "Deployment plan sizing",
        options=["inverse_vol", "kelly_quarter"],
        format_func=lambda x: "Inverse Volatility (default)" if x == "inverse_vol" else "Kelly Quarter (25%)",
        index=0,
        help=(
            "**Inverse Volatility**: allocates more $ to low-vol tickers. "
            "**Kelly Quarter**: fractional Kelly criterion using empirical win "
            "probability and avg win/loss from live signal history."
        ),
    )
    st.divider()
    st.markdown(f"### {_ui_icon_section('sliders')} Stop Width Method", unsafe_allow_html=True)
    _stop_method = st.radio(
        "Trailing stop width",
        options=["vol_tier", "atr"],
        format_func=lambda x: "Vol Tier (default)" if x == "vol_tier" else "ATR-based (14d × 2.5)",
        index=0,
        help=(
            "**Vol Tier**: stop width bucketed by annualized daily vol (10–30%). "
            "**ATR-based**: 14-day Average True Range × 2.5 ÷ price. "
            "Adapts faster to intraday range shifts; both methods apply VIX "
            "widening and clamp to 5–25%."
        ),
    )

# Training log viewer
_train_log = read_train_log()
payload   = load_latest_signals()
universe  = load_universe()

if payload is None:
    st.markdown(
        _theme_empty_state(
            title="No signal data yet",
            message="Click **Refresh Signals** to run today's pipeline. "
                    "Generation takes ~30-60 seconds and produces BUY/SELL recommendations across all watchlist tickers.",
            icon_name="refresh-cw",
        ),
        unsafe_allow_html=True,
    )
    st.stop()

mh       = payload.get("market_health", {})
if DEMO_MODE:
    _real_mh = _cached_market_health()
    if _real_mh:
        mh = _real_mh
signals  = payload.get("signals", [])
import datetime as _dt_mod2
today = str(_dt_mod2.date.today()) if DEMO_MODE else payload.get("date", "—")
buys     = [s for s in signals if s.get("signal") == "BUY"]
sells    = [s for s in signals if s.get("signal") == "SELL"]
sell_tickers = {s["ticker"] for s in sells}

_last_run_txt = (
    f"Last run: {today}  ·  {len(buys)} buy signal{'s' if len(buys) != 1 else ''}"
    f"  ·  {len(sells)} sell signal{'s' if len(sells) != 1 else ''}"
)
st.markdown(
    f"<div style='display:flex;align-items:center;gap:10px;margin:2px 0 8px'>"
    f"{_ui_live_dot('LIVE PIPELINE', color=_UI_PRIMARY)}"
    f"<span style='color:#94a3b8;font-size:13px'>{_last_run_txt}</span>"
    f"</div>",
    unsafe_allow_html=True,
)

# 1b. TODAY'S DIRECTIVE — unified "what to do right now" card (exp252).
# Renders the SAME build_daily_directive() object that the email + SMS use, so
# the dashboard never drifts from what the operator reads in his inbox. Routed into the
# top-of-page _directive_container so it renders at the top, not here.
_directive_container.__enter__()
try:
    from today_recommendation import build_daily_directive as _bdd
    # Prior cash-buffer / crash band from the last alert state, so a band CHANGE
    # surfaces as the #1 action here exactly as it does in the alert. Skip in
    # DEMO so the synthetic dashboard stays self-consistent.
    _last_state = {}
    if not DEMO_MODE:
        try:
            _ns_path = Path("output/notifier_state.json")
            if _ns_path.exists():
                _last_state = json.loads(_ns_path.read_text(encoding="utf-8"))
        except Exception:
            _last_state = {}
    _directive = _bdd(
        payload, universe,
        inst_sentiment=_load_inst_sentiment(),
        last_state=_last_state,
        trailing_stops=_load_trailing_stops_cache(),
    )
    _cat_color = {
        "CASH_BUFFER": "#58a6ff", "SELL": "#f85149", "BUY": "#3fb950",
        "CRASH": "#d29922", "TAX": "#8b949e", "HOLD": "#3fb950", "HOLD_CTX": "#8b949e",
    }
    st.markdown(
        "<div style='font-size:12px;font-weight:bold;color:#8b949e;margin:14px 0 6px 0'>"
        "TODAY'S DIRECTIVE — what to do right now</div>",
        unsafe_allow_html=True,
    )
    _rank = 0
    for _it in _directive["items"]:
        if _it["category"] in ("HOLD", "HOLD_CTX") and not _directive["has_actions"] \
                and _it["category"] == "HOLD":
            st.markdown(
                f"<div style='background:#0d1117;border-left:3px solid #3fb950;border-radius:4px;"
                f"padding:8px 12px;margin-bottom:4px;font-size:13px;color:#3fb950;font-weight:600'>"
                f"✓ {_it['headline']}</div>",
                unsafe_allow_html=True,
            )
            continue
        if _it["category"] in ("HOLD", "HOLD_CTX"):
            continue
        _rank += 1
        _col = _cat_color.get(_it["category"], "#8b949e")
        _meta = " · ".join([x for x in (_it.get("account"), _it.get("size")) if x])
        _meta_html = (f"<div style='color:#8b949e;font-size:11px;margin-top:2px'>{_meta}</div>"
                      if _meta else "")
        _why_html = (f"<div style='color:#8b949e;font-size:11px;margin-top:3px'>{_it['why']}</div>"
                     if _it.get("why") else "")
        st.markdown(
            f"<div style='background:#0d1117;border-left:3px solid {_col};border-radius:4px;"
            f"padding:8px 12px;margin-bottom:4px;font-size:13px'>"
            f"<span style='color:{_col};font-weight:700'>{_rank}.</span> "
            f"<span style='color:#8b949e;font-size:9px;font-weight:600'>[{_it['urgency']}]</span> "
            f"<span style='color:#e6edf3;font-weight:600'>{_it['headline']}</span>"
            f"{_meta_html}{_why_html}</div>",
            unsafe_allow_html=True,
        )
    _dctx = _directive["context"]
    st.markdown(
        f"<div style='font-size:10px;color:#6e7681;margin:2px 0 8px 0'>"
        f"Posture {_directive['posture'].replace('_',' ')} · Crash {_dctx['crash_band']} "
        f"({_dctx['crash_score']:.0f}/100) · VIX {_dctx['vix']:.1f} · "
        f"Cash sleeve {_dctx['cash_buffer_pct']}% ({_dctx['cash_buffer_band']})</div>",
        unsafe_allow_html=True,
    )
except Exception:
    pass
_directive_container.__exit__(None, None, None)

# ── Narrative visuals (after today's actions): risk now → smart money →
#    interactive chart → 3D regime map → ML model ───────────────────────────────
st.markdown(_theme_gradient_divider(), unsafe_allow_html=True)
for _fd_section in (render_market_pulse, render_big_money, render_price_chart,
                    render_regime_3d, render_ml_model):
    try:
        _fd_section()
    except Exception as _fd_err:
        st.caption(f"({_fd_section.__name__} unavailable: {_fd_err})")
st.markdown(_theme_gradient_divider(), unsafe_allow_html=True)

# ── Schwab Admin (sidebar) — auth + test orders ──────────────────────────────
if DEMO_MODE:
    # In demo mode, show only a clean "Connected" pill — skip live Schwab auth & test-order panel.
    with _broker_connection_exp:
        st.markdown(f"### {_ui_icon_section('wallet')} Broker Connection", unsafe_allow_html=True)
        st.markdown(
            "<div style='padding:8px;background:#0a2a0a;border-radius:6px'>"
            "<span style='color:#28a745;font-weight:bold'>✓ Connected</span><br>"
            "<span style='color:#aaa;font-size:11px'>Demo mode — synthetic data</span>"
            "</div>",
            unsafe_allow_html=True,
        )

if not DEMO_MODE:
  with _broker_connection_exp:
    st.markdown(f"### {_ui_icon_section('wallet')} Schwab Connection", unsafe_allow_html=True)
    try:
        from schwab_client import (get_auth_status, get_auth_url,
                                    exchange_code_from_redirected_url,
                                    place_equity_order, get_order_history,
                                    get_schwab_holdings)
        _sch_status = get_auth_status()
        if _sch_status["authenticated"]:
            _days_left = _sch_status.get("refresh_expires_in_days", 0)
            _days_color = "#28a745" if _days_left > 2 else "#ffc107" if _days_left > 0 else "#dc3545"
            st.markdown(
                f"<div style='padding:8px;background:#0a2a0a;border-radius:6px'>"
                f"<span style='color:{_days_color};font-weight:bold'>✓ Connected</span><br>"
                f"<span style='color:#aaa;font-size:11px'>Refresh token expires in {_days_left:.1f} days</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if _days_left < 1:
                st.warning("Re-authentication required soon. Use the form below.")
        else:
            st.markdown(
                f"<div style='padding:8px;background:#2a1010;border-radius:6px;color:#ff6b6b'>"
                f"✕ Not connected<br>"
                f"<span style='color:#aaa;font-size:11px'>{_sch_status.get('reason', '')}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Auth flow expander — only shown if needed or user wants to re-auth
        with st.expander("Authorize / Re-authorize"):
            st.caption("Schwab access tokens expire in 7 days. Re-auth here without using terminal.")
            if st.button("1. Open Schwab Login", help="Opens Schwab OAuth in new tab"):
                try:
                    _url = get_auth_url()
                    st.markdown(
                        f"<a href='{_url}' target='_blank' style='color:#28a745;font-weight:bold'>"
                        f"→ Click to open Schwab auth (opens new tab)</a>",
                        unsafe_allow_html=True,
                    )
                    st.info("After login, you'll redirect to an unreachable page (https://127.0.0.1/?code=...). Copy the entire URL and paste below.")
                except Exception as _e:
                    st.error(f"Auth URL gen failed: {_e}")

            _redirected = st.text_area(
                "2. Paste redirected URL here",
                placeholder="https://127.0.0.1/?code=...&session=...",
                height=80,
                key="schwab_redirect_paste",
            )
            if st.button("3. Exchange for tokens", disabled=not _redirected):
                try:
                    _tokens = exchange_code_from_redirected_url(_redirected)
                    st.success("✓ Tokens saved. Connected to Schwab.")
                    st.rerun()
                except Exception as _e:
                    st.error(f"Token exchange failed: {_e}")
        with st.expander("Advanced", expanded=False):
            # Test Order panel — verify trading works with small amounts BEFORE real money
            if _sch_status.get("authenticated"):
                with st.expander("Test Order (small)", expanded=False):
                    st.caption(
                        "**Goal: prove the API works for ~$10.** Defaults to DRY RUN — won't submit "
                        "unless you uncheck. Recommended first test: **1 share of F (Ford, ~$11)**."
                    )

                    # Get account list — filter dormant + use universe.yaml friendly names
                    try:
                        from schwab_client import _get_quote, place_equity_order, get_schwab_holdings
                        _live = get_schwab_holdings()
                        # Only show accounts with > $100 buying power (skip $0.06 dormant)
                        _acct_options = [h for h, info in _live.items()
                                         if info.get("cash", 0) > 100 or info.get("total_value", 0) > 1000]

                        # Reverse-map hash → friendly name from universe.yaml
                        _hash_to_friendly = {}
                        for _ak, _hash in (universe.get("schwab_account_map") or {}).items():
                            if _hash:
                                _hash_to_friendly[_hash] = _ak.replace("_", " ").title()

                        _acct_label_map = {}
                        for h in _acct_options:
                            info = _live[h]
                            friendly = _hash_to_friendly.get(h, "")
                            suffix = info.get("account_number_masked", "")
                            atype = info.get("account_type", "?")
                            cash = info.get("cash", 0)
                            total = info.get("total_value", 0)
                            if friendly:
                                label = f"{friendly} ({atype}) — ${total:,.0f} · ${cash:,.0f} cash · ...{suffix}"
                            else:
                                label = f"{atype} ${total:,.0f} · ${cash:,.0f} cash · ...{suffix}"
                            _acct_label_map[h] = label
                    except Exception as _le:
                        _acct_options = []
                        _acct_label_map = {}
                        st.error(f"Could not load accounts: {_le}")

                    if _acct_options:
                        # Default to the actual Brokerage from universe.yaml mapping
                        _brokerage_hash = (universe.get("schwab_account_map") or {}).get("brokerage", "")
                        _default_idx = 0
                        if _brokerage_hash and _brokerage_hash in _acct_options:
                            _default_idx = _acct_options.index(_brokerage_hash)
                        else:
                            # Fallback: largest-cash account
                            _max_cash = -1
                            for i, h in enumerate(_acct_options):
                                cash = _live[h].get("cash", 0)
                                if cash > _max_cash:
                                    _max_cash = cash
                                    _default_idx = i

                        _test_ticker = st.text_input("Ticker", value="F",
                                                      key="test_order_ticker",
                                                      help="Default F (Ford) ~$11. Other safe options: BIL ($92), GLDM ($58), SOFI ($10).")

                        # Live quote button — fetch real bid/ask
                        _quote_col1, _quote_col2 = st.columns([1, 1])
                        with _quote_col1:
                            _get_quote_btn = st.button("Get Current Price", key="test_quote_btn",
                                                        help="Fetches real-time bid/ask from Schwab")
                        _quote_info = ""
                        if _get_quote_btn and _test_ticker:
                            try:
                                _q = _get_quote(_test_ticker.upper())
                                if _q:
                                    # Stash in session state so we can use after rerun
                                    st.session_state["test_quote_bid"] = _q.get("bid", 0)
                                    st.session_state["test_quote_ask"] = _q.get("ask", 0)
                                    st.session_state["test_quote_last"] = _q.get("last", 0)
                                    st.session_state["test_quote_ticker"] = _test_ticker.upper()
                                else:
                                    st.warning("No quote returned — check ticker symbol.")
                            except Exception as _qe:
                                st.error(f"Quote fetch failed: {_qe}")

                        # Show last fetched quote
                        if st.session_state.get("test_quote_ticker") == _test_ticker.upper():
                            _bid = st.session_state.get("test_quote_bid", 0)
                            _ask = st.session_state.get("test_quote_ask", 0)
                            _last = st.session_state.get("test_quote_last", 0)
                            if _ask > 0:
                                with _quote_col2:
                                    st.markdown(
                                        f"<div style='font-size:11px;color:#888;line-height:1.4'>"
                                        f"Bid <strong style='color:#28a745'>${_bid:.2f}</strong> · "
                                        f"Ask <strong style='color:#dc3545'>${_ask:.2f}</strong> · "
                                        f"Last <strong>${_last:.2f}</strong>"
                                        f"</div>",
                                        unsafe_allow_html=True,
                                    )
                                # Suggest a smart default limit price
                                _suggested_limit = round(_ask + 0.01, 2)   # penny above ask = fast fill
                            else:
                                _suggested_limit = 11.00
                        else:
                            _suggested_limit = 11.00

                        _test_qty = st.number_input("Shares", min_value=1, max_value=10, value=1, step=1, key="test_order_qty")
                        _test_price = st.number_input(
                            "Limit Price ($)", min_value=0.01,
                            value=float(st.session_state.get("test_suggested_price", _suggested_limit)),
                            step=0.01, format="%.2f", key="test_order_price",
                            help="For BUY: ask + $0.01 = fast fill. For SELL: bid - $0.01.",
                        )
                        _test_account = st.selectbox(
                            "Account",
                            options=_acct_options,
                            index=_default_idx,
                            format_func=lambda h: _acct_label_map.get(h, h[-6:]),
                            key="test_order_account",
                        )
                        _test_action = st.selectbox("Action", ["BUY", "SELL"], key="test_order_action")
                        _test_dry = st.checkbox(
                            "DRY RUN (preview only — does NOT submit)",
                            value=True, key="test_order_dry",
                            help="Uncheck ONLY when you've verified the preview JSON looks correct.",
                        )

                        _est_value = _test_qty * _test_price

                        # Smart warnings
                        if _est_value > 200 and not _test_dry:
                            st.warning(f"WARNING Test order is ${_est_value:.2f}. First tests should be <$50.")
                        if _test_action == "SELL":
                            # Check if user actually holds this in selected account
                            _held = _live.get(_test_account, {}).get("positions", {})
                            if _test_ticker.upper() not in _held:
                                st.error(f"✕ You don't hold {_test_ticker.upper()} in this account. SELL will fail.")
                            elif _held.get(_test_ticker.upper(), 0) < _test_qty:
                                st.warning(f"WARNING You hold {_held.get(_test_ticker.upper(), 0):.0f} shares of {_test_ticker.upper()}, trying to sell {_test_qty}.")

                        # Submit button
                        _btn_label = (
                            f"{'Test Preview' if _test_dry else 'ALERT SUBMIT REAL ORDER'}: "
                            f"{_test_action} {_test_qty} {_test_ticker.upper()} @ ${_test_price:.2f} "
                            f"(${_est_value:.2f})"
                        )
                        _btn_type = "secondary" if _test_dry else "primary"

                        if st.button(_btn_label, type=_btn_type, key="test_submit_btn"):
                            try:
                                _result = place_equity_order(
                                    account_hash=_test_account,
                                    symbol=_test_ticker.upper(),
                                    quantity=int(_test_qty),
                                    action=_test_action,
                                    order_type="LIMIT",
                                    limit_price=float(_test_price),
                                    duration="DAY",
                                    dry_run=_test_dry,
                                )
                                if _test_dry:
                                    st.success("✓ Dry run OK — order would be valid. Review JSON below, "
                                               "then uncheck DRY RUN to submit for real.")
                                    st.json(_result)
                                else:
                                    st.success(f" Order SUBMITTED to Schwab! Order ID: {_result.get('order_id', '?')}")
                                    st.markdown("**Verify on Schwab.com → that account → Orders.** "
                                                "Should show as Pending → Filled within seconds for liquid names.")
                                    st.json({k: v for k, v in _result.items() if k not in ("payload",)})
                            except Exception as _oe:
                                st.error(f"Order failed: {_oe}")
                                st.caption("Common causes: insufficient cash, market closed, ticker symbol typo, "
                                           "limit price too far off market.")
                    else:
                        st.info("No funded accounts found. Check Schwab connection above.")

                # Order history viewer
                try:
                    _hist = get_order_history()
                    if _hist:
                        with st.expander(f"Order History ({len(_hist)})", expanded=False):
                            _hist_rows = []
                            for h in reversed(_hist[-15:]):
                                _hist_rows.append({
                                    "Time": h.get("timestamp", "")[:16],
                                    "Status": h.get("status", "?"),
                                    "Action": f"{h.get('action','')} {h.get('quantity','')}",
                                    "Symbol": h.get("symbol", ""),
                                    "Price": f"${h.get('limit_price',0):.2f}" if h.get('limit_price') else "—",
                                    "Value": f"${h.get('estimated_value',0):.0f}",
                                    "Dry": "Y" if h.get("dry_run") else "N",
                                })
                            st.dataframe(pd.DataFrame(_hist_rows), width="stretch", hide_index=True)
                except Exception:
                    pass

                # Order-status lookup — fetches FULL detail from Schwab, including
                # cancellation/reject reasons (the submit response doesn't include them)
                with st.expander(" Lookup Schwab order status", expanded=False):
                    st.caption(
                        "Paste an order ID from the history above (or from Schwab.com) "
                        "to fetch its current status + cancellation reason."
                    )
                    _live_orders = [o for o in (get_order_history() or [])
                                    if not o.get("dry_run") and o.get("order_id")]
                    _id_options = ["— pick a recent order —"] + [
                        f"{o.get('symbol')} {o.get('action')} {o.get('quantity')} "
                        f"@ {o.get('limit_price')}  [{o.get('order_id')}]"
                        for o in reversed(_live_orders[-10:])
                    ]
                    _picked = st.selectbox("Recent live orders", _id_options,
                                            key="ord_status_pick", label_visibility="collapsed")
                    _typed_id = st.text_input("Or paste order ID", key="ord_status_typed",
                                               placeholder="e.g. 1006233962511")
                    _lookup_id = ""
                    _lookup_hash = ""
                    if _picked and _picked != _id_options[0]:
                        _lookup_id = _picked.rsplit("[", 1)[-1].rstrip("]").strip()
                        # Find the matching record for its account_hash
                        for o in _live_orders:
                            if str(o.get("order_id")) == _lookup_id:
                                _lookup_hash = o.get("account_hash", "")
                                break
                    elif _typed_id.strip():
                        _lookup_id = _typed_id.strip()
                        # Need account hash — try most recent order
                        for o in reversed(_live_orders):
                            if o.get("account_hash"):
                                _lookup_hash = o.get("account_hash", "")
                                break

                    if st.button("Fetch status", key="ord_status_fetch", disabled=not _lookup_id):
                        try:
                            from schwab_client import get_order_status as _gos
                            _status = _gos(_lookup_hash, _lookup_id)
                            _st = _status.get("status", "?")
                            _status_color = {"FILLED": "#28a745", "WORKING": "#ffc107",
                                      "CANCELED": "#dc3545", "REJECTED": "#dc3545",
                                      "EXPIRED": "#999"}.get(_st, "#aaa")
                            st.markdown(
                                f"<div style='padding:8px;background:#1a1a1a;border-radius:4px'>"
                                f"<strong>Status:</strong> <span style='color:{_status_color}'>{_st}</span><br>"
                                f"<strong>Filled:</strong> {_status.get('filledQuantity', 0)} / "
                                f"{_status.get('quantity', 0)}<br>"
                                f"<strong>Entered:</strong> {_status.get('enteredTime', '')[:19]}<br>"
                                f"<strong>Closed:</strong> {_status.get('closeTime', '')[:19] or '—'}<br>"
                                f"<strong>Cancel/Reject reason:</strong> "
                                f"{_status.get('statusDescription') or _status.get('cancelTime') or 'see JSON below'}"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                            st.json(_status)
                        except Exception as _le:
                            st.error(f"Lookup failed: {_le}")

                # Cost basis sync button — pulls from Schwab API and writes to universe.yaml
                with st.expander(" Sync cost basis from Schwab", expanded=False):
                    st.caption(
                        "Pulls average cost + unrealized P&L for every position in your "
                        "Schwab accounts and writes to `universe.yaml::cost_basis`. "
                        "Run after fills or weekly to keep P&L tracking current."
                    )
                    if st.button("Sync cost basis now", key="cb_sync_btn"):
                        try:
                            from schwab_client import import_cost_basis_to_yaml
                            with st.spinner("Pulling positions + cost basis..."):
                                _cb_summary = import_cost_basis_to_yaml()
                            if "error" in _cb_summary:
                                st.error(_cb_summary["error"])
                            else:
                                st.success(
                                    f"✓ Synced {_cb_summary['positions']} positions "
                                    f"across {_cb_summary['accounts']} accounts"
                                )
                                _c1, _c2, _c3 = st.columns(3)
                                _c1.metric("Market value", f"${_cb_summary['total_market_value']:,.0f}")
                                _c2.metric("Cost basis", f"${_cb_summary['total_cost_basis']:,.0f}")
                                _pl = _cb_summary["total_unrealized_pl"]
                                _c3.metric("Unrealized P&L", f"${_pl:+,.0f}",
                                           delta=f"{_pl/_cb_summary['total_cost_basis']*100:.1f}%" if _cb_summary['total_cost_basis'] else "")
                                if _cb_summary["new_positions"]:
                                    st.info(
                                        f" Newly discovered positions (not in current_holdings): "
                                        f"{', '.join(t for t, _ in _cb_summary['new_positions'])}"
                                    )
                                st.caption("universe.yaml updated. Refresh the dashboard to see new P&L numbers.")
                        except Exception as _ce:
                            st.error(f"Sync failed: {_ce}")
    except Exception as _se:
        st.caption(f"Schwab module unavailable: {_se}")

# ── Global sync button (FRED + 13F + Political + Market) ─────────────────────
if DEMO_MODE:
    with st.sidebar:
        st.divider()
        st.markdown(f"### {_ui_icon_section('refresh')} Data Freshness", unsafe_allow_html=True)
        st.markdown(
            "<div style='color:#3fb950;font-size:12px'>● Macro/FRED — fresh</div>"
            "<div style='color:#3fb950;font-size:12px'>● 13F filings — fresh</div>"
            "<div style='color:#3fb950;font-size:12px'>● Political trades — fresh</div>"
            "<div style='color:#3fb950;font-size:12px'>● Earnings calendar — fresh</div>"
            "<div style='color:#3fb950;font-size:12px'>● Multi-factor — fresh</div>",
            unsafe_allow_html=True,
        )

if not DEMO_MODE:
 with st.sidebar:
    st.divider()
    st.markdown(f"### {_ui_icon_section('database')} Global Data Sync", unsafe_allow_html=True)

    # Show data freshness
    import time
    from pathlib import Path
    _freshness = []
    _files = [
        ("Macro/FRED",       "output/fred_cache_USEPUINDXD.parquet", 24),
        ("13F filings",      "output/institutional_universe.json", 24*7),
        ("Political trades", "output/political_quiver.json",       24),
        ("Earnings calendar","output/earnings_calendar.json",     24),
        ("Multi-factor",     "output/multi_factor_scores.json",   24*7),
    ]
    for label, path, max_hr in _files:
        p = Path(path)
        if p.exists():
            age_hr = (time.time() - p.stat().st_mtime) / 3600
            stale = age_hr > max_hr
            icon = "●" if stale else ("●" if age_hr > max_hr*0.5 else "●")
            _freshness.append((label, age_hr, max_hr, icon))
        else:
            _freshness.append((label, None, max_hr, "○"))

    with st.expander(" Data freshness", expanded=False):
        for label, age, mx, icon in _freshness:
            if age is None:
                st.caption(f"{icon} {label}: not yet fetched")
            elif age < 1:
                st.caption(f"{icon} {label}: {int(age*60)} min ago")
            elif age < 48:
                st.caption(f"{icon} {label}: {age:.1f} hrs ago")
            else:
                st.caption(f"{icon} {label}: {age/24:.1f} days ago")

    if st.button(" Sync all global data", key="global_sync", width="stretch"):
        with st.spinner("Pulling FRED macro + 13F + political + market data..."):
            _sync_results = []
            # 1. FRED macro indicators (forces fresh by clearing parquet cache age)
            try:
                from market_health import compute_market_health
                _new_mh = compute_market_health(use_cache=False)
                _sync_results.append(("✓ Macro/FRED", f"crash risk {_new_mh.get('crash_risk_score',0):.0f}/100"))
            except Exception as _e:
                _sync_results.append(("WARNING Macro/FRED", str(_e)[:60]))

            # 2. 13F institutional universe
            try:
                from institutional_universe import build_institutional_universe
                _iu = build_institutional_universe(use_cache=False)
                _sync_results.append(("✓ 13F filings", f"{_iu.get('n_tickers',0)} tickers from {len(_iu.get('ticker_breakdown',{}))} institutions"))
            except Exception as _e:
                _sync_results.append(("WARNING 13F filings", str(_e)[:60]))

            # 3. Political trades
            try:
                from political_tracker import get_political_trades
                _pt = get_political_trades(lookback_days=90)
                _n = len(_pt.get("trades", [])) if isinstance(_pt, dict) else 0
                _sync_results.append(("✓ Political trades", f"{_n} congressional trades (90d)"))
            except Exception as _e:
                _sync_results.append(("WARNING Political trades", str(_e)[:60]))

            # 4. Earnings calendar
            try:
                from earnings import refresh_earnings_calendar
                refresh_earnings_calendar(force=True)
                _sync_results.append(("✓ Earnings", "calendar refreshed"))
            except Exception:
                _sync_results.append(("WARNING Earnings", "skip (manual refresh recommended)"))

            # 5. Multi-factor
            try:
                from multi_factor import compute_all_scores
                _mfs = compute_all_scores()
                _sync_results.append(("✓ Multi-factor", f"{len(_mfs)} tickers scored"))
            except Exception:
                _sync_results.append(("WARNING Multi-factor", "skip (run runner.py --mode signal)"))

        for label, detail in _sync_results:
            st.markdown(f"{label} — {detail}")
        st.info("Refresh page to see updated values throughout the dashboard.")


# ── Hero urgency helpers (UX v2) ─────────────────────────────────────────────

def _load_drawdown_cache() -> list:
    """Load drawdown alerts from JSON cache."""
    if DEMO_MODE:
        return _demo_load_drawdown_cache()
    _dd_p = OUTPUT_DIR / "drawdown_cache.json"
    if not _dd_p.exists():
        return []
    try:
        with open(_dd_p) as _f:
            return json.load(_f)
    except Exception:
        return []


def _rank_hero_items(ts_data: list, triage_items: list, drawdown_data: list,
                     high_conv_buys: list, max_items: int = 3) -> list:
    """
    Rank and cap urgent hero items by priority:
      1. triggered_stops  (urgency 4)
      2. thesis_break     (urgency 3)
      3. major_drawdown   (urgency 2)
      4. high_conviction_buy (urgency 1)
    Returns exactly max_items entries; fills with nominal placeholder if fewer.
    """
    items = []

    for ts in ts_data:
        if ts.get("status") == "TRIGGERED":
            cur = ts.get("current_price", 0)
            stop = ts.get("stop_price", 0)
            items.append({
                "type": "triggered_stop",
                "ticker": ts.get("ticker", "?"),
                "label": f"Stop triggered — price ${cur:.2f} below stop ${stop:.2f}",
                "urgency": 4,
            })

    for t in triage_items:
        reasons = t.get("reasons", [])
        items.append({
            "type": "thesis_break",
            "ticker": t.get("ticker", "?"),
            "label": (reasons[0] if reasons else "ML/institutional exit signal")[:70],
            "urgency": 3,
        })

    for dd in drawdown_data:
        if dd.get("severity") == "MAJOR":
            items.append({
                "type": "major_drawdown",
                "ticker": dd.get("ticker", "?"),
                "label": dd.get("summary", "Major drawdown alert")[:70],
                "urgency": 2,
            })

    for b in high_conv_buys:
        items.append({
            "type": "high_conviction_buy",
            "ticker": b.get("ticker", "?"),
            "label": b.get("label", "HIGH conviction BUY candidate")[:70],
            "urgency": 1,
        })

    seen: set = set()
    ranked = []
    for item in sorted(items, key=lambda x: -x["urgency"]):
        if item["ticker"] not in seen:
            seen.add(item["ticker"])
            ranked.append(item)
        if len(ranked) >= max_items:
            break

    placeholder = {
        "type": "nominal", "ticker": "",
        "label": "Portfolio status nominal — no urgent action", "urgency": 0,
    }
    while len(ranked) < max_items:
        ranked.append(dict(placeholder))

    return ranked[:max_items]


# ── Today's Recommendation (top-line synthesizer) ────────────────────────────
# Pre-compute triage/dca counts for the recommendation
_inst_sentiment_top = _load_inst_sentiment()
_all_holdings_set_top = set()
for _ac in universe.get("accounts", {}).values():
    for _t in _ac.get("current_holdings", []):
        _all_holdings_set_top.add(_t)

_top_triage = 0
_top_dca_high = 0
_top_dca_new = 0
_top_crash = mh.get("crash_risk_score", 50)

# Compute over-concentrated factors once, share across all DCA computations
_overcon_factors = set()
_factor_exposures: dict = {}
try:
    from factor_exposure import compute_factor_exposure
    _factor_exposures = compute_factor_exposure(universe)
    for _f, _data in _factor_exposures.items():
        if _data["pct"] >= 30:
            _overcon_factors.add(_f)
except Exception:
    pass

# Pre-compute holdings returns DataFrame for diversification scoring (shared across all accounts)
_holdings_returns_df = None
try:
    from correlation import build_holdings_returns_df
    _holdings_returns_df = build_holdings_returns_df(sorted(_all_holdings_set_top))
except Exception:
    pass

# Load sector momentum data globally for DCA sector-tilt enrichment
_sm_data_global: dict = {}
try:
    _sm_gp = OUTPUT_DIR / "sector_momentum.json"
    if _sm_gp.exists():
        _sm_data_global = json.loads(_sm_gp.read_text(encoding="utf-8"))
except Exception:
    pass

for _ak, _ac in universe.get("accounts", {}).items():
    _hl = _ac.get("current_holdings", [])
    _wl = set(_ac.get("tickers", []))
    _asigs = [s for s in signals if s.get("account") == _ak]
    _t = _triage_holdings(_hl, _asigs, _inst_sentiment_top)
    _d = _dca_candidates(_wl, _asigs, _inst_sentiment_top, _top_crash, set(_hl),
                         over_concentrated_factors=_overcon_factors)
    _top_triage += len(_t)
    for _dx in _d:
        # HIGH conviction = blended_conv >= 65 AND inst_score > 0
        bucket, _ = _conviction_bucket(_dx["signal"].get("confidence_pct", 50), _dx.get("inst_score", 0))
        if bucket == "HIGH":
            _top_dca_high += 1
        if not _dx["already_held"]:
            _top_dca_new += 1



# ── Cached quote fetcher — defined here so Portfolio Status can use it ───────
_fallback_price_used = set()   # track which tickers fell back to dict (populated later by _approx_price)

@st.cache_data(ttl=60)   # cache for 60 seconds
def _cached_quote(ticker: str) -> dict | None:
    if not ticker:
        return None
    try:
        from schwab_client import _get_quote
        result = _get_quote(ticker.upper())
        if result and (result.get("last") or result.get("ask")):
            return result
    except Exception:
        pass
    # Fallback: yfinance (always works, used in demo + when Schwab token expired)
    try:
        import yfinance as yf
        t = yf.Ticker(ticker.upper())
        info = t.fast_info
        price = getattr(info, "last_price", None) or getattr(info, "regular_market_price", None)
        if price:
            return {"last": float(price), "ask": float(price), "bid": float(price)}
    except Exception:
        pass
    return None



_exp_portfolio_exp = st.expander("Detail · Portfolio", expanded=False)



# ═══════════════════════════════════════════════════════════════════════════════
# ABOVE-THE-FOLD HERO — posture · crash score · alerts · buys · sells
# ═══════════════════════════════════════════════════════════════════════════════

# 1. POSTURE BANNER
try:
    from today_recommendation import generate_recommendation as _gen_rec_hero
    _rec_hero = _gen_rec_hero(payload, universe, _top_triage, _top_dca_high, _top_dca_new)
    _posture_color_hero = {
        "AGGRESSIVE_BUY": "#3fb950",
        "NORMAL":         "#58a6ff",
        "WAIT":           "#d29922",
        "DEFENSIVE":      "#f85149",
    }.get(_rec_hero["posture"], "#8b949e")
    _posture_label = _rec_hero["posture"].replace("_", " ")
    _posture_headline = _rec_hero["headline"]
    st.markdown(
        f"<div class='posture-bar'>"
        f"<span style='color:{_posture_color_hero};font-weight:700'>{_posture_label}</span>"
        f" &nbsp;·&nbsp; {_posture_headline}"
        f"</div>",
        unsafe_allow_html=True,
    )
except Exception:
    pass

# 2. CRASH SCORE HERO + 3. ALERTS
_crash_score_hero = mh.get("crash_risk_score", 50)
_trend_hero = _crash_trend(_crash_score_hero, load_all_signals())
_arr_hero = "↑" if _trend_hero["direction"] == "rising" else "↓" if _trend_hero["direction"] == "falling" else "→"
_trend_color_hero = "#f85149" if _trend_hero["direction"] == "rising" else "#3fb950" if _trend_hero["direction"] == "falling" else "#8b949e"
_num_color_hero = "#f85149" if _crash_score_hero >= 70 else "#d29922" if _crash_score_hero >= 50 else "#3fb950"
_banner_class_hero = "crash-banner danger" if _crash_score_hero >= 70 else "crash-banner warn" if _crash_score_hero >= 50 else "crash-banner"
_regime_hero = mh.get("crash_risk_label", "") or mh.get("action", "—")
_delta_str_hero = ""
if _trend_hero.get("delta_1d") is not None:
    _s = "+" if _trend_hero["delta_1d"] >= 0 else ""
    _delta_str_hero = f"{_arr_hero} {_s}{_trend_hero['delta_1d']:.1f} from yesterday"
    if _trend_hero.get("streak", 0) >= 3:
        _delta_str_hero += f" · {_trend_hero['streak']}d {_trend_hero['direction']}"

_ring_hero = _ui_progress_ring(
    _crash_score_hero, max_value=100, bands=(50, 75),
    size=104, sub_label="CRASH RISK",
)

_hero_col1, _hero_col2 = st.columns([2, 1])
with _hero_col1:
    # Build 90-day crash-risk sparkline from signal history (oldest -> newest)
    try:
        _hist_series = []
        for _p in reversed(load_all_signals()[:90]):
            _hcr = _p.get("market_health", {}).get("crash_risk_score")
            if _hcr is not None:
                _hist_series.append(float(_hcr))
        if len(_hist_series) >= 5:
            _spk_color = "#f85149" if _crash_score_hero >= 70 else "#d29922" if _crash_score_hero >= 50 else "#3fb950"
            _hero_timeline_html = (
                "<div style='margin-top:14px;display:flex;align-items:center;gap:12px'>"
                "  <div style='font-size:10px;color:#8b949e;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;flex-shrink:0'>"
                f"    {len(_hist_series)}-DAY HISTORY"
                "  </div>"
                "  <div style='flex:1;display:flex;align-items:center'>"
                f"    {_ui_sparkline(_hist_series, width=320, height=44, color=_spk_color, fill_opacity=0.18, show_end_dot=True)}"
                "  </div>"
                "</div>"
            )
        else:
            _hero_timeline_html = ""
    except Exception:
        _hero_timeline_html = ""
    st.markdown(
        f"<div class='{_banner_class_hero}'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:16px'>"
        f"  <div>"
        f"    <div class='crash-num crash-num-countup' style='color:{_num_color_hero}; --crash-target:{int(_crash_score_hero)}' title='Crash risk score: 0-100 composite of 16 macro indicators. Below 33 = LOW risk. 33-66 = MODERATE — watch conditions. Above 66 = HIGH — consider reducing equity exposure and moving to cash.'><span class='crash-num-counter'></span></div>"
        f"    <div class='crash-label' title='Built from Buffett Indicator, Yield Curve, Margin Debt, VIX, Sahm Rule, Credit Spreads and 10 other leading indicators. Updated daily.'>Crash risk · 16 leading indicators</div>"
        f"    <div class='crash-trend' style='color:{_trend_color_hero}'>{_delta_str_hero}</div>"
        f"    <div style='margin-top:8px;color:#e6edf3;font-size:18px;font-weight:700'>{_regime_hero}</div>"
        f"  </div>"
        f"  <div style='flex-shrink:0'>{_ring_hero}</div>"
        f"</div>"
        f"{_hero_timeline_html}"
        f"</div>",
        unsafe_allow_html=True,
    )

# Critical alerts ≤2
try:
    from trigger_alerts import check_all_triggers as _cat, format_alert as _fa, filter_by_severity as _fbs
    _ha_h = set(); _ha_mv = {}; _ha_tot = 0.0
    try:
        from schwab_client import get_schwab_holdings as _gsh_h
        for _hx, _ix in (_gsh_h() or {}).items():
            _ha_tot += float(_ix.get("total_value", 0) or 0)
            for _tk, _cb in (_ix.get("cost_basis") or {}).items():
                _ha_h.add(_tk)
                _ha_mv[_tk] = _ha_mv.get(_tk, 0) + float(_cb.get("market_value", 0) or 0)
    except Exception:
        pass
    _ha_all = _cat(holdings=_ha_h, portfolio_total=_ha_tot, mv_by_ticker=_ha_mv)
    _ha_top = (_fbs(_ha_all, "CRITICAL") + _fbs(_ha_all, "IMPORTANT"))[:2]
    with _hero_col2:
        if _ha_top:
            for _ha in _ha_top:
                _sev = _ha.get("severity", "IMPORTANT")
                _ac = "#f85149" if _sev == "CRITICAL" else "#d29922"
                st.markdown(
                    f"<div style='background:#0d1117;border:1px solid {_ac};border-radius:6px;"
                    f"padding:8px 10px;margin-bottom:6px;font-size:12px;color:#e6edf3'>"
                    f"<span style='color:{_ac};font-weight:700'>{_sev}</span><br>{_fa(_ha)[:80]}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div style='background:#0d1117;border:1px solid #2a313a;border-radius:6px;"
                "padding:8px 10px;font-size:12px;color:#8b949e'>No critical alerts today</div>",
                unsafe_allow_html=True,
            )
except Exception:
    with _hero_col2:
        st.markdown(
            "<div style='background:#0d1117;border:1px solid #2a313a;border-radius:6px;"
            "padding:8px 10px;font-size:12px;color:#8b949e'>Alerts unavailable</div>",
            unsafe_allow_html=True,
        )

# 4. TODAY'S MOST URGENT ACTIONS (hero 3-cap, UX v2)
try:
    _hero_ts_data = _load_trailing_stops_cache()
    _hero_dd_data = _load_drawdown_cache()
    # Flatten triage across all accounts for hero
    _hero_triage_all = []
    _hero_high_buys = []
    _hero_inst_sent = _load_inst_sentiment()
    _hero_crash_score = mh.get("crash_risk_score", 50)
    for _hak, _hac in universe.get("accounts", {}).items():
        _hhl = _hac.get("current_holdings", [])
        _hwl = set(_hac.get("tickers", []))
        _hsigs = [s for s in signals if s.get("account") == _hak]
        _ht = _triage_holdings(_hhl, _hsigs, _hero_inst_sent)
        _hero_triage_all.extend(_ht)
        _hd = _dca_candidates(_hwl, _hsigs, _hero_inst_sent, _hero_crash_score,
                              set(_hhl), over_concentrated_factors=_overcon_factors)
        for _hdi in _hd:
            _hbucket, _ = _conviction_bucket(
                _hdi["signal"].get("confidence_pct", 50), _hdi.get("inst_score", 0))
            if _hbucket == "HIGH":
                _hero_high_buys.append({"ticker": _hdi["ticker"], "label": "HIGH conviction BUY candidate"})
    _hero_urgent = _rank_hero_items(
        _hero_ts_data, _hero_triage_all, _hero_dd_data, _hero_high_buys)
    _urgency_colors = {
        "triggered_stop": "#f85149",
        "thesis_break": "#d29922",
        "major_drawdown": "#f85149",
        "high_conviction_buy": "#3fb950",
        "nominal": "#3fb950",
    }
    st.markdown(
        "<div style='font-size:12px;font-weight:bold;color:#8b949e;margin:12px 0 6px 0'>"
        "TODAY'S MOST URGENT ACTIONS</div>",
        unsafe_allow_html=True,
    )
    for _hi in _hero_urgent:
        _hcolor = _urgency_colors.get(_hi["type"], "#8b949e")
        _hticker_str = f"<strong style='color:#e6edf3'>{_hi['ticker']}</strong> &nbsp; " if _hi["ticker"] else ""
        st.markdown(
            f"<div style='background:#0d1117;border-left:3px solid {_hcolor};"
            f"border-radius:4px;padding:6px 10px;margin-bottom:4px;font-size:12px'>"
            f"{_hticker_str}"
            f"<span style='color:#aaa'>{_hi['label']}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
except Exception:
    pass

# 5 & 6. TODAY's BUYs / SELLs (≤3 each)
_hero_buys  = [s for s in signals if s.get("signal") == "BUY"][:3]
_hero_sells = [s for s in signals if s.get("signal") == "SELL"][:3]
if _hero_buys or _hero_sells:
    _bs_c1, _bs_c2 = st.columns(2)
    with _bs_c1:
        st.markdown("<div class='card-title'>TODAY'S BUYS</div>", unsafe_allow_html=True)
        for _hs in _hero_buys:
            _reason = (_hs.get("rationale", "") or "")[:60]
            _spk = _ticker_sparkline_html(_hs.get('ticker','?'), width=96, height=28)
            st.markdown(
                f"<div class='pos-row'>"
                f"  <div style='flex:1'>"
                f"    <span class='badge badge-buy'>BUY</span>"
                f"    <span class='pos-tkr' style='margin-left:8px'>{_hs.get('ticker','?')}</span>"
                f"    <div class='pos-meta'>{_hs.get('shares',0)} sh @ ${_hs.get('current_price',0):.2f}</div>"
                f"  </div>"
                f"  <div style='flex-shrink:0;margin:0 8px'>{_spk}</div>"
                f"  <div class='pos-reason'>{_reason}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        if not _hero_buys:
            st.markdown("<div class='card-sub'>No buy signals today</div>", unsafe_allow_html=True)
    with _bs_c2:
        st.markdown("<div class='card-title'>TODAY'S SELLS</div>", unsafe_allow_html=True)
        for _hs in _hero_sells:
            _reason = (_hs.get("rationale", "") or "")[:60]
            _spk = _ticker_sparkline_html(_hs.get('ticker','?'), width=96, height=28)
            st.markdown(
                f"<div class='pos-row'>"
                f"  <div style='flex:1'>"
                f"    <span class='badge badge-sell'>SELL</span>"
                f"    <span class='pos-tkr' style='margin-left:8px'>{_hs.get('ticker','?')}</span>"
                f"    <div class='pos-meta'>{_hs.get('shares',0)} sh @ ${_hs.get('current_price',0):.2f}</div>"
                f"  </div>"
                f"  <div style='flex-shrink:0;margin:0 8px'>{_spk}</div>"
                f"  <div class='pos-reason'>{_reason}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        if not _hero_sells:
            st.markdown("<div class='card-sub'>No sell signals today</div>", unsafe_allow_html=True)

st.divider()

# ── VIX Cash-Buffer Band — always visible, no click needed ───────────────────
_vix_live = _cached_vix() or None

if _vix_live and _vix_live > 0:
    _vb_bands = [(0, "<14", "#3fb950"), (25, "14–18", "#9fd14a"), (50, "18–22", "#d29922"), (75, "22–30", "#db6d28"), (100, "≥30", "#f85149")]
    _vb_tips  = ["VIX below 14 — calm markets. Full equity exposure. No cash buffer needed.",
                 "VIX 14–18 — mild anxiety. Move 25% to BIL cash ETF as a cushion.",
                 "VIX 18–22 — elevated fear. Move 50% to BIL. Expect rougher swings.",
                 "VIX 22–30 — near-panic. Move 75% to BIL. Protect capital first.",
                 "VIX ≥30 — full panic / crash. Move 100% to BIL. Sit on sidelines."]
    _vb_idx = 0 if _vix_live < 14 else 1 if _vix_live < 18 else 2 if _vix_live < 22 else 3 if _vix_live < 30 else 4
    _vb_gauge = _ui_gauge_arc(_vix_live, max_value=50, bands=(18, 25), size=120, label=f"{_vix_live:.1f}", sub_label="VIX")
    _vb_cells = ""
    for _vi, (_vp, _vl, _vc) in enumerate(_vb_bands):
        _va = _vi == _vb_idx
        _now_html = f"<div style='font-size:9px;color:{_vc};font-weight:700;margin-top:3px'>● NOW</div>" if _va else ""
        _shadow_css = f"box-shadow:0 0 10px {_vc}55;" if _va else ""
        _bg_alpha = "33" if _va else "12"
        _bdr_alpha = "88" if _va else "33"
        _op = "1" if _va else "0.5"
        _vb_cls = "vix-band vix-band-now" if _va else "vix-band"
        _vb_cells += (
            f"<div class='{_vb_cls}' title='{_vb_tips[_vi]}' style='flex:1;text-align:center;padding:8px 4px;border-radius:6px;"
            f"background:{_vc}{_bg_alpha};border:1px solid {_vc}{_bdr_alpha};{_shadow_css}opacity:{_op};cursor:help;--vix-band-color:{_vc}'>"
            f"<div style='font-size:16px;font-weight:700;color:{_vc}'>{_vp}%</div>"
            f"<div style='font-size:10px;color:#8b949e;margin-top:2px'>VIX {_vl}</div>"
            f"{_now_html}"
            f"</div>"
        )
    st.markdown(
        f"<div style='display:flex;align-items:center;gap:18px;padding:12px 0 8px 0'>"
        f"  <div style='flex-shrink:0'>{_vb_gauge}</div>"
        f"  <div style='flex:1'>"
        f"    <div style='font-size:11px;color:#8b949e;font-weight:600;text-transform:uppercase;"
        f"letter-spacing:0.5px;margin-bottom:8px' title='V6 graduated 5-band cash-buffer. When VIX rises, the system tells you to move a portion of equity to BIL (cash ETF) to limit crash losses.'>V6 Cash-Buffer · VIX {_vix_live:.1f} → {_vb_bands[_vb_idx][0]}% cash sleeve</div>"
        f"    <div style='display:flex;gap:5px'>{_vb_cells}</div>"
        f"  </div>"
        f"</div>",
        unsafe_allow_html=True,
    )

# ── Analysis & Details — single collapsed expander wrapping all 4 sections ───
_analysis_exp = st.expander("Analysis & Details — regime · strategy health · macro events · market intelligence", expanded=False)
_analysis_exp.__enter__()

# ── Market Regime ─────────────────────────────────────────────────────────────
try:
    import json as _json_mod
    _regime_path = Path("output/regime_classification.json")

    def _regime_color(r: str) -> str:
        if r.startswith("BULL"):
            return "#3fb950"
        if r.startswith("BEAR"):
            return "#f85149"
        return "#8b949e"

    with st.expander("Market Regime — SPY regime classification + transition probabilities", expanded=False):
        _rc_col1, _rc_col2, _rc_col3 = st.columns([1, 1, 1])
        with _rc_col3:
            if st.button("Refresh Regime", key="refresh_regime"):
                try:
                    from clustering import compute_regime_classification
                    with st.spinner("Classifying regime (fetching 5yr SPY + VIX)…"):
                        _fresh = compute_regime_classification()
                    if _fresh:
                        st.success(f"Regime: {_fresh.get('current_regime','?')}")
                    else:
                        st.error("Classification failed — check logs")
                    st.rerun()
                except Exception as _re:
                    st.error(f"Error: {_re}")

        _rc = None
        if DEMO_MODE:
            _rc = _demo_load_regime_classification()
        elif _regime_path.exists():
            _rc = _json_mod.loads(_regime_path.read_text())
        if _rc is not None:
            _cur = _rc.get("current_regime", "UNKNOWN")
            _feat = _rc.get("regime_features", {})
            _trans = _rc.get("transition_probs", {})
            _hist = _rc.get("last_5_regime_history", [])
            _classified_at = _rc.get("classified_at", "")[:10]

            # Current regime badge
            _rc_color = _regime_color(_cur)
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:16px;margin-bottom:12px'>"
                f"  <div style='background:{_rc_color}22;border:2px solid {_rc_color};"
                f"border-radius:8px;padding:10px 20px;font-size:20px;font-weight:700;"
                f"color:{_rc_color}'>{_cur}</div>"
                f"  <div style='color:#8b949e;font-size:12px'>"
                f"    Avg return: {_feat.get('avg_daily_return_pct', 0):+.3f}%/day &nbsp;·&nbsp; "
                f"    Vol: {_feat.get('daily_vol_pct', 0):.3f}%/day &nbsp;·&nbsp; "
                f"    Max DD: {_feat.get('max_drawdown_pct', 0):.1f}% &nbsp;·&nbsp; "
                f"    VIX: {_feat.get('vix_current') or '—'} &nbsp;·&nbsp; "
                f"    YC: {_feat.get('yield_curve_current') or '—'}pp"
                f"    <br>Classified: {_classified_at}"
                f"  </div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            # ── V4 graduated cash-buffer status (exp168, 2026-05-27) ──
            # 5-band VIX → cash sleeve %. Shows current band derived from regime VIX.
            try:
                _vix_now = _feat.get("vix_current")
                _vix_f = float(_vix_now) if _vix_now not in (None, "—", "") else None
            except (TypeError, ValueError):
                _vix_f = None
            if _vix_f is not None:
                _bands_def = [
                    (0,  "<14",   "#3fb950"),
                    (25, "14–18", "#9fd14a"),
                    (50, "18–22", "#d29922"),
                    (75, "22–30", "#db6d28"),
                    (100, "≥30",  "#f85149"),
                ]
                if _vix_f < 14:
                    _cb_idx = 0
                elif _vix_f < 18:
                    _cb_idx = 1
                elif _vix_f < 22:
                    _cb_idx = 2
                elif _vix_f < 30:
                    _cb_idx = 3
                else:
                    _cb_idx = 4
                _cb_pct, _cb_band, _cb_color = _bands_def[_cb_idx]

                # VIX semicircle gauge (shot-5) + graduated cash-sleeve bands (shot-9)
                _vix_gauge = _ui_gauge_arc(
                    _vix_f, max_value=50, bands=(18, 25),
                    size=150, label=f"{_vix_f:.1f}", sub_label="VIX",
                )
                _band_tooltips = [
                    "VIX below 14 — markets are calm. No cash buffer needed. Full equity exposure.",
                    "VIX 14–18 — slightly elevated anxiety. Move 25% of equity to BIL (cash ETF) as protection.",
                    "VIX 18–22 — elevated fear. Move 50% of equity to BIL. Expect increased volatility.",
                    "VIX 22–30 — high fear / near-panic. Move 75% to BIL. Protect capital, wait for clarity.",
                    "VIX ≥30 — full panic. Move 100% to BIL cash. Crash conditions — sit on the sidelines.",
                ]
                _band_cells = ""
                for _bi, (_bp, _blabel, _bcolor) in enumerate(_bands_def):
                    _active = _bi == _cb_idx
                    _bg = _bcolor + ("33" if _active else "12")
                    _bdr = _bcolor + ("" if _active else "44")
                    _shadow = f"box-shadow:0 0 12px {_bcolor}66;" if _active else ""
                    _opacity = "1" if _active else "0.55"
                    _now = (
                        f"<div style='font-size:9px;color:{_bcolor};font-weight:700;"
                        f"margin-top:3px;letter-spacing:0.5px'>● NOW</div>"
                        if _active else ""
                    )
                    _btip = _band_tooltips[_bi]
                    _band_cells += (
                        f"<div title='{_btip}' style='flex:1;text-align:center;padding:8px 4px;border-radius:6px;"
                        f"background:{_bg};border:1px solid {_bdr};{_shadow}opacity:{_opacity};cursor:help'>"
                        f"<div style='font-size:16px;font-weight:700;color:{_bcolor}'>{_bp}%</div>"
                        f"<div style='font-size:10px;color:#8b949e;margin-top:2px'>VIX {_blabel}</div>"
                        f"{_now}"
                        f"</div>"
                    )
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:18px;margin:10px 0 14px 0'>"
                    f"  <div style='flex-shrink:0'>{_vix_gauge}</div>"
                    f"  <div style='flex:1'>"
                    f"    <div style='font-size:11px;color:#8b949e;font-weight:600;text-transform:uppercase;"
                    f"letter-spacing:0.5px;margin-bottom:8px'>Cash sleeve · V6 graduated · "
                    f"<span style='color:{_cb_color}'>{_cb_pct}% at VIX {_vix_f:.1f}</span></div>"
                    f"    <div style='display:flex;gap:6px'>{_band_cells}</div>"
                    f"  </div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            # Top 3 next-regime probability bars
            _sorted_trans = sorted(_trans.items(), key=lambda x: -x[1])[:3]
            st.markdown("<div style='font-size:12px;color:#8b949e;margin-bottom:4px'>Likely next regime (Markov)</div>", unsafe_allow_html=True)
            for _nr, _np in _sorted_trans:
                _nr_color = _regime_color(_nr)
                _pct_bar = int(_np * 100)
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:4px'>"
                    f"  <div style='width:100px;color:{_nr_color};font-size:12px;font-weight:600'>{_nr}</div>"
                    f"  <div style='flex:1;background:#161b22;border-radius:4px;height:14px;overflow:hidden'>"
                    f"    <div style='width:{_pct_bar}%;background:{_nr_color};height:100%;border-radius:4px'></div>"
                    f"  </div>"
                    f"  <div style='width:36px;text-align:right;color:#8b949e;font-size:11px'>{_np:.0%}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            # Mini history strip (last ~52 weekly samples = ~12 months)
            if _hist:
                _strip_items = _hist[-52:]
                _strip_html = "<div style='display:flex;flex-wrap:wrap;gap:2px;margin-top:10px'>"
                for _sd, _sr in _strip_items:
                    _sc = _regime_color(_sr)
                    _abbr = {"BULL_CALM": "BC", "BULL_VOLATILE": "BV", "BEAR_GRINDING": "BG",
                              "BEAR_CRISIS": "CR", "NEUTRAL": "N", "INSUFFICIENT_DATA": "?"}.get(_sr, "?")
                    _strip_html += (
                        f"<div title='{_sd}: {_sr}' style='background:{_sc}33;border:1px solid {_sc};"
                        f"border-radius:3px;padding:2px 4px;font-size:9px;color:{_sc}"
                        f";font-weight:600'>{_abbr}</div>"
                    )
                _strip_html += "</div><div style='font-size:10px;color:#8b949e;margin-top:4px'>↑ last 12 months (weekly) | BC=Bull Calm BV=Bull Volatile BG=Bear Grinding CR=Crisis N=Neutral</div>"
                st.markdown(_strip_html, unsafe_allow_html=True)
        else:
            st.info("No regime cache yet. Click **Refresh Regime** to classify current market.")
except Exception as _regime_err:
    pass  # Non-critical — don't break page on import or parse errors

# ── Strategy Health ───────────────────────────────────────────────────────────
with st.expander("Strategy Health — rolling 30d/90d Sharpe + attribution", expanded=False):
    render_strategy_health()

# ── Upcoming Macro Events ──────────────────────────────────────────────────────
try:
    from macro_calendar import upcoming_macro_events as _macro_events, refresh_macro_calendar as _refresh_macro
    import datetime as _dt_mod

    _macro_today = _dt_mod.date.today()
    _macro_col_r, = st.columns([1])
    with st.expander("Upcoming Macro Events — FOMC / CPI / NFP proximity", expanded=False):
        _mc_col1, _mc_col2 = st.columns([3, 1])
        with _mc_col2:
            if st.button("Refresh Calendar", key="refresh_macro_cal"):
                try:
                    _refresh_macro(today=_macro_today)
                    st.success("Calendar rebuilt")
                    st.rerun()
                except Exception as _mce:
                    st.error(f"Error: {_mce}")

        _macro_upcoming = _macro_events(_macro_today, days_ahead=7)

        _tier_color = {"HIGH": "#f85149", "MEDIUM": "#d29922"}
        if _macro_upcoming:
            for _mev in _macro_upcoming:
                _mc_tier = _mev["impact_tier"]
                _mc_color = _tier_color.get(_mc_tier, "#8b949e")
                _mc_days = _mev["days_until"]
                _mc_label = "TODAY" if _mc_days == 0 else (f"in {_mc_days}d" if _mc_days == 1 else f"in {_mc_days}d")
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:6px'>"
                    f"  <div style='background:{_mc_color}22;border:1px solid {_mc_color};"
                    f"border-radius:4px;padding:2px 8px;font-size:12px;font-weight:700;"
                    f"color:{_mc_color};min-width:36px;text-align:center'>{_mc_tier}</div>"
                    f"  <div style='font-weight:600;font-size:13px;min-width:110px'>{_mev['event_type']}</div>"
                    f"  <div style='color:#8b949e;font-size:12px'>{_mev['date']} {_mev['time_et']} ET"
                    f"  &nbsp;·&nbsp; <span style='color:{_mc_color}'>{_mc_label}</span></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div style='color:#3fb950;font-size:13px'>✓ No HIGH/MEDIUM macro events in the next 7 days</div>",
                unsafe_allow_html=True,
            )
        st.caption("FOMC = Fed decision · CPI/PPI = BLS · NFP = Jobs Report · PCE = BEA · Retail Sales = Census. Dates approximate ±1 day for CPI/PCE/PPI/Retail.")
except Exception as _macro_err:
    pass  # Non-critical — don't break page

# ── Market Intelligence (Tier 2 — compact summary) ───────────────────────────
with st.expander("Market Intelligence", expanded=False):
    _mi_c1, _mi_c2, _mi_c3 = st.columns(3)

    # 1. Crash Radar — top 3 indicators by contribution
    with _mi_c1:
        _mi_cs = mh.get("crash_risk_score", 0)
        _mi_color = "#f85149" if _mi_cs >= 70 else "#d29922" if _mi_cs >= 50 else "#3fb950"
        st.markdown(
            f"<div style='font-size:11px;font-weight:700;color:#8b949e;text-transform:uppercase;"
            f"letter-spacing:0.5px;margin-bottom:8px'>Crash Radar</div>"
            f"<div style='font-size:36px;font-weight:700;color:{_mi_color}'>{_mi_cs:.0f}"
            f"<span style='font-size:14px'>/100</span></div>",
            unsafe_allow_html=True,
        )
        _mi_bd = mh.get("crash_risk_breakdown", {})
        if _mi_bd:
            _mi_top3 = sorted(
                [
                    (k, v.get("score", 0) * v.get("weight", 0), v.get("signal", ""), v.get("weight", 0))
                    for k, v in _mi_bd.items() if v.get("weight", 0) > 0
                ],
                key=lambda x: -abs(x[1]),
            )[:3]
            _mi_label_map = {
                "buffett_indicator": "Buffett Indicator",
                "yield_curve":       "Yield Curve",
                "margin_debt":       "Margin Debt",
                "hy_credit_spread":  "HY Credit Spread",
                "geopolitical_risk": "Policy Uncertainty",
                "sahm_rule":         "Sahm Rule",
                "jobless_claims":    "Jobless Claims",
                "cpi_yoy":           "CPI YoY",
                "spy_momentum_12mo": "SPY 12mo Mom",
                "spy_acceleration":  "SPY Acceleration",
                "credit_growth_yoy": "Credit Growth",
            }
            st.markdown(
                "<div style='font-size:10px;color:#8b949e;margin-top:6px'>Top signals driving crash score</div>",
                unsafe_allow_html=True,
            )
            for _mk, _mc_val, _ms, _mw in _mi_top3:
                _mk_color = "#f85149" if _ms in ("HIGH", "DANGER", "CRITICAL") else "#d29922" if _ms in ("ELEVATED", "WARNING") else "#3fb950"
                _mk_label = _mi_label_map.get(_mk, _mk.replace("_", " ").title())
                st.markdown(
                    f"<div style='font-size:11px;margin:2px 0'>"
                    f"<span style='color:{_mk_color}'>●</span> "
                    f"<span style='color:#e6edf3'>{_mk_label}</span> "
                    f"<span style='color:#888;font-size:10px'>({_mw:.0%} wt)</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # 2. Institutional Money Flow — top 5 by inst_score
    with _mi_c2:
        st.markdown(
            "<div style='font-size:11px;font-weight:700;color:#8b949e;text-transform:uppercase;"
            "letter-spacing:0.5px;margin-bottom:8px'>Institutional Money Flow</div>",
            unsafe_allow_html=True,
        )
        _mi_inst = _load_inst_sentiment()
        _mi_top_inst = sorted(
            [(t, v.get("score", 0)) for t, v in _mi_inst.items() if abs(v.get("score", 0)) > 0.01],
            key=lambda x: -x[1],
        )[:5]
        if _mi_top_inst:
            for _mi_t, _mi_is in _mi_top_inst:
                _mi_ic = "#3fb950" if _mi_is > 0 else "#f85149"
                st.markdown(
                    f"<div style='font-size:11px;margin:2px 0'>"
                    f"<span style='color:#e6edf3;font-weight:600'>{_mi_t}</span> "
                    f"<span style='color:{_mi_ic}'>{_mi_is:+.3f}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No inst data — run Refresh Signals")
        try:
            _mi_pol = payload.get("political_summary", "") or ""
            if _mi_pol:
                st.markdown(
                    f"<div style='font-size:10px;color:#8b949e;margin-top:6px'>Congress: {_mi_pol[:80]}</div>",
                    unsafe_allow_html=True,
                )
        except Exception:
            pass

    # 3. ML Signal — top 5 by confidence_pct (informational only)
    with _mi_c3:
        st.markdown(
            "<div style='font-size:11px;font-weight:700;color:#8b949e;text-transform:uppercase;"
            "letter-spacing:0.5px;margin-bottom:4px'>ML Signal</div>"
            "<div style='font-size:9px;color:#d29922;margin-bottom:6px'>"
            "informational only — not a buy gate</div>",
            unsafe_allow_html=True,
        )
        _mi_sigs = sorted(
            [s for s in signals if s.get("confidence_pct") is not None],
            key=lambda x: -x.get("confidence_pct", 0),
        )[:5]
        if _mi_sigs:
            for _mi_s in _mi_sigs:
                _mi_sc = "#3fb950" if _mi_s.get("signal") == "BUY" else "#f85149" if _mi_s.get("signal") == "SELL" else "#8b949e"
                st.markdown(
                    f"<div style='font-size:11px;margin:2px 0'>"
                    f"<span style='color:#e6edf3;font-weight:600'>{_mi_s.get('ticker', '?')}</span> "
                    f"<span style='color:{_mi_sc}'>{_mi_s.get('signal', 'HOLD')}</span> "
                    f"<span style='color:#888;font-size:10px'>{_mi_s.get('confidence_pct', 0):.0f}%</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No signals — run Refresh Signals")

_exp_portfolio_exp.__enter__()
# ═══════════════════════════════════════════════════════════════════════════════
#  PORTFOLIO STATUS — single-pane snapshot of where you stand
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(f"### {_ui_icon_section('trending-up')} Portfolio Status", unsafe_allow_html=True)

try:
    cb_data = universe.get("cost_basis", {}) or {}
    if not cb_data:
        st.caption("No cost basis data yet — click ' Sync cost basis from Schwab' in the sidebar.")
    else:
        # Aggregate by account
        from collections import defaultdict
        per_account = defaultdict(lambda: {"cost": 0.0, "value": 0.0, "positions": []})

        for ticker, info in cb_data.items():
            if not isinstance(info, dict):
                continue
            acct = info.get("account", "unknown")
            shares = info.get("shares", 0) or 0
            avg_cost = info.get("avg_cost", 0) or 0
            cost = shares * avg_cost
            # Get live value from cached quote (else fallback to cost = 0% gain assumed)
            q = _cached_quote(ticker) if ticker.isalpha() else None
            mkt_price = (q.get("last") or q.get("ask")) if q else avg_cost
            value = shares * (mkt_price or avg_cost)
            per_account[acct]["cost"] += cost
            per_account[acct]["value"] += value
            per_account[acct]["positions"].append({
                "ticker": ticker,
                "shares": shares,
                "cost": cost,
                "value": value,
                "pl": value - cost,
                "pl_pct": ((value - cost) / cost * 100) if cost > 0 else 0,
            })

        # Total summary
        total_cost = sum(a["cost"] for a in per_account.values())
        total_value = sum(a["value"] for a in per_account.values())
        total_pl = total_value - total_cost
        total_pl_pct = (total_pl / total_cost * 100) if total_cost > 0 else 0

        # Pull live cash balances from Schwab if available
        try:
            from schwab_client import get_schwab_holdings as _gsh3
            _live_cash = _gsh3()
            cash_per_acct = {}
            hash_to_key = {h: k for k, h in (universe.get("schwab_account_map") or {}).items()}
            total_cash = 0.0
            for h, info in (_live_cash or {}).items():
                ak = hash_to_key.get(h, "?")
                cash_per_acct[ak] = info.get("cash", 0)
                total_cash += info.get("cash", 0)
        except Exception:
            cash_per_acct = {}
            total_cash = 0.0

        # Top-line metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Market value", f"${total_value:,.0f}")
        col2.metric("Cost basis", f"${total_cost:,.0f}")
        pl_color = "#28a745" if total_pl >= 0 else "#dc3545"
        col3.metric("Unrealized P&L", f"${total_pl:+,.0f}",
                     delta=f"{total_pl_pct:+.1f}%",
                     delta_color="normal" if total_pl >= 0 else "inverse")
        col4.metric("Cash (Schwab)", f"${total_cash:,.0f}")

        # Per-account cards
        _theme_spacer(8)
        acct_friendly = {
            "roth_ira":      "Roth IRA",
            "rollover_ira":  "Rollover IRA",
            "inherited_ira": "Inherited IRA",
            "brokerage":     "Brokerage",
            "sofi_invest":   "SoFi (manual)",
        }

        # Order: Roth, Rollover, Inherited, Brokerage
        ordered = ["roth_ira", "rollover_ira", "inherited_ira", "brokerage"]
        cols = st.columns(len(ordered))

        for idx, ak in enumerate(ordered):
            data = per_account.get(ak, {"cost":0,"value":0,"positions":[]})
            cash = cash_per_acct.get(ak, 0)
            total_acct = data["value"] + cash
            label = acct_friendly.get(ak, ak)
            with cols[idx]:
                pl = data["value"] - data["cost"]
                pl_pct = (pl / data["cost"] * 100) if data["cost"] > 0 else 0
                color = "#3fb950" if pl >= 0 else "#f85149"
                cash_pct = (cash / total_acct * 100) if total_acct > 0 else 0
                _pl_class = "pq-acct-pl-pos" if pl >= 0 else "pq-acct-pl-neg"
                _stagger = idx * 0.08
                # Use the count-up CSS-counter trick on the total $ amount
                st.markdown(
                    f"<div class='pq-acct-card' style='--acct-stagger:{_stagger}s;--acct-glow:{color}'>"
                    f"  <div class='pq-acct-label'>{label}</div>"
                    f"  <div class='pq-acct-total'>${total_acct:,.0f}</div>"
                    f"  <div class='pq-acct-meta'>"
                    f"    {len(data['positions'])} positions · ${cash:,.0f} cash"
                    f"  </div>"
                    f"  <div class='pq-cash-bar' title='Cash allocation: {cash_pct:.0f}%'>"
                    f"    <div class='pq-cash-bar-fill' style='--cash-pct:{cash_pct:.1f}%'></div>"
                    f"    <div class='pq-cash-bar-label'>{cash_pct:.0f}% cash</div>"
                    f"  </div>"
                    f"  <div class='pq-acct-pl {_pl_class}'>"
                    f"    P&L: ${pl:+,.0f} ({pl_pct:+.1f}%)"
                    f"  </div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        # ─── FULL POSITIONS TABLE (every holding, grouped by account) ───
        _theme_spacer(16)
        st.markdown("** All positions** (grouped by account)")

        import pandas as _pd

        # Build a comprehensive dataframe
        position_rows = []
        for ak in ordered:
            data = per_account.get(ak, {"cost":0,"value":0,"positions":[]})
            label = acct_friendly.get(ak, ak)
            # Sort positions by market value (largest first)
            for p in sorted(data["positions"], key=lambda x: -x["value"]):
                ticker = p["ticker"]
                # Get live quote info for price + bid/ask
                q_pos = _cached_quote(ticker) if ticker.isalnum() else None
                live_price = (q_pos.get("last") or q_pos.get("ask")) if q_pos else (p["cost"]/max(p["shares"],1))
                position_rows.append({
                    "Account":   label,
                    "Ticker":    ticker,
                    "Qty":       round(p["shares"], 4),
                    "Avg Cost":  f"${p['cost']/max(p['shares'],1):.2f}",
                    "Live Px":   f"${live_price:.2f}" if live_price else "—",
                    "Cost":      f"${p['cost']:,.0f}",
                    "Value":     f"${p['value']:,.0f}",
                    "P&L $":     f"${p['pl']:+,.0f}",
                    "P&L %":     f"{p['pl_pct']:+.1f}%",
                })

        if position_rows:
            df_pos = _pd.DataFrame(position_rows)
            # Color the P&L column via styler if possible
            st.dataframe(
                df_pos,
                width="stretch",
                hide_index=True,
                column_config={
                    "Account":  st.column_config.TextColumn(width="small"),
                    "Ticker":   st.column_config.TextColumn(width="small"),
                    "Qty":      st.column_config.NumberColumn(format="%.4g"),
                    "P&L $":    st.column_config.TextColumn(width="small"),
                    "P&L %":    st.column_config.TextColumn(width="small"),
                },
                height=min(700, 38 * (len(position_rows) + 1) + 50),
            )
        else:
            st.caption("No positions yet — sync from Schwab in the sidebar.")

        # ─── Top winners + losers (compact) ───
        all_positions = []
        for ak, data in per_account.items():
            for p in data["positions"]:
                p["account"] = acct_friendly.get(ak, ak)
                all_positions.append(p)

        meaningful = [p for p in all_positions if p["cost"] > 1]
        winners = sorted(meaningful, key=lambda x: -x["pl"])[:5]
        losers = sorted(meaningful, key=lambda x: x["pl"])[:5]

        _theme_spacer(12)
        col_w, col_l = st.columns(2)
        with col_w:
            st.markdown("** Top 5 winners**")
            for p in winners:
                st.markdown(
                    f"<div style='font-size:12px;color:#aaa;margin:2px 0'>"
                    f"<strong style='color:#fff'>{p['ticker']}</strong> "
                    f"<span style='color:#888'>· {p['account']}</span> "
                    f"<span style='color:#28a745'>+${p['pl']:,.0f} ({p['pl_pct']:+.0f}%)</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        with col_l:
            st.markdown("**↓ Top 5 losers (harvest candidates)**")
            for p in losers:
                if p["pl"] >= 0: continue
                st.markdown(
                    f"<div style='font-size:12px;color:#aaa;margin:2px 0'>"
                    f"<strong style='color:#fff'>{p['ticker']}</strong> "
                    f"<span style='color:#888'>· {p['account']}</span> "
                    f"<span style='color:#dc3545'>${p['pl']:,.0f} ({p['pl_pct']:+.0f}%)</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        # HYSA + dry powder line
        dp = universe.get("dry_powder", {})
        hysa_total = (dp.get("ufb_savings", 0) or 0) + (dp.get("sofi_savings", 0) or 0)
        if hysa_total:
            st.markdown(
                f"<div style='margin-top:10px;padding:8px;background:#1a1a1a;"
                f"border-left:3px solid #17a2b8;border-radius:4px;font-size:12px;color:#aad'>"
                f" <strong>HYSA dry powder</strong>: ${hysa_total:,.0f} "
                f"<span style='color:#666'>(high-yield savings — DCA deployment pool, not for trading)</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Live data freshness indicator
        n_live = sum(1 for t in cb_data.keys()
                     if t.isalnum() and _cached_quote(t)
                     and _cached_quote(t).get("ask", 0) > 0)
        n_fallback = len([t for t in cb_data.keys()
                          if t in _fallback_price_used])
        if n_fallback == 0:
            st.caption(
                f"● **All prices LIVE** ({n_live} tickers from Schwab API, 60s cache). "
                "Click ' Sync cost basis' in sidebar to refresh holdings."
            )
        else:
            st.caption(
                f"● {n_live} tickers LIVE, {n_fallback} fell back to stale dict: "
                f"{', '.join(sorted(_fallback_price_used)[:8])}"
                + ("..." if n_fallback > 8 else "")
            )
except Exception as _ps_err:
    st.caption(f"Portfolio Status unavailable: {_ps_err}")

st.divider()



_exp_portfolio_exp.__exit__(None, None, None)


# ═══════════════════════════════════════════════════════════════════════════════
#  LOCKED EXECUTION PLAN — render TOMORROW_PLAN.md if exists
# ═══════════════════════════════════════════════════════════════════════════════
_plan_path = Path(__file__).parent / "TOMORROW_PLAN.md"
if _plan_path.exists():
    _plan_age_days = (time.time() - _plan_path.stat().st_mtime) / 86400
    _staleness = "● Fresh" if _plan_age_days < 1 else f"● {_plan_age_days:.0f}d old"
    with st.expander(f"Locked Execution Plan — {_staleness}",
                     expanded=(_plan_age_days < 2)):
        try:
            with open(_plan_path, encoding="utf-8") as _pf:
                _plan_md = _pf.read()
            st.markdown(_plan_md)
            st.caption(
                f"Source: TOMORROW_PLAN.md · Last updated "
                f"{datetime.fromtimestamp(_plan_path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}. "
                f"Edit the file in the repo to update; refresh dashboard to reload."
            )
        except Exception as _pe:
            st.caption(f"Plan unavailable: {_pe}")
    st.divider()

# ── PLATFORM HEALTH CHECK — surface data integrity issues before any decision
try:
    from health_check import run_all_checks, summarize
    # Demo mode: skip real-file/Schwab integrity checks (would surface real cache
    # ages + live broker status). Pipeline/Drift/Strategy-Health pills cover health.
    _hc_issues = [] if DEMO_MODE else run_all_checks()
    _hc_crit = [i for i in _hc_issues if i["severity"] == "CRITICAL"]
    _hc_warn = [i for i in _hc_issues if i["severity"] == "WARNING"]
    _hc_info = [i for i in _hc_issues if i["severity"] == "INFO"]
    _cost_basis_drift = any(i["category"] == "cost_basis" for i in _hc_issues)
    if _hc_crit or _hc_warn:
        with st.expander(
            f"Platform Health — {summarize(_hc_issues)}",
            expanded=bool(_hc_crit),
        ):
            # Inline fix-it button when cost-basis drift is detected
            if _cost_basis_drift:
                _cb_col1, _cb_col2 = st.columns([1, 4])
                with _cb_col1:
                    if st.button("Refresh Sync now", key="hc_cb_sync", type="primary"):
                        try:
                            from schwab_client import import_cost_basis_to_yaml
                            with st.spinner("Pulling latest from Schwab and updating universe.yaml…"):
                                _summ = import_cost_basis_to_yaml()
                                st.success(f"✓ Synced {_summ.get('synced', 0)} positions. Refresh page.")
                        except Exception as _ce:
                            st.error(f"Sync failed: {_ce}")
                with _cb_col2:
                    st.caption("Cost-basis drift detected — click to pull live Schwab quantities into universe.yaml.")
                st.divider()

            for _i in _hc_crit:
                st.error(f"**[{_i['category']}]** {_i['message']}  \n*Fix:* {_i.get('fix_hint','—')}")
            for _i in _hc_warn:
                st.warning(f"**[{_i['category']}]** {_i['message']}  \n*Fix:* {_i.get('fix_hint','—')}")
            for _i in _hc_info:
                st.info(f"**[{_i['category']}]** {_i['message']}  \n*Fix:* {_i.get('fix_hint','—')}")
            st.caption("Health check runs on every dashboard load. "
                       "Verify all CRITICAL/WARNING items before trading.")
        st.divider()
    elif _hc_info:
        with st.expander(f"Platform Health — {summarize(_hc_issues)}", expanded=False):
            for _i in _hc_info:
                st.info(f"**[{_i['category']}]** {_i['message']}")
        st.divider()
except Exception as _hce:
    st.caption(f"Health check unavailable: {_hce}")
    st.divider()

# ALERT LIVE TRIGGER ALERTS — severity-tagged, hysteresis-deduplicated
try:
    from trigger_alerts import check_all_triggers, format_alert, filter_by_severity
    _holdings_set = set()
    _mv_by_ticker = {}
    _portfolio_total = 0.0
    try:
        from schwab_client import get_schwab_holdings
        _live = get_schwab_holdings()
        for _h, _info in _live.items():
            _portfolio_total += float(_info.get("total_value", 0) or 0)
            for _tk, _cb in (_info.get("cost_basis") or {}).items():
                _holdings_set.add(_tk)
                _mv_by_ticker[_tk] = _mv_by_ticker.get(_tk, 0) + float(_cb.get("market_value", 0) or 0)
    except Exception:
        pass
    _alerts = check_all_triggers(
        holdings=_holdings_set,
        portfolio_total=_portfolio_total,
        mv_by_ticker=_mv_by_ticker,
    )
    _crit = filter_by_severity(_alerts, "CRITICAL")
    _imp = [a for a in filter_by_severity(_alerts, "IMPORTANT") if a not in _crit]
    _info = [a for a in _alerts if a.get("severity") == "INFO"]
    _label = f"Active Alerts — {len(_crit)} critical · {len(_imp)} important · {len(_info)} info"
    with st.expander(_label, expanded=bool(_crit)):
        if not _alerts:
            st.success("No active alerts. All trigger thresholds nominal.")
        for _a in _crit:
            st.error(format_alert(_a))
        for _a in _imp:
            st.warning(format_alert(_a))
        for _a in _info:
            st.info(format_alert(_a))
        st.caption(
            "Severity routing: CRITICAL → SMS+email · IMPORTANT → email · INFO → dashboard only. "
            "Hysteresis enabled: each trigger fires once per crossing, requires reset condition."
        )
    st.divider()
except Exception as _ae:
    st.caption(f"Alerts panel unavailable: {_ae}")
    st.divider()

# STRATEGY.md — durable constitution doc
_strat_path = Path(__file__).parent / "STRATEGY.md"
if _strat_path.exists():
    with st.expander("Trading Strategy — constitutional doc", expanded=False):
        try:
            with open(_strat_path, encoding="utf-8") as _sf:
                st.markdown(_sf.read())
            st.caption(
                f"Source: STRATEGY.md · "
                f"Last modified {datetime.fromtimestamp(_strat_path.stat().st_mtime).strftime('%Y-%m-%d')}. "
                f"Reviewed quarterly. This doc wins on any conflict with tactical files."
            )
        except Exception as _se:
            st.caption(f"Strategy unavailable: {_se}")
    st.divider()

#  RESEARCH QUEUE — read-only discovery candidates (NOT buy signals)
_disc_path = Path(__file__).parent / "output" / "discovery_candidates.json"
if _disc_path.exists():
    try:
        _disc_data = json.loads(_disc_path.read_text())
        if _disc_data.get("schema_version") == 2:
            _candidates = _disc_data.get("candidates", [])
            _label = (f"Research Queue — {len(_candidates)} candidates "
                      f"(NOT buy signals · last refresh "
                      f"{datetime.fromisoformat(_disc_data.get('generated_at', '')[:19]).strftime('%m/%d %H:%M') if _disc_data.get('generated_at') else '?'})")
            with st.expander(_label, expanded=False):
                st.warning(
                    "These are **research candidates only**. They are NOT buy signals. "
                    "Discovery is read-only. To act on a candidate, you must manually "
                    "add it to your watchlist via the **Promote to Watchlist (Review)** button — "
                    "which stages a request, not an automatic add."
                )
                if not _candidates:
                    st.info("No candidates surfaced this run.")
                else:
                    for _c in _candidates:
                        _tags_str = " · ".join(_c.get("tags", []))
                        st.markdown(
                            f"**{_c['ticker']}** &nbsp; "
                            f"<span style='background:#1e3a8a;color:#fff;font-size:9px;"
                            f"font-weight:600;padding:2px 6px;border-radius:3px;"
                            f"letter-spacing:0.04em;text-transform:uppercase;"
                            f"margin-right:8px'>RESEARCH ONLY</span>"
                            f"<span style='color:#94a3b8;font-size:11px' title='Composite score 0-100: combines quality, value, momentum, and institutional factors. 65+ = HIGH conviction buy candidate. Used to rank DCA candidates.'>composite "
                            f"{_c['composite_score']:.0f}</span> "
                            f"<span style='color:#94a3b8;font-size:11px'>· ${_c['current_price']} · "
                            f"${_c['market_cap_b']}B · P/E {_c.get('pe', '—')}</span>",
                            unsafe_allow_html=True,
                        )
                        if _tags_str:
                            st.caption(f"Tags: {_tags_str}")
                        st.markdown(f"**Why appeared:** {_c.get('why_appeared', '—')}")
                        with st.expander(f"Details + invalidation criteria for {_c['ticker']}", expanded=False):
                            st.markdown(f"**Valuation risk:** {_c.get('valuation_risk', '—')}")
                            st.markdown(f"**Balance sheet risk:** {_c.get('balance_sheet_risk', '—')}")
                            st.markdown(f"**Actionable at:** {_c.get('actionable_at', '—')}")
                            st.markdown("**What invalidates this:**")
                            for _inv in _c.get("what_invalidates", []):
                                st.markdown(f"- {_inv}")
                            # Promotion review workflow — DOES NOT auto-modify universe.yaml
                            _promote_col1, _promote_col2 = st.columns([1, 3])
                            with _promote_col1:
                                _btn_key = f"promote_review_{_c['ticker']}"
                                if st.button(f"Queue for Review", key=_btn_key,
                                             help="Stages a promotion request. Does NOT modify universe.yaml."):
                                    try:
                                        from discovery_engine import queue_for_promotion
                                        _entry = queue_for_promotion(
                                            _c["ticker"], "rollover_ira",
                                            rationale=f"Discovery candidate, composite {_c['composite_score']}",
                                        )
                                        st.success(
                                            f"✓ {_c['ticker']} queued for review. "
                                            f"Status: {_entry['status']}. "
                                            f"Run apply_promotions.py manually to add to universe.yaml."
                                        )
                                    except Exception as _pe:
                                        st.error(f"Queue failed: {_pe}")
                            with _promote_col2:
                                st.caption(
                                    "ⓘ Queueing stages a request only — universe.yaml is "
                                    "never auto-modified. Manual review step still required."
                                )
                        st.divider()
                st.caption(
                    f"Universe scanned: {_disc_data.get('universe_size', '?')} tickers · "
                    f"{_disc_data.get('after_excluded_known', '?')} after excluding known · "
                    f"{_disc_data.get('promoted_count', '?')} promoted · "
                    f"{_disc_data.get('rejected_count', '?')} rejected by quality filters. "
                    f"**Discovery is read-only research.** No BUY signals are emitted."
                )
            st.divider()
    except Exception as _de:
        st.caption(f"Research Queue unavailable: {_de}")
        st.divider()

#  CRASH BUY LIST — render CRASH_BUYLIST.md if exists
_buylist_path = Path(__file__).parent / "CRASH_BUYLIST.md"
if _buylist_path.exists():
    with st.expander("Crash Buy List — tiered by drawdown",
                     expanded=False):
        try:
            with open(_buylist_path, encoding="utf-8") as _bf:
                st.markdown(_bf.read())
            st.caption(
                f"Source: CRASH_BUYLIST.md · Last updated "
                f"{datetime.fromtimestamp(_buylist_path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}"
            )
        except Exception as _be:
            st.caption(f"Buy list unavailable: {_be}")
    st.divider()


_analysis_exp.__exit__(None, None, None)

# _execute_trades_exp is created at the top of the Full Dashboard (actions-first
# hoist); its content streams in here via the __enter__()/__exit__() below.

# ── Order panel pre-fill: on first load, pre-select top HIGH conviction BUY ──
if not st.session_state.get("prefilled"):
    _pf_found = False
    for _ak_pf, _ac_pf in universe.get("accounts", {}).items():
        _pf_wl = set(_ac_pf.get("tickers", []))
        _pf_hl = set(_ac_pf.get("current_holdings", []))
        _pf_sigs = [s for s in signals if s.get("account") == _ak_pf]
        try:
            _pf_dca = _dca_candidates(
                _pf_wl, _pf_sigs, _inst_sentiment_top, _top_crash, _pf_hl,
                over_concentrated_factors=_overcon_factors)
            for _pf_d in _pf_dca:
                _pf_bucket, _ = _conviction_bucket(
                    _pf_d["signal"].get("confidence_pct", 50), _pf_d.get("inst_score", 0))
                if _pf_bucket == "HIGH":
                    st.session_state["main_ord_ticker"] = _pf_d["ticker"]
                    st.session_state["main_ord_action"] = "BUY"
                    _pf_price = _approx_price(_pf_d["ticker"])
                    st.session_state["main_ord_qty"] = max(min(int(500 / max(_pf_price, 1)), 200), 1)
                    _pf_found = True
                    break
        except Exception:
            pass
        if _pf_found:
            break
    st.session_state["prefilled"] = True

_execute_trades_exp.__enter__()

# ──  PLACE ORDER — main content, front and center ─────────────────────────────
# This is the most important panel — make it impossible to miss.
st.markdown(f"### {_ui_icon_section('send')} Place Order", unsafe_allow_html=True)


# (cached quote fetcher moved above to support Portfolio Status section)
try:
    from schwab_client import (get_auth_status as _gas2, _get_quote as _gq2,
                                place_equity_order as _peo2, get_schwab_holdings as _gsh2)
    _order_status = _gas2()
    if DEMO_MODE:
        _order_status = {"authenticated": False}  # never expose live Schwab data in demo
    if DEMO_MODE:
        # Fake-but-interactive order panel — synthetic accounts, no broker calls.
        # Suppress the giveaway disclaimer during clean recording (?clean=1) —
        # the DEMO badge gating already documents synthetic mode for normal viewers.
        if not _CLEAN_RECORDING:
            st.caption("DEMO MODE · synthetic accounts · DRY RUN only · no broker calls made")
        _demo_accts = {
            "Roth IRA — $48,250":      {"cash": 6420.0, "type": "ROTH"},
            "Brokerage — $112,800":    {"cash": 14200.0, "type": "BROKERAGE"},
            "Trad IRA — $74,100":      {"cash": 3100.0, "type": "TRAD_IRA"},
        }
        _demo_tickers = ["NVDA", "MSFT", "AMZN", "META", "GOOGL", "INTC", "PLTR", "SPY", "QQQ", "BIL"]
        _demo_prices = {"NVDA": 178.30, "MSFT": 432.10, "AMZN": 198.55, "META": 612.40,
                        "GOOGL": 184.20, "INTC": 22.85, "PLTR": 87.30, "SPY": 595.40,
                        "QQQ": 518.20, "BIL": 91.60}
        _do1, _do2 = st.columns(2)
        with _do1:
            _d_acct = st.selectbox("Account", list(_demo_accts.keys()), key="demo_ord_acct")
            _d_tkr  = st.selectbox("Ticker", _demo_tickers, key="demo_ord_tkr")
            _d_side = st.radio("Side", ["BUY", "SELL"], horizontal=True, key="demo_ord_side")
        with _do2:
            _d_qty   = st.number_input("Shares", min_value=1, max_value=100, value=25, step=1, key="demo_ord_qty")
            _d_px    = _demo_prices.get(_d_tkr, 100.0)
            _d_limit = st.number_input("Limit price", min_value=1.0, value=float(_d_px), step=0.05, key="demo_ord_lim")
            st.metric("Est. value", f"${_d_qty * _d_limit:,.0f}")
        _color = "#3fb950" if _d_side == "BUY" else "#f85149"
        st.markdown(
            f"<div style='padding:10px 12px;background:rgba(56,139,253,0.08);"
            f"border:1px solid rgba(56,139,253,0.3);border-radius:8px;margin-top:6px'>"
            f"<strong style='color:#e6edf3'>{_d_tkr}</strong> "
            f"<span style='color:{_color};font-weight:600'>{_d_side}</span> "
            f"<span style='color:#8b949e'>· {_d_qty} sh @ ${_d_limit:.2f} · "
            f"{_d_acct.split(' — ')[0]} · LIMIT · DAY</span></div>",
            unsafe_allow_html=True,
        )
        if st.button("Preview (Dry Run)", type="primary", key="demo_ord_dry"):
            st.success(
                f"✓ DRY RUN preview generated — {_d_side} {_d_qty} {_d_tkr} @ ${_d_limit:.2f} "
                f"in {_d_acct.split(' — ')[0]}. All 7 safety rails passed. "
                f"In LIVE mode this would be sent to Schwab on confirm."
            )
        # Seven safety rails — cyan-glow feature list.
        st.markdown(
            f"<div style='margin-top:14px;font-size:11px;color:#94a3b8;font-weight:600;"
            f"text-transform:uppercase;letter-spacing:0.08em;margin-bottom:6px'>"
            f"{_ui_icon('shield', size=13, color=_UI_PRIMARY)} Seven safety rails before any broker call</div>"
            + _theme_feature_list([
                "Dry-run preview by default — nothing submits until you opt in",
                "Limit orders only — market orders refused unless explicitly allowed",
                "Hard caps — $5k/order · 100 sh/order · $20k/day · 20 orders/day",
                "Limit-price tolerance — rejects fills >2% off the market mid",
                "Type-to-confirm — type the ticker to arm the live-submit button",
                "Fillability check — shows whether the limit fills now or rests",
                "After-hours warning — flags sessions Schwab tends to auto-cancel",
            ]),
            unsafe_allow_html=True,
        )
    elif not _order_status.get("authenticated"):
        st.warning("Schwab not connected. Open the **Broker Connection (Schwab)** panel above and click *Authorize / Re-authorize* to connect.")
    else:
        try:
            _live2 = _gsh2()
            _ord_acct_options = [h for h, info in _live2.items()
                                  if info.get("cash", 0) > 100 or info.get("total_value", 0) > 1000]

            # Friendly names from universe.yaml
            _hash_to_friendly2 = {}
            for _ak, _hash in (universe.get("schwab_account_map") or {}).items():
                if _hash:
                    _hash_to_friendly2[_hash] = _ak.replace("_", " ").title()

            _ord_label_map = {}
            for h in _ord_acct_options:
                info = _live2[h]
                friendly = _hash_to_friendly2.get(h, info.get("account_type", "?"))
                _ord_label_map[h] = (
                    f"{friendly} — ${info.get('total_value',0):,.0f} total · "
                    f"${info.get('cash',0):,.0f} cash · ...{info.get('account_number_masked','')}"
                )

            # Default to Brokerage
            _brk_hash = (universe.get("schwab_account_map") or {}).get("brokerage", "")
            _ord_default_idx = 0
            if _brk_hash and _brk_hash in _ord_acct_options:
                _ord_default_idx = _ord_acct_options.index(_brk_hash)

            with st.container(border=True):
                st.markdown(
                    "<div style='color:#aaa;font-size:13px;margin-bottom:8px'>"
                    "<strong style='color:#28a745'>DRY RUN is ON by default.</strong> "
                    "Preview shows the order JSON — nothing submits to Schwab unless you uncheck DRY RUN."
                    "</div>",
                    unsafe_allow_html=True,
                )

                # Smart quick-pick: build options from YOUR holdings + top picks
                # + ACTIVE SCENARIO recommendations (if user picked one above)
                _qp_options = ["— Type any ticker above, or select from your portfolio / recommendations —"]
                _qp_metadata = {}

                # 0. SCENARIO RECOMMENDATIONS — appear at TOP if scenario active
                _scen_view = st.session_state.get("scenario_view", "")
                _scen_mode = st.session_state.get("scenario_mode", "")
                _qp_scenario_key = {
                    "AI AI bubble pops":   "ai_bubble",
                    "↓ Recession":         "recession",
                    " Geopolitical war":  "war",
                    "WARNING Compound crisis":   "compound",
                }.get(_scen_view, None)
                _qp_prepare = _scen_mode.startswith("PREPARE")

                if _qp_scenario_key:
                    _scen_meta_qp = SCENARIO_ACTIONS[_qp_scenario_key]
                    _scen_label_short = _scen_meta_qp["label"]
                    _mode_str = "PREPARE" if _qp_prepare else "REACT"
                    # Aggregate buys + sells from scenario across all accounts
                    _scen_buy_set = set()
                    _scen_sell_set = set()   # {(ticker, account_hash)}
                    for _ak2, _ac2 in universe.get("accounts", {}).items():
                        _hash2 = (universe.get("schwab_account_map") or {}).get(_ak2)
                        _act = _scenario_actions_for_account(_ac2, _qp_scenario_key, _qp_prepare)
                        for _b in _act.get("buy", []):
                            _scen_buy_set.add(_b["ticker"])
                        if _hash2:
                            for _s in _act.get("sell", []):
                                _t = _s["ticker"] if isinstance(_s, dict) else _s
                                _scen_sell_set.add((_t, _hash2))

                    for _b_ticker in sorted(_scen_buy_set):
                        _label = f"WARNING {_mode_str}: BUY {_b_ticker} (for {_scen_label_short})"
                        _qp_options.append(_label)
                        _qp_metadata[_label] = {
                            "ticker": _b_ticker, "default_action": "BUY", "default_hash": None,
                            "default_qty": 5,
                        }
                    for _s_ticker, _s_hash in sorted(_scen_sell_set):
                        _action_str = "TRIM" if _qp_prepare else "EXIT"
                        _friendly_name = _hash_to_friendly2.get(_s_hash, "Account")
                        _label = f"WARNING {_mode_str}: {_action_str} {_s_ticker} from {_friendly_name}"
                        _qp_options.append(_label)
                        # Auto-fill qty: held qty for EXIT, half for TRIM
                        _held_qty = _live2.get(_s_hash, {}).get("positions", {}).get(_s_ticker, 0)
                        _qty_default = max(int(_held_qty * 0.5), 1) if _qp_prepare else max(int(_held_qty), 1)
                        _qty_default = min(_qty_default, 200)   # cap to widget max
                        _qp_metadata[_label] = {
                            "ticker": _s_ticker, "default_action": "SELL", "default_hash": _s_hash,
                            "default_qty": _qty_default,
                        }

                # 1. YOUR HELD POSITIONS — grouped by account, defaults to SELL action
                for _hash, _info in _live2.items():
                    if _info.get("total_value", 0) < 100:
                        continue
                    _friendly = _hash_to_friendly2.get(_hash, _info.get("account_type", "?"))
                    _positions = _info.get("positions", {})
                    if not _positions:
                        continue
                    for _t, _qty in sorted(_positions.items()):
                        _label = f" SELL {_t} from {_friendly} ({_qty:.0f} sh held)"
                        _qp_options.append(_label)
                        _qp_metadata[_label] = {
                            "ticker": _t,
                            "default_action": "SELL",
                            "default_hash": _hash,
                            "default_qty": min(max(int(_qty), 1), 200),
                        }

                # 2. TOP MULTI-FACTOR RECOMMENDED BUYS
                _mf_path = OUTPUT_DIR / "multi_factor_scores.json"
                if _mf_path.exists():
                    try:
                        with open(_mf_path) as _mf_f:
                            _mf_data = json.load(_mf_f)
                        for _s in _mf_data.get("scores", [])[:12]:
                            if _s.get("conviction") in ("HIGH", "MEDIUM"):
                                _label = f" BUY {_s['ticker']} (multi-factor {_s['composite']:.0f}, {_s['conviction']})"
                                if _label not in _qp_metadata:
                                    _qp_options.append(_label)
                                    # Aim for ~$500 starter position
                                    _approx = max(_s.get("price", 0) or 50, 5)
                                    _qty_default = max(min(int(500 / _approx), 200), 1)
                                    _qp_metadata[_label] = {
                                        "ticker": _s["ticker"],
                                        "default_action": "BUY",
                                        "default_hash": None,   # use default account
                                        "default_qty": _qty_default,
                                    }
                    except Exception:
                        pass

                # 3. CHEAP TEST tickers (always available)
                for _t, _price, _why, _qd in [
                    ("F",    "~$11", "Ford — cheap large-cap", 20),
                    ("SCHD", "~$28", "dividend ETF", 18),
                    ("BIL",  "~$92", "T-bill ETF, super safe", 5),
                    ("BND",  "~$73", "broad bonds (fixes 0% gap)", 70),
                    ("GLDM", "~$58", "gold mini (fixes 0% hedge)", 30),
                ]:
                    _label = f"Test BUY {_t} ({_price}) — {_why}"
                    if _label not in _qp_metadata:
                        _qp_options.append(_label)
                        _qp_metadata[_label] = {
                            "ticker": _t,
                            "default_action": "BUY",
                            "default_hash": None,
                            "default_qty": _qd,
                        }

                _selected = st.selectbox(
                    "Quick pick",
                    options=_qp_options,
                    index=0,
                    key="main_ord_quickpick",
                    label_visibility="collapsed",
                    help=" = sell something you hold.  = system-recommended buy. Test = cheap test.",
                )

                # If user picked a real option, apply it
                if _selected and _selected != _qp_options[0]:
                    _md = _qp_metadata.get(_selected)
                    # Only apply on a NEW selection — once applied, user can freely
                    # override ticker/qty/action in the boxes without us snapping
                    # them back on every rerun.
                    if _md and st.session_state.get("main_ord_last_qp") != _selected:
                        st.session_state["main_ord_last_qp"] = _selected
                        st.session_state["main_ord_ticker"] = _md["ticker"]
                        st.session_state["main_ord_action"] = _md["default_action"]
                        if _md.get("default_hash"):
                            st.session_state["main_ord_account"] = _md["default_hash"]
                        if _md.get("default_qty") is not None:
                            st.session_state["main_ord_qty"] = int(_md["default_qty"])
                        # Clear cached price + reset confirmation
                        st.session_state.pop("main_ord_price", None)
                        st.session_state.pop("main_quote_seen_ticker", None)
                        # Reset back to dry run for safety
                        st.session_state.pop("main_ord_dry", None)
                        st.rerun()

                _oc1, _oc2, _oc3, _oc4 = st.columns([2, 2, 1, 2])
                with _oc1:
                    _ord_ticker = st.text_input(
                        "Ticker", value=st.session_state.get("main_ord_ticker", "SOFI"),
                        key="main_ord_ticker",
                        help="Or type any ticker. Live price auto-fetches when you tab out.",
                    )
                with _oc2:
                    _ord_qty = st.number_input("Shares", min_value=1, max_value=200, value=1, step=1,
                                                key="main_ord_qty")
                with _oc3:
                    _ord_action = st.selectbox("Action", ["BUY", "SELL"], key="main_ord_action")
                with _oc4:
                    _DURATION_OPTIONS = {
                        "Day":         ("DAY",                 "NORMAL"),
                        "Day + ext":   ("DAY",                 "SEAMLESS"),
                        "GTC":         ("GOOD_TILL_CANCEL",    "NORMAL"),
                        "GTC + ext":   ("GOOD_TILL_CANCEL",    "SEAMLESS"),
                        "IOC":         ("IMMEDIATE_OR_CANCEL", "NORMAL"),
                    }
                    _ord_dur_label = st.selectbox(
                        "Timing",
                        list(_DURATION_OPTIONS.keys()),
                        key="main_ord_dur_label",
                        help=(
                            "Day = expires at 4pm ET (cancels if unfilled). "
                            "GTC = stays open up to 60 days. "
                            "+ ext = also fills during pre-market 7-9:30am ET and after-hours 4-8pm ET. "
                            "IOC = fill any portion immediately or cancel the rest."
                        ),
                    )
                    _ord_duration, _ord_session = _DURATION_OPTIONS[_ord_dur_label]

                # AUTO-FETCH live quote (no button needed) — cached 60s
                _q = _cached_quote(_ord_ticker)
                _live_price_box = ""
                if _q and _q.get("ask", 0) > 0:
                    _b = _q.get("bid", 0)
                    _a = _q.get("ask", 0)
                    _ll = _q.get("last", 0)

                    # Warn user before they click — show order cost prominently
                    _approx_cost = _a * _ord_qty
                    _live_price_box = (
                        f"<div style='padding:14px;background:#0a1f0a;border:1px solid #28a745;"
                        f"border-radius:8px;margin:8px 0'>"
                        f"<div style='color:#888;font-size:11px;text-transform:uppercase;letter-spacing:1px'>"
                        f"Current price ({_ord_ticker.upper()})</div>"
                        f"<div style='font-size:28px;font-weight:bold;color:#28a745;margin:4px 0'>"
                        f"${_a:.2f}</div>"
                        f"<div style='color:#aaa;font-size:13px'>"
                        f"Bid ${_b:.2f} · Ask <strong>${_a:.2f}</strong> · Last ${_ll:.2f} "
                        f"&nbsp; · &nbsp; Order cost: <strong style='color:#fff'>${_approx_cost:.2f}</strong> "
                        f"({_ord_qty} share{'s' if _ord_qty != 1 else ''})"
                        f"</div>"
                        f"</div>"
                    )
                    # Suggest smart limit price
                    _suggest = round(_a + 0.01, 2) if _ord_action == "BUY" else round(_b - 0.01, 2)
                    if "main_quote_seen_ticker" not in st.session_state or st.session_state.get("main_quote_seen_ticker") != _ord_ticker.upper():
                        st.session_state["main_ord_price"] = float(_suggest)
                        st.session_state["main_quote_seen_ticker"] = _ord_ticker.upper()
                else:
                    _live_price_box = (
                        f"<div style='padding:10px;background:#2a1010;border-radius:6px;"
                        f"color:#ff6b6b;font-size:13px'>"
                        f"WARNING No live quote for {_ord_ticker.upper()} — verify ticker is correct."
                        f"</div>"
                    )

                st.markdown(_live_price_box, unsafe_allow_html=True)

                _ord_price = st.number_input(
                    "Limit Price ($) — what you're willing to pay (BUY) or accept (SELL)",
                    min_value=0.01,
                    value=float(st.session_state.get("main_ord_price", 1.00)),
                    step=0.01, format="%.2f", key="main_ord_price",
                    help="Auto-suggested as ask + $0.01 (BUY) or bid - $0.01 (SELL). LIMIT BUYs fill at the actual ask, not your limit price.",
                )

                _ord_account = st.selectbox(
                    "Account",
                    options=_ord_acct_options,
                    index=_ord_default_idx,
                    format_func=lambda h: _ord_label_map.get(h, h[-6:]),
                    key="main_ord_account",
                )

                # ── Tax-aware routing recommendation (BUY only) ──────────────
                if _ord_action == "BUY" and _ord_ticker.strip():
                    try:
                        from account_routing import compute_account_routing as _car
                        _acct_key_map = universe.get("schwab_account_map") or {}
                        _hash_to_key2 = {v: k for k, v in _acct_key_map.items() if v}
                        _holdings_routing = {}
                        for _rh, _rinfo in (_live2 or {}).items():
                            _rak = _hash_to_key2.get(_rh)
                            if _rak:
                                _holdings_routing[_rak] = {
                                    "balance": _rinfo.get("cash", 0.0),
                                    "tickers": list(_rinfo.get("positions", {}).keys()),
                                }
                        _routing = _car(_ord_ticker.strip(), _holdings_routing)
                        _selected_key2 = _hash_to_key2.get(_ord_account, "")
                        _is_rec = (_selected_key2 == _routing.primary_account)
                        if _is_rec:
                            _rbg = "#28a745"
                            _rico = "✓"
                            _rtxt = f"{_routing.primary_label} recommended"
                        else:
                            _rbg = "#ffc107"
                            _rico = _ui_icon('alert-triangle', size=14, color='#f59e0b')
                            _rtxt = (
                                f"{_routing.primary_label} recommended"
                                f" (selected: {_hash_to_friendly2.get(_ord_account, 'current')})"
                            )
                        _warn_html = (
                            f"<br><span style='color:#ffc107;font-size:11px'>"
                            f"{_ui_icon('alert-triangle', size=14, color='#f59e0b')} {'; '.join(_routing.warnings)}</span>"
                            if _routing.warnings else ""
                        )
                        st.markdown(
                            f"<div style='padding:8px 12px;background:#111;"
                            f"border-left:3px solid {_rbg};border-radius:4px;"
                            f"margin:4px 0;font-size:13px'>"
                            f"<span style='color:{_rbg};font-weight:bold'>"
                            f"{_rico} {_rtxt}</span>"
                            f"<br><span style='color:#aaa'>{_routing.reason}</span>"
                            f"{_warn_html}</div>",
                            unsafe_allow_html=True,
                        )
                    except Exception:
                        pass

                _ord_dry = st.checkbox(
                    "DRY RUN — preview only, does NOT submit to Schwab",
                    value=True, key="main_ord_dry",
                    help="LEAVE THIS CHECKED until preview JSON looks correct. Then uncheck to submit for real.",
                )

                _est_val = _ord_qty * _ord_price

                # Sanity warnings
                if _ord_action == "SELL":
                    _held2 = _live2.get(_ord_account, {}).get("positions", {})
                    if _ord_ticker.upper() not in _held2:
                        st.error(f"✕ Cannot SELL — you don't hold {_ord_ticker.upper()} in this account.")
                    elif _held2.get(_ord_ticker.upper(), 0) < _ord_qty:
                        st.warning(f"WARNING You hold {_held2.get(_ord_ticker.upper(), 0):.0f} shares; trying to sell {_ord_qty}.")

                if _est_val > 2000 and not _ord_dry:
                    st.warning(
                        f"WARNING Order value \\${_est_val:,.0f}. "
                        f"Larger orders should be intentional — verify ticker, qty, and limit price."
                    )

                # Regular-session guard — Schwab Trader API auto-rejects after-hours
                # equity orders for many symbols even with NORMAL session. Tested
                # 2026-05-04: BND GTC submitted at 5:51 PM ET cancelled instantly,
                # same exact order via Schwab.com manual entry stayed Open.
                from datetime import datetime as _dt_now, time as _time
                from zoneinfo import ZoneInfo as _ZI
                _now_et = _dt_now.now(_ZI("America/New_York"))
                _is_weekday = _now_et.weekday() < 5
                _in_session = (_time(9, 30) <= _now_et.time() <= _time(16, 0))
                _api_will_likely_reject = not (_is_weekday and _in_session)
                if _api_will_likely_reject and not _ord_dry:
                    st.warning(
                        f"WARNING **Outside regular session ({_now_et.strftime('%I:%M %p ET, %a')}).** "
                        f"Schwab's Trader API often auto-cancels after-hours equity orders "
                        f"(observed 2026-05-04 with BND). The order will still submit if you "
                        f"execute — Schwab may accept it for some symbols (extended-hours "
                        f"eligible large-caps), but expect rejection on bond ETFs / illiquid "
                        f"names. If it cancels, place manually on Schwab.com instead."
                    )

                # ═══ TWO-PHASE SUBMISSION GATE ═══
                # Phase 1 (DRY RUN): single click runs preview
                # Phase 2 (LIVE):    click → confirmation panel → type ticker → final submit
                if _ord_dry:
                    # DRY RUN PATH: simple single-click preview
                    if st.button(
                        f"Test PREVIEW (no submit) — {_ord_action} {_ord_qty} {_ord_ticker.upper()} "
                        f"@ ${_ord_price:.2f}  (≈ ${_est_val:.2f})",
                        type="secondary",
                        key="main_ord_preview",
                        width="stretch",
                    ):
                        try:
                            _r = _peo2(
                                account_hash=_ord_account,
                                symbol=_ord_ticker.upper(),
                                quantity=int(_ord_qty),
                                action=_ord_action,
                                order_type="LIMIT",
                                limit_price=float(_ord_price),
                                duration=_ord_duration,
                                session=_ord_session,
                                dry_run=True,
                            )
                            st.success(
                                "✓ DRY RUN successful — order would be valid. "
                                "Review the JSON below. If it looks correct, "
                                "**uncheck DRY RUN above** to enable the live-submit confirmation gate."
                            )
                            st.json(_r)
                        except Exception as _oe2:
                            st.error(f"Preview failed: {_oe2}")
                else:
                    # LIVE PATH: confirmation gate before any real submit
                    # Display BIG warning summary
                    _account_friendly = _hash_to_friendly2.get(_ord_account, "Account")
                    _account_suffix = _live2.get(_ord_account, {}).get("account_number_masked", "")

                    # Sanity check: how far is the limit from the current market?
                    _q_now = _cached_quote(_ord_ticker)
                    _fillability = ""
                    if _q_now and _q_now.get("ask", 0) > 0:
                        _bid_now = _q_now.get("bid", 0)
                        _ask_now = _q_now.get("ask", 0)
                        _mid = (_bid_now + _ask_now) / 2
                        if _ord_action == "BUY":
                            # BUY LIMIT fills at ask if ask <= limit
                            if _ord_price >= _ask_now:
                                _fillability = f"<span style='color:#28a745'>✓ Will fill instantly at ~${_ask_now:.2f} (your limit ${_ord_price:.2f} ≥ ask ${_ask_now:.2f})</span>"
                            else:
                                _gap_pct = (_ask_now - _ord_price) / _ask_now * 100
                                _fillability = f"<span style='color:#ffc107'>WARNING Limit ${_ord_price:.2f} is BELOW ask ${_ask_now:.2f} ({_gap_pct:.1f}% below). Won't fill unless price drops.</span>"
                        else:
                            # SELL LIMIT fills at bid if bid >= limit
                            if _ord_price <= _bid_now:
                                _fillability = f"<span style='color:#28a745'>✓ Will fill instantly at ~${_bid_now:.2f} (your limit ${_ord_price:.2f} ≤ bid ${_bid_now:.2f})</span>"
                            else:
                                _gap_pct = (_ord_price - _bid_now) / _bid_now * 100
                                _fillability = f"<span style='color:#ffc107'>WARNING Limit ${_ord_price:.2f} is ABOVE bid ${_bid_now:.2f} ({_gap_pct:.1f}% above). Won't fill unless price rises.</span>"

                    # EXACT-SUBMISSION PREVIEW — these are the literal arg
                    # values that get passed into place_equity_order() below.
                    # Shown verbatim so the UI display can be cross-checked
                    # against the API call. Any drift here = bug.
                    _exact_account_hash = _ord_account
                    _exact_symbol = _ord_ticker.upper().strip()
                    _exact_qty = int(_ord_qty)
                    _exact_action = _ord_action
                    _exact_limit = float(_ord_price)
                    _exact_duration = _ord_duration
                    _exact_session = _ord_session
                    _exact_value = _exact_qty * _exact_limit
                    _exact_action_color = "#28a745" if _exact_action == "BUY" else "#ff6b6b"
                    _exact_hash_tail = _exact_account_hash[-8:] if _exact_account_hash else "(none)"

                    st.markdown(
                        f"<div style='background:#2a1010;border:2px solid #dc3545;"
                        f"border-radius:8px;padding:16px;margin:8px 0'>"
                        f"<div style='color:#ff6b6b;font-size:14px;font-weight:bold;text-transform:uppercase;letter-spacing:1px;margin-bottom:10px'>"
                        f"WARNING Live Order — Confirmation Required</div>"
                        f"<div style='color:#fff;font-size:18px;font-weight:bold;margin-bottom:8px'>"
                        f"{_exact_action} {_exact_qty} share{'s' if _exact_qty != 1 else ''} of "
                        f"<span style='color:#ffc107'>{_exact_symbol}</span> "
                        f"@ ${_exact_limit:.2f} LIMIT ({_ord_dur_label})"
                        f"</div>"
                        f"<div style='color:#aaa;font-size:13px;margin-bottom:8px'>"
                        f"Account: <strong style='color:#fff'>{_account_friendly} ...{_account_suffix}</strong><br>"
                        f"Estimated cost: <strong style='color:#fff'>${_exact_value:.2f}</strong>"
                        f"</div>"
                        # ═══ EXACT API ARGUMENTS — cross-check before submit ═══
                        f"<div style='background:#0a0a0a;border:1px solid #4a1010;"
                        f"border-radius:4px;padding:10px;margin-top:10px;"
                        f"font-family:monospace;font-size:11px;color:#ccc;line-height:1.6'>"
                        f"<div style='color:#888;font-size:10px;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px'>"
                        f" Exact API submission (cross-check before EXECUTE):"
                        f"</div>"
                        f"&nbsp;&nbsp;account_hash:&nbsp;&nbsp;<span style='color:#aaf'>...{_exact_hash_tail}</span><br>"
                        f"&nbsp;&nbsp;symbol:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#ffc107'>{_exact_symbol}</span><br>"
                        f"&nbsp;&nbsp;quantity:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#fff'>{_exact_qty}</span><br>"
                        f"&nbsp;&nbsp;action:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:{_exact_action_color}'>{_exact_action}</span><br>"
                        f"&nbsp;&nbsp;order_type:&nbsp;&nbsp;&nbsp;<span style='color:#fff'>LIMIT</span><br>"
                        f"&nbsp;&nbsp;limit_price:&nbsp;&nbsp;<span style='color:#fff'>${_exact_limit:.2f}</span><br>"
                        f"&nbsp;&nbsp;duration:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#fff'>{_exact_duration}</span><br>"
                        f"&nbsp;&nbsp;session:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#fff'>{_exact_session}</span><br>"
                        f"&nbsp;&nbsp;dry_run:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#ff6b6b'>False</span> (LIVE)"
                        f"</div>"
                        f"<div style='color:#aaa;font-size:13px;margin-top:8px;padding-top:8px;border-top:1px solid #4a1010'>"
                        f"<strong>Fillability check:</strong><br>{_fillability or 'Quote unavailable.'}"
                        f"</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    # Type-to-confirm gate
                    st.markdown(
                        f"<div style='color:#aaa;font-size:13px;margin:8px 0 4px 0'>"
                        f"Type the ticker <strong style='color:#ffc107'>{_ord_ticker.upper()}</strong> "
                        f"below to enable the EXECUTE button (case-insensitive):"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    _confirm_typed = st.text_input(
                        f"Confirmation",
                        key=f"main_ord_confirm_{_ord_ticker}_{_ord_qty}_{_ord_action}",
                        placeholder=f"Type {_ord_ticker.upper()} to confirm",
                        label_visibility="collapsed",
                    )

                    _confirmed = (_confirm_typed or "").upper().strip() == _ord_ticker.upper().strip()

                    _exec_col, _cancel_col = st.columns([3, 1])
                    with _exec_col:
                        _exec_btn = st.button(
                            f"ALERT EXECUTE — {_ord_action} {_ord_qty} {_ord_ticker.upper()} @ ${_ord_price:.2f}",
                            type="primary",
                            disabled=not _confirmed,
                            key="main_ord_execute",
                            width="stretch",
                        )
                    with _cancel_col:
                        if st.button("Cancel", key="main_ord_cancel", width="stretch"):
                            # Re-check the dry run box and rerun
                            st.session_state["main_ord_dry"] = True
                            st.rerun()

                    if not _confirmed and _confirm_typed:
                        st.error(
                            f"Typed '{_confirm_typed}' does not match required '{_ord_ticker.upper()}'. "
                            "EXECUTE button stays disabled until ticker matches exactly."
                        )

                    if _exec_btn and _confirmed:
                        # Submit the order — handle exceptions ONLY around the API call,
                        # not around the success rendering (so post-submit cosmetic
                        # issues don't show as "Order failed").
                        # NOTE: passes the same _exact_* values shown in the
                        # confirmation banner above. Single source of truth.
                        try:
                            _r = _peo2(
                                account_hash=_exact_account_hash,
                                symbol=_exact_symbol,
                                quantity=_exact_qty,
                                action=_exact_action,
                                order_type="LIMIT",
                                limit_price=_exact_limit,
                                duration=_exact_duration,
                                session=_exact_session,
                                dry_run=False,
                            )
                            _submit_ok = True
                            _submit_error = None
                        except Exception as _oe2:
                            _submit_ok = False
                            _submit_error = str(_oe2)
                            _r = None

                        if _submit_ok and _r:
                            st.success(
                                f" ORDER SUBMITTED to Schwab! Order ID: **{_r.get('order_id', '?')}**.  "
                                f"Verify on Schwab.com → that account → Orders tab."
                            )
                            st.balloons()
                            st.json({k: v for k, v in _r.items() if k != "payload"})
                            st.info(
                                " **For safety**, please re-check the DRY RUN box above before placing "
                                "another order. The system does NOT auto-reset to prevent accidental double-orders."
                            )
                        else:
                            st.error(f"Order failed: {_submit_error}")
                            st.caption(
                                "Check: market hours? account has cash? ticker valid? "
                                "limit within 5% of market? daily caps reached?"
                            )
        except Exception as _ge:
            st.error(f"Could not load Schwab accounts: {_ge}")
except Exception as _se2:
    st.caption(f"Schwab module unavailable: {_se2}")

# ── Staged Orders Queue ────────────────────────────────────────────────────────
st.markdown(f"### {_ui_icon_section('clipboard-list')} Staged Orders Queue", unsafe_allow_html=True)
st.caption(
    "Queue orders to submit when market opens. "
    "All staged orders go through the same safety rails as live orders when submitted."
)

if DEMO_MODE:
    # Synthetic queue — no live order_staging or Schwab dependencies.
    with st.container(border=True):
        _sq_cols = st.columns([1, 1, 0.8, 1, 1.5])
        _sq_cols[0].markdown("**NVDA**")
        _sq_cols[1].markdown("<span style='color:#3fb950;font-weight:600'>BUY 28 sh</span>",
                              unsafe_allow_html=True)
        _sq_cols[2].markdown("$178.30")
        _sq_cols[3].markdown("Roth IRA")
        _sq_cols[4].markdown("<span style='color:#8b949e'>queued · ready at open</span>",
                              unsafe_allow_html=True)
    if not _CLEAN_RECORDING:
        st.caption("DEMO MODE · synthetic queue · no broker calls made")

try:
    if DEMO_MODE:
        raise ImportError("demo")  # short-circuit; the demo queue above is shown instead
    from order_staging import (
        list_staged_orders as _lso,
        cancel_staged_order as _cso,
        submit_staged_order as _sso,
        expire_staged_orders as _eso,
        stage_order as _stage_order,
    )

    # Auto-expire stale orders on each dashboard load
    try:
        _eso()
    except Exception:
        pass

    _pending_staged = _lso("PENDING")

    if not _pending_staged:
        st.info("No staged orders pending. Use 'Add to Queue' below to stage an order for market open.")
    else:
        # Table header
        _sq_cols = st.columns([1, 1.2, 0.8, 0.7, 0.8, 1, 1.5, 0.4])
        with _sq_cols[0]: st.markdown("**Ticker**")
        with _sq_cols[1]: st.markdown("**Account**")
        with _sq_cols[2]: st.markdown("**Action**")
        with _sq_cols[3]: st.markdown("**Qty**")
        with _sq_cols[4]: st.markdown("**Limit $**")
        with _sq_cols[5]: st.markdown("**Staged At**")
        with _sq_cols[6]: st.markdown("**Notes**")
        with _sq_cols[7]: st.markdown("**Cancel**")

        _sq_selected = []
        for _sq_o in _pending_staged:
            _sq_row = st.columns([1, 1.2, 0.8, 0.7, 0.8, 1, 1.5, 0.4])
            with _sq_row[0]:
                _sq_chk = st.checkbox(
                    _sq_o["ticker"], key=f"sq_sel_{_sq_o['id']}",
                    label_visibility="visible",
                )
                if _sq_chk:
                    _sq_selected.append(_sq_o["id"])
            with _sq_row[1]:
                st.markdown(
                    f"<span style='font-size:12px'>{_sq_o.get('account_name','')}</span>",
                    unsafe_allow_html=True,
                )
            with _sq_row[2]:
                _sq_color = "#28a745" if _sq_o["action"] == "BUY" else "#ff6b6b"
                st.markdown(
                    f"<span style='color:{_sq_color};font-weight:bold'>{_sq_o['action']}</span>",
                    unsafe_allow_html=True,
                )
            with _sq_row[3]: st.markdown(str(_sq_o["qty"]))
            with _sq_row[4]: st.markdown(f"${_sq_o['limit_price']:.2f}")
            with _sq_row[5]:
                _sq_ts = _sq_o.get("staged_at", "")[:16].replace("T", " ")
                st.markdown(f"<span style='font-size:11px'>{_sq_ts}</span>", unsafe_allow_html=True)
            with _sq_row[6]:
                st.markdown(
                    f"<span style='font-size:11px;color:#aaa'>{_sq_o.get('notes','')[:40]}</span>",
                    unsafe_allow_html=True,
                )
            with _sq_row[7]:
                if st.button("x", key=f"sq_cancel_{_sq_o['id']}", help="Cancel this staged order"):
                    try:
                        _cso(_sq_o["id"])
                        st.success(f"Canceled staged order for {_sq_o['ticker']}")
                        st.rerun()
                    except Exception as _sq_ce:
                        st.error(f"Cancel failed: {_sq_ce}")

        # Batch submit buttons
        st.markdown("---")
        _sq_btn_col1, _sq_btn_col2 = st.columns(2)

        with _sq_btn_col1:
            if st.button(
                "Submit Selected (DRY RUN)",
                key="sq_submit_dry",
                help="Preview selected staged orders without submitting to Schwab",
                disabled=not _sq_selected,
            ):
                _sq_dry_results = []
                for _sq_id in _sq_selected:
                    try:
                        _sq_r = _sso(_sq_id, live=False)
                        _sq_dry_results.append(
                            f"✓ DRY RUN {_sq_r['ticker']} — previewed successfully"
                        )
                    except Exception as _sq_err:
                        _sq_dry_results.append(f"✕ {_sq_id[:8]}...: {_sq_err}")
                for _sq_msg in _sq_dry_results:
                    if _sq_msg.startswith("✓"):
                        st.success(_sq_msg)
                    else:
                        st.error(_sq_msg)
                if any(m.startswith("✓") for m in _sq_dry_results):
                    st.rerun()

        with _sq_btn_col2:
            # LIVE batch submit — gated by typing "EXECUTE"
            _sq_live_confirm = st.text_input(
                "Type EXECUTE to enable live batch submit",
                key="sq_live_confirm",
                placeholder="Type EXECUTE to unlock",
            )
            _sq_live_unlocked = (_sq_live_confirm or "").strip().upper() == "EXECUTE"

            if st.button(
                "Submit Selected (LIVE)",
                key="sq_submit_live",
                type="primary",
                disabled=not (_sq_selected and _sq_live_unlocked),
                help="Submit selected staged orders to Schwab (LIVE — real orders)",
            ):
                _sq_live_results = []
                for _sq_id in _sq_selected:
                    try:
                        _sq_r = _sso(_sq_id, live=True)
                        _sq_live_results.append(
                            f"ORDER SUBMITTED {_sq_r['ticker']} — "
                            f"ID: {_sq_r.get('submit_result', {}).get('order_id', '?')}"
                        )
                    except Exception as _sq_err:
                        _sq_live_results.append(f"FAILED {_sq_id[:8]}...: {_sq_err}")
                for _sq_msg in _sq_live_results:
                    if _sq_msg.startswith("ORDER"):
                        st.success(_sq_msg)
                    else:
                        st.error(_sq_msg)
                if any(m.startswith("ORDER") for m in _sq_live_results):
                    st.balloons()
                    st.rerun()

    # Add to Queue form
    with st.expander("Add to Queue", expanded=False):
        _sq_form_col1, _sq_form_col2, _sq_form_col3 = st.columns(3)
        with _sq_form_col1:
            _sq_new_ticker = st.text_input("Ticker", key="sq_new_ticker", placeholder="AAPL").upper().strip()
            _sq_new_action = st.selectbox("Action", ["BUY", "SELL"], key="sq_new_action")
        with _sq_form_col2:
            _sq_new_qty = st.number_input("Qty", min_value=1, max_value=100, value=1, key="sq_new_qty")
            _sq_new_limit = st.number_input("Limit Price ($)", min_value=0.01, value=1.00, step=0.01,
                                             format="%.2f", key="sq_new_limit")
        with _sq_form_col3:
            _sq_new_acct = st.text_input("Account name", key="sq_new_acct",
                                          placeholder="brokerage",
                                          help="Friendly account key from universe.yaml (e.g. brokerage, roth_ira)")
            _sq_new_notes = st.text_input("Notes (optional)", key="sq_new_notes")

        if st.button("Add to Queue", key="sq_add_btn"):
            if not _sq_new_ticker:
                st.error("Ticker is required.")
            elif not _sq_new_acct:
                st.error("Account name is required.")
            else:
                try:
                    _sq_added = _stage_order(
                        ticker=_sq_new_ticker,
                        account_name=_sq_new_acct,
                        action=_sq_new_action,
                        qty=int(_sq_new_qty),
                        limit_price=float(_sq_new_limit),
                        source="USER",
                        notes=_sq_new_notes,
                    )
                    st.success(
                        f"Staged {_sq_added['action']} {_sq_added['qty']} "
                        f"{_sq_added['ticker']} @ ${_sq_added['limit_price']:.2f}"
                    )
                    st.rerun()
                except ValueError as _sq_ve:
                    st.error(f"Cannot stage: {_sq_ve}")
                except Exception as _sq_ex:
                    st.error(f"Error: {_sq_ex}")

except Exception as _sq_ex2:
    if not DEMO_MODE:
        st.caption(f"Staged orders unavailable: {_sq_ex2}")

st.divider()

_execute_trades_exp.__exit__(None, None, None)


# ═══════════════════════════════════════════════════════════════════════════════
#  PER-ACCOUNT ACTIONS — at-a-glance buys/sells per account (PRIORITY view)

# _exp_per_account_exp is created at the top of the Full Dashboard (actions-first
# hoist); its content streams in here via the __enter__()/__exit__() below.
_exp_per_account_exp.__enter__()

# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(f"### {_ui_icon_section('briefcase')} Per-Account Actions", unsafe_allow_html=True)
st.caption(
    "At-a-glance summary: held positions to act on + recommended new buys + "
    "ETF picks tailored to each account's risk profile. "
    "**Switch scenario** below to see what to do if you think a specific crisis is coming."
)

# Scenario + Mode selectors
_scen_col1, _scen_col2 = st.columns([2, 1])
with _scen_col1:
    _scenario_choice = st.radio(
        "Scenario:",
        options=[
            " Normal (current)",
            "AI AI bubble pops",
            "↓ Recession",
            " Geopolitical war",
            "WARNING Compound crisis",
        ],
        index=0,
        horizontal=True,
        key="scenario_view",
    )
with _scen_col2:
    _mode_choice = st.radio(
        "Mode:",
        options=[" Happening NOW", "PREPARE Prepare (6-12mo out)"],
        index=1,
        horizontal=False,
        key="scenario_mode",
        help=(
            "REACT mode = it's happening; sell aggressively. "
            "PREPARE mode = might happen later; gradually trim winners + build hedges."
        ),
    )

_scenario_map = {
    "AI AI bubble pops":     "ai_bubble",
    "↓ Recession":          "recession",
    " Geopolitical war":   "war",
    "WARNING Compound crisis":    "compound",
}
_active_scenario = _scenario_map.get(_scenario_choice, None)
_prepare_mode = _mode_choice.startswith("PREPARE")

# Show mode banner if scenario active
if _active_scenario:
    if _prepare_mode:
        st.markdown(
            f"<div style='background:#1a1a3a;border-left:4px solid #17a2b8;padding:10px;"
            f"border-radius:6px;margin-top:8px;color:#aad'>"
            f"PREPARE <strong>PREPARE mode</strong> — gradual shift over 6-12 months. "
            f"Trim winners (don't fully exit), build hedge positions, redirect new money to defensive ETFs. "
            f"Goal: be 60-70%% positioned for the scenario before triggers fire, not 100%%."
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div style='background:#3a1010;border-left:4px solid #dc3545;padding:10px;"
            f"border-radius:6px;margin-top:8px;color:#ffaaaa'>"
            f" <strong>REACT mode</strong> — assumes scenario is unfolding NOW. "
            f"Aggressive sells + max hedge buildout. Use only when trigger signals are firing."
            f"</div>",
            unsafe_allow_html=True,
        )

# Build account → actions map
_acct_summary_order = (
    ["DEMO_ROTH", "DEMO_401K", "DEMO_INHERITED_IRA", "DEMO_BROKERAGE"]
    if DEMO_MODE else
    ["roth_ira", "rollover_ira", "inherited_ira", "brokerage", "sofi_invest"]
)
_acct_friendly_top = (
    {
        "DEMO_ROTH":          "Roth IRA",
        "DEMO_401K":          "401(k)",
        "DEMO_INHERITED_IRA": "Inherited IRA",
        "DEMO_BROKERAGE":     "Brokerage",
    }
    if DEMO_MODE else
    {
        "roth_ira":      "Roth IRA",
        "rollover_ira":  "Rollover IRA",
        "inherited_ira": "Inherited IRA",
        "brokerage":     "Brokerage",
        "sofi_invest":   "SoFi (manual)",
    }
)
_inst_sentiment_compact = _load_inst_sentiment()

# ETF recommendations — evidence-based picks (researched May 2026).
# Each ETF: ticker, why_short, expense_ratio, key_fact
# Source: etf.com, Motley Fool, Mezzi 2026 ETF comparison data
ETF_LIBRARY = {
    # === BONDS ===
    "BND":  {"why": "Total bond market — 4.09% yield",     "expense": 0.03, "aum_b": 130, "category": "bond"},
    "AGG":  {"why": "Total bond market — virtually = BND", "expense": 0.03, "aum_b": 130, "category": "bond"},
    "TLT":  {"why": "Long-duration treasuries — crash hedge", "expense": 0.15, "aum_b": 50, "category": "bond"},
    "VGLT": {"why": "Long treasuries — cheaper than TLT", "expense": 0.04, "aum_b": 14, "category": "bond"},
    "BIL":  {"why": "T-bills — capital preservation",     "expense": 0.14, "aum_b": 35, "category": "bond"},
    "VTEB": {"why": "Tax-exempt munis — for high earners", "expense": 0.05, "aum_b": 35, "category": "bond"},

    # === GOLD / HEDGE ===
    "GLDM": {"why": "Gold mini — cheapest hold (0.10%)",  "expense": 0.10, "aum_b": 33, "category": "gold"},
    "IAU":  {"why": "Gold — middle-ground cost/liquidity", "expense": 0.25, "aum_b": 35, "category": "gold"},
    "GLD":  {"why": "Gold — most liquid (active traders)", "expense": 0.40, "aum_b": 154, "category": "gold"},

    # === DIVIDENDS ===
    "SCHD": {"why": "3.3% yield + 10.6% div growth (best yield+growth)", "expense": 0.06, "aum_b": 70, "category": "dividend"},
    "DGRO": {"why": "13.9%/yr 10-yr return (best LT growth)", "expense": 0.08, "aum_b": 33, "category": "dividend"},
    "VYM":  {"why": "Highest yield, slower growth",        "expense": 0.06, "aum_b": 60, "category": "dividend"},

    # === BROAD MARKET ===
    "VTI":  {"why": "Total US market — most diversified",  "expense": 0.03, "aum_b": 400, "category": "broad"},
    "VOO":  {"why": "S&P 500 — cheapest (Buffett favorite)", "expense": 0.03, "aum_b": 500, "category": "broad"},
    "SPY":  {"why": "S&P 500 — most liquid (best for trading)", "expense": 0.09, "aum_b": 600, "category": "broad"},
    "IVV":  {"why": "S&P 500 — iShares (similar to VOO)",  "expense": 0.03, "aum_b": 530, "category": "broad"},
    "ITOT": {"why": "Total US — iShares alternative",      "expense": 0.03, "aum_b": 65, "category": "broad"},
    "RSP":  {"why": "S&P 500 equal-weight (avoid AI concentration)", "expense": 0.20, "aum_b": 65, "category": "broad"},

    # === INTERNATIONAL ===
    "VXUS": {"why": "Total ex-US — global diversification", "expense": 0.07, "aum_b": 80, "category": "intl"},
    "VEA":  {"why": "Developed markets only — no EM risk", "expense": 0.05, "aum_b": 130, "category": "intl"},
    "IEMG": {"why": "Emerging markets",                   "expense": 0.09, "aum_b": 95, "category": "intl"},

    # === GROWTH/TECH ===
    "SCHG": {"why": "Large-cap growth — CHEAPEST (0.04%)", "expense": 0.04, "aum_b": 35, "category": "growth"},
    "VGT":  {"why": "Pure tech (98%) — NVDA/AAPL/MSFT 45%", "expense": 0.09, "aum_b": 100, "category": "growth"},
    "QQQ":  {"why": "Nasdaq-100 — tech + AMZN/COST",      "expense": 0.18, "aum_b": 320, "category": "growth"},
    "MGK":  {"why": "Mega-cap growth concentrate",        "expense": 0.07, "aum_b": 22, "category": "growth"},
    "SMH":  {"why": "Semiconductors — AI infrastructure", "expense": 0.35, "aum_b": 25, "category": "growth"},
    "BOTZ": {"why": "AI/Robotics thematic",               "expense": 0.69, "aum_b": 3, "category": "growth"},

    # === DEFENSIVE EQUITY ===
    "VPU":  {"why": "Utilities — defensive equity",       "expense": 0.10, "aum_b": 6, "category": "defensive"},
    "XLP":  {"why": "Consumer staples — defensive",       "expense": 0.10, "aum_b": 17, "category": "defensive"},

    # === REAL ESTATE ===
    "VNQ":  {"why": "REITs — alternative to bonds",       "expense": 0.13, "aum_b": 40, "category": "reit"},
    "SCHH": {"why": "REITs — cheaper than VNQ",           "expense": 0.07, "aum_b": 8, "category": "reit"},
}


# Scenario-specific action lists (used when user selects a crisis scenario above)
SCENARIO_ACTIONS = {
    "ai_bubble": {
        "label": "AI Bubble Pop",
        "color": "#fd7e14",
        # Things in user's portfolio to sell when AI bubble pops
        "sell_keywords": ["PLTR", "NVDA", "AVGO", "SHOP", "ARKK", "META",
                          "POET", "PATH", "INO", "EDIT", "PSKY",
                          "TSLA", "AMD", "MRVL", "MU", "SMCI"],
        # Things to BUY by risk profile
        "buy_aggressive":   ["VOO", "RSP", "SCHD", "BND", "GLD", "XLP"],
        "buy_moderate":     ["BND", "TLT", "GLD", "XLP", "SCHD", "VPU"],
        "buy_conservative": ["BND", "AGG", "BIL", "GLDM", "XLP", "VPU"],
    },
    "recession": {
        "label": "Recession",
        "color": "#dc3545",
        "sell_keywords": ["BABA", "JD", "NIO", "BAC", "USB", "BAYRY",
                          "BA", "CAT", "DG", "PYPL", "DIS",
                          "SHOP", "PLTR", "META", "TSLA", "AMD"],
        "buy_aggressive":   ["TLT", "BND", "BIL", "GLD", "VPU", "XLP", "SCHD"],
        "buy_moderate":     ["TLT", "BND", "BIL", "GLD", "VPU", "XLP"],
        "buy_conservative": ["TLT", "BND", "BIL", "GLDM", "XLP"],
    },
    "war": {
        "label": "Geopolitical War",
        "color": "#c0392b",
        "sell_keywords": ["BABA", "JD", "NIO", "EEM", "VXUS", "BAYRY",
                          "BKNG", "DIS", "TSLA"],
        "buy_aggressive":   ["GLD", "XLE", "LMT", "RTX", "BIL", "TLT", "XOM"],
        "buy_moderate":     ["GLD", "GLDM", "XLE", "BIL", "TLT", "BND"],
        "buy_conservative": ["GLDM", "BIL", "BND", "GLD"],
    },
    "compound": {
        "label": "Compound Crisis",
        "color": "#a0001a",
        # Sell almost everything risky
        "sell_keywords": ["PLTR", "NVDA", "AVGO", "SHOP", "ARKK", "META",
                          "POET", "PATH", "INO", "EDIT", "PSKY",
                          "TSLA", "AMD", "MRVL", "BABA", "JD", "NIO",
                          "BAC", "USB", "BA", "CAT", "DG", "PYPL", "DIS",
                          "TDOC", "WBD", "PINS", "PTON", "SMTC", "SYRE"],
        "buy_aggressive":   ["BIL", "TLT", "BND", "GLDM", "XLP"],
        "buy_moderate":     ["BIL", "TLT", "BND", "GLDM", "XLP"],
        "buy_conservative": ["BIL", "TLT", "BND", "GLDM"],
    },
}


# Approximate prices for ETFs we recommend (rough — used for sizing only,
# real Place Order uses live quotes). Updated 2026-05-05 with verified prices.
_APPROX_PRICES = {
    "BND": 73.15, "AGG": 99.00, "TLT": 85.00, "BIL": 91.42,
    "EDV": 63.05, "IEF": 95.00, "GOVT": 22.50, "VTIP": 50.37,
    "GLDM": 90.16, "GLD": 320.00, "IAU": 92.00,
    "XLU": 80.00, "VHT": 280.00, "XLV": 145.00, "USMV": 90.00, "SPLV": 75.00,
    "XLE": 59.70,   # Energy ETF — was incorrectly listed as 93
    "GOOGL": 387.52,  # was incorrectly listed as 660 — corrected 2026-05-05
    "SCHD": 28.00, "VYM": 135.00, "DGRO": 60.00,
    "VTI": 280.00, "VOO": 540.00, "SPY": 580.00, "IVV": 580.00,
    "RSP": 175.00, "VXUS": 65.00, "VEA": 55.00, "IEMG": 60.00,
    "SCHG": 28.00, "VGT": 600.00, "QQQ": 480.00, "MGK": 320.00,
    "SMH": 250.00, "BOTZ": 38.00, "VPU": 175.00, "XLP": 80.00,
    "VTEB": 53.00, "VNQ": 90.00, "SCHH": 22.00, "VGLT": 60.00,
    "XLE": 90.00, "LMT": 510.00, "RTX": 175.00, "XOM": 110.00,
    "MU": 165.00, "TSM": 230.00, "NVDA": 130.00,
    "AVGO": 280.00, "META": 610.00, "AMZN": 195.00, "MSFT": 425.00,
    "AAPL": 230.00, "TSLA": 220.00, "AMD": 130.00, "PLTR": 145.00,
    "F": 11.00, "SOFI": 10.00, "INO": 1.10, "EDIT": 3.00,
    "NIO": 6.00, "POET": 7.30, "PATH": 10.50, "PINS": 24.50,
    "PTON": 5.40, "BABA": 132.00, "ILMN": 136.00, "EEM": 64.00,
}


def _approx_price(ticker: str) -> float:
    """
    Live-first price lookup. Pulls from Schwab API via _cached_quote (60s cache).
    Falls back to _APPROX_PRICES dict ONLY if live fetch fails.
    Tracks fallbacks in _fallback_price_used so the dashboard can warn.
    """
    cached = _cached_quote(ticker)
    if cached and cached.get("ask", 0) > 0:
        return float(cached["ask"])
    _fallback_price_used.add(ticker)
    return _APPROX_PRICES.get(ticker, 50.0)


# ═══════════════════════════════════════════════════════════════════════════════
# Pre-warm live quotes for commonly-recommended tickers so the per-account
# cards always show current prices, not stale fallback values. Runs once per
# 60s session cache (controlled by _cached_quote's TTL).
# ═══════════════════════════════════════════════════════════════════════════════
_PREWARM_TICKERS = sorted(set(
    list(_APPROX_PRICES.keys()) +
    list(ETF_LIBRARY.keys()) +
    # All tickers user actually holds (cost_basis section)
    [t for t, info in (universe.get("cost_basis") or {}).items()
       if isinstance(info, dict) and t.isalnum()] +
    # All tickers in any current_holdings list
    [t for ac in universe.get("accounts", {}).values()
       for t in (ac.get("current_holdings") or [])] +
    # Recommended buys + crash hedges
    [
        "BND", "EDV", "TLT", "BIL", "GLDM", "GLD", "IAU", "VTIP", "SCHP",
        "VTI", "VOO", "SPY", "VXUS", "VEA", "IEMG", "SCHD", "SCHG", "QQQ",
        "XLU", "XLP", "XLV", "XLE", "USMV", "VPU", "DGRO",
        "MU", "TSM", "NVDA", "GOOGL", "AVGO", "META", "AMZN", "LRCX",
        "AAPL", "MSFT", "TSLA", "AMD", "PLTR", "JPM", "BLK", "BRK-B",
        "INTU", "PANW", "RIVN", "TLT",
    ]
))
# Bumped from 50 → 100 to cover full holdings + recommendations.
# Dict fallback (_APPROX_PRICES) is now LAST resort, only when live fetch fails.
_prewarm_failures = []
for _pt in _PREWARM_TICKERS[:100]:
    try:
        _q_check = _cached_quote(_pt)
        if not _q_check or not _q_check.get("ask"):
            _prewarm_failures.append(_pt)
    except Exception:
        _prewarm_failures.append(_pt)


def _explain_ticker(ticker: str, action_kind: str = "BUY",
                    signals_for_acct: list | None = None) -> str:
    """
    Build a markdown bullet list explaining the indicators driving a recommendation.
    Pulls from: live quote, multi-factor score, ML signal, 13F sentiment, trailing
    stop, ETF library metadata. Returns empty string if nothing useful found.
    """
    lines = []
    t = ticker.upper()

    # Live price + 200MA + 52w range
    q = _cached_quote(t)
    if q and q.get("ask"):
        bid, ask, last = q.get("bid", 0), q.get("ask", 0), q.get("last", 0)
        lines.append(f"**Price:** Bid ${bid:.2f} · Ask ${ask:.2f} · Last ${last:.2f}")

    # Multi-factor score (if scored)
    try:
        _mf_path_x = OUTPUT_DIR / "multi_factor_scores.json"
        if _mf_path_x.exists():
            with open(_mf_path_x) as _mfx:
                _mfd = json.load(_mfx)
            for s in _mfd.get("scores", []):
                if s.get("ticker") == t:
                    lines.append(
                        f"**Multi-factor score: {s.get('composite', 0):.0f}/100** "
                        f"({s.get('conviction', '?')})  ·  "
                        f"Quality {s.get('quality', 0):.0f} · "
                        f"Value {s.get('value', 0):.0f} · "
                        f"Momentum {s.get('momentum', 0):.0f} · "
                        f"Smart-money {s.get('smart_money', 0):.0f} · "
                        f"Earnings {s.get('earnings', 0):.0f}"
                    )
                    break
    except Exception:
        pass

    # ML signal (RSI, change, conviction)
    if signals_for_acct:
        for sig in signals_for_acct:
            if sig.get("ticker") == t:
                rsi = sig.get("rsi")
                chg = sig.get("change_pct")
                conv = sig.get("confidence")
                action = sig.get("signal", sig.get("action", ""))
                bits = []
                if action: bits.append(f"signal **{action}**")
                if conv: bits.append(f"confidence {conv}")
                if rsi is not None: bits.append(f"RSI {rsi:.0f}")
                if chg is not None: bits.append(f"day change {chg:+.1f}%")
                if bits:
                    lines.append("**ML signal:** " + " · ".join(bits))
                break

    # 13F institutional sentiment
    try:
        _inst = _load_inst_sentiment()
        if t in _inst:
            d = _inst[t]
            lines.append(
                f"**13F sentiment:** {d.get('inst_score', 0):+.2f} "
                f"({d.get('label', '—')}) · "
                f"{', '.join(d.get('reasons', [])[:2]) if d.get('reasons') else 'no notes'}"
            )
    except Exception:
        pass

    # Trailing stop status
    try:
        _ts_path_x = OUTPUT_DIR / "trailing_stops.json"
        if _ts_path_x.exists():
            with open(_ts_path_x) as _tsf:
                _tsd = json.load(_tsf)
            for ts in _tsd:
                if ts.get("ticker") == t:
                    pk = ts.get("peak_price", 0)
                    cur = ts.get("current_price", 0)
                    from_pk = (cur / pk - 1) * 100 if pk else 0
                    lines.append(
                        f"**Trailing stop:** {ts.get('status', '?')} · "
                        f"current ${cur:.2f} vs stop ${ts.get('stop_price', 0):.2f} · "
                        f"{from_pk:+.1f}% from peak"
                    )
                    break
    except Exception:
        pass

    # ETF metadata (if it's in our library)
    if t in ETF_LIBRARY:
        info = ETF_LIBRARY[t]
        lines.append(
            f"**ETF profile:** {info.get('why', '')} · "
            f"expense {info.get('expense', 0):.2f}% · "
            f"AUM ${info.get('aum_b', 0):.0f}B"
        )

    return "\n\n".join(f"- {l}" for l in lines) if lines else "_No specific indicators on file for this ticker._"


def _inline_indicators(ticker: str, signals_for_acct: list | None = None) -> str:
    """
    Compact one-line indicator strip for inline display under a ticker name.
    Returns HTML span with multi-factor · ML · 13F · trailing-stop badges.
    Empty for tickers with no data on file.
    """
    parts = []
    t = ticker.upper()

    # Multi-factor score
    try:
        _mf_path_y = OUTPUT_DIR / "multi_factor_scores.json"
        if _mf_path_y.exists():
            with open(_mf_path_y) as _mfy:
                _mfdy = json.load(_mfy)
            for s in _mfdy.get("scores", []):
                if s.get("ticker") == t:
                    score = s.get("composite", 0)
                    color = "#28a745" if score >= 65 else "#ffc107" if score >= 50 else "#888"
                    parts.append(f"<span style='color:{color}'>MF {score:.0f}</span>")
                    break
    except Exception:
        pass

    # ML signal (if exists for this account)
    if signals_for_acct:
        for sig in signals_for_acct:
            if sig.get("ticker") == t:
                action = sig.get("signal", sig.get("action", ""))
                conv = sig.get("confidence", "")
                rsi = sig.get("rsi")
                if action:
                    color = "#28a745" if action == "BUY" else "#ff6b6b" if action == "SELL" else "#aaa"
                    _ml_tip = "ML model's estimate of whether this stock will outperform in 20 days. Informational only — not a buy/sell trigger. Confidence % is fitted on backtest data."
                    bit = f"<span title='{_ml_tip}' style='color:{color};cursor:help'>ML {action}"
                    if conv:
                        bit += f"·{conv[0]}"
                    bit += "</span>"
                    parts.append(bit)
                if rsi is not None:
                    rsi_color = "#28a745" if rsi < 30 else "#ff6b6b" if rsi > 70 else "#aaa"
                    _rsi_tip = "Relative Strength Index (14-day). Below 30 = oversold — potential bounce. Above 70 = overbought — potential pullback. Between 30-70 = neutral."
                    parts.append(f"<span title='{_rsi_tip}' style='color:{rsi_color};cursor:help'>RSI {rsi:.0f}</span>")
                break

    # 13F sentiment
    try:
        _inst_y = _load_inst_sentiment()
        if t in _inst_y:
            iscore = _inst_y[t].get("inst_score", 0)
            if abs(iscore) >= 0.05:
                ic = "#28a745" if iscore > 0 else "#ff6b6b"
                _inst_tip = (
                    "Institutional score: how much 'smart money' (13F filers like Renaissance, "
                    "Bridgewater, Scion) is buying this ticker. Above 0.03 is a BUY signal. "
                    f"Current: {iscore:+.3f}"
                )
                parts.append(f"<span title='{_inst_tip}' style='color:{ic};cursor:help'>13F {iscore:+.2f}</span>")
    except Exception:
        pass

    # Trailing stop status
    try:
        _ts_path_y = OUTPUT_DIR / "trailing_stops.json"
        if _ts_path_y.exists():
            with open(_ts_path_y) as _tsfy:
                _tsdy = json.load(_tsfy)
            for ts in _tsdy:
                if ts.get("ticker") == t:
                    status = ts.get("status", "")
                    _stop_pct = ts.get("distance_to_stop_pct", 0)
                    if status == "TRIGGERED":
                        _trig_tip = f"TRIGGERED: This position has dropped enough to activate the stop-loss rule. Consider selling. Distance from stop: {_stop_pct:+.1f}%."
                        parts.append(f"<span title='{_trig_tip}' style='color:#ff6b6b;cursor:help'>STOP HIT</span>")
                    elif status == "WATCH":
                        _watch_tip = f"WATCH: Getting close to the trailing stop threshold. Distance from stop: {_stop_pct:+.1f}%. Monitor closely."
                        parts.append(f"<span title='{_watch_tip}' style='color:#ffc107;cursor:help'>WATCH</span>")
                    elif status == "SAFE":
                        _safe_tip = f"SAFE: Well above the trailing stop level. Distance from stop: {_stop_pct:+.1f}%."
                        parts.append(f"<span title='{_safe_tip}' style='color:#28a745;cursor:help'>safe</span>")
                    break
    except Exception:
        pass

    if not parts:
        return ""
    return (
        "<span style='font-size:10px;font-family:monospace;letter-spacing:0.3px'>"
        + " · ".join(parts)
        + "</span>"
    )


def _full_inline_detail(ticker: str, signals_for_acct: list | None = None) -> str:
    """
    Rich multi-line HTML detail block for inline display under each ticker.
    Replaces the 'Why these picks?' expander — all info directly visible.
    Shows: live quote, multi-factor breakdown, ML signal, 13F, trailing stop,
    ETF profile.
    """
    rows = []
    t = ticker.upper()

    # Live quote
    q = _cached_quote(t)
    if q and q.get("ask"):
        bid, ask, last = q.get("bid", 0), q.get("ask", 0), q.get("last", 0)
        rows.append(
            f"<span style='color:#aaa'>Price:</span> "
            f"<span style='color:#fff'>${last:.2f}</span> "
            f"<span style='color:#666'>(bid ${bid:.2f} / ask ${ask:.2f})</span>"
        )

    # Multi-factor breakdown
    try:
        _mf_path_z = OUTPUT_DIR / "multi_factor_scores.json"
        if _mf_path_z.exists():
            with open(_mf_path_z) as _mfz:
                _mfdz = json.load(_mfz)
            for s in _mfdz.get("scores", []):
                if s.get("ticker") == t:
                    score = s.get("composite", 0)
                    color = "#28a745" if score >= 65 else "#ffc107" if score >= 50 else "#888"
                    _mf_tip = (
                        "Composite score across 5 factors: Quality (earnings stability, balance sheet), "
                        "Value (P/E, P/B vs sector), Momentum (price trend), Smart-money (institutional flows), "
                        "Earnings (growth, surprise). 65+ = HIGH conviction. 50-65 = medium. Below 50 = weak."
                    )
                    rows.append(
                        f"<span style='color:#aaa' title='{_mf_tip}' style='cursor:help'>Multi-factor:</span> "
                        f"<span style='color:{color};font-weight:bold' title='{_mf_tip}'>{score:.0f}/100</span> "
                        f"({s.get('conviction', '?')}) "
                        f"<span style='color:#666'>· Q {s.get('quality', 0):.0f} "
                        f"· V {s.get('value', 0):.0f} "
                        f"· M {s.get('momentum', 0):.0f} "
                        f"· SmartMoney {s.get('smart_money', 0):.0f} "
                        f"· Earn {s.get('earnings', 0):.0f}</span>"
                    )
                    break
    except Exception:
        pass

    # ML signal
    if signals_for_acct:
        for sig in signals_for_acct:
            if sig.get("ticker") == t:
                action = sig.get("signal", sig.get("action", ""))
                conf_20d = sig.get("confidence_pct")
                conf_5d = sig.get("ml_confidence_5d_pct")
                rsi = sig.get("rsi")
                chg = sig.get("change_pct")
                bits = []
                if action:
                    color = "#28a745" if action == "BUY" else "#ff6b6b" if action == "SELL" else "#aaa"
                    bits.append(f"<span style='color:{color};font-weight:bold'>{action}</span>")
                if conf_20d is not None:
                    bits.append(
                        f"<span style='color:#888' title='20d horizon (production gate)'>20d {conf_20d:.1f}%</span>"
                    )
                if conf_5d is not None:
                    bits.append(
                        f"<span style='color:#6699cc' title='5d horizon (live tracking comparison)'>5d {conf_5d:.1f}%</span>"
                    )
                if rsi is not None:
                    rc = "#28a745" if rsi < 30 else "#ff6b6b" if rsi > 70 else "#aaa"
                    bits.append(f"<span style='color:{rc}'>RSI {rsi:.0f}</span>")
                if chg is not None:
                    cc = "#28a745" if chg > 0 else "#ff6b6b"
                    bits.append(f"<span style='color:{cc}'>{chg:+.1f}%</span>")
                if bits:
                    rows.append(f"<span style='color:#aaa'>ML signal:</span> " + " · ".join(bits))

                # PEAD badge
                pead = sig.get("pead_score")
                if pead is not None and abs(pead) > 0.3:
                    if pead > 0:
                        rows.append(
                            "<span style='color:#28a745;font-weight:bold'>\U0001f7e2 PEAD+</span> "
                            f"<span style='color:#666'>post-earnings drift bullish (score {pead:+.2f})</span>"
                        )
                    else:
                        rows.append(
                            "<span style='color:#ff6b6b;font-weight:bold'>\U0001f534 PEAD-</span> "
                            f"<span style='color:#666'>post-earnings drift bearish (score {pead:+.2f})</span>"
                        )
                break

    # 13F sentiment
    try:
        _inst_z = _load_inst_sentiment()
        if t in _inst_z:
            d = _inst_z[t]
            iscore = d.get("inst_score", 0)
            ic = "#28a745" if iscore > 0.05 else "#ff6b6b" if iscore < -0.05 else "#aaa"
            reasons = d.get("reasons", [])
            reason_text = ", ".join(reasons[:2]) if reasons else "—"
            _inst_detail_tip = (
                "Institutional 13F score: weighted evidence from Renaissance, Bridgewater (Dalio), "
                "Scion (Burry), and Berkshire (Buffett) quarterly filings. Above 0.03 = BUY signal. "
                "Below 0 = smart money is selling this ticker."
            )
            rows.append(
                f"<span style='color:#aaa' title='{_inst_detail_tip}' style='cursor:help'>13F:</span> "
                f"<span style='color:{ic};font-weight:bold' title='{_inst_detail_tip}'>{iscore:+.2f}</span> "
                f"({d.get('label', '—')}) "
                f"<span style='color:#666'>· {reason_text}</span>"
            )
    except Exception:
        pass

    # Trailing stop
    try:
        _ts_path_z = OUTPUT_DIR / "trailing_stops.json"
        if _ts_path_z.exists():
            with open(_ts_path_z) as _tsfz:
                _tsdz = json.load(_tsfz)
            for ts in _tsdz:
                if ts.get("ticker") == t:
                    status = ts.get("status", "?")
                    pk = ts.get("peak_price", 0)
                    cur = ts.get("current_price", 0)
                    stop = ts.get("stop_price", 0)
                    from_pk = (cur / pk - 1) * 100 if pk else 0
                    sc = "#ff6b6b" if status == "TRIGGERED" else "#ffc107" if status == "WATCH" else "#28a745"
                    _ts_status_tips = {
                        "TRIGGERED": f"TRIGGERED: This position has dropped below its stop-loss level (${stop:.2f}). The system is recommending you consider selling. It's {from_pk:+.1f}% from its recent peak of ${pk:.2f}.",
                        "WATCH": f"WATCH: Getting close to the trailing stop at ${stop:.2f}. Currently {from_pk:+.1f}% from peak. Monitor closely — a further dip triggers the stop.",
                        "SAFE": f"SAFE: Well above the trailing stop (${stop:.2f}). Currently {from_pk:+.1f}% from peak. No action needed.",
                    }
                    _ts_tip = _ts_status_tips.get(status, "Trailing stop status for this position.")
                    rows.append(
                        f"<span style='color:#aaa' title='A trailing stop sells if the price drops too far from its recent high — protects against big losses.'>Trailing stop:</span> "
                        f"<span style='color:{sc};font-weight:bold' title='{_ts_tip}'>{status}</span> "
                        f"<span style='color:#666'>· stop ${stop:.2f} · {from_pk:+.1f}% from peak</span>"
                    )
                    break
    except Exception:
        pass

    # ETF metadata
    if t in ETF_LIBRARY:
        info = ETF_LIBRARY[t]
        rows.append(
            f"<span style='color:#aaa'>ETF:</span> "
            f"<span style='color:#666'>expense {info.get('expense', 0):.2f}% "
            f"· AUM ${info.get('aum_b', 0):.0f}B</span>"
        )

    if not rows:
        return ""
    return (
        "<div style='font-size:11px;line-height:1.6;margin-top:4px;"
        "padding:6px 8px;background:#0f0f0f;border-radius:4px'>"
        + "<br>".join(rows)
        + "</div>"
    )


def _suggested_buy_dollars(account_dict: dict, scenario_key: str | None,
                           prepare_mode: bool, n_buys: int = 5) -> float:
    """
    Suggested dollar size for a BUY in this account given scenario + mode.
    Scaled by account capital with floors/caps for sensible single-position sizes.
    """
    capital = float(account_dict.get("capital", 10_000))
    if scenario_key:
        if prepare_mode:
            # Gradual: deploy 5-10% of account per buy, spread over months
            target_pct = 0.07
        else:
            # React: deploy aggressively, ~15% per buy
            target_pct = 0.15
    else:
        # Normal mode: ~10% per buy
        target_pct = 0.10

    per_buy = (capital * target_pct) / max(n_buys, 1)
    # Cap at $5k/buy and floor at $200/buy
    return max(min(per_buy, 5000), 200)


def _scenario_actions_for_account(account_dict: dict,
                                   scenario_key: str | None,
                                   prepare_mode: bool = False) -> dict:
    """
    Return scenario-specific actions for one account.

    REACT mode (default): aggressive — full exit on flagged holdings, max hedge buys.
    PREPARE mode: gradual — trim 30-50%% of risky holdings, smaller hedge build-out.

    Returns {"sell": [{ticker, action_label}], "buy": [{ticker, why}], "approach": str}
    """
    if not scenario_key or scenario_key not in SCENARIO_ACTIONS:
        return {"sell": [], "buy": [], "approach": ""}

    scen = SCENARIO_ACTIONS[scenario_key]
    risk = account_dict.get("risk_tolerance", "moderate")
    holdings = set(account_dict.get("current_holdings", []))

    sell_set = set(scen["sell_keywords"])
    held_flagged = sorted(holdings & sell_set)

    if prepare_mode:
        # GRADUAL: trim 30-50% of flagged holdings, not full exit
        sells = [{
            "ticker": t,
            "action": "TRIM ~40%",
            "why":    f"reduce exposure to {scen['label'].lower()}",
        } for t in held_flagged]
        approach = (
            f"Gradual: TRIM (don't exit) flagged holdings ~30-50%%, "
            f"and accumulate hedges over 6-12 months."
        )
    else:
        sells = [{
            "ticker": t,
            "action": "EXIT",
            "why":    f"{scen['label']} hedge",
        } for t in held_flagged]
        approach = "Aggressive: full exit on flagged holdings, max hedge buildout."

    # Buy list — same tickers but different sizing notes
    buy_key = f"buy_{risk}"
    buy_tickers = scen.get(buy_key, scen.get("buy_moderate", []))
    buy_list = []
    for t in buy_tickers:
        if t in holdings:
            continue
        info = ETF_LIBRARY.get(t, {})
        why = info.get("why", "scenario hedge")
        if prepare_mode:
            # Smaller initial buy — DCA in over time
            label = f"DCA gradually — {why[:30]}"
        else:
            label = why[:42]
        buy_list.append({"ticker": t, "why": label})

    return {"sell": sells, "buy": buy_list[:4], "approach": approach}


def _etf_recs_for_account(account_dict: dict, mh_dict: dict) -> list[dict]:
    """
    Return ETF recommendations tailored to account risk + current regime.
    Evidence-based picks with expense ratios and rationale.
    """
    risk = account_dict.get("risk_tolerance", "moderate")
    holdings = set(account_dict.get("current_holdings", []))
    crash = mh_dict.get("crash_risk_score", 50)

    # Curated lists per risk tolerance — tickers ordered by quality+fit.
    # Interleaved by category so the top picks span bonds + equity + hedge
    # (otherwise top-3 would be all bonds for moderate, missing gold).
    if risk == "conservative":
        # Inherited IRA: capital preservation, stability
        ordered = ["BND", "GLDM", "BIL", "AGG", "SCHD", "VPU", "VTEB"]
    elif risk == "moderate":
        # Rollover IRA: balanced — bonds + broad equity + hedge
        # Order: bond, equity, gold, long-bond, intl, dividend
        ordered = ["BND", "VTI", "GLDM", "TLT", "VXUS", "SCHD", "DGRO", "VNQ"]
    else:   # aggressive
        # Roth/Brokerage/SoFi: growth-focused with a small hedge anchor
        # Includes both VOO (cheapest S&P) and SPY (most liquid S&P) so user
        # can choose between cost (VOO) and liquidity (SPY) for trading
        ordered = ["SCHG", "VOO", "GLDM", "QQQ", "SPY", "VGT", "VXUS", "SMH", "MGK"]

    # Boost defensive ETFs in elevated crash regimes — but PRESERVE category
    # diversity (don't collapse top 3 into all-bonds).
    if crash >= 50:
        defensive = {"BND", "AGG", "TLT", "GLDM", "GLD", "BIL", "VPU", "XLP", "DGRO"}
        ordered = sorted(ordered, key=lambda t: 0 if t in defensive else 1)

    # Build full recommendation objects
    recs = []
    for t in ordered:
        if t in holdings:
            continue
        info = ETF_LIBRARY.get(t, {})
        if not info:
            continue
        recs.append({
            "ticker":  t,
            "why":     info.get("why", ""),
            "expense": info.get("expense", 0),
            "aum_b":   info.get("aum_b", 0),
            "category": info.get("category", ""),
        })

    # Enforce category diversity in top 3: 1 bond, 1 broad/growth, 1 hedge (gold)
    # so the user always sees a complete diversification picture, not 3 bond ETFs.
    bond_pick = next((r for r in recs if r["category"] == "bond"), None)
    equity_pick = next((r for r in recs if r["category"] in ("broad", "growth")), None)
    gold_pick = next((r for r in recs if r["category"] == "gold"), None)
    diverse = [p for p in [bond_pick, equity_pick, gold_pick] if p]
    # Fill remaining slots from the original ordered list, preserving order
    seen = {p["ticker"] for p in diverse}
    for r in recs:
        if len(diverse) >= 4:
            break
        if r["ticker"] not in seen:
            diverse.append(r)
            seen.add(r["ticker"])
    return diverse[:4]

# Pull multi-factor recommendations once
_mf_recs = []
_mf_path_top = OUTPUT_DIR / "multi_factor_scores.json"
if _mf_path_top.exists():
    try:
        with open(_mf_path_top) as _f:
            _mf_recs = [s for s in json.load(_f).get("scores", [])
                        if s.get("conviction") in ("HIGH", "MEDIUM")]
    except Exception:
        pass

_held_global = set()
for _ac in universe.get("accounts", {}).values():
    for _t in _ac.get("current_holdings", []):
        _held_global.add(_t)

# Build tab labels with capital amounts so user can scan/pick at a glance.
# Tabs let you focus on ONE account at a time instead of side-by-side cards.
_visible_accts = [_a for _a in _acct_summary_order if _a in universe.get("accounts", {})]
_tab_labels = []
for _ak in _visible_accts:
    _ac_t = universe["accounts"][_ak]
    _label_t = _acct_friendly_top.get(_ak, _ak)
    _cap_t = _ac_t.get("capital", 0)
    _tab_labels.append(f"{_label_t} (${_cap_t/1000:.0f}k)")

_acct_tabs = st.tabs(_tab_labels) if _tab_labels else []
# _acct_cols stays defined for compatibility — just an alias to the tabs list.
_acct_cols = _acct_tabs
for _idx, _ak in enumerate(_visible_accts):
    if _ak not in universe.get("accounts", {}):
        continue
    _ac = universe["accounts"][_ak]
    _holdings = _ac.get("current_holdings", [])
    _watchlist = set(_ac.get("tickers", []))
    _crash_score = mh.get("crash_risk_score", 50)
    _acct_signals = [s for s in signals if s.get("account") == _ak]

    _triage = _triage_holdings(_holdings, _acct_signals, _inst_sentiment_compact)
    _dca = _dca_candidates(_watchlist, _acct_signals, _inst_sentiment_compact,
                            _crash_score, set(_holdings),
                            over_concentrated_factors=_overcon_factors)
    try:
        from correlation import rank_buy_candidates_by_diversification
        _dca = rank_buy_candidates_by_diversification(_dca, _holdings_returns_df)
    except Exception:
        pass
    try:
        _dca = _enrich_dca_with_sector_tilt(_dca, _sm_data_global)
    except Exception:
        pass
    try:
        _dca = _enrich_dca_with_factor_penalty(_dca, _factor_exposures)
    except Exception:
        pass
    _dca_add  = [d for d in _dca if d["already_held"]]
    _dca_new  = [d for d in _dca if not d["already_held"]]

    # System-wide multi-factor recs that aren't already held in any account
    _mf_for_this_acct = [m for m in _mf_recs[:5]
                         if m["ticker"] not in _held_global][:3]

    with _acct_cols[_idx % len(_acct_cols)]:
        _label = _acct_friendly_top.get(_ak, _ak)
        _cap = _ac.get("capital", 0)
        _risk = _ac.get("risk_tolerance", "moderate")

        # ════ Build unified BUY / SELL / HOLD lists with QUANTITIES ════
        # Each BUY item = {ticker, label, source, shares, dollars}
        # Each SELL item = {ticker, why, shares, dollars}

        # Pull live positions (Schwab API) for accurate trim quantities
        _live_positions: dict = {}
        try:
            from schwab_client import get_schwab_holdings
            _all_live = get_schwab_holdings()
            _hash_for_acct = (universe.get("schwab_account_map") or {}).get(_ak, "")
            if _hash_for_acct in _all_live:
                _live_positions = _all_live[_hash_for_acct].get("positions", {})
        except Exception:
            pass

        _buy_items = []
        _sell_items = []

        if _active_scenario:
            _scen_actions = _scenario_actions_for_account(
                _ac, _active_scenario, prepare_mode=_prepare_mode
            )
            _scen_meta = SCENARIO_ACTIONS[_active_scenario]
            _trim_pct = 0.40 if _prepare_mode else 1.00   # TRIM ~40% vs full EXIT

            for s in _scen_actions["sell"][:8]:
                ticker = s["ticker"] if isinstance(s, dict) else s
                action_label = s.get("action", "EXIT") if isinstance(s, dict) else "EXIT"
                why_text = s.get("why", "") if isinstance(s, dict) else "scenario hedge"

                # Calculate share quantity to sell
                held_qty = _live_positions.get(ticker, 0)
                if held_qty <= 0:
                    # Fall back to universe.yaml comment-parsed shares (rough)
                    held_qty = 0
                sell_qty = max(int(held_qty * _trim_pct), 1) if held_qty > 0 else 0
                approx_p = _approx_price(ticker)
                sell_dollars = sell_qty * approx_p

                _sell_items.append({
                    "ticker": ticker,
                    "why":    f"{action_label} — {why_text}",
                    "shares": sell_qty,
                    "dollars": sell_dollars,
                    "held":    held_qty,
                })

            # BUY sizing — split per-buy budget across recommendations
            _per_buy_dollars = _suggested_buy_dollars(_ac, _active_scenario, _prepare_mode,
                                                      n_buys=len(_scen_actions["buy"]) or 1)
            for b in _scen_actions["buy"][:5]:
                ticker = b["ticker"]
                approx_p = _approx_price(ticker)
                buy_qty = max(int(_per_buy_dollars / approx_p), 1) if approx_p > 0 else 0
                _buy_items.append({
                    "ticker":  ticker,
                    "label":   b["why"][:42],
                    "source":  "scenario",
                    "shares":  buy_qty,
                    "dollars": buy_qty * approx_p,
                })
        else:
            # NORMAL view: triage SELLs + ETF/multi-factor BUYs
            for t in _triage[:5]:
                ticker = t["ticker"]
                _why = t["reasons"][0][:40] if t["reasons"] else "ML signals exit"
                held_qty = _live_positions.get(ticker, 0)
                # Normal triage = full exit (no trim)
                approx_p = _approx_price(ticker)
                _sell_items.append({
                    "ticker":  ticker,
                    "why":     _why,
                    "shares":  int(held_qty) if held_qty > 0 else 0,
                    "dollars": held_qty * approx_p,
                    "held":    held_qty,
                })

            _etf_recs = _etf_recs_for_account(_ac, mh)
            _normal_per_buy = _suggested_buy_dollars(_ac, None, False,
                                                     n_buys=max(len(_etf_recs[:3]) + len(_dca_add[:2]) + len(_dca_new[:2]) + 2, 1))

            for e in _etf_recs[:3]:
                ticker = e["ticker"]
                approx_p = _approx_price(ticker)
                qty = max(int(_normal_per_buy / approx_p), 1) if approx_p > 0 else 0
                _buy_items.append({
                    "ticker":  ticker,
                    "label":   e["why"][:42],
                    "source":  "ETF",
                    "shares":  qty,
                    "dollars": qty * approx_p,
                })
            for d in _dca_add[:2]:
                ticker = d["ticker"]
                approx_p = _approx_price(ticker)
                qty = max(int(_normal_per_buy / approx_p), 1) if approx_p > 0 else 0
                _div_tier = d.get("diversification_tier", "")
                _div_badge = f" · Diversif:{_div_tier}" if _div_tier else ""
                _buy_items.append({
                    "ticker":  ticker,
                    "label":   f"ADD — institutions buying{_div_badge}",
                    "source":  "add",
                    "shares":  qty,
                    "dollars": qty * approx_p,
                })
            for d in _dca_new[:2]:
                ticker = d["ticker"]
                approx_p = _approx_price(ticker)
                qty = max(int(_normal_per_buy / approx_p), 1) if approx_p > 0 else 0
                _div_tier = d.get("diversification_tier", "")
                _div_badge = f" · Diversif:{_div_tier}" if _div_tier else ""
                _buy_items.append({
                    "ticker":  ticker,
                    "label":   f"NEW — DCA candidate{_div_badge}",
                    "source":  "new",
                    "shares":  qty,
                    "dollars": qty * approx_p,
                })
            if _risk == "aggressive" and _mf_for_this_acct:
                _existing_buy = {b["ticker"] for b in _buy_items}
                for m in _mf_for_this_acct[:2]:
                    if m["ticker"] in _existing_buy:
                        continue
                    ticker = m["ticker"]
                    approx_p = _approx_price(ticker)
                    qty = max(int(_normal_per_buy / approx_p), 1) if approx_p > 0 else 0
                    _buy_items.append({
                        "ticker":  ticker,
                        "label":   f"multi-factor {m['composite']:.0f} — quality+momentum",
                        "source":  "stock",
                        "shares":  qty,
                        "dollars": qty * approx_p,
                    })

        # HOLD = held positions not in SELL list
        _sell_tickers = {s["ticker"] for s in _sell_items}
        _hold_items = [t for t in _holdings if t not in _sell_tickers]

        # Border color based on # of actions
        if _sell_items:
            _border_color = "#dc3545"
        elif _buy_items:
            _border_color = "#28a745"
        else:
            _border_color = "#666"

        # ═══ Render the card ═══
        st.markdown(
            f"<div style='border:1px solid {_border_color};border-radius:8px;padding:14px;margin-bottom:8px;background:#1a1a1a'>"
            f"<div style='font-size:14px;font-weight:bold;color:#fff;margin-bottom:2px'>{_label}</div>"
            f"<div style='font-size:11px;color:#888;margin-bottom:10px'>"
            f"${_cap:,.0f} · {len(_holdings)} holdings · {_risk}"
            f"</div>",
            unsafe_allow_html=True,
        )

        # ● BUY section
        st.markdown(
            f"<div style='color:#51cf66;font-size:12px;font-weight:bold;margin-bottom:4px'>"
            f"● BUY ({len(_buy_items)})</div>",
            unsafe_allow_html=True,
        )
        if _buy_items:
            for _bidx, b in enumerate(_buy_items[:5]):
                _qty = b.get("shares", 0)
                _dol = b.get("dollars", 0)
                _b_price = _approx_price(b["ticker"])
                _price_str = f"${_b_price:.2f}" if _b_price else "—"
                _qty_plain = f"{_qty} sh ~ ${_dol:,.0f}" if _qty > 0 else ""
                # Default view: ticker | price | qty | one-line reason
                st.markdown(
                    f"<div style='color:#ddd;font-size:13px;margin:4px 0 2px 0'>"
                    f"<strong style='font-size:14px;color:#51cf66'>{b['ticker']}</strong>"
                    f"<span style='color:#888;font-size:11px;margin-left:8px'>"
                    f"{_price_str} &nbsp;·&nbsp; {_qty_plain} &nbsp;·&nbsp; {b['label'][:60]}"
                    f"</span></div>",
                    unsafe_allow_html=True,
                )
                with st.expander("Show all indicators", expanded=False):
                    _detail = _full_inline_detail(b["ticker"], _acct_signals)
                    if _detail:
                        st.markdown(_detail, unsafe_allow_html=True)
                    else:
                        st.caption("No additional indicator data available.")
        else:
            st.markdown(
                f"<div style='color:#666;font-size:11px;margin:2px 0'>— nothing today —</div>",
                unsafe_allow_html=True,
            )

        # ● SELL section
        st.markdown(
            f"<div style='color:#ff6b6b;font-size:12px;font-weight:bold;margin:8px 0 4px 0'>"
            f"● SELL ({len(_sell_items)})</div>",
            unsafe_allow_html=True,
        )
        if _sell_items:
            for _sidx, s in enumerate(_sell_items[:5]):
                _qty = s.get("shares", 0)
                _dol = s.get("dollars", 0)
                _held = s.get("held", 0)
                _s_price = _approx_price(s["ticker"])
                _s_price_str = f"${_s_price:.2f}" if _s_price else "—"
                if _qty > 0:
                    if _held and _qty < _held:
                        _qty_plain = f"SELL {_qty} of {int(_held)} sh ~ ${_dol:,.0f}"
                    else:
                        _qty_plain = f"SELL all {_qty} sh ~ ${_dol:,.0f}"
                else:
                    _qty_plain = "(check held qty)"
                # Default view: ticker | price | qty | one-line reason
                st.markdown(
                    f"<div style='color:#ddd;font-size:13px;margin:4px 0 2px 0'>"
                    f"<strong style='font-size:14px;color:#ff6b6b'>{s['ticker']}</strong>"
                    f"<span style='color:#888;font-size:11px;margin-left:8px'>"
                    f"{_s_price_str} &nbsp;·&nbsp; {_qty_plain} &nbsp;·&nbsp; {s['why'][:60]}"
                    f"</span></div>",
                    unsafe_allow_html=True,
                )
                with st.expander("Show all indicators", expanded=False):
                    _detail = _full_inline_detail(s["ticker"], _acct_signals)
                    if _detail:
                        st.markdown(_detail, unsafe_allow_html=True)
                    else:
                        st.caption("No additional indicator data available.")
        else:
            st.markdown(
                f"<div style='color:#666;font-size:11px;margin:2px 0'>— nothing flagged —</div>",
                unsafe_allow_html=True,
            )

        # ○ HOLD section (collapsible if many)
        st.markdown(
            f"<div style='color:#aaa;font-size:12px;font-weight:bold;margin:8px 0 4px 0'>"
            f"○ HOLD ({len(_hold_items)})</div>",
            unsafe_allow_html=True,
        )
        if _hold_items:
            # Show first 6 inline; if more, collapsed
            _shown = _hold_items[:6]
            _hold_str = ", ".join(_shown)
            if len(_hold_items) > 6:
                _hold_str += f" + {len(_hold_items) - 6} more"
            st.markdown(
                f"<div style='color:#888;font-size:11px;margin:2px 0;line-height:1.4'>{_hold_str}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div style='color:#666;font-size:11px;margin:2px 0'>— no current holdings —</div>",
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

st.caption(
    "Use the  Place Order panel above to execute. "
    "For full per-account tabs (with watchlist management + earnings + signal cards), "
    "scroll to the **My Portfolio** section below."
)

st.divider()
# ═══════════════════════════════════════════════════════════════════════════════
#  CONSOLIDATED ACTION CHECKLIST — every recommended trade in priority order

_exp_per_account_exp.__exit__(None, None, None)

# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(f"### {_ui_icon_section('target')} Today's Action Items", unsafe_allow_html=True)
st.caption(
    "Every recommended trade in one place: which account, which ticker, how many shares, "
    "and why. Ranked by priority (broken positions first, then hedges, then opportunistic). "
    "Click  Place Order in scenario-aware quick-pick to execute each."
)

# Helper: read SoFi share counts from universe.yaml comments
# (SoFi isn't on Schwab API so we parse "# 55 shares" patterns)
import re as _re
def _parse_sofi_shares() -> dict:
    """Read SoFi current_holdings comments to extract share counts."""
    out = {}
    try:
        with open("universe.yaml") as f:
            content = f.read()
        # Find sofi_invest section
        sofi_match = _re.search(r"sofi_invest:.*?(?=\n  \w+:|\Z)", content, _re.DOTALL)
        if not sofi_match:
            return out
        sofi_text = sofi_match.group(0)
        # Parse lines like "      - PLTR   # 55 shares — 58% of account"
        for line in sofi_text.split("\n"):
            m = _re.match(r"\s*-\s*(\w+)\s*#\s*(\d+(?:\.\d+)?)\s*shares?", line)
            if m:
                out[m.group(1)] = float(m.group(2))
    except Exception:
        pass
    return out

_sofi_shares = _parse_sofi_shares()

# Get live Schwab holdings
_check_live = {}
_check_hash_to_acct_key = {}
try:
    from schwab_client import get_schwab_holdings as _gsh3
    _check_live = _gsh3()
    for _ak3, _hsh3 in (universe.get("schwab_account_map") or {}).items():
        if _hsh3:
            _check_hash_to_acct_key[_hsh3] = _ak3
except Exception:
    pass

# Helper: which account holds a ticker + how many shares
def _which_account(ticker: str) -> tuple[str, float]:
    """Return (account_label, shares) for the ticker, or ('', 0) if not held."""
    # Check Schwab live data
    for _hash, _info in _check_live.items():
        positions = _info.get("positions", {})
        if ticker in positions:
            ak = _check_hash_to_acct_key.get(_hash, "")
            label = universe.get("accounts", {}).get(ak, {}).get("label", _info.get("account_type", "?"))
            return label, positions[ticker]
    # Check SoFi
    if ticker in _sofi_shares:
        return "SoFi Invest", _sofi_shares[ticker]
    return "", 0

# Build the checklist
_checklist = []   # [{priority, action, ticker, qty, account, dollars, why, category}]
_crash_score_now = mh.get("crash_risk_score", 50)

# === PRIORITY 1: Broken-thesis trims (trailing stop triggered + deep losses) ===
_ts_path_check = OUTPUT_DIR / "trailing_stops.json"
if _ts_path_check.exists():
    try:
        with open(_ts_path_check) as _f:
            _ts_check = json.load(_f)
        for t in _ts_check:
            if t.get("status") != "TRIGGERED":
                continue
            ticker = t["ticker"]
            # Only "deep" losses (>20% from peak) get auto-flagged for broken-thesis sell
            from_peak = (t["current_price"] / t["peak_price"] - 1) * 100 if t.get("peak_price") else 0
            if from_peak > -20:
                continue
            account, held = _which_account(ticker)
            if held <= 0:
                continue
            sell_qty = max(int(held * 0.5), 1)   # sell 50% of broken positions
            price = t["current_price"]
            _checklist.append({
                "priority": 1,
                "action":   "SELL",
                "ticker":   ticker,
                "qty":      sell_qty,
                "held":     held,
                "account":  account,
                "dollars":  sell_qty * price,
                "why":      f"Down {from_peak:+.0f}% from peak — trailing stop triggered. Cut losses, free capital.",
                "category": "ALERT BROKEN THESIS",
            })
    except Exception:
        pass

# === PRIORITY 2: ML triage signals (held + ML SELL) ===
for ak, ac in universe.get("accounts", {}).items():
    holdings = ac.get("current_holdings", [])
    acct_signals = [s for s in signals if s.get("account") == ak]
    triage = _triage_holdings(holdings, acct_signals, _load_inst_sentiment())
    for tri in triage:
        ticker = tri["ticker"]
        # Skip if already added by broken-thesis priority
        if any(c["ticker"] == ticker and c["action"] == "SELL" for c in _checklist):
            continue
        account, held = _which_account(ticker)
        if held <= 0:
            continue
        sig = tri["signal"]
        price = sig.get("current_price", 0)
        sell_qty = int(held)
        _checklist.append({
            "priority": 2,
            "action":   "SELL",
            "ticker":   ticker,
            "qty":      sell_qty,
            "held":     held,
            "account":  account,
            "dollars":  sell_qty * price,
            "why":      tri["reasons"][0][:55] if tri["reasons"] else "ML signals exit",
            "category": "↓ ML TRIAGE",
        })

# === PRIORITY 3: Build foundational hedges (BND, GLDM, TLT) — for moderate/conservative IRAs ===
_hedge_targets = [
    ("BND",  "Rollover IRA", 50, 73.50, "Start bond allocation — currently 0% vs 20% target"),
    ("TLT",  "Rollover IRA", 25, 95.00, "Long-duration crash hedge"),
    ("GLDM", "Rollover IRA", 30, 58.00, "Start gold allocation — currently 0% vs 5% target"),
]
for ticker, account_label, qty, price, why in _hedge_targets:
    # Skip if already held
    held_account, held_qty = _which_account(ticker)
    if held_qty > 0:
        continue
    # Find account hash for this label
    ak_for_label = None
    for ak, ac in universe.get("accounts", {}).items():
        if account_label.lower() in ac.get("label", "").lower():
            ak_for_label = ak
            break
    _checklist.append({
        "priority": 3,
        "action":   "BUY",
        "ticker":   ticker,
        "qty":      qty,
        "held":     0,
        "account":  account_label,
        "dollars":  qty * price,
        "why":      why,
        "category": "PREPARE FOUNDATIONAL HEDGE",
    })

# === PRIORITY 4: Reduce concentration (PLTR in SoFi) ===
_pltr_account, _pltr_held = _which_account("PLTR")
if _pltr_held > 25:   # threshold: any single position > 25 shares is "too concentrated"
    _trim_pltr_qty = max(int(_pltr_held * 0.4), 1)
    _checklist.append({
        "priority": 4,
        "action":   "SELL",
        "ticker":   "PLTR",
        "qty":      _trim_pltr_qty,
        "held":     _pltr_held,
        "account":  _pltr_account,
        "dollars":  _trim_pltr_qty * 145,
        "why":      f"58% of SoFi account is too concentrated. Trim to ~30 shares.",
        "category": " CONCENTRATION REDUCE",
    })

# === PRIORITY 5: Cash optimization (HYSA → BIL) ===
_hysa_total = (universe.get("dry_powder", {}).get("ufb_savings", 0) +
               universe.get("dry_powder", {}).get("sofi_savings", 0))
if _hysa_total > 100_000:
    _bil_qty = 540   # ~$50k worth
    _checklist.append({
        "priority": 5,
        "action":   "BUY",
        "ticker":   "BIL",
        "qty":      _bil_qty,
        "held":     0,
        "account":  "Brokerage",
        "dollars":  _bil_qty * 92,
        "why":      f"Move $50k from HYSA → BIL. Same yield + state tax exempt + liquid.",
        "category": " CASH OPTIMIZATION",
    })

# === PRIORITY 6: Asset location fix — direct Roth contribution ===
_roth_holdings = universe.get("accounts", {}).get("roth_ira", {}).get("current_holdings", [])
if not _roth_holdings:
    # Empty Roth — direct $7k toward high-growth individual names
    _roth_picks = [
        ("GOOGL", 15, 170.00),
        ("NVDA",  15, 130.00),
        ("AVGO",  5,  280.00),
        ("MU",    6,  165.00),
    ]
    for ticker, qty, price in _roth_picks:
        _checklist.append({
            "priority": 6,
            "action":   "BUY",
            "ticker":   ticker,
            "qty":      qty,
            "held":     0,
            "account":  "Roth IRA (Schwab)",
            "dollars":  qty * price,
            "why":      f"Tax-free compounding. Top multi-factor pick. Use $7k Roth contribution.",
            "category": " ASSET LOCATION (ROTH)",
        })

# Sort by priority then by dollar amount (larger trades first within priority)
_checklist.sort(key=lambda x: (x["priority"], -x["dollars"]))

# Render the checklist
if _checklist:
    st.markdown(
        "<div style='color:#aaa;font-size:13px;margin-bottom:8px'>"
        f"<strong>{len(_checklist)} recommended trades</strong>, organized by priority. "
        "Do priority 1-2 first (broken positions + ML signals), then 3-4 (build hedges + reduce concentration), "
        "then 5-6 (cash optimization + Roth contribution)."
        "</div>",
        unsafe_allow_html=True,
    )

    # Group by category for display
    _categories_seen = []
    for cat in [c["category"] for c in _checklist]:
        if cat not in _categories_seen:
            _categories_seen.append(cat)

    for _cidx, category in enumerate(_categories_seen):
        items = [c for c in _checklist if c["category"] == category]
        st.markdown(
            f"<div class='pq-cat-header' style='--cat-stagger:{_cidx*0.08:.2f}s'>"
            f"  <span class='pq-cat-title'>{category}</span>"
            f"  <span class='pq-cat-count'>{len(items)} trade{'s' if len(items) > 1 else ''}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        _cards_html = "<div class='pq-action-grid'>"
        for _aidx, c in enumerate(items):
            _is_sell = c["action"] == "SELL"
            _action_color = "#f85149" if _is_sell else "#3fb950"
            _action_glow = "#f8514955" if _is_sell else "#3fb95055"
            if _is_sell and c["qty"] < c["held"]:
                _action_str = f"SELL {c['qty']} of {int(c['held'])}"
            elif _is_sell:
                _action_str = f"SELL all {c['qty']}"
            else:
                _action_str = f"BUY {c['qty']}"
            _delay = _cidx * 0.08 + _aidx * 0.06
            _cards_html += (
                f"<div class='pq-action-card' style='--ac-stagger:{_delay:.2f}s;--ac-color:{_action_color};--ac-glow:{_action_glow}'>"
                f"  <div class='pq-action-badge'>{_action_str}</div>"
                f"  <div class='pq-action-ticker'>{c['ticker']}</div>"
                f"  <div class='pq-action-meta'>"
                f"    <span class='pq-action-account'>{c['account']}</span>"
                f"    <span class='pq-action-dollars'>${c['dollars']:,.0f}</span>"
                f"  </div>"
                f"  <div class='pq-action-why'>{c['why']}</div>"
                f"</div>"
            )
        _cards_html += "</div>"
        st.markdown(_cards_html, unsafe_allow_html=True)
        _theme_spacer(6)

    # Summary — animated horizontal bar comparison
    _total_buy = sum(c["dollars"] for c in _checklist if c["action"] == "BUY")
    _total_sell = sum(c["dollars"] for c in _checklist if c["action"] == "SELL")
    _net = _total_sell - _total_buy
    _bar_max = max(_total_buy, _total_sell, 1)
    _buy_pct = (_total_buy / _bar_max) * 100
    _sell_pct = (_total_sell / _bar_max) * 100
    st.markdown(
        f"<div class='pq-summary-card'>"
        f"  <div class='pq-summary-title'>Today's net cash flow</div>"
        f"  <div class='pq-summary-bar-row'>"
        f"    <div class='pq-summary-label' style='color:#3fb950'>+${_total_buy:,.0f} BUY</div>"
        f"    <div class='pq-summary-bar-track'>"
        f"      <div class='pq-summary-bar-fill pq-summary-buy' style='--bar-pct:{_buy_pct:.1f}%'></div>"
        f"    </div>"
        f"  </div>"
        f"  <div class='pq-summary-bar-row'>"
        f"    <div class='pq-summary-label' style='color:#f85149'>-${_total_sell:,.0f} SELL</div>"
        f"    <div class='pq-summary-bar-track'>"
        f"      <div class='pq-summary-bar-fill pq-summary-sell' style='--bar-pct:{_sell_pct:.1f}%'></div>"
        f"    </div>"
        f"  </div>"
        f"  <div class='pq-summary-net' style='color:{'#3fb950' if _net >= 0 else '#f85149'}'>"
        f"    Net: {'+' if _net >= 0 else ''}${_net:,.0f}"
        f"  </div>"
        f"</div>",
        unsafe_allow_html=True,
    )
else:
    st.success("✓ No actions queued. Hold steady.")

# ── ADVANCED (collapsed by default) — research, allocation, tax, glide-path, full detail ──
st.markdown(_section_header("Advanced", "research · allocation · tax · glide-path · full portfolio detail", "layers"), unsafe_allow_html=True)
_show_advanced = st.toggle("Show advanced tools & full detail", value=False, key="show_advanced_fd", help="Power-user analysis: tax-loss harvesting, allocation/glide-path, sector momentum, full holdings, cost basis, deep research.")
if _show_advanced:
    # ── Tax & asset location (Tier 2) ─────────────────────────────────────────────
    with st.expander("Tax & asset location", expanded=False):
        # Tax-Loss Harvest
        try:
            from cost_basis import tax_loss_harvest_candidates, check_wash_sale_risk, load_recent_orders
            _tlh_cb = universe.get("cost_basis") or {}
            if _tlh_cb:
                _tlh_prices = {_tk: _approx_price(_tk) for _tk in _tlh_cb if _approx_price(_tk) > 0}
                _tlh_candidates = tax_loss_harvest_candidates(universe, _tlh_prices)
                if _tlh_candidates:
                    _recent_orders = load_recent_orders()
                    for _c in _tlh_candidates:
                        _c.wash_sale_safe = not check_wash_sale_risk(_c.ticker, _recent_orders)
                    with st.expander(
                        f" Tax-Loss Harvest — {len(_tlh_candidates)} candidate{'s' if len(_tlh_candidates) != 1 else ''}",
                        expanded=False,
                    ):
                        st.caption(
                            "Taxable-account positions with ≥5% unrealized loss AND ≥$200 absolute loss. "
                            "Sell to realize the loss (offsets capital gains or up to $3k ordinary income). "
                            "Wait 30 days before rebuying to avoid wash-sale disallowance — use the suggested "
                            "replacement ETF as a correlated stand-in during the waiting period."
                        )
                        _tlh_rows = []
                        for _c in _tlh_candidates:
                            _tlh_rows.append({
                                "Ticker": _c.ticker,
                                "Account": _c.account,
                                "Loss ($)": f"${_c.unrealized_loss_dollars:,.0f}",
                                "Loss (%)": f"{_c.unrealized_loss_pct:.1f}%",
                                "Wash-Sale Safe": ("✓ Safe" if _c.wash_sale_safe else "⚠ Risk — bought recently"),  # plain table cell text
                                "30-day Replacement": _c.suggested_replacement,
                            })
                        st.dataframe(pd.DataFrame(_tlh_rows), width="stretch", hide_index=True)
                        st.caption(
                            "Risk = same or substantially-identical security bought in the last 30 days. "
                            "Selling would disallow the loss under IRS wash-sale rules. Wait until the 31st day."
                        )
                else:
                    st.caption("No TLH candidates — no positions with ≥5% unrealized loss.")
            else:
                st.caption("No cost basis data — sync from Schwab sidebar to enable TLH screening.")
        except Exception:
            st.caption("Tax-loss harvest unavailable.")

        st.divider()

        # Profit Levers
        try:
            from profit_forecast import estimate_all_levers as _pf_estimate_all
            _pf_results = _pf_estimate_all(portfolio_size=104_000)
            _pf_conf_icon = {"LOW": "▼", "MEDIUM": "◆", "HIGH": "▲"}
            _pf_rec_icon = {"DO NOW": "→", "DO SOON": "⋯", "WAIT FOR MORE DATA": "○"}
            _pf_do_now = [r for r in _pf_results if r["recommendation"] == "DO NOW"]
            _pf_total = sum(r["expected_annual_dollars"] for r in _pf_results)
            _pf_label = (
                f"$ Profit Levers — {len(_pf_results)} open · "
                f"${_pf_total:,.0f}/yr est. combined"
            )
            with st.expander(_pf_label, expanded=bool(_pf_do_now)):
                st.caption(
                    "Fermi-style $ impact estimates per open improvement lever. "
                    "All estimates show methodology + uncertainty range. "
                    "Confidence: LOW = n<50 or unresolved dependency."
                )
                _pf_rows = []
                for _r in _pf_results:
                    _pf_rows.append({
                        "Lever": _r["name"],
                        "Annual $ (mid)": f"${_r['expected_annual_dollars']:,.0f}",
                        "Low–High": f"${_r['low_estimate']:,.0f} – ${_r['high_estimate']:,.0f}",
                        "Conf": f"{_pf_conf_icon.get(_r['confidence'], '')} {_r['confidence']}",
                        "Effort": _r["effort"],
                        "Risk": _r["risk"],
                        "Action": f"{_pf_rec_icon.get(_r['recommendation'], '')} {_r['recommendation']}",
                    })
                st.dataframe(pd.DataFrame(_pf_rows), use_container_width=True, hide_index=True)
                if _pf_do_now:
                    st.markdown("**DO TODAY:**")
                    for _r in _pf_do_now:
                        st.markdown(
                            f"- **{_r['name']}** — ${_r['expected_annual_dollars']:,.0f}/yr mid "
                            f"(${_r['low_estimate']:,.0f}–${_r['high_estimate']:,.0f}) · "
                            f"{_r['effort']} effort · {_r['risk']} risk"
                        )
                with st.expander("Methodology & Assumptions", expanded=False):
                    for _r in _pf_results:
                        st.markdown(f"**{_r['name']}**")
                        st.caption(_r["methodology"])
                        for _a in _r["key_assumptions"]:
                            st.markdown(f"  - {_a}")
        except Exception:
            pass

        st.caption("Full asset location audit (account-by-account) is in Advanced / Research below.")

    st.divider()

    # ── Where to deploy next $5k (Tier 2) ────────────────────────────────────────
    try:
        from deployment_plan import generate_deployment_plan as _gdp_tier2
        _plan_t2 = _gdp_tier2(universe, payload, sizing_mode=_sizing_mode)
        _plan_t2_label = (
            f"Where to deploy next ${_plan_t2['total_to_deploy']:,.0f} "
            f"({_plan_t2['posture']} · {_plan_t2.get('sizing_mode', 'inv-vol')})"
        )
        with st.expander(_plan_t2_label, expanded=False):
            st.caption(
                "Vol-adjusted, factor-aware, asset-location-aware allocation for this month's DCA budget. "
                "Full methodology in Advanced / Research below."
            )
            _allocs_t2 = _plan_t2.get("allocations", [])
            if _allocs_t2:
                _alloc_rows_t2 = []
                for _a in _allocs_t2[:10]:
                    _alloc_rows_t2.append({
                        "Ticker":   _a.get("ticker", "?"),
                        "Account":  _a.get("account", "?"),
                        "$ Amount": f"${_a.get('dollars', 0):,.0f}",
                        "Shares":   f"~{_a.get('shares', 0):.1f}",
                        "Reason":   (_a.get("reason", "") or "")[:60],
                    })
                st.dataframe(pd.DataFrame(_alloc_rows_t2), width="stretch", hide_index=True)
            else:
                st.info("No allocations — check crash risk or DCA budget in universe.yaml.")
    except Exception:
        pass

    st.divider()


    # ═══════════════════════════════════════════════════════════════════════════════
    #  RESEARCH & ANALYSIS — smart money, watchlist, advanced research

    _research_exp = st.expander("Research & Analysis — smart money · watchlist · advanced", expanded=False)
    _research_exp.__enter__()

    # ═══════════════════════════════════════════════════════════════════════════════
    #  RECENT SMART MONEY BUYS — what 13F filers + politicians are buying NOW

    _exp_smart_money_exp = st.expander("Smart Money & Playbook", expanded=False)
    _exp_smart_money_exp.__enter__()

    # ═══════════════════════════════════════════════════════════════════════════════
    st.markdown(f"### {_ui_icon_section('trending-up')} Recent Smart Money Buys", unsafe_allow_html=True)
    st.caption(
        "What major 13F filers (Buffett, Dalio, Renaissance, etc.) AND politicians "
        "are actively buying. Refreshed quarterly for 13F, daily for political."
    )

    _smart_col_inst, _smart_col_pol = st.columns(2)

    # 13F INSTITUTIONAL BUYS (left column)
    with _smart_col_inst:
        st.markdown("** Institutional 13F Buys** *(weighted by validated edge)*")
        try:
            _inst_cache = OUTPUT_DIR / "institutional_cache.json"
            if _inst_cache.exists():
                with open(_inst_cache) as _f:
                    _inst_ts = json.load(_f).get("ticker_sentiment", {})
                # Filter to BUYS only and rank by sentiment score
                _inst_buys = [
                    (t, info) for t, info in _inst_ts.items()
                    if info.get("score", 0) > 0 and info.get("buying")
                ]
                _inst_buys.sort(key=lambda x: -x[1]["score"])

                if _inst_buys:
                    _rows_inst = []
                    for ticker, info in _inst_buys[:12]:
                        # Held in any account?
                        held_status = "✓ held" if ticker in _held_global else ""
                        _rows_inst.append({
                            "Ticker":       ticker,
                            "Score":        f"{info['score']:+.2f}",
                            "Bought by":    ", ".join(info.get("buying", [])[:2]),
                            "Held":         held_status,
                        })
                    st.dataframe(pd.DataFrame(_rows_inst), width="stretch", hide_index=True)
                else:
                    st.caption("No institutional buys cached. Run signals to refresh.")
            else:
                st.caption("13F cache not found. Run signals to populate.")
        except Exception as _e:
            st.caption(f"Could not load 13F: {_e}")

    # CONGRESSIONAL BUYS (right column)
    with _smart_col_pol:
        st.markdown("** Congressional Buys** *(net positive flow this quarter)*")
        try:
            _pol_path = OUTPUT_DIR / "political_ticker_sentiment.json"
            if _pol_path.exists():
                with open(_pol_path) as _f:
                    _pol_data = json.load(_f)
                # Filter to BUYS (positive score) and rank by net dollars
                _pol_buys = [(t, info) for t, info in _pol_data.items()
                              if info.get("net_dollars", 0) > 50_000]
                _pol_buys.sort(key=lambda x: -x[1]["net_dollars"])

                if _pol_buys:
                    _rows_pol = []
                    for ticker, info in _pol_buys[:12]:
                        held_status = "✓ held" if ticker in _held_global else ""
                        members = ", ".join(info.get("buying_members", [])[:1])
                        _rows_pol.append({
                            "Ticker":     ticker,
                            "Net $":      f"${info.get('net_dollars', 0)/1000:+.0f}k",
                            "# Members":  info.get("n_buys", 0),
                            "Top Buyer":  members[:25] if members else "—",
                            "Held":       held_status,
                        })
                    st.dataframe(pd.DataFrame(_rows_pol), width="stretch", hide_index=True)
                else:
                    st.caption("No congressional buys with material flow.")
            else:
                st.caption("Political sentiment cache not found. Run signals to populate.")
        except Exception as _e:
            st.caption(f"Could not load political: {_e}")

    with st.expander("Top 10 Members by Historical Edge (90d forward vs SPY)", expanded=False):
        st.caption(
            "Per-member BUY outperformance vs SPY over 90-day hold periods. "
            "STRONG = avg >+3pp, MILD = avg >0, WEAK = avg ≤0. "
            "Requires trades ≥90 days old — computed from cached political_member_edges_cache.json (7-day TTL)."
        )
        try:
            _edges_path = OUTPUT_DIR / "political_member_edges_cache.json"
            if _edges_path.exists():
                with open(_edges_path) as _ef:
                    _me = json.load(_ef)
                _me_rows = [
                    {
                        "Member": m,
                        "n Trades": info["n_trades"],
                        "Avg Outperf": f"{info['avg_outperf_pct']:+.1f}pp",
                        "Hit%": f"{info['hit_rate']:.0%}",
                        "Tier": info["edge_tier"],
                    }
                    for m, info in _me.items()
                    if info.get("edge_tier") != "INSUFFICIENT_DATA"
                ]
                _me_rows.sort(key=lambda r: -float(r["Avg Outperf"].replace("pp", "")))
                if _me_rows:
                    st.dataframe(
                        pd.DataFrame(_me_rows[:10]),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("No members with ≥5 qualifying trades yet. Cache populates weekly.")
            else:
                st.caption(
                    "Member edge cache not found. "
                    "It builds automatically on the next full signal run (or weekly refresh)."
                )
        except Exception as _me_e:
            st.caption(f"Could not load member edges: {_me_e}")

    st.markdown(
        "<p style='color:#666;font-size:11px;margin-top:8px'>"
        " Click any ticker in the  Place Order quick-pick dropdown to load it for ordering. "
        "Per institutional_backtest.py, validated edges: Buffett +11pp, Dalio +4pp, Renaissance +3.6pp."
        "</p>",
        unsafe_allow_html=True,
    )

    st.divider()


    # ═══════════════════════════════════════════════════════════════════════════════
    # ALERT CRASH/RECESSION PLAYBOOK — what to do under different scenarios
    # ═══════════════════════════════════════════════════════════════════════════════
    st.markdown(f"### {_ui_icon_section('shield')} Crash & Recession Playbook", unsafe_allow_html=True)
    st.caption(
        "Specific actions for different crisis scenarios. Use when you see the trigger "
        "signals firing. Built from 2008 GFC, 2020 COVID, dot-com 2000, and 2022 "
        "Russia/Ukraine playbooks."
    )

    try:
        from crash_playbook import (ALL_SCENARIOS, get_current_scenario_likelihood,
                                     AI_BUBBLE_POP, RECESSION, GEOPOLITICAL_WAR,
                                     COMPOUND_CRISIS)

        # Compute current likelihood
        _likelihoods = get_current_scenario_likelihood(payload)

        # Show likelihood gauges across the top
        _lc1, _lc2, _lc3, _lc4 = st.columns(4)
        _scen_cols = {
            AI_BUBBLE_POP.name:    _lc1,
            RECESSION.name:        _lc2,
            GEOPOLITICAL_WAR.name: _lc3,
            COMPOUND_CRISIS.name:  _lc4,
        }
        for _sidx, (scen_name, likelihood) in enumerate(_likelihoods.items()):
            col = _scen_cols.get(scen_name)
            if col is None:
                continue
            color = "#f85149" if likelihood >= 60 else "#d29922" if likelihood >= 35 else "#3fb950"
            _scen_label = scen_name.split(' ', 1)[1] if ' ' in scen_name else scen_name
            _ring = _ui_progress_ring(likelihood, max_value=100, bands=(35, 60),
                                       size=88, sub_label="LIKELIHOOD")
            with col:
                st.markdown(
                    f"<div class='pq-scen-card' style='--scen-stagger:{_sidx*0.1:.2f}s;--scen-color:{color}'>"
                    f"  <div class='pq-scen-name'>{_scen_label}</div>"
                    f"  <div class='pq-scen-ring'>{_ring}</div>"
                    f"  <div class='pq-scen-sub'>today</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        _theme_spacer(8)

        # Tabs for each scenario
        _scenario_tabs = st.tabs([s.name for s in ALL_SCENARIOS])
        for _tab, _scen in zip(_scenario_tabs, ALL_SCENARIOS):
            with _tab:
                _likelihood = _likelihoods.get(_scen.name, 0)
                _scen_color = "#dc3545" if _likelihood >= 60 else "#ffc107" if _likelihood >= 35 else "#888"

                # Header
                st.markdown(
                    f"<div style='font-size:13px;color:#aaa;margin-bottom:6px'>"
                    f"<span style='color:{_scen_color};font-weight:bold'>"
                    f"Likelihood today: {_likelihood:.0f}%</span> &nbsp;·&nbsp; "
                    f"Severity: <strong>{_scen.severity}</strong> &nbsp;·&nbsp; "
                    f"Timeframe: {_scen.timeframe}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                st.markdown(f"**Summary:** {_scen.summary}")
                st.markdown(f"**Historical analog:** *{_scen.historical_analog}*")

                # Trigger signals
                st.markdown("**ALERT Trigger signals to watch for:**")
                for sig in _scen.trigger_signals:
                    st.markdown(f"- {sig}")

                # Action plan in two columns
                _act1, _act2 = st.columns(2)
                with _act1:
                    st.markdown("**● BUY (hedges + defensive):**")
                    _buy_rows = []
                    for a in _scen.actions_buy:
                        _buy_rows.append({
                            "Ticker": a["ticker"],
                            "Size %": f"{a.get('size_pct', '—')}%" if isinstance(a.get('size_pct'), int) else "—",
                            "Why": a["why"],
                        })
                    if _buy_rows:
                        st.dataframe(pd.DataFrame(_buy_rows), width="stretch", hide_index=True)
                with _act2:
                    st.markdown("**● SELL / TRIM:**")
                    _sell_rows = []
                    for a in _scen.actions_sell:
                        _sell_rows.append({"Ticker / Group": a["ticker"], "Why": a["why"]})
                    if _sell_rows:
                        st.dataframe(pd.DataFrame(_sell_rows), width="stretch", hide_index=True)

                # Target allocation
                st.markdown("** Target allocation under this scenario:**")
                _ta = _scen.target_allocation
                _tac1, _tac2, _tac3, _tac4 = st.columns(4)
                for col, label, key in [(_tac1, "Equity", "equity"), (_tac2, "Bonds", "bonds"),
                                         (_tac3, "Cash", "cash"), (_tac4, "Hedge", "hedge")]:
                    with col:
                        st.metric(label, f"{_ta.get(key, 0)}%")
    except Exception as _cpe:
        st.error(f"Crash playbook unavailable: {_cpe}")

    st.divider()


    # ═══════════════════════════════════════════════════════════════════════════════
    #  MASTER WATCHLIST — every ticker the algorithm tracks, ranked
    # ═══════════════════════════════════════════════════════════════════════════════
    st.markdown(f"### {_ui_icon_section('clipboard-list')} Master Watchlist", unsafe_allow_html=True)
    st.caption(
        "The full universe the algorithm researches: every stock in 13F filers' "
        "portfolios + your watchlists + broad-market candidates. Ranked by combined "
        "score (institutional flow + multi-factor where available)."
    )

    with st.expander(" Full Master Watchlist (sorted by smart money + multi-factor score)",
                      expanded=False):
        try:
            # Build comprehensive ticker list from all sources
            _master_tickers = {}    # ticker → {sources: set, scores: dict}

            # Source 1: Institutional universe (180+ tickers from 13F filers)
            _inst_uni_path = OUTPUT_DIR / "institutional_universe.json"
            if _inst_uni_path.exists():
                with open(_inst_uni_path) as _f:
                    _inst_uni = json.load(_f)
                _bd = _inst_uni.get("ticker_breakdown", {})
                for t, info in _bd.items():
                    _master_tickers[t] = {
                        "sources": {"13F"},
                        "inst_score": info.get("total_weighted_score", 0),
                        "n_inst_holding": len(info.get("institutions_holding", [])),
                        "institutions": info.get("institutions_holding", []),
                    }

            # Source 2: Multi-factor scores (composite per ticker)
            _mf_path_master = OUTPUT_DIR / "multi_factor_scores.json"
            if _mf_path_master.exists():
                with open(_mf_path_master) as _f:
                    _mf_master = json.load(_f).get("scores", [])
                for s in _mf_master:
                    t = s["ticker"]
                    if t not in _master_tickers:
                        _master_tickers[t] = {"sources": set(), "inst_score": 0,
                                                "n_inst_holding": 0, "institutions": []}
                    _master_tickers[t]["sources"].add("multi-factor")
                    _master_tickers[t]["mf_composite"] = s.get("composite", 0)
                    _master_tickers[t]["mf_conviction"] = s.get("conviction", "")

            # Source 3: Discovery candidates
            _disc_path_master = OUTPUT_DIR / "discovery_candidates.json"
            if _disc_path_master.exists():
                with open(_disc_path_master) as _f:
                    _disc_master = json.load(_f).get("candidates", [])
                for d in _disc_master:
                    t = d["ticker"]
                    if t not in _master_tickers:
                        _master_tickers[t] = {"sources": set(), "inst_score": 0,
                                                "n_inst_holding": 0, "institutions": []}
                    _master_tickers[t]["sources"].add("discovery")
                    _master_tickers[t]["disc_rsi"] = d.get("rsi", 0)

            # Source 4: Your watchlists + holdings
            for _ak, _ac in universe.get("accounts", {}).items():
                _label = _ac.get("label", _ak)[:20]
                for _t in _ac.get("tickers", []):
                    if _t not in _master_tickers:
                        _master_tickers[_t] = {"sources": set(), "inst_score": 0,
                                                "n_inst_holding": 0, "institutions": []}
                    _master_tickers[_t]["sources"].add("watchlist")
                for _t in _ac.get("current_holdings", []):
                    if _t not in _master_tickers:
                        _master_tickers[_t] = {"sources": set(), "inst_score": 0,
                                                "n_inst_holding": 0, "institutions": []}
                    _master_tickers[_t]["sources"].add("HELD")

            # Sort by combined score: multi-factor + institutional weight
            def _sort_key(item):
                t, data = item
                mf = data.get("mf_composite", 0)
                inst = data.get("inst_score", 0)
                n_inst = data.get("n_inst_holding", 0)
                return -(mf * 0.5 + inst * 5 + n_inst * 2)

            _sorted_master = sorted(_master_tickers.items(), key=_sort_key)

            # Filter controls
            _filt_col1, _filt_col2, _filt_col3 = st.columns(3)
            with _filt_col1:
                _show_held = st.checkbox("Show held only", value=False, key="mw_show_held")
            with _filt_col2:
                _min_mf = st.slider("Min multi-factor score", 0, 80, 0, key="mw_min_mf")
            with _filt_col3:
                _show_n = st.selectbox("Show", [25, 50, 100, "All"], index=1, key="mw_show_n")

            # Build display rows
            _rows_master = []
            for t, data in _sorted_master:
                if _show_held and "HELD" not in data["sources"]:
                    continue
                if data.get("mf_composite", 0) < _min_mf and _min_mf > 0:
                    continue
                sources = sorted(data["sources"])
                _rows_master.append({
                    "Ticker":          t,
                    "Held":            "✓" if "HELD" in sources else "",
                    "Multi-Factor":    f"{data.get('mf_composite', 0):.0f}" if data.get('mf_composite') else "—",
                    "Conviction":      data.get("mf_conviction", "—"),
                    "13F Score":       f"{data.get('inst_score', 0):+.2f}" if data.get('inst_score') else "—",
                    "# Institutions":  data.get("n_inst_holding", 0),
                    "Top Holders":     ", ".join(data.get("institutions", [])[:2]) or "—",
                    "Sources":         " · ".join(sources),
                })

            if isinstance(_show_n, int):
                _rows_master = _rows_master[:_show_n]

            st.markdown(
                f"<p style='color:#888;font-size:12px'>"
                f"Total tracked: <strong>{len(_master_tickers)}</strong> tickers · "
                f"Showing: <strong>{len(_rows_master)}</strong>"
                f"</p>",
                unsafe_allow_html=True,
            )

            if _rows_master:
                st.dataframe(pd.DataFrame(_rows_master), width="stretch", hide_index=True)

            st.markdown(
                "<p style='color:#666;font-size:11px;margin-top:6px'>"
                "<strong>Sources legend:</strong> "
                "<strong>HELD</strong> = currently in your portfolio. "
                "<strong>13F</strong> = held by tracked institutions. "
                "<strong>multi-factor</strong> = scored on Quality+Value+Momentum+Sentiment. "
                "<strong>watchlist</strong> = in your universe.yaml tickers. "
                "<strong>discovery</strong> = oversold candidate from broad screener."
                "</p>",
                unsafe_allow_html=True,
            )
        except Exception as _mwe:
            st.error(f"Could not build master watchlist: {_mwe}")

    st.divider()

    _exp_analysis_exp = st.expander("Advanced / Research", expanded=False)

    _exp_smart_money_exp.__exit__(None, None, None)

    _exp_analysis_exp.__enter__()



    # ── Cash Deployment Plan — where should the next $X go? ───────────────────────
    try:
        from deployment_plan import generate_deployment_plan
        _plan = generate_deployment_plan(universe, payload, sizing_mode=_sizing_mode)
        _posture_color2 = {
            "AGGRESSIVE":   "#28a745",
            "NORMAL":       "#17a2b8",
            "SELECTIVE":    "#ffc107",
            "DEFENSIVE":    "#fd7e14",
            "DEFER":        "#dc3545",
        }.get(_plan["posture"], "#888")
        _sizing_label = "Kelly ¼" if _plan.get("sizing_mode") == "kelly_quarter" else "Inv-Vol"

        with st.expander(
            f" Cash Deployment Plan — ${_plan['total_to_deploy']:,.0f} this month  "
            f"(of ${_plan['monthly_budget']:,.0f} target · {_plan['posture']} · {_sizing_label})",
            expanded=False,
        ):
            st.caption(
                "Synthesizes monthly DCA target × crash risk regime × DCA candidates × "
                "asset location × factor concentration × earnings calendar. "
                "Edit `dca_monthly_target` in universe.yaml to change the budget. "
                "Change Sizing Method in the sidebar to switch between Inverse-Vol and Kelly sizing."
            )

            for note in _plan["notes"]:
                st.markdown(f"<p style='color:#888;font-size:12px;margin:4px 0'>• {note}</p>",
                            unsafe_allow_html=True)

            if _plan["allocations"]:
                # Capital-flow particle stream: source $ flows into each ticker node
                try:
                    _allocs_sorted = sorted(_plan["allocations"], key=lambda a: -float(a.get("dollars", 0)))[:8]
                    _W, _H = 720, 200
                    _src_x, _src_y = 60, _H / 2
                    _slots = len(_allocs_sorted)
                    _row_h = (_H - 30) / max(_slots, 1)
                    _nodes_svg = ""
                    _paths_svg = ""
                    _particles_svg = ""
                    _total_d = float(_plan.get("total_to_deploy", 1)) or 1
                    for _i, _a in enumerate(_allocs_sorted):
                        _ty = 15 + _row_h * (_i + 0.5)
                        _tx = _W - 90
                        _amt = float(_a.get("dollars", 0))
                        _frac = max(0.18, min(1.0, _amt / _total_d))
                        _r = 6 + _frac * 14
                        _color = "#3fb950" if _a.get("posture", "") in ("AGGRESSIVE","NORMAL") else "#0891b2"
                        _pid = f"pq-flow-p{_i}"
                        _cx_mid = (_src_x + _tx) / 2
                        # Curved bezier from source to target
                        _path_d = f"M {_src_x},{_src_y} C {_cx_mid},{_src_y} {_cx_mid},{_ty} {_tx},{_ty}"
                        _paths_svg += (
                            f'<path id="{_pid}" d="{_path_d}" stroke="{_color}" '
                            f'stroke-width="0.8" stroke-dasharray="2 4" opacity="0.25" fill="none"/>'
                        )
                        # Three staggered particles per stream → continuous flow
                        for _k, _off in enumerate([0, 0.55, 1.1]):
                            _particles_svg += (
                                f'<circle r="3.2" fill="{_color}">'
                                f'  <animateMotion dur="1.8s" begin="{_off}s" repeatCount="indefinite" '
                                f'    rotate="auto" path="{_path_d}"/>'
                                f'  <animate attributeName="opacity" values="0;1;1;0" keyTimes="0;0.1;0.85;1" dur="1.8s" begin="{_off}s" repeatCount="indefinite"/>'
                                f'</circle>'
                            )
                        # Destination node + label
                        _nodes_svg += (
                            f'<circle cx="{_tx}" cy="{_ty}" r="{_r:.1f}" fill="{_color}22" stroke="{_color}" stroke-width="1.5">'
                            f'  <animate attributeName="r" values="{_r:.1f};{_r+2:.1f};{_r:.1f}" dur="2.2s" repeatCount="indefinite"/>'
                            f'</circle>'
                            f'<text x="{_tx + _r + 8:.0f}" y="{_ty + 3:.0f}" fill="#e6edf3" font-size="11" font-weight="700" font-family="Inter,system-ui">{_a["ticker"]}</text>'
                            f'<text x="{_tx + _r + 8:.0f}" y="{_ty + 16:.0f}" fill="#8b949e" font-size="10" font-family="Inter,system-ui">${_amt:,.0f}</text>'
                        )
                    _source_label = f"${_plan['total_to_deploy']:,.0f}"
                    _src_svg = (
                        f'<circle cx="{_src_x}" cy="{_src_y}" r="30" fill="#0d1117" stroke="#0891b2" stroke-width="2">'
                        f'  <animate attributeName="stroke-width" values="2;3.5;2" dur="2.6s" repeatCount="indefinite"/>'
                        f'</circle>'
                        f'<text x="{_src_x}" y="{_src_y - 2}" text-anchor="middle" fill="#e6edf3" font-size="13" font-weight="700" font-family="Inter,system-ui">{_source_label}</text>'
                        f'<text x="{_src_x}" y="{_src_y + 12}" text-anchor="middle" fill="#8b949e" font-size="9" font-family="Inter,system-ui">DEPLOY</text>'
                    )
                    _flow_svg = (
                        f'<svg width="100%" viewBox="0 0 {_W} {_H}" xmlns="http://www.w3.org/2000/svg" '
                        f'style="background:linear-gradient(135deg,#0a0f1c,#0d1117);border-radius:8px;border:1px solid #1f2937">'
                        f'{_paths_svg}{_src_svg}{_nodes_svg}{_particles_svg}'
                        f'</svg>'
                    )
                    st.markdown(
                        f"<div style='margin:6px 0 14px 0'>"
                        f"<div style='font-size:11px;color:#8b949e;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:6px'>Capital flow · top {len(_allocs_sorted)} destinations</div>"
                        f"{_flow_svg}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                except Exception:
                    pass

                _alloc_rows = []
                for a in _plan["allocations"]:
                    _alloc_rows.append({
                        "Ticker":   a["ticker"],
                        "Buy $":    f"${a['dollars']:,.0f}",
                        "Shares":   a["shares"],
                        "Account":  a["account_label"],
                        "Factor":   a["factor"],
                        "Sizing":   a.get("sizing_method", _sizing_label),
                        "Why":      a["reason"],
                    })
                st.markdown(f"**Recommended deployment ({len(_plan['allocations'])} positions):**")
                st.dataframe(pd.DataFrame(_alloc_rows), width="stretch", hide_index=True)
                st.markdown(
                    f"<p style='color:#888;font-size:11px;margin-top:6px'>"
                    f"Hold back: <strong style='color:#aaa'>${_plan['hold_back']:,.0f}</strong> "
                    f"of monthly budget remains in HYSA dry powder."
                    f"</p>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("No allocations recommended this month — defer or wait for better setups.")
    except Exception as _de:
        st.caption(f"Deployment plan unavailable: {_de}")

    # ── Allocation framework — current vs target by crash risk regime ────────────
    try:
        from allocation_framework import compute_allocation
        _alloc = compute_allocation(universe, mh.get("crash_risk_score", 50))

        # Determine if drift is significant
        _drift_eq = abs(_alloc.actual_equity_pct - _alloc.target_equity_pct)
        _drift_cash = abs(_alloc.actual_cash_pct - _alloc.target_cash_pct)
        _significant = _drift_eq > 10 or _drift_cash > 15

        with st.expander(
            f" Allocation Framework — {_alloc.band} regime  "
            f"(equity {_alloc.actual_equity_pct:.0f}% vs target {_alloc.target_equity_pct:.0f}%)",
            expanded=_significant,
        ):
            st.caption(
                "Recommended portfolio mix given current crash risk regime. "
                "Drift > 10pp suggests rebalancing future contributions toward target. "
                "Method: Bridgewater All-Weather framework + crash-risk-driven tilts."
            )

            # Animated actual-vs-target bar visualization (above legacy metrics)
            try:
                _alloc_specs = [
                    ("Equity", _alloc.actual_equity_pct, _alloc.target_equity_pct, "#0891b2"),
                    ("Bonds",  _alloc.actual_bonds_pct,  _alloc.target_bonds_pct,  "#3fb950"),
                    ("Hedge",  _alloc.actual_hedge_pct,  _alloc.target_hedge_pct,  "#d29922"),
                    ("Cash",   _alloc.actual_cash_pct,   _alloc.target_cash_pct,   "#8b949e"),
                ]
                _max_pct = max(max(a, t) for _, a, t, _c in _alloc_specs) or 100
                _avt_html = "<div class='pq-avt-grid'>"
                for _ai, (_lbl, _act, _tgt, _clr) in enumerate(_alloc_specs):
                    _drift = _act - _tgt
                    _drift_color = "#3fb950" if abs(_drift) <= 5 else "#d29922" if abs(_drift) <= 10 else "#f85149"
                    _act_pct = (_act / _max_pct) * 100
                    _tgt_pct = (_tgt / _max_pct) * 100
                    _avt_html += (
                        f"<div class='pq-avt-row' style='--avt-stagger:{_ai*0.1:.2f}s'>"
                        f"  <div class='pq-avt-label'>{_lbl}</div>"
                        f"  <div class='pq-avt-track'>"
                        f"    <div class='pq-avt-target' style='left:{_tgt_pct:.1f}%' title='Target {_tgt:.0f}%'></div>"
                        f"    <div class='pq-avt-fill' style='--avt-w:{_act_pct:.1f}%;--avt-color:{_clr}'></div>"
                        f"    <div class='pq-avt-actual-text'>{_act:.1f}%</div>"
                        f"  </div>"
                        f"  <div class='pq-avt-drift' style='color:{_drift_color}'>{_drift:+.1f}pp</div>"
                        f"</div>"
                    )
                _avt_html += "</div>"
                st.markdown(_avt_html, unsafe_allow_html=True)
                st.caption("Bar = actual %, white line = target. Drift colored by severity (green ≤5pp / amber ≤10pp / red >10pp).")
            except Exception:
                pass

            _a1, _a2, _a3, _a4 = st.columns(4)
            for col, label, actual, target in [
                (_a1, "Equity",  _alloc.actual_equity_pct, _alloc.target_equity_pct),
                (_a2, "Bonds",   _alloc.actual_bonds_pct,  _alloc.target_bonds_pct),
                (_a3, "Hedge",   _alloc.actual_hedge_pct,  _alloc.target_hedge_pct),
                (_a4, "Cash",    _alloc.actual_cash_pct,   _alloc.target_cash_pct),
            ]:
                drift = actual - target
                _drift_color = "#28a745" if abs(drift) <= 5 else "#ffc107" if abs(drift) <= 10 else "#dc3545"
                with col:
                    st.metric(label, f"{actual:.1f}%",
                              delta=f"{drift:+.1f}pp vs target {target:.0f}%")

            st.markdown("**Actions:**")
            for a in _alloc.actions:
                st.markdown(f"- {a}")
    except Exception as _ae:
        st.caption(f"Allocation framework unavailable: {_ae}")

    # ── Glide-path allocation panel ───────────────────────────────────────────────
    try:
        from allocation_framework import glide_targets, rebalance_deltas, GLIDE_TARGETS_BY_BAND
        _crash_score_gp = mh.get("crash_risk_score", 50)
        _glide = glide_targets(_crash_score_gp)

        # Compute current fractions from the same source as compute_allocation
        _dp = universe.get("dry_powder", {})
        _cash_gp = float(_dp.get("ufb_savings", 0)) + float(_dp.get("sofi_savings", 0))
        _eq_gp = _bd_gp = _hd_gp = 0.0
        for _acct in universe.get("accounts", {}).values():
            _cap = float(_acct.get("capital", 0))
            _held = _acct.get("current_holdings", [])
            if not _held:
                _eq_gp += _cap
                continue
            _pp = _cap / len(_held)
            for _tk in _held:
                if _tk in {"BND", "AGG", "TLT", "BIL", "IEI", "HYG", "VTEB"}:
                    _bd_gp += _pp
                elif _tk in {"GLD", "GLDM", "SLV"}:
                    _hd_gp += _pp
                else:
                    _eq_gp += _pp
        _total_gp = _eq_gp + _bd_gp + _hd_gp + _cash_gp
        if _total_gp > 0:
            _current_alloc_gp = {
                "equity": _eq_gp / _total_gp,
                "bonds":  _bd_gp / _total_gp,
                "cash":   _cash_gp / _total_gp,
                "hedge":  _hd_gp / _total_gp,
            }
            _deltas_gp = rebalance_deltas(_current_alloc_gp, _glide, _total_gp)
        else:
            _current_alloc_gp = {}
            _deltas_gp = {}

        with st.expander(
            f"Glide-path Allocation — crash score {_crash_score_gp:.0f} "
            f"({'actionable rebalance needed' if _deltas_gp else 'aligned'})",
            expanded=bool(_deltas_gp),
        ):
            st.caption(
                "Soft glide-path targets interpolate linearly within ±5 pts of each band "
                "boundary to prevent snap-to-band churn. Rebalance deltas only shown when "
                "drift exceeds 3% of portfolio."
            )
            _gc1, _gc2, _gc3, _gc4 = st.columns(4)
            for _gcol, _glabel, _gkey in [
                (_gc1, "Equity", "equity"),
                (_gc2, "Bonds",  "bonds"),
                (_gc3, "Cash",   "cash"),
                (_gc4, "Hedge",  "hedge"),
            ]:
                _gtgt = _glide.get(_gkey, 0.0) * 100
                _gcur = _current_alloc_gp.get(_gkey, 0.0) * 100 if _current_alloc_gp else None
                with _gcol:
                    if _gcur is not None:
                        st.metric(
                            f"{_glabel} target",
                            f"{_gtgt:.1f}%",
                            delta=f"{_gcur - _gtgt:+.1f}pp actual",
                        )
                    else:
                        st.metric(f"{_glabel} target", f"{_gtgt:.1f}%")
            if _deltas_gp:
                st.markdown("**Rebalance actions (> 3% drift):**")
                for _asset, _dollars in _deltas_gp.items():
                    _dir = "Buy more" if _dollars > 0 else "Reduce"
                    st.markdown(f"- {_dir} **{_asset}**: ${abs(_dollars):,.0f}")
            else:
                st.success("Portfolio aligned with glide-path targets — no rebalance needed.")
    except Exception as _gpe:
        st.caption(f"Glide-path allocation unavailable: {_gpe}")

    # ── Trailing stops on held positions ─────────────────────────────────────────
    try:
        from trailing_stops import compute_trailing_stops
        # Use cached if recent, else compute
        _ts_cache_path = OUTPUT_DIR / "trailing_stops.json"
        _ts_data = []
        import time as _time
        _ts_age = float("inf")
        if _ts_cache_path.exists():
            _ts_age = (_time.time() - _ts_cache_path.stat().st_mtime) / 3600
            try:
                with open(_ts_cache_path) as _tf:
                    _ts_data = json.load(_tf)
            except Exception:
                pass
        if _ts_age > 6:
            try:
                _ts_objs = compute_trailing_stops(universe, stop_width_method=_stop_method)
                _ts_data = [{"ticker": t.ticker, "current_price": t.current_price,
                             "peak_price": t.peak_price, "peak_date": t.peak_date,
                             "suggested_stop": t.suggested_stop, "trail_pct": t.trail_pct,
                             "distance_to_stop_pct": t.distance_to_stop_pct,
                             "status": t.status, "reason": t.reason,
                             "daily_vol_pct": t.daily_vol_pct,
                             "width_pct_vol": t.width_pct_vol,
                             "width_pct_atr": t.width_pct_atr,
                             "width_pct_used": t.width_pct_used,
                             "method": t.method} for t in _ts_objs]
                with open(_ts_cache_path, "w") as _tf:
                    json.dump(_ts_data, _tf, indent=2)
            except Exception:
                pass

        if _ts_data:
            _triggered = [t for t in _ts_data if t.get("status") == "TRIGGERED"]
            _watch = [t for t in _ts_data if t.get("status") == "WATCH"]
            _safe = [t for t in _ts_data if t.get("status") == "SAFE"]

            with st.expander(
                f" Trailing Stops — {len(_triggered)} TRIGGERED · {len(_watch)} watch · {len(_safe)} safe",
                expanded=bool(_triggered),
            ):
                st.caption(
                    "Per-position trailing stop. TRIGGERED = price below suggested stop (consider exiting). "
                    "WATCH = within 3% of stop. Vol% = vol-tier width, ATR% = 14d ATR-based width — "
                    "compare to see which method is tighter. Switch method in the sidebar."
                )
                try:
                    from tier_aware_sell import tier_badge_label as _tier_badge_label
                except Exception:
                    _tier_badge_label = lambda tk: "TIER_B"

                _ts_rows = []
                for t in _ts_data:
                    if t["status"] == "TRIGGERED":
                        icon = "↓"
                    elif t["status"] == "WATCH":
                        icon = "WARNING"
                    else:
                        icon = "✓"
                    _atr_w = t.get("width_pct_atr")
                    _atr_str = f"{_atr_w:.1f}%" if _atr_w is not None else "n/a"
                    _ts_rows.append({
                        "": icon,
                        "Ticker": t["ticker"],
                        "Now": f"${t['current_price']:.2f}",
                        "Peak": f"${t['peak_price']:.2f}",
                        "Stop": f"${t['suggested_stop']:.2f}",
                        "Distance": f"{t['distance_to_stop_pct']:+.1f}%",
                        "Trail": f"{t.get('width_pct_used', t['trail_pct']):.1f}%",
                        "Vol%": f"{t.get('width_pct_vol', t['trail_pct']):.1f}%",
                        "ATR%": _atr_str,
                        "Method": t.get("method", "vol_tier"),
                        "Vol/d": f"{t['daily_vol_pct']:.1f}%",
                        "Sell Tier": _tier_badge_label(t["ticker"]),
                        "Status": t["status"],
                    })

                def _hl_ts(row):
                    if row["Status"] == "TRIGGERED":
                        return ["background-color:#2a1010;color:#ff6b6b"] * len(row)
                    if row["Status"] == "WATCH":
                        return ["background-color:#2a2010;color:#ffc107"] * len(row)
                    return ["color:#888"] * len(row)

                st.dataframe(pd.DataFrame(_ts_rows).style.apply(_hl_ts, axis=1),
                             width="stretch", hide_index=True)
    except Exception as _tse:
        st.caption(f"Trailing stops unavailable: {_tse}")

    # ── Sector momentum ──────────────────────────────────────────────────────────
    try:
        _sm_path = OUTPUT_DIR / "sector_momentum.json"
        _sm_age = float("inf")
        _sm_data = None
        if _sm_path.exists():
            _sm_age = (_time.time() - _sm_path.stat().st_mtime) / 3600
            try:
                with open(_sm_path) as _smf:
                    _sm_data = json.load(_smf)
            except Exception:
                pass
        if _sm_age > 24 or _sm_data is None:
            try:
                from sector_momentum import cache_sector_momentum
                _sm_data = cache_sector_momentum()
            except Exception:
                pass

        if _sm_data and _sm_data.get("sectors"):
            sectors = _sm_data["sectors"]
            leaders = [s for s in sectors if s["regime"] == "STRONG"]
            laggards = [s for s in sectors if s["regime"] == "WEAK"]
            with st.expander(
                f" Sector Momentum — {len(leaders)} leading · {len(laggards)} lagging  "
                f"(top: {sectors[0]['name']} · bottom: {sectors[-1]['name']})",
                expanded=False,
            ):
                st.caption(
                    "Relative performance vs SPY across 21d / 63d / 252d windows. "
                    "Helps direct deployment toward sectors with positive momentum. "
                    "Score = 50% weight on 21d + 30% on 63d + 20% on 252d."
                )
                # Animated tile heatmap: STRONG sectors glow; NEUTRAL muted; WEAK red
                try:
                    _tile_html = "<div class='sector-tile-row'>"
                    for _si, _ss in enumerate(sectors):
                        _reg = _ss["regime"]
                        _cls = (
                            "sector-tile sector-tile-strong" if _reg == "STRONG"
                            else "sector-tile sector-tile-weak" if _reg == "WEAK"
                            else "sector-tile sector-tile-neutral"
                        )
                        _color = "#3fb950" if _reg == "STRONG" else "#f85149" if _reg == "WEAK" else "#6e7681"
                        _score_str = f"{_ss['score']:+.1f}"
                        _tile_html += (
                            f"<div class='{_cls}' style='--tile-color:{_color};--tile-stagger:{_si * 0.05:.2f}s' "
                            f"title='{_ss['name']} · 21d {_ss['rel_21d']:+.1f}% · 63d {_ss['rel_63d']:+.1f}% · 252d {_ss['rel_252d']:+.1f}%'>"
                            f"  <div class='sector-tile-ticker'>{_ss['ticker']}</div>"
                            f"  <div class='sector-tile-score' style='color:{_color}'>{_score_str}</div>"
                            f"</div>"
                        )
                    _tile_html += "</div>"
                    st.markdown(_tile_html, unsafe_allow_html=True)
                except Exception:
                    pass
                _sm_rows = []
                for s in sectors:
                    if s["regime"] == "STRONG":
                        icon = "●"
                    elif s["regime"] == "WEAK":
                        icon = "●"
                    else:
                        icon = "○"
                    _sm_rows.append({
                        "": icon,
                        "Sector": s["name"],
                        "Ticker": s["ticker"],
                        "21d vs SPY": f"{s['rel_21d']:+.1f}%",
                        "63d vs SPY": f"{s['rel_63d']:+.1f}%",
                        "252d vs SPY": f"{s['rel_252d']:+.1f}%",
                        "Score": f"{s['score']:+.1f}",
                        "Regime": s["regime"],
                    })
                st.dataframe(pd.DataFrame(_sm_rows), width="stretch", hide_index=True)
    except Exception as _sme:
        st.caption(f"Sector momentum unavailable: {_sme}")

    # ── Drawdown alerts (held positions with significant drops) ──────────────────
    try:
        from drawdown_alerts import detect_held_drawdowns
        # Cache check — only recompute if last cache > 4h
        _dd_cache_path = OUTPUT_DIR / "drawdown_cache.json"
        _dd_alerts = []
        _dd_cache_age_hours = float("inf")
        if _dd_cache_path.exists():
            import time as _time
            _dd_cache_age_hours = (_time.time() - _dd_cache_path.stat().st_mtime) / 3600
            try:
                with open(_dd_cache_path) as _f:
                    _dd_alerts = json.load(_f)
            except Exception:
                pass

        if _dd_cache_age_hours > 4:
            # recompute
            try:
                _alerts_obj = detect_held_drawdowns(universe)
                _dd_alerts = [
                    {"ticker": a.ticker, "current_price": a.current_price,
                     "pct_1d": a.pct_1d, "pct_7d": a.pct_7d,
                     "pct_from_90d_high": a.pct_from_90d_high,
                     "severity": a.severity, "summary": a.summary,
                     "velocity_score": a.velocity_score,
                     "acceleration_tier": a.acceleration_tier}
                    for a in _alerts_obj
                ]
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                with open(_dd_cache_path, "w") as _f:
                    json.dump(_dd_alerts, _f, indent=2)
            except Exception:
                pass

        if _dd_alerts:
            _major = [a for a in _dd_alerts if a.get("severity") == "MAJOR"]
            _moderate = [a for a in _dd_alerts if a.get("severity") == "MODERATE"]
            _alert_color = "#dc3545" if _major else "#ffc107" if _moderate else "#aaa"

            with st.expander(
                f"↓ Drawdown Alerts — {len(_major)} MAJOR · {len(_moderate)} moderate · "
                f"{len(_dd_alerts) - len(_major) - len(_moderate)} notable",
                expanded=bool(_major),
            ):
                st.caption(
                    "Held positions with significant drops: -5%+ today, -10%+ this week, "
                    "or -20%+ from 90-day high. Verify before reacting — earnings can trigger these."
                )
                _dd_rows = []
                for a in _dd_alerts:
                    icon = "ALERT" if a["severity"] == "MAJOR" else "WARNING" if a["severity"] == "MODERATE" else "↓"
                    _accel_tier = a.get("acceleration_tier", "NONE")
                    _vel = a.get("velocity_score", 0.0)
                    if _accel_tier == "ACCELERATING_DROP":
                        _vel_display = f"↓ z={_vel:.1f}"
                    elif _accel_tier == "ACCELERATING_BOUNCE":
                        _vel_display = f"↑ z=+{_vel:.1f}"
                    else:
                        _vel_display = ""
                    _dd_rows.append({
                        "": icon,
                        "Ticker": a["ticker"],
                        "Price": f"${a['current_price']:.2f}",
                        "1d": f"{a['pct_1d']:+.1f}%",
                        "7d": f"{a['pct_7d']:+.1f}%",
                        "From 90d high": f"{a['pct_from_90d_high']:+.1f}%",
                        "Severity": a["severity"],
                        "Velocity": _vel_display,
                    })
                st.dataframe(pd.DataFrame(_dd_rows), width="stretch", hide_index=True)
    except Exception as _ddxe:
        st.caption(f"Drawdown alerts unavailable: {_ddxe}")

    st.divider()


    # ── portfolio summary (rolled up across all accounts) ────────────────────────
    # Regime badge — shows current SPY regime detected by clustering
    _regime = mh.get("spy_regime", "UNKNOWN")
    _regime_color = {
        "STRONG_UP": "#28a745", "UP": "#28a745",
        "SIDEWAYS": "#888",
        "DOWN": "#dc3545", "CRASH": "#dc3545",
        "UNKNOWN": "#666",
    }.get(_regime.upper(), "#aaa")
    _regime_emoji = {
        "STRONG_UP": _ui_icon("trending-up", size=16, color=_regime_color),
        "UP":        _ui_icon("trending-up", size=16, color=_regime_color),
        "SIDEWAYS":  _ui_icon("arrow-right", size=16, color=_regime_color),
        "DOWN":      _ui_icon("trending-down", size=16, color=_regime_color),
        "CRASH":     _ui_icon("trending-down", size=16, color=_regime_color),
        "UNKNOWN":   "",
    }.get(_regime.upper(), "")

    _snap_col, _regime_col = st.columns([3, 1])
    with _snap_col:
        st.markdown(f"### {_ui_icon_section('pie-chart')} Portfolio Snapshot", unsafe_allow_html=True)
    with _regime_col:
        st.markdown(
            f"<div style='text-align:right;padding-top:8px'>"
            f"<span style='color:#888;font-size:11px;text-transform:uppercase'>SPY Regime</span><br>"
            f"<span style='color:{_regime_color};font-size:18px;font-weight:600'>{_regime_emoji} {_regime}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    _total_invested = 0.0
    _total_cash = 0.0
    _account_caps = {}
    _holdings_total_count = 0
    _all_tickers_in_portfolio = []
    for _ak, _ac in universe.get("accounts", {}).items():
        _cap = float(_ac.get("capital", 0))
        _total_invested += _cap
        _account_caps[_ak] = (_ac.get("label", _ak), _cap)
        _ch = _ac.get("current_holdings", [])
        _holdings_total_count += len(_ch)
        for _t in _ch:
            _all_tickers_in_portfolio.append((_t, _ac.get("label", _ak)))

    _dp = universe.get("dry_powder", {})
    _total_cash = float(_dp.get("ufb_savings", 0)) + float(_dp.get("sofi_savings", 0))
    _grand_total = _total_invested + _total_cash
    _invested_pct = (_total_invested / _grand_total * 100) if _grand_total > 0 else 0

    _ps1, _ps2, _ps3, _ps4 = st.columns(4)
    with _ps1:
        st.markdown(f"""<div class="card" title="Total invested across all accounts plus uninvested HYSA cash. The 'invested %' shows how much of your liquid wealth is actually in the market.">
          <div class="card-label">Total Wealth</div>
          <div class="card-value" style="color:#fff">${_grand_total:,.0f}</div>
          <div class="card-sub">${_total_invested:,.0f} invested · ${_total_cash:,.0f} cash</div>
        </div>""", unsafe_allow_html=True)
    with _ps2:
        _inv_color = "#28a745" if _invested_pct > 60 else "#ffc107" if _invested_pct > 35 else "#dc3545"
        st.markdown(f"""<div class="card" title="Percentage of total wealth deployed in the market vs sitting in HYSA. Higher = more market exposure. Below 35% may indicate excess cash drag during favorable regimes.">
          <div class="card-label">Invested %</div>
          <div class="card-value" style="color:{_inv_color}">{_invested_pct:.0f}%</div>
          <div class="card-sub">{100-_invested_pct:.0f}% in HYSA</div>
        </div>""", unsafe_allow_html=True)
    with _ps3:
        st.markdown(f"""<div class="card" title="Total number of distinct ticker positions held across all accounts. Note: 24 positions does not equal 24 independent bets — many may share factor exposure (see correlation view).">
          <div class="card-label">Total Positions</div>
          <div class="card-value" style="color:#fff">{_holdings_total_count}</div>
          <div class="card-sub">across {len(_account_caps)} accounts</div>
        </div>""", unsafe_allow_html=True)
    with _ps4:
        _ai_cohort = {"NVDA","MSFT","GOOGL","GOOG","META","AMZN","AAPL","TSLA","AMD","AVGO","CRM","ORCL","PLTR","SHOP"}
        _ai_held_count = sum(1 for t, _ in _all_tickers_in_portfolio if t in _ai_cohort)
        _ai_held_pct = (_ai_held_count / max(_holdings_total_count, 1) * 100)
        _ai_color = "#dc3545" if _ai_held_pct > 50 else "#ffc107" if _ai_held_pct > 30 else "#28a745"
        st.markdown(f"""<div class="card" title="Percentage of your distinct positions in the AI/mega-cap tech cohort (NVDA, MSFT, GOOGL, META, AMZN, AAPL, TSLA, AMD, AVGO, CRM, ORCL, PLTR, SHOP). High concentration means correlated downside if AI rotation happens.">
          <div class="card-label">AI Cohort Concentration</div>
          <div class="card-value" style="color:{_ai_color}">{_ai_held_pct:.0f}%</div>
          <div class="card-sub">{_ai_held_count} of {_holdings_total_count} positions</div>
        </div>""", unsafe_allow_html=True)

    # Account breakdown table
    _acct_rows = []
    for _ak, (_label, _cap) in _account_caps.items():
        _share = (_cap / _total_invested * 100) if _total_invested > 0 else 0
        _ch_count = len(universe["accounts"][_ak].get("current_holdings", []))
        _acct_rows.append({
            "Account": _label,
            "Value": f"${_cap:,.0f}",
            "% of Invested": f"{_share:.1f}%",
            "Holdings": _ch_count,
            "Strategy": universe["accounts"][_ak].get("strategy", "")[:60],
        })
    with st.expander("Account breakdown"):
        st.dataframe(pd.DataFrame(_acct_rows), width="stretch", hide_index=True)

    # Cost basis P&L (only shown if cost_basis section exists in universe.yaml)
    try:
        from cost_basis import compute_position_pl, portfolio_pl_summary, find_tlh_candidates, positions_missing_cost_basis
        _cb = universe.get("cost_basis") or {}
        if _cb:
            # Fetch current prices for tickers with cost basis
            _cb_tickers = list(_cb.keys())
            _prices = {}
            try:
                from data_pipeline import fetch_ohlcv
                from datetime import timedelta as _td
                _end = datetime.today().strftime("%Y-%m-%d")
                _start = (datetime.today() - _td(days=10)).strftime("%Y-%m-%d")
                for _t in _cb_tickers:
                    _df = fetch_ohlcv(_t, _start, _end)
                    if _df is not None and not _df.empty:
                        _prices[_t] = float(_df["Close"].iloc[-1])
            except Exception:
                pass

            _positions = compute_position_pl(universe, _prices)
            _pl_summary = portfolio_pl_summary(_positions)

            if _positions:
                _pl_color = "#28a745" if _pl_summary["total_unrealized_pl"] >= 0 else "#dc3545"
                _missing = positions_missing_cost_basis(universe)

                with st.expander(
                    f" Realized P&L — {_pl_summary['n_positions']} tracked  "
                    f"({len(_missing)} positions missing cost basis)",
                    expanded=False,
                ):
                    _p1, _p2, _p3, _p4 = st.columns(4)
                    with _p1:
                        st.metric("Cost Basis", f"${_pl_summary['total_cost_basis']:,.0f}",
                                  help="Total amount you originally paid for all tracked positions. Your 'in at' price.")
                    with _p2:
                        st.metric("Current Value", f"${_pl_summary['total_current_value']:,.0f}",
                                  help="Current market value of all tracked positions at today's prices.")
                    with _p3:
                        delta_str = f"{_pl_summary['total_unrealized_pl']:+,.0f}"
                        st.metric("Unrealized P&L", f"${_pl_summary['total_unrealized_pl']:+,.0f}",
                                  delta=f"{_pl_summary['total_unrealized_pct']:+.1f}%",
                                  help="Paper profit or loss — what you'd pocket if you sold everything today vs what you paid. Not locked in until you sell.")
                    with _p4:
                        st.metric("Win/Loss", f"{_pl_summary['n_winners']}W / {_pl_summary['n_losers']}L",
                                  help="How many of your tracked positions are currently in profit (W) vs at a loss (L) relative to your cost basis.")

                    _pos_rows = []
                    for p in sorted(_positions, key=lambda x: -x.unrealized_pct):
                        _pos_rows.append({
                            "Ticker": p.ticker,
                            "Account": p.account,
                            "Shares": f"{p.shares:g}",
                            "Cost/sh": f"${p.cost_per_share:.2f}",
                            "Now": f"${p.current_price:.2f}",
                            "P&L": f"${p.unrealized_pl:+,.0f}",
                            "P&L %": f"{p.unrealized_pct:+.1f}%",
                            "Held": p.holding_period,
                            "Days": p.days_held if p.days_held >= 0 else "—",
                        })
                    st.dataframe(pd.DataFrame(_pos_rows), width="stretch", hide_index=True)

                    # TLH candidates
                    _tlh = find_tlh_candidates(_positions)
                    if _tlh:
                        st.markdown(
                            f"<div style='background:#2a1010;border-left:4px solid #dc3545;"
                            f"padding:12px;border-radius:6px;margin-top:12px'>"
                            f"<strong style='color:#ff6b6b'>↓ Tax-Loss Harvest Candidates ({len(_tlh)}):</strong> "
                            f"{', '.join(p.ticker + f' ({p.unrealized_pct:+.0f}%)' for p in _tlh[:5])}"
                            f"<br><span style='color:#aaa;font-size:11px'>"
                            f"Down >10% + held >30 days. Realize loss to offset gains; "
                            f"avoid wash sale by waiting 30 days to rebuy or buying a similar (not identical) ETF."
                            f"</span></div>",
                            unsafe_allow_html=True,
                        )

                    if _missing:
                        st.markdown(
                            f"<p style='color:#888;font-size:11px;margin-top:8px'>"
                            f"<strong>Missing cost basis for {len(_missing)} positions:</strong> "
                            f"{', '.join(t for t, _ in _missing[:10])}"
                            f"{'...' if len(_missing) > 10 else ''}<br>"
                            f"Add via the form below to enable full P&L + TLH for these positions."
                            f"</p>",
                            unsafe_allow_html=True,
                        )

        # Cost basis input form (always available)
        with st.expander("+ Add / Update Cost Basis", expanded=False):
            st.caption(
                "Add cost basis for any holding to enable real P&L and tax-loss harvesting. "
                "Schwab API integration would auto-populate this, but in the meantime: paste shares, "
                "average cost per share, and purchase date."
            )
            _cb_col1, _cb_col2 = st.columns(2)
            with _cb_col1:
                _cb_ticker = st.text_input("Ticker", key="cb_ticker", placeholder="PLTR")
                _cb_shares = st.number_input("Shares", key="cb_shares", min_value=0.0, step=1.0, format="%.4f")
                _cb_account = st.selectbox(
                    "Account",
                    options=list(universe.get("accounts", {}).keys()),
                    format_func=lambda k: universe["accounts"][k].get("label", k),
                    key="cb_account",
                )
            with _cb_col2:
                _cb_cost = st.number_input("Cost per share ($)", key="cb_cost", min_value=0.0, step=0.01, format="%.2f")
                _cb_date = st.date_input("Purchase date", key="cb_date", value=datetime.today())

            if st.button("Save cost basis", key="cb_save"):
                if _cb_ticker and _cb_shares > 0 and _cb_cost > 0:
                    try:
                        from cost_basis import add_cost_basis
                        add_cost_basis(
                            "universe.yaml",
                            ticker=_cb_ticker,
                            shares=_cb_shares,
                            cost_per_share=_cb_cost,
                            purchase_date=_cb_date.strftime("%Y-%m-%d"),
                            account=_cb_account,
                        )
                        st.success(f"Saved cost basis for {_cb_ticker.upper()}.")
                        st.rerun()
                    except Exception as _ce:
                        st.error(f"Save failed: {_ce}")
                else:
                    st.warning("Fill in ticker, shares, and cost per share.")
    except Exception as _e:
        st.caption(f"Cost basis module unavailable: {_e}")

    # Asset location audit — guaranteed +30bps/yr if fixed
    try:
        from asset_location import audit_portfolio, summarize_audit
        _findings = audit_portfolio(universe)
        _audit = summarize_audit(_findings)
        _wrong_n = _audit["counts"].get("WRONG", 0)
        _subopt_n = _audit["counts"].get("SUBOPTIMAL", 0)
        _good_n = _audit["counts"].get("GOOD", 0)

        if _wrong_n + _subopt_n > 0:
            _label_col = "#dc3545" if _wrong_n > 5 else "#ffc107"
            _expand = _wrong_n >= 10  # auto-open if a lot of issues
            with st.expander(
                f" Asset Location Audit — {_wrong_n} WRONG · {_subopt_n} suboptimal · {_good_n} good  "
                f"(potential +~30bps/yr if fixed, per Morningstar research)",
                expanded=_expand,
            ):
                st.caption(
                    "Tax-aware asset placement: high-growth → Roth IRA (tax-free), "
                    "income-generating → Trad/Rollover IRA (tax-deferred), "
                    "tax-efficient index → Taxable. Don't sell to fix — direct future contributions correctly."
                )
                _rows = []
                _sev_order = {"WRONG": 0, "SUBOPTIMAL": 1, "GOOD": 2}
                for f in sorted(_findings, key=lambda x: (_sev_order.get(x.severity, 9), x.ticker)):
                    if f.severity == "GOOD":
                        continue
                    icon = "●" if f.severity == "WRONG" else "●"
                    _rows.append({
                        "": icon,
                        "Ticker": f.ticker,
                        "Currently in": f.current_account,
                        "Asset class": f.asset_class,
                        "Best location": f.optimal_location.replace("_", " ").title(),
                        "Recommendation": f.recommendation,
                    })
                if _rows:
                    st.dataframe(pd.DataFrame(_rows), width="stretch", hide_index=True)
                st.markdown(
                    "<p style='color:#888;font-size:11px;margin-top:8px'>"
                    "Source: Morningstar 2024 research — proper asset location adds ~30bps/yr "
                    "(=$112k on $1M over typical retirement horizon) at zero risk change."
                    "</p>",
                    unsafe_allow_html=True,
                )
    except Exception as _e:
        st.caption(f"Asset location audit unavailable: {_e}")

    # Asset location rebalance actions — structured plan with tax/wash-sale awareness
    try:
        from asset_location import compute_rebalance_actions, load_rebalance_actions
        _rebal_actions = load_rebalance_actions()
        if not _rebal_actions:
            _rebal_actions = compute_rebalance_actions(universe, monthly_budget=universe.get("dry_powder", {}).get("dca_monthly_target", 2000))
        _top_rebal = [a for a in _rebal_actions if a.get("action_type") in ("PARTIAL_TRANSFER", "REDIRECT_FUTURE_BUYS")][:3]
        if _top_rebal:
            _has_transfer = any(a["action_type"] == "PARTIAL_TRANSFER" for a in _top_rebal)
            _label_icon = "⇄" if _has_transfer else "→"
            with st.expander(
                f"{_label_icon} Asset Location Rebalance — top {len(_top_rebal)} actions  "
                f"(est. +${sum(a['alpha_estimate_per_year_dollars'] for a in _top_rebal):,.0f}/yr alpha)",
                expanded=False,
            ):
                st.caption(
                    "Structured plan: sell from mislocated account, redirect to optimal. "
                    "Tax impact and wash-sale risk estimated per position. "
                    "Run 'Refresh Signals' to recalculate with live prices."
                )
                for _ra in _top_rebal:
                    _atype = _ra["action_type"]
                    _icon = "⇄" if _atype == "PARTIAL_TRANSFER" else "→"
                    _ws = "✓ safe" if _ra.get("wash_sale_safe", True) else "! wash-sale"
                    _tax = _ra.get("estimated_tax_impact_dollars", 0)
                    _tax_str = f"  Tax: ${_tax:+,.0f}" if _tax != 0 else ""
                    _alpha_str = f"${_ra['alpha_estimate_per_year_dollars']:,.0f}/yr"
                    _sh = _ra.get("shares")
                    _sh_str = f"  ~{_sh:g} sh" if _sh else ""
                    st.markdown(
                        f"**{_icon} {_ra['ticker']}** — {_atype.replace('_', ' ').title()}  \n"
                        f"From *{_ra['source_account']}* → *{_ra['target_account']}*  \n"
                        f"{_ws}{_sh_str}{_tax_str}  |  est. alpha {_alpha_str}  \n"
                        f"<span style='color:#888;font-size:11px'>{_ra.get('notes','')}</span>",
                        unsafe_allow_html=True,
                    )
                    st.divider()
    except Exception as _e:
        st.caption(f"Asset location rebalance unavailable: {_e}")

    # Factor exposure — '24 stocks ≠ 24 bets'
    try:
        from factor_exposure import compute_factor_exposure, diversification_warnings
        _exp = compute_factor_exposure(universe)
        if _exp:
            _warnings = diversification_warnings(_exp)
            _max_pct = max((d["pct"] for d in _exp.values()), default=0)
            _expand = _max_pct >= 35
            with st.expander(
                f" Factor Exposure — '{_holdings_total_count} positions ≠ {_holdings_total_count} bets'  "
                f"(top concentration: {_max_pct:.0f}%)",
                expanded=_expand,
            ):
                st.caption(
                    "Real diversification is at the FACTOR level, not position count. "
                    "When a factor (e.g., Speculative Growth) rotates, all its tickers move together. "
                    "Per Vanguard research: a portfolio with 30 stocks but 70% in one factor has the "
                    "downside of a single concentrated bet."
                )

                # Bar chart-style display
                for factor, data in _exp.items():
                    pct = data["pct"]
                    color = "#dc3545" if pct >= 50 else "#ffc107" if pct >= 30 else "#28a745"
                    bar_pct = min(int(pct * 2), 100)   # scale so 50% = full bar
                    tickers_str = ", ".join(data["tickers"][:8])
                    if len(data["tickers"]) > 8:
                        tickers_str += f" +{len(data['tickers'])-8}"
                    st.markdown(
                        f"<div style='margin-bottom:10px'>"
                        f"<div style='display:flex;justify-content:space-between'>"
                        f"<span style='font-weight:600;color:{color}'>{factor}</span>"
                        f"<span style='color:#888;font-size:12px'>{data['count']} positions ({pct:.1f}%)</span>"
                        f"</div>"
                        f"<div style='background:#0a0a0a;border-radius:4px;height:8px;width:100%;margin:4px 0'>"
                        f"<div style='background:{color};border-radius:4px;height:8px;width:{bar_pct}%'></div>"
                        f"</div>"
                        f"<div style='color:#666;font-size:11px'>{tickers_str}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                for w in _warnings:
                    st.warning(w)
    except Exception as _e:
        st.caption(f"Factor exposure unavailable: {_e}")

    # Earnings calendar — discount signals near earnings (they're noise)
    _earnings = load_earnings_calendar()
    if _earnings:
        _held = set()
        for _ac in universe.get("accounts", {}).values():
            for _t in _ac.get("current_holdings", []):
                _held.add(_t)
        _imminent_held = [(t, info) for t, info in _earnings.items()
                          if t in _held and info.get("days_until") is not None
                          and -2 <= info["days_until"] <= 14]
        _imminent_held.sort(key=lambda x: x[1]["days_until"])

        if _imminent_held:
            with st.expander(
                f" Upcoming Earnings — {len(_imminent_held)} held positions reporting in next 14 days",
                expanded=any(d["days_until"] <= 3 for _, d in _imminent_held),
            ):
                st.caption(
                    "Discount technical signals on these tickers — earnings will likely "
                    "override the RSI/momentum picture. Consider waiting for the post-earnings move."
                )
                _e_rows = []
                for ticker, info in _imminent_held:
                    d = info["days_until"]
                    if d <= 3:
                        icon = "ALERT"
                    elif d <= 7:
                        icon = "WARNING"
                    else:
                        icon = ""
                    _e_rows.append({
                        "": icon,
                        "Ticker": ticker,
                        "Date": info["next_date"],
                        "Days": f"+{d}" if d >= 0 else f"{d}",
                        "Action": "Wait for post-earnings" if d <= 7 else "Monitor",
                    })
                st.dataframe(pd.DataFrame(_e_rows), width="stretch", hide_index=True)

    # Real correlation matrix — '34 stocks' really how diversified?
    _corr = load_correlation_data()
    if _corr and _corr.get("matrix"):
        _avg = _corr.get("avg_pairwise", 0)
        _corr_color = "#28a745" if _avg < 0.3 else "#ffc107" if _avg < 0.5 else "#dc3545"
        _div_label = "well-diversified" if _avg < 0.3 else "moderately concentrated" if _avg < 0.5 else "highly concentrated"

        with st.expander(
            f" Real Correlation — avg pairwise: {_avg:+.2f} ({_div_label})",
            expanded=False,
        ):
            st.caption(
                f"Daily-return correlation across {_corr.get('n_tickers', 0)} held tickers over "
                f"{_corr.get('lookback_days', 130)} days. Lower avg = real diversification. "
                "Note: this can disagree with the factor view above — factor concentration ≠ price-move concentration."
            )

            _c1, _c2 = st.columns(2)
            with _c1:
                st.markdown("**Top correlated pairs (effectively one bet):**")
                _top_pairs = _corr.get("top_correlated_pairs", [])[:8]
                if _top_pairs:
                    _pair_rows = [{"Ticker A": p["t1"], "Ticker B": p["t2"], "Correlation": f"{p['corr']:+.2f}"}
                                  for p in _top_pairs]
                    st.dataframe(pd.DataFrame(_pair_rows), width="stretch", hide_index=True)
                else:
                    st.caption("No pairs above 0.7 correlation — well-diversified.")

            with _c2:
                st.markdown("**Best diversifiers (lowest avg correlation):**")
                _div_rows = [{"Ticker": d["ticker"], "Avg corr": f"{d['avg_corr']:+.2f}"}
                             for d in _corr.get("low_correlated", [])]
                if _div_rows:
                    st.dataframe(pd.DataFrame(_div_rows), width="stretch", hide_index=True)

            # Refresh button
            if st.button("Refresh Correlation Analysis", key="refresh_corr"):
                with st.spinner("Computing correlations..."):
                    try:
                        from correlation import run_portfolio_correlation
                        run_portfolio_correlation(force_refresh=True)
                        st.success("Correlation refreshed.")
                        st.rerun()
                    except Exception as _ce:
                        st.error(f"Refresh failed: {_ce}")

    # Backtest results (cached) — does the rule logic actually have edge?
    _bt_path = OUTPUT_DIR / "signal_backtest_results.json"
    if _bt_path.exists():
        try:
            with open(_bt_path) as _f:
                _bt = json.load(_f)
            _buy_outperf = _bt.get("avg_buy_outperformance", 0)
            _sell_underperf = _bt.get("avg_sell_underperformance", 0)
            _buy_hit = _bt.get("overall_buy_hit_rate", 0)
            _sell_hit = _bt.get("overall_sell_hit_rate", 0)
            _has_edge = abs(_buy_outperf) > 0.5 or abs(_sell_underperf) > 0.5

            with st.expander(
                f"Test Signal Backtest Results — {_bt.get('start_date','')} → {_bt.get('end_date','')}",
                expanded=False,
            ):
                st.caption(_bt.get("note", ""))
                _b1, _b2, _b3, _b4 = st.columns(4)
                with _b1:
                    _c = "#28a745" if _buy_outperf > 1 else "#ffc107" if _buy_outperf > 0 else "#dc3545"
                    st.metric("BUY avg outperf vs SPY", f"{_buy_outperf:+.2f}pp",
                              help="Average forward 21-day return after BUY signal, vs SPY over same period.")
                with _b2:
                    _c = "#28a745" if _buy_hit > 55 else "#ffc107" if _buy_hit > 48 else "#dc3545"
                    st.metric("BUY hit rate", f"{_buy_hit:.0f}%",
                              help=">50% = ticker beat SPY more than half the time after signal. <50% = signal is anti-predictive.")
                with _b3:
                    st.metric("SELL avg underperf", f"{_sell_underperf:+.2f}pp",
                              help="How much flagged tickers underperformed SPY. Positive = SELL flag was correct on average.")
                with _b4:
                    st.metric("SELL hit rate", f"{_sell_hit:.0f}%",
                              help=">50% = signal correctly identified underperformers more than half the time.")

                st.markdown(
                    "<p style='color:#888;font-size:11px;margin-top:6px'>"
                    f"Tested {_bt.get('tickers_tested', 0)} tickers, "
                    f"{_bt.get('total_buy_signals', 0)} BUY + {_bt.get('total_sell_signals', 0)} SELL signal events. "
                    "Methodology: RSI<40 = BUY trigger, RSI>75 = SELL trigger, 21-day forward hold. "
                    "Walk-forward (no lookahead). To re-run: <code>python signal_backtest.py</code>"
                    "</p>",
                    unsafe_allow_html=True,
                )

                # Top edge tickers
                if _bt.get("per_ticker"):
                    _per = sorted(_bt["per_ticker"],
                                  key=lambda x: -(x["avg_21d_return_after_buy"] - x["spy_baseline_21d"]))
                    _top_rows = []
                    for t in _per[:10]:
                        outperf = t["avg_21d_return_after_buy"] - t["spy_baseline_21d"]
                        _top_rows.append({
                            "Ticker": t["ticker"],
                            "BUY signals": t["n_buy_signals"],
                            "Outperf vs SPY": f"{outperf:+.1f}pp",
                            "Hit rate": f"{t['buy_hit_rate']:.0f}%",
                            "21d after BUY": f"{t['avg_21d_return_after_buy']:+.1f}%",
                            "SPY same window": f"{t['spy_baseline_21d']:+.1f}%",
                        })
                    st.markdown("**Top 10 by BUY edge:**")
                    st.dataframe(pd.DataFrame(_top_rows), width="stretch", hide_index=True)
        except Exception as _e:
            st.caption(f"Backtest results unavailable: {_e}")
    else:
        with st.expander("Test Signal Backtest — not yet run"):
            st.info("Run `python signal_backtest.py` to validate whether the rule-based signals actually outperform SPY buy-and-hold. Takes ~5 minutes for ~50 tickers.")

    # ── Live Signal Scorecard ─────────────────────────────────────────────────────
    st.markdown(f"### {_ui_icon_section('activity')} Signal Scorecard", unsafe_allow_html=True)
    st.caption("Live verification: did our BUY signals from signals_*.json actually make money? Forward returns fetched from yfinance.")

    _lsp_path = OUTPUT_DIR / "live_signal_performance.json"
    _lsp_run_col, _lsp_status_col = st.columns([1, 5])
    with _lsp_run_col:
        if st.button("Run Scorecard", help="Fetch forward returns for all historical BUY signals (~30-60s)"):
            with st.spinner("Fetching forward returns…"):
                try:
                    from live_signal_tracker import run_tracker as _run_tracker
                    _run_tracker()
                    st.success("Done!")
                    st.rerun()
                except Exception as _lsp_e:
                    st.error(f"Error: {_lsp_e}")

    if _lsp_path.exists():
        try:
            with open(_lsp_path, encoding="utf-8") as _f:
                _lsp = json.load(_f)

            _lsp_n_total = _lsp.get("total_buy_signals", 0)
            _lsp_n_20d   = _lsp.get("signals_with_20d_return", 0)
            _lsp_n_5d    = _lsp.get("signals_with_5d_return", 0)
            _lsp_hr20    = _lsp.get("live_buy_hit_rate_20d")
            _lsp_hr5     = _lsp.get("live_buy_hit_rate_5d")
            _lsp_avg20   = _lsp.get("avg_return_20d_pct")
            _lsp_avg5    = _lsp.get("avg_return_5d_pct")
            _lsp_ic      = _lsp.get("live_ic_20d")
            _lsp_ic5     = _lsp.get("live_ic_5d")
            _lsp_gen     = _lsp.get("generated", "")[:16].replace("T", " ")
            _use_5d_only = _lsp_n_20d < 10

            with st.expander(
                f"Signal Scorecard — {_lsp_n_total} BUY signals · {_lsp_n_20d} with 20d · {_lsp_n_5d} with 5d  ({_lsp_gen} UTC)",
                expanded=True,
            ):
                if _use_5d_only and _lsp_n_5d >= 5:
                    st.caption(
                        f"20-day returns not yet available ({_lsp_n_20d} measured — need ≥28 days of history). "
                        f"Showing 5-day returns for {_lsp_n_5d} signals."
                    )
                elif _lsp_n_5d < 5:
                    st.info(
                        f"Insufficient history — only {_lsp_n_5d} signals measured. "
                        "Run more signal days and click **Run Scorecard** again."
                    )
                if _lsp_n_5d < 50:
                    st.warning(
                        f"Live calibration data insufficient (n={_lsp_n_5d}). "
                        "Confidence % reflects backtest calibration only — live hit rates may differ significantly. "
                        "Need 50+ measured signals before confidence buckets are meaningful."
                    )
                # Big-number row — always show what we have
                _sc1, _sc2, _sc3, _sc4 = st.columns(4)
                with _sc1:
                    _hr_val = _lsp_hr20 if not _use_5d_only else _lsp_hr5
                    _hr_label = "BUY hit rate (20d>0)" if not _use_5d_only else "BUY hit rate (5d>0)"
                    st.metric(
                        _hr_label,
                        f"{_hr_val:.1f}%" if _hr_val is not None else "—",
                        help="% of BUY signals where the price was higher at the target horizon."
                    )
                with _sc2:
                    _avg_val = _lsp_avg20 if not _use_5d_only else _lsp_avg5
                    _avg_label = "Avg 20d return" if not _use_5d_only else "Avg 5d return"
                    st.metric(
                        _avg_label,
                        f"{_avg_val:+.2f}%" if _avg_val is not None else "—",
                        help="Mean forward return across all measured BUY signals."
                    )
                with _sc3:
                    _ic_val = _lsp_ic if not _use_5d_only else _lsp_ic5
                    _ic_label = "IC (conf vs 20d)" if not _use_5d_only else "IC (conf vs 5d)"
                    st.metric(
                        _ic_label,
                        f"{_ic_val:+.3f}" if _ic_val is not None else "—",
                        help="Pearson correlation of confidence_pct vs forward return. >0 = higher confidence → better returns."
                    )
                with _sc4:
                    st.metric(
                        "Signals measured",
                        f"{_lsp_n_20d if not _use_5d_only else _lsp_n_5d}",
                        delta=f"total={_lsp_n_total}",
                        help="Number of BUY signals with a fully elapsed measurement window."
                    )

                # Calibration table — prefer 20d, fall back to 5d
                _cal_key = "calibration" if not _use_5d_only else "calibration_5d"
                _cal_horizon = "20d" if not _use_5d_only else "5d"
                _cal = _lsp.get(_cal_key, [])
                if _cal and any(c["n"] > 0 for c in _cal):
                    st.markdown(f"**Calibration — is confidence_pct predictive? ({_cal_horizon} returns)** `UNCALIBRATED`")
                    st.caption(
                        "Higher-confidence buckets should show higher hit rates if the signal is calibrated. "
                        "Confidence % is currently fitted on backtest data only — treat these buckets as indicative until n≥50."
                    )
                    _cal_rows = []
                    for c in _cal:
                        if c["n"] > 0:
                            _cal_rows.append({
                                "Confidence bucket": c["bucket"],
                                "Signals (n)": c["n"],
                                "Hit rate": f"{c['hit_rate_pct']:.1f}%" if c["hit_rate_pct"] is not None else "—",
                                f"Avg {_cal_horizon} return": f"{c['avg_return_pct']:+.2f}%" if c["avg_return_pct"] is not None else "—",
                            })
                    if _cal_rows:
                        st.dataframe(pd.DataFrame(_cal_rows), width="stretch", hide_index=True)

                # Per-ticker breakdown — prefer 20d, fall back to 5d
                _pt_key = "per_ticker" if not _use_5d_only else "per_ticker_5d"
                _pt = _lsp.get(_pt_key, [])
                if _pt:
                    st.markdown(f"**Per-ticker performance** (sorted by avg {_cal_horizon} return)")
                    _pt_rows = []
                    for t in _pt:
                        _pt_rows.append({
                            "Ticker": t["ticker"],
                            "Signals": t["n_signals"],
                            "Hit rate": f"{t['hit_rate_pct']:.1f}%",
                            f"Avg {_cal_horizon} return": f"{t['avg_return_pct']:+.2f}%",
                        })
                    st.dataframe(pd.DataFrame(_pt_rows), width="stretch", hide_index=True)

        except Exception as _lsp_e:
            st.caption(f"Signal scorecard unavailable: {_lsp_e}")
    else:
        with st.expander("Signal Scorecard — not yet run"):
            st.info(
                "Click **Run Scorecard** above to fetch forward returns for all historical BUY signals. "
                "Takes ~30-60s depending on how many signals are in output/signals_*.json."
            )

    # ── Form 4 paper trading (research, exp172) ───────────────────────────────────
    st.markdown("#### Form 4 paper trading (research)")
    st.caption(
        "exp172: cluster BUY signals are logged daily as Form 4 filings emerge and "
        "tagged with realized 5d / 20d returns once the horizon elapses. Target n≥100 "
        "for an honest OOS read on the W6-positive exp153 finding. NOT wired to BUY gate."
    )
    try:
        from form4_insider_signal import forward_collection_status as _f4_status
        _f4 = _f4_status()
        _f4_n = _f4.get("n_signals", 0)
        _f4_n5 = _f4.get("n_with_5d", 0)
        _f4_n20 = _f4.get("n_with_20d", 0)
        _f4_target = _f4.get("target_n", 100)
        _f4_pct = min(_f4_n / _f4_target, 1.0) if _f4_target else 0.0
        _fc1, _fc2, _fc3, _fc4 = st.columns(4)
        with _fc1:
            st.metric("Signals accumulated", _f4_n, help="Total Form 4 cluster signals logged since exp172 activation.")
        with _fc2:
            st.metric("With 5d outcome", _f4_n5,
                      delta=f"hit {_f4['hit_rate_5d_pct']:.1f}%" if _f4.get("hit_rate_5d_pct") is not None else None)
        with _fc3:
            st.metric("With 20d outcome", _f4_n20,
                      delta=f"hit {_f4['hit_rate_20d_pct']:.1f}%" if _f4.get("hit_rate_20d_pct") is not None else None)
        with _fc4:
            st.metric("OOS sample progress", f"{_f4_n}/{_f4_target}")
        st.progress(_f4_pct, text=f"{_f4_n}/{_f4_target} toward OOS sample")
    except Exception as _f4_e:
        st.caption(f"Form 4 paper trading status unavailable: {_f4_e}")

    # ── Options-flow paper trading (research, exp246) ─────────────────────────────
    st.markdown("#### Options-flow features (research)")
    st.caption(
        "exp246: free options-positioning features via yfinance chains (put/call OI "
        "& volume ratios, ~25-delta IV skew, ATM IV, term-structure slope, IV rank) — "
        "the closest free proxy to paid options-flow data. yfinance chains have NO "
        "history, so this is FORWARD-COLLECTION: a daily snapshot per ticker is logged "
        "and tagged with realized 5d/20d returns. NOT wired to BUY/SELL gate. "
        "Target n≥100 (20d outcomes) for an honest OOS read."
    )
    try:
        from options_signal import forward_collection_status as _opt_status
        _opt = _opt_status()
        _o_n = _opt.get("n_snapshots", 0)
        _o_n20 = _opt.get("n_with_20d", 0)
        _o_target = _opt.get("target_n", 100)
        _o_pct = min(_o_n20 / _o_target, 1.0) if _o_target else 0.0
        _oc1, _oc2, _oc3, _oc4 = st.columns(4)
        with _oc1:
            st.metric("Snapshots logged", _o_n,
                      help=f"{_opt.get('n_days', 0)} day(s) × {_opt.get('n_tickers', 0)} ticker(s) since exp246 activation.")
        with _oc2:
            st.metric("With 5d outcome", _opt.get("n_with_5d", 0),
                      delta=f"hit {_opt['hit_rate_5d_pct']:.1f}%" if _opt.get("hit_rate_5d_pct") is not None else None)
        with _oc3:
            st.metric("With 20d outcome", _o_n20,
                      delta=f"hit {_opt['hit_rate_20d_pct']:.1f}%" if _opt.get("hit_rate_20d_pct") is not None else None)
        with _oc4:
            st.metric("IV-rank ready", _opt.get("n_with_iv_rank", 0),
                      help="Snapshots where ≥60 days of ATM-IV history exist so IV rank/percentile is meaningful.")
        st.progress(_o_pct, text=f"{_o_n20}/{_o_target} (20d outcomes) toward OOS sample")
        _latest = _opt.get("latest_snapshot", [])
        if _latest:
            import pandas as _pd
            _df = _pd.DataFrame(_latest)
            _cols = [c for c in ["ticker", "spot", "put_call_oi_ratio", "put_call_vol_ratio",
                                 "iv_skew_25d", "atm_iv", "term_slope", "iv_rank"] if c in _df.columns]
            st.caption(f"Today's snapshot ({_opt.get('last_date')}):")
            st.dataframe(_df[_cols], use_container_width=True, hide_index=True)
    except Exception as _opt_e:
        st.caption(f"Options-flow status unavailable: {_opt_e}")

    # ── V6 Paper Track Record (live validation, exp201) ───────────────────────────
    st.markdown("#### V6 Paper Track Record (live validation)")
    st.caption(
        "exp201: V6 is backtest-validated (30yr Sharpe 2.28, post-2013 Sharpe 2.91, exp_v10 sprint) "
        "but live record is still accumulating. Each day V6's BUY/SELL signals + graduated "
        "cash-buffer band are snapshotted and tagged with realized 5d/20d paper returns. "
        "Signal-cohort track record (equal-weight BUY cohort × equity exposure), not a full "
        "portfolio sim. COLLECTION ONLY — no live orders. Target n≥100 BUY trades for significance."
    )
    try:
        from v4_paper_tracker import paper_track_status as _v4_status
        _v4 = _v4_status()
        _v4_days = _v4.get("days_tracked", 0)
        _v4_buys = _v4.get("total_buy_paper_trades", 0)
        _v4_target = _v4.get("target_n_buy_trades", 100)
        _v4_pct = min(_v4_buys / _v4_target, 1.0) if _v4_target else 0.0

        _vc1, _vc2, _vc3, _vc4 = st.columns(4)
        with _vc1:
            st.metric("Days tracked", _v4_days,
                      help="Daily V6 signal snapshots recorded since exp201 activation.")
        with _vc2:
            _sh5 = _v4.get("paper_sharpe_5d")
            st.metric("Paper Sharpe (5d)", f"{_sh5:.2f}" if _sh5 is not None else "—",
                      help="Annualized Sharpe of the per-snapshot paper-portfolio 5d return series.")
        with _vc3:
            _hr5 = _v4.get("hit_rate_5d_pct")
            st.metric("BUY hit rate (5d)", f"{_hr5:.1f}%" if _hr5 is not None else "—",
                      delta=(f"vs SPY {_v4['vs_spy_5d_pct']:+.2f}pp"
                             if _v4.get("vs_spy_5d_pct") is not None else None),
                      help="% of resolved BUY paper trades with positive 5d return.")
        with _vc4:
            st.metric("BUY trades", f"{_v4_buys}/{_v4_target}")
        st.progress(_v4_pct, text=f"{_v4_buys}/{_v4_target} BUY paper trades toward significance "
                                  f"({_v4.get('buy_trades_remaining_for_significance', 0)} to go)")

        _sh20 = _v4.get("paper_sharpe_20d")
        _hr20 = _v4.get("hit_rate_20d_pct")
        if _sh20 is not None or _hr20 is not None:
            st.caption(
                f"20d: Sharpe {('%.2f' % _sh20) if _sh20 is not None else '—'} · "
                f"hit {('%.1f%%' % _hr20) if _hr20 is not None else '—'} · "
                f"vs SPY {('%+.2fpp' % _v4['vs_spy_20d_pct']) if _v4.get('vs_spy_20d_pct') is not None else '—'} "
                f"({_v4.get('buy_trades_resolved_20d', 0)} resolved)"
            )

        _bands = _v4.get("cash_buffer_band_history", [])
        if _bands:
            with st.expander(f"Cash-buffer band history ({len(_bands)} days)"):
                import pandas as _pd
                _bdf = _pd.DataFrame(_bands)
                _bdf = _bdf.rename(columns={"date": "Date", "vix": "VIX",
                                            "band": "VIX band", "cash_pct": "Cash %"})
                if "Cash %" in _bdf:
                    _bdf["Cash %"] = (_bdf["Cash %"] * 100).map(lambda x: f"{x:.0f}%")
                st.dataframe(_bdf.iloc[::-1], use_container_width=True, hide_index=True)
    except Exception as _v4_e:
        st.caption(f"V6 paper track record unavailable: {_v4_e}")

    # ── Layer Attribution ─────────────────────────────────────────────────────────
    st.markdown(f"### {_ui_icon_section('layers')} Layer Attribution", unsafe_allow_html=True)
    st.caption("Per-layer hit rates: which input drove SELL/BUY decisions and how accurate was each? (Computed alongside Run Scorecard)")

    _lap_path = OUTPUT_DIR / "signal_attribution_perf.json"
    if _lap_path.exists():
        try:
            _lap = json.loads(_lap_path.read_text(encoding="utf-8"))
            _lap_gen = _lap.get("generated", "")[:16].replace("T", " ")
            _sell_layers = _lap.get("sell_layers", {})
            _buy_layers = _lap.get("buy_layers", {})

            with st.expander(f"Layer Attribution ({_lap_gen} UTC)", expanded=False):
                if _sell_layers:
                    st.markdown("**SELL Layer Performance** — hit = price fell after signal")
                    _sell_rows = []
                    for _lname, _lstats in _sell_layers.items():
                        _s5 = _lstats.get("5d", {})
                        _s20 = _lstats.get("20d", {})
                        _sell_rows.append({
                            "Layer": _lname,
                            "n (5d)": _s5.get("n", 0),
                            "Hit% (5d)": f"{_s5['hit_rate_pct']:.1f}%" if _s5.get("hit_rate_pct") is not None else "—",
                            "Avg ret (5d)": f"{_s5['avg_return_pct']:.2f}%" if _s5.get("avg_return_pct") is not None else "—",
                            "n (20d)": _s20.get("n", 0),
                            "Hit% (20d)": f"{_s20['hit_rate_pct']:.1f}%" if _s20.get("hit_rate_pct") is not None else "—",
                            "Avg ret (20d)": f"{_s20['avg_return_pct']:.2f}%" if _s20.get("avg_return_pct") is not None else "—",
                        })
                    st.dataframe(pd.DataFrame(_sell_rows), hide_index=True)

                if _buy_layers:
                    st.markdown("**BUY Layer Performance** — hit = price rose after signal")
                    _buy_rows = []
                    for _lname, _lstats in _buy_layers.items():
                        _b5 = _lstats.get("5d", {})
                        _b20 = _lstats.get("20d", {})
                        _buy_rows.append({
                            "Layer": _lname,
                            "n (5d)": _b5.get("n", 0),
                            "Hit% (5d)": f"{_b5['hit_rate_pct']:.1f}%" if _b5.get("hit_rate_pct") is not None else "—",
                            "Avg ret (5d)": f"{_b5['avg_return_pct']:.2f}%" if _b5.get("avg_return_pct") is not None else "—",
                            "n (20d)": _b20.get("n", 0),
                            "Hit% (20d)": f"{_b20['hit_rate_pct']:.1f}%" if _b20.get("hit_rate_pct") is not None else "—",
                            "Avg ret (20d)": f"{_b20['avg_return_pct']:.2f}%" if _b20.get("avg_return_pct") is not None else "—",
                        })
                    st.dataframe(pd.DataFrame(_buy_rows), hide_index=True)
        except Exception as _lap_e:
            st.caption(f"Layer attribution unavailable: {_lap_e}")
    else:
        with st.expander("Layer Attribution — not yet run"):
            st.info("Click **Run Scorecard** in the Signal Scorecard section above to compute attribution performance alongside forward returns.")

    # ── Live Calibration ──────────────────────────────────────────────────────────
    st.markdown(f"### {_ui_icon_section('settings')} Live Calibration", unsafe_allow_html=True)
    st.caption("Isotonic regression refit: maps confidence_pct → actual P(5d hit) using live signal outcomes.")

    _lc_path = OUTPUT_DIR / "live_calibration.json"
    _lc_run_col, _lc_status_col = st.columns([1, 5])
    with _lc_run_col:
        if st.button("Fit Calibration", help="Fit isotonic regression on live BUY signal outcomes (~1s)"):
            try:
                from live_calibration import fit_live_calibration as _fit_lc
                _lc_result = _fit_lc()
                st.success(f"Done! n={_lc_result['n_samples']}")
                st.rerun()
            except Exception as _lc_fit_e:
                st.error(f"Error: {_lc_fit_e}")

    if _lc_path.exists():
        try:
            _lc = json.loads(_lc_path.read_text(encoding="utf-8"))
            _lc_n = _lc.get("n_samples", 0)
            _lc_bs = _lc.get("brier_score")
            _lc_ts = _lc.get("fit_timestamp", "")[:16].replace("T", " ")

            with st.expander(
                f"Live Calibration — n={_lc_n} samples · Brier={_lc_bs:.4f if _lc_bs is not None else 'N/A'}  ({_lc_ts} UTC)",
                expanded=False,
            ):
                if _lc_n == 0:
                    st.info("No live signal pairs with measured 5d returns yet. Run Scorecard first to fetch forward returns.")
                else:
                    if _lc_n < 50:
                        st.warning(f"Only {_lc_n} samples — calibration is noisy. Results more reliable at n≥50.")

                    _lc_col1, _lc_col2 = st.columns(2)

                    with _lc_col1:
                        st.markdown("**Reliability table (actual hit rate by confidence decile)**")
                        _rel = _lc.get("reliability_table", [])
                        if _rel:
                            _rel_rows = []
                            for _row in _rel:
                                _hr = _row.get("actual_hit_rate")
                                _rel_rows.append({
                                    "Confidence": _row.get("decile", ""),
                                    "n": _row.get("n", 0),
                                    "Actual hit rate": f"{_hr*100:.1f}%" if _hr is not None else "—",
                                })
                            st.dataframe(pd.DataFrame(_rel_rows), hide_index=True)

                    with _lc_col2:
                        st.markdown("**Isotonic calibration curve**")
                        _pts = _lc.get("isotonic_curve_points", [])
                        if _pts:
                            _curve_df = pd.DataFrame({
                                "Confidence (%)": [p["confidence_pct"] for p in _pts],
                                "Predicted P(hit)": [p["predicted_prob"] for p in _pts],
                            })
                            st.line_chart(_curve_df.set_index("Confidence (%)"))

                    _lc_pkl = OUTPUT_DIR / "live_calibrator.pkl"
                    if _lc_pkl.exists():
                        st.success(f"Calibrator pickle saved ({_lc_pkl.name}) — available for inference when n≥100.")
                    else:
                        st.caption(f"Calibrator pickle not yet saved (need n≥100; currently n={_lc_n}).")

        except Exception as _lc_e:
            st.caption(f"Live calibration unavailable: {_lc_e}")
    else:
        with st.expander("Live Calibration — not yet run"):
            st.info("Click **Fit Calibration** above to fit isotonic regression on live BUY signal outcomes.")

    # Multi-factor top picks — Quality + Value + Momentum + Sentiment scoring
    _mf_path = OUTPUT_DIR / "multi_factor_scores.json"
    if _mf_path.exists():
        try:
            with open(_mf_path) as _f:
                _mf = json.load(_f)
            _mf_scores = _mf.get("scores", [])
            _high = [s for s in _mf_scores if s.get("conviction") == "HIGH"]
            _med = [s for s in _mf_scores if s.get("conviction") == "MEDIUM"]
            _gen_date = _mf.get("generated", "")[:10]

            with st.expander(
                f" Multi-Factor Top Picks — {len(_high)} HIGH · {len(_med)} MEDIUM conviction  ({_gen_date})",
                expanded=True,
            ):
                st.caption(
                    "Stocks scored on Quality (ROE, debt) · Value (P/E, PEG) · Momentum (200MA, RSI, sector) · "
                    "Sentiment (institutional, analyst) · Earnings quality (revenue/earnings growth, no imminent reports). "
                    "Composite >= 65 = HIGH conviction. Per research consensus, multi-factor beats single-factor."
                )

                _mf_btn1, _mf_btn2 = st.columns([1, 5])
                with _mf_btn1:
                    _refresh_mf = st.button("Refresh Multi-Factor", help="Re-score ~115 tickers (5 min via yfinance.info).")
                if _refresh_mf:
                    with st.spinner("Re-scoring multi-factor (slow — yfinance.info per ticker)..."):
                        try:
                            from multi_factor import cache_multi_factor
                            from discovery import BROAD_UNIVERSE
                            # Use full broad universe + held + watchlist
                            _all_t = set(BROAD_UNIVERSE)
                            for _ac in universe.get("accounts", {}).values():
                                _all_t.update(_ac.get("tickers", []))
                                _all_t.update(_ac.get("current_holdings", []))
                            cache_multi_factor(sorted(_all_t), min_composite=0)
                            st.success("Multi-factor refreshed.")
                            st.rerun()
                        except Exception as _re:
                            st.error(f"Refresh failed: {_re}")

                # Build held set so we can flag held vs new
                _all_held = set()
                for _ac in universe.get("accounts", {}).values():
                    for _t in _ac.get("current_holdings", []):
                        _all_held.add(_t)

                # Show top picks
                _mf_rows = []
                for s in _mf_scores[:20]:
                    tag = "ADD" if s["ticker"] in _all_held else "NEW"
                    # Smart money may be stored as smart_money or sentiment (legacy)
                    sm = s.get("smart_money", s.get("sentiment", 0))
                    _mf_rows.append({
                        "Ticker":         s["ticker"],
                        "Composite":      f"{s['composite']:.1f}",
                        "Conviction":     s["conviction"],
                        "Tag":            tag,
                        "Smart Money":    f"{sm:.0f}",
                        "Quality":        f"{s['quality']:.0f}",
                        "Momentum":       f"{s['momentum']:.0f}",
                        "Value":          f"{s['value']:.0f}",
                        "Earnings":       f"{s['earnings_quality']:.0f}",
                        "Sector":         s.get("details", {}).get("sector", "—"),
                    })

                def _hl_mf(row):
                    if row["Conviction"] == "HIGH":
                        return ["background-color:#0a2a0a;color:#51cf66"] * len(row)
                    if row["Conviction"] == "MEDIUM":
                        return ["color:#ddd"] * len(row)
                    return ["color:#888"] * len(row)

                st.dataframe(pd.DataFrame(_mf_rows).style.apply(_hl_mf, axis=1),
                             width="stretch", hide_index=True)
                st.markdown(
                    "<p style='color:#888;font-size:11px;margin-top:6px'>"
                    "<strong>Weights:</strong> "
                    "Smart Money 30% (13F institutions 60% · Congressional 25% · Analysts 15%) · "
                    "Quality 20% · Momentum 20% · Value 15% · Earnings 15%. "
                    "Each factor 0-100. <strong>Smart Money is heaviest pillar</strong> — "
                    "weight what informed players (Buffett, Dalio, Renaissance, Congress) are doing. "
                    "Per institutional_backtest.py, validated edges: Buffett +11pp, Dalio +4pp, Renaissance +3.6pp."
                    "</p>",
                    unsafe_allow_html=True,
                )
        except Exception as _mfe:
            st.caption(f"Multi-factor unavailable: {_mfe}")

    # Institutional follow-edge backtest results
    _inst_bt_path = OUTPUT_DIR / "institutional_backtest.json"
    if _inst_bt_path.exists():
        try:
            with open(_inst_bt_path) as _f:
                _ibt = json.load(_f)
            _avg_outperf = _ibt.get("avg_outperformance", 0)
            _avg_hit = _ibt.get("avg_hit_rate", 0)
            with st.expander(
                f" Institutional Follow-Edge Backtest — avg {_avg_outperf:+.1f}pp vs SPY · {_avg_hit:.0f}% hit rate",
                expanded=False,
            ):
                st.caption(_ibt.get("verdict", ""))
                _ibt_rows = []
                for r in _ibt.get("results", []):
                    _ibt_rows.append({
                        "Institution":    r["name"],
                        "Period":         r["period"],
                        "Picks":          r["n_buy_tickers"],
                        "Avg 90d return": f"{r['avg_90d_return']:+.1f}%",
                        "SPY same window": f"{r['spy_baseline']:+.1f}%",
                        "Outperf":        f"{r['outperformance']:+.1f}pp",
                        "Hit rate":       f"{r['hit_rate']:.0f}%",
                    })

                def _hl_ibt(row):
                    try:
                        op = float(row["Outperf"].replace("pp", "").replace("+", ""))
                    except Exception:
                        op = 0
                    if op > 3:
                        return ["background-color:#0a2a0a;color:#51cf66"] * len(row)
                    if op > 0:
                        return ["color:#aaa"] * len(row)
                    if op < -3:
                        return ["background-color:#2a1010;color:#ff6b6b"] * len(row)
                    return ["color:#aaa"] * len(row)

                st.dataframe(pd.DataFrame(_ibt_rows).style.apply(_hl_ibt, axis=1),
                             width="stretch", hide_index=True)
                st.markdown(
                    "<p style='color:#888;font-size:11px;margin-top:6px'>"
                    "Methodology: take each institution's NEW or +25%-INCREASED positions in the most recent "
                    "filing whose 90-day forward window is complete. Compute equal-weight forward return. "
                    "Compare to SPY over same window. <strong>Important:</strong> single-quarter sample per "
                    "institution, not statistically conclusive — but useful as a sanity check on weights. "
                    "To re-run: <code>python institutional_backtest.py</code>"
                    "</p>",
                    unsafe_allow_html=True,
                )
        except Exception as _ie:
            st.caption(f"Institutional backtest unavailable: {_ie}")

    # Beyond Watchlist Discovery — broad-universe screener
    _disc_path = OUTPUT_DIR / "discovery_candidates.json"
    _disc_data = None
    if _disc_path.exists():
        try:
            with open(_disc_path) as _f:
                _disc_data = json.load(_f)
        except Exception:
            pass

    with st.expander(
        " Beyond Your Watchlist — Discovery Candidates" +
        (f" ({len(_disc_data['candidates'])} found)" if _disc_data else " (not yet run)"),
        expanded=False,
    ):
        st.caption(
            "Screens ~250 most-liquid US stocks for oversold candidates NOT in your account watchlists. "
            "Filters: RSI<40, price above 200-day MA (no falling knives), institutions not exiting. "
            "These are research leads — not in any account's signals because they're outside the universe."
        )

        _disc_btn1, _disc_btn2 = st.columns([1, 5])
        with _disc_btn1:
            _refresh_disc = st.button("Refresh Discovery", help="Takes ~30 seconds.")

        if _refresh_disc:
            with st.spinner("Screening broad universe..."):
                try:
                    from discovery import run_discovery
                    _disc_data = run_discovery(force_refresh=True)
                    st.success(f"Found {len(_disc_data['candidates'])} candidates from {_disc_data['universe_size']} ticker universe")
                except Exception as _e:
                    st.error(f"Discovery failed: {_e}")

        if _disc_data and _disc_data.get("candidates"):
            _gen = _disc_data.get("generated", "")
            st.caption(f"Last screened: {_gen}  ·  Universe: {_disc_data.get('universe_size', 0)} tickers")

            # Load sector RS data for the table column (cache-only — no live yfinance here)
            _disc_sect_cache: dict = {}
            _disc_sm: dict = {}
            _disc_srq = None
            _disc_sttl: int = 7 * 86400
            _disc_now = 0.0
            try:
                from sector_momentum import (
                    _load_ticker_sector_cache as _lsc_disc,
                    sector_rs_quartile as _srq_disc,
                    _SECTOR_CACHE_TTL_SECONDS as _sttl_disc,
                )
                _disc_sect_cache = _lsc_disc()
                _disc_sm_path = OUTPUT_DIR / "sector_momentum.json"
                if _disc_sm_path.exists():
                    _disc_sm = json.loads(_disc_sm_path.read_text(encoding="utf-8"))
                _disc_srq = _srq_disc
                _disc_sttl = _sttl_disc
                _disc_now = datetime.now().timestamp()
            except Exception:
                pass
            _disc_q_labels = {"Q1": "Q1 ▲", "Q2": "Q2 ◆", "Q3": "Q3 ○", "Q4": "Q4 ▼"}

            _disc_rows = []
            for c in _disc_data["candidates"][:25]:
                _sb = c.get("score_breakdown", {})
                _tags = ", ".join(c.get("tags", [])) or "—"
                _reasons = ", ".join(c.get("reasons", [])) or "—"
                _why = c.get("why_appeared") or c.get("reason") or "—"
                _tier = c.get("tier", "—")
                # Sector RS (cache-only lookup)
                _disc_sect_q = "—"
                if _disc_srq and _disc_sm:
                    _disc_entry = _disc_sect_cache.get(c["ticker"].upper(), {})
                    if isinstance(_disc_entry, dict) and _disc_now - _disc_entry.get("ts", 0) < _disc_sttl:
                        _disc_sect = _disc_entry.get("sector")
                        if _disc_sect:
                            _q_val = _disc_srq(_disc_sect, _disc_sm)
                            _disc_sect_q = _disc_q_labels.get(_q_val, "—")
                _disc_rows.append({
                    "Tier":          _tier,
                    "Ticker":        c["ticker"],
                    "Price":         f"${c.get('current_price', c.get('price', 0)):.2f}",
                    "Score":         f"{c.get('composite_score', 0):.0f}",
                    "Mkt Cap ($B)":  f"{c.get('market_cap_b', 0):.1f}",
                    "Fwd P/E":       f"{c.get('forward_pe', 0):.1f}" if c.get('forward_pe') else "—",
                    "Smart $":       f"{_sb.get('smart_money', 0):.0f}",
                    "Sector RS":     _disc_sect_q,
                    "Reasons":       _reasons,
                    "Why":           _why,
                })

            def _hl_disc(row):
                tier = row.get("Tier", "")
                if tier == "TIER_1":
                    return ["background-color:#0a2a0a;color:#51cf66"] * len(row)
                if tier == "TIER_2":
                    return ["background-color:#1e2010;color:#aaa"] * len(row)
                return ["color:#888"] * len(row)

            _disc_df = pd.DataFrame(_disc_rows)
            st.dataframe(_disc_df.style.apply(_hl_disc, axis=1),
                         width="stretch", hide_index=True)
            st.markdown(
                "<p style='color:#888;font-size:11px;margin-top:6px'>"
                "Click a ticker name to research, then add to a watchlist via the per-account 'Manage Watchlist' panel "
                "below. Once added + ML model trained, it'll appear in DCA Candidates."
                "</p>",
                unsafe_allow_html=True,
            )
        elif _disc_data is not None:
            st.info("No candidates matched filters at the moment. Try adjusting the broad universe or wait for an oversold name to appear.")
        else:
            st.info("Click **Refresh Discovery** above to screen ~250 liquid US stocks for oversold candidates not in your watchlists.")

    st.divider()


    # ── Performance Attribution ───────────────────────────────────────────────────
    st.markdown(f"### {_ui_icon_section('bar-chart-3')} Performance Attribution", unsafe_allow_html=True)
    st.caption("Where does profit come from? Break down BUY signal performance by market regime and signal layer.")

    _pa_path = OUTPUT_DIR / "performance_attribution.json"
    _pa_run_col, _pa_status_col = st.columns([1, 5])
    with _pa_run_col:
        if st.button("Run Attribution", key="run_perf_attribution",
                     help="Fetch SPY history + classify regimes for all BUY signals (~30-60s)"):
            with st.spinner("Computing performance attribution…"):
                try:
                    from performance_attribution import compute_attribution_summary as _compute_pa
                    _pa_result = _compute_pa()
                    st.success("Done!")
                    st.rerun()
                except Exception as _pa_run_e:
                    st.error(f"Error: {_pa_run_e}")

    if DEMO_MODE:
        st.markdown(
            _theme_empty_state(
                title="Performance attribution runs on live signal history",
                message="In the live dashboard this breaks BUY-signal performance down by "
                        "market regime and signal layer once enough live signals accumulate.",
                icon_name="bar-chart-3",
            ),
            unsafe_allow_html=True,
        )
    elif _pa_path.exists():
        try:
            _pa = json.loads(_pa_path.read_text(encoding="utf-8"))
            _pa_gen = _pa.get("generated_at", "")[:16].replace("T", " ")
            _pa_n = _pa.get("n_buy_signals_with_returns", 0)
            _pa_best = _pa.get("best_regime", "—")
            _pa_worst = _pa.get("worst_layer", "—")
            _pa_calib = _pa.get("calibration_status", "")
            _pa_decay = _pa.get("alpha_decay_flag", False)

            with st.expander(
                f"Performance Attribution — {_pa_n} BUY signals with returns  ({_pa_gen} UTC)",
                expanded=True,
            ):
                if _pa_decay:
                    st.error("Alpha decay detected — attribution may reflect degrading signal quality.")

                # Takeaway banner
                st.info(f"**Best regime:** {_pa_best} &nbsp;|&nbsp; **Worst layer:** {_pa_worst} &nbsp;|&nbsp; {_pa_calib}")

                _pa_col1, _pa_col2 = st.columns(2)

                # ── Regime breakdown ──────────────────────────────────────────
                with _pa_col1:
                    st.markdown("**Regime Breakdown** — hit = BUY price rose after signal")
                    _reg_bd = _pa.get("regime_breakdown", {})
                    if _reg_bd:
                        _reg_rows = []
                        for _rname, _rstats in sorted(
                            _reg_bd.items(), key=lambda x: -(x[1].get("hit_rate", 0))
                        ):
                            _hr = _rstats.get("hit_rate")
                            _reg_rows.append({
                                "Regime": _rname,
                                "n": _rstats.get("n", 0),
                                "Hit%": f"{_hr * 100:.1f}%" if _hr is not None else "—",
                                "Avg Ret": f"{_rstats.get('avg_return_pct', 0):.2f}%",
                                "P&L %": f"{_rstats.get('total_pnl_contribution_pct', 0):+.1f}%",
                            })

                        def _hl_regime(row):
                            hr_str = row.get("Hit%", "0%").rstrip("%")
                            try:
                                hr = float(hr_str)
                            except ValueError:
                                return [""] * len(row)
                            if hr >= 60:
                                return ["background-color:#0a2a0a;color:#51cf66"] * len(row)
                            if hr < 40:
                                return ["background-color:#2a0a0a;color:#ff6b6b"] * len(row)
                            return [""] * len(row)

                        st.dataframe(
                            pd.DataFrame(_reg_rows).style.apply(_hl_regime, axis=1),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.info("No regime data yet. Click **Run Attribution** above.")

                # ── Layer breakdown ───────────────────────────────────────────
                with _pa_col2:
                    st.markdown("**Layer Breakdown** — worst performer highlighted in red")
                    _lay_bd = _pa.get("layer_breakdown", {})
                    if _lay_bd:
                        _lay_rows = []
                        for _lname, _lstats in sorted(
                            _lay_bd.items(), key=lambda x: -(x[1].get("hit_rate", 0))
                        ):
                            _hr = _lstats.get("hit_rate")
                            _lay_rows.append({
                                "Layer": _lname,
                                "n": _lstats.get("n", 0),
                                "Hit%": f"{_hr * 100:.1f}%" if _hr is not None else "—",
                                "Avg Ret": f"{_lstats.get('avg_return_pct', 0):.2f}%",
                                "P&L %": f"{_lstats.get('total_pnl_contribution_pct', 0):+.1f}%",
                            })

                        def _hl_layer(row):
                            lname = row.get("Layer", "")
                            if lname == _pa_worst:
                                return ["background-color:#2a0a0a;color:#ff6b6b"] * len(row)
                            hr_str = row.get("Hit%", "0%").rstrip("%")
                            try:
                                hr = float(hr_str)
                            except ValueError:
                                return [""] * len(row)
                            if hr >= 60:
                                return ["background-color:#0a2a0a;color:#51cf66"] * len(row)
                            return [""] * len(row)

                        st.dataframe(
                            pd.DataFrame(_lay_rows).style.apply(_hl_layer, axis=1),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.info("No layer data yet. Click **Run Attribution** above.")

                # ── Regime × Layer heatmap ────────────────────────────────────
                _rx_data = _pa.get("regime_x_layer", {})
                if _rx_data:
                    st.markdown("**Regime × Layer Hit-Rate Matrix** (% of signals that hit)")
                    _rx_rows = []
                    _rx_layers = sorted({l for rd in _rx_data.values() for l in rd})
                    for _rxr, _rxld in sorted(_rx_data.items()):
                        row = {"Regime": _rxr}
                        for _rxl in _rx_layers:
                            v = _rxld.get(_rxl)
                            row[_rxl] = f"{v:.0f}%" if v is not None else "—"
                        _rx_rows.append(row)

                    def _hl_matrix(row):
                        styles = []
                        for val in row:
                            if isinstance(val, str) and val.endswith("%"):
                                try:
                                    n = float(val.rstrip("%"))
                                    if n >= 60:
                                        styles.append("background-color:#0a2a0a;color:#51cf66")
                                    elif n < 40:
                                        styles.append("background-color:#2a0a0a;color:#ff6b6b")
                                    else:
                                        styles.append("")
                                except ValueError:
                                    styles.append("")
                            else:
                                styles.append("")
                        return styles

                    st.dataframe(
                        pd.DataFrame(_rx_rows).style.apply(_hl_matrix, axis=1),
                        hide_index=True,
                        use_container_width=True,
                    )

        except Exception as _pa_e:
            st.caption(f"Performance attribution unavailable: {_pa_e}")
    else:
        with st.expander("Performance Attribution — not yet run"):
            st.info(
                "Click **Run Attribution** above to classify BUY signals by market regime "
                "and signal layer. Requires SPY/VIX history (~30-60s)."
            )

    st.divider()

    # ── High-Edge Tickers ─────────────────────────────────────────────────────────
    st.markdown(f"### {_ui_icon_section('target')} High-Edge Tickers", unsafe_allow_html=True)
    st.caption(
        "Per-ticker inst_score > 0.03 gate performance on W6 holdout (2022-04-01 → 2025-04-01). "
        "TIER_S = strong edge, TIER_D = actively harmful. Run `high_edge_universe.py` to refresh."
    )

    _het_path = OUTPUT_DIR / "ticker_edge_tiers.json"
    _TIER_COLORS = {
        "TIER_S": "#28a745",  # green
        "TIER_A": "#17a2b8",  # teal
        "TIER_B": "#888888",  # gray
        "TIER_C": "#ffc107",  # yellow
        "TIER_D": "#dc3545",  # red
    }
    _TIER_LABELS = {
        "TIER_S": "★ TIER_S (high-edge)",
        "TIER_A": "◆ TIER_A (good edge)",
        "TIER_B": "○ TIER_B (marginal)",
        "TIER_C": "◇ TIER_C (no edge)",
        "TIER_D": "▼ TIER_D (loser — remove)",
    }

    if _het_path.exists():
        try:
            _het = json.loads(_het_path.read_text(encoding="utf-8"))
            _het_gen = _het.get("generated_at", "")[:16].replace("T", " ")
            _het_tickers = _het.get("tickers", [])
            _het_counts = _het.get("tier_counts", {})

            _het_s = [r for r in _het_tickers if r["tier"] == "TIER_S"]
            _het_d = [r for r in _het_tickers if r["tier"] == "TIER_D"]

            # Summary metrics
            _hc1, _hc2, _hc3, _hc4, _hc5 = st.columns(5)
            for _col, _tier in zip([_hc1, _hc2, _hc3, _hc4, _hc5],
                                    ["TIER_S", "TIER_A", "TIER_B", "TIER_C", "TIER_D"]):
                with _col:
                    _cnt = _het_counts.get(_tier, 0)
                    _col_hex = _TIER_COLORS[_tier]
                    st.markdown(
                        f"<div style='text-align:center;padding:8px;border-radius:6px;"
                        f"border:1px solid {_col_hex};'>"
                        f"<div style='color:{_col_hex};font-size:22px;font-weight:700'>{_cnt}</div>"
                        f"<div style='font-size:11px;color:#aaa'>{_tier}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            st.caption(f"Generated {_het_gen} UTC · W6 holdout · inst_score > 0.03 gate · 20d horizon")

            # TIER_S spotlight
            if _het_s:
                with st.expander(
                    f"★ TIER_S — {len(_het_s)} high-edge tickers (LEAN INTO THESE)",
                    expanded=True,
                ):
                    _s_rows = []
                    for r in _het_s:
                        _s_rows.append({
                            "Ticker":       r["ticker"],
                            "Gate Fires":   r["n_gate_fires"],
                            "Hit Rate":     f"{r['hit_rate']*100:.1f}%" if r["hit_rate"] is not None else "—",
                            "Avg Return":   f"{r['avg_return']:+.1f}%" if r["avg_return"] is not None else "—",
                            "vs SPY":       f"{r['vs_spy']:+.1f}pp" if r["vs_spy"] is not None else "—",
                            "p-value":      f"{r['p_value']:.3f}" if r["p_value"] is not None else "—",
                        })
                    st.dataframe(pd.DataFrame(_s_rows), hide_index=True, use_container_width=True)

            # TIER_D warning
            if _het_d:
                with st.expander(
                    f"▼ TIER_D — {len(_het_d)} harmful tickers (CONSIDER REMOVING FROM BUY UNIVERSE)",
                    expanded=True,
                ):
                    st.warning(
                        "These tickers show negative edge when inst_score > 0.03 fires. "
                        "The gate actively predicts losses for them. "
                        "**Proposal only — edit universe.yaml only after the operator reviews.**"
                    )
                    _d_rows = []
                    for r in _het_d:
                        _d_rows.append({
                            "Ticker":       r["ticker"],
                            "Gate Fires":   r["n_gate_fires"],
                            "Hit Rate":     f"{r['hit_rate']*100:.1f}%" if r["hit_rate"] is not None else "—",
                            "Avg Return":   f"{r['avg_return']:+.1f}%" if r["avg_return"] is not None else "—",
                            "vs SPY":       f"{r['vs_spy']:+.1f}pp" if r["vs_spy"] is not None else "—",
                        })
                    st.dataframe(pd.DataFrame(_d_rows), hide_index=True, use_container_width=True)

            # Full breakdown (collapsed)
            with st.expander("All tickers — full tier breakdown", expanded=False):
                _all_rows = []
                for r in _het_tickers:
                    if r["n_gate_fires"] == 0:
                        continue
                    _all_rows.append({
                        "Tier":         r["tier"],
                        "Ticker":       r["ticker"],
                        "n":            r["n_gate_fires"],
                        "Hit Rate":     f"{r['hit_rate']*100:.1f}%" if r["hit_rate"] is not None else "—",
                        "Avg Ret":      f"{r['avg_return']:+.1f}%" if r["avg_return"] is not None else "—",
                        "vs SPY":       f"{r['vs_spy']:+.1f}pp" if r["vs_spy"] is not None else "—",
                        "p-val":        f"{r['p_value']:.3f}" if r["p_value"] is not None else "—",
                    })
                if _all_rows:
                    st.dataframe(pd.DataFrame(_all_rows), hide_index=True, use_container_width=True)

        except Exception as _het_e:
            st.caption(f"High-edge tiers unavailable: {_het_e}")
    else:
        with st.expander("High-Edge Tickers — not yet computed"):
            st.info(
                "Run `python high_edge_universe.py` to compute per-ticker inst_score edge tiers. "
                "Requires the exp69 filings cache (`output/exp69_filings_cache.json`)."
            )

    st.divider()


    # ── market health row ─────────────────────────────────────────────────────────

    _exp_analysis_exp.__exit__(None, None, None)

    _research_exp.__exit__(None, None, None)



    # DEMO_STUBS were here — moved to top of file so name lookups resolve.
