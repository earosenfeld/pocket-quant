"""social_demo.py — Portrait-format (9:16) demo page for Instagram Reels / TikTok / YouTube Shorts.

All data is SYNTHETIC (DEMO_ prefix). No real account names, holdings, or balances.

Launch:
    .venv/Scripts/python.exe -m streamlit run social_demo.py --server.port 8504 --server.headless true

Film at 540 × 960 viewport (9:16). Each scene is designed to fill one screen height.
Scroll smoothly through scenes 1→8 for a continuous Reel.
"""
from __future__ import annotations

import math
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from dashboard_theme import inject_global_css, hero_tile
from ui_icons import animated_icon, sparkline, count_up_number

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="pocket-quant · social demo",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Inherit the dashboard design system (Inter font, cyan theme tokens, animations,
# hero-tile / sparkline / count-up keyframes). Portrait-specific overrides follow.
inject_global_css()

# ── Global CSS ────────────────────────────────────────────────────────────────
_CSS = """
<style>
/* Hide all Streamlit chrome */
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],
[data-testid="stSidebarNav"],#MainMenu,footer,.stDeployButton,
[data-testid="collapsedControl"] { display:none !important; }

/* App body */
html, body, .stApp {
  background: linear-gradient(180deg, #0a0e1a 0%, #1a1f2e 100%) !important;
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display",
               "Helvetica Neue", sans-serif;
  color: #fff;
  overflow-x: hidden;
}

/* Portrait column — 540 px max */
.block-container {
  max-width: 540px !important;
  padding: 0 20px !important;
  margin: 0 auto !important;
}

/* ── Scene wrapper (applied via HTML divs that Streamlit renders inline) ── */
.scene-header {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 48px 0 24px;
  width: 100%;
  animation: fadein 0.9s ease both;
}

@keyframes fadein {
  from { opacity: 0; transform: translateY(20px); }
  to   { opacity: 1; transform: translateY(0); }
}

@keyframes bounce {
  0%, 100% { transform: translateY(0); }
  50%       { transform: translateY(10px); }
}

/* ── Typography ── */
.scene-tag {
  font-size: 0.70rem;
  text-transform: uppercase;
  letter-spacing: 0.16em;
  color: #475569;
  margin-bottom: 14px;
}

.hero {
  font-size: 4.2rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.0;
  color: #fff;
}

.hero-sub {
  font-size: 1.0rem;
  color: #94a3b8;
  letter-spacing: 0.02em;
  margin-top: 14px;
  max-width: 360px;
  line-height: 1.5;
}

.caption {
  font-size: 0.92rem;
  color: #94a3b8;
  letter-spacing: 0.02em;
  margin-top: 16px;
  max-width: 380px;
  line-height: 1.5;
}

.small-caps {
  font-size: 0.70rem;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  color: #475569;
  margin-top: 10px;
}

/* ── Cards ── */
.card {
  background: rgba(255,255,255,0.05);
  backdrop-filter: blur(12px);
  border: 1px solid rgba(255,255,255,0.07);
  border-radius: 16px;
  padding: 20px 24px;
  width: 100%;
  box-sizing: border-box;
  margin: 6px 0;
}

/* ── Scene divider ── */
.scene-divider {
  width: 48px;
  height: 2px;
  border-radius: 2px;
  background: linear-gradient(90deg, transparent, #334155, transparent);
  margin: 0 auto;
}

/* ── Animated chevron ── */
.chevron {
  animation: bounce 1.6s ease-in-out infinite;
  font-size: 2.0rem;
  color: #475569;
  margin-top: 32px;
  display: block;
  text-align: center;
}

/* ── Ticker badge ── */
.ticker-badge {
  display: inline-block;
  background: rgba(59,130,246,0.18);
  border: 1px solid rgba(59,130,246,0.40);
  color: #93c5fd;
  border-radius: 12px;
  padding: 6px 20px;
  font-size: 1.05rem;
  font-weight: 700;
  letter-spacing: 0.07em;
  margin-bottom: 14px;
}

/* ── BUY score ── */
.buy-score {
  font-size: 3.6rem;
  font-weight: 700;
  color: #10b981;
  letter-spacing: -0.02em;
  margin-top: 12px;
}

/* ── Tier cards row ── */
.tier-row {
  display: flex;
  gap: 8px;
  justify-content: center;
  flex-wrap: nowrap;
  margin: 16px 0;
}

.tier-card {
  display: flex;
  flex-direction: column;
  align-items: center;
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.06);
  border-radius: 14px;
  padding: 14px 12px;
  min-width: 76px;
  flex: 1;
}

.tier-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  margin-bottom: 8px;
}

.tier-count {
  font-size: 1.9rem;
  font-weight: 700;
  color: #fff;
  line-height: 1;
}

.tier-label {
  font-size: 0.62rem;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: #64748b;
  margin-top: 6px;
}

/* ── Ticker list ── */
.ticker-list {
  width: 100%;
  margin-top: 12px;
}

.ticker-list-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 0;
  border-bottom: 1px solid rgba(255,255,255,0.05);
  font-size: 0.92rem;
}

.ticker-list-row:last-child { border-bottom: none; }

.ticker-sym  { color: #93c5fd; font-weight: 700; letter-spacing: 0.04em; }
.ticker-rate { color: #10b981; font-weight: 600; }

/* ── End card ── */
.end-card {
  background: linear-gradient(135deg, #1e3a5f 0%, #1e1b4b 100%);
  border: 1px solid rgba(99,102,241,0.25);
  border-radius: 20px;
  padding: 36px 28px;
  text-align: center;
  width: 100%;
  box-sizing: border-box;
}

.end-logo {
  font-size: 1.4rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: #fff;
  margin-bottom: 24px;
}

.end-stat {
  font-size: 0.95rem;
  color: #94a3b8;
  margin: 10px 0;
  letter-spacing: 0.01em;
}

.end-stat strong { color: #e2e8f0; }

.qr-placeholder {
  width: 100px;
  height: 100px;
  border: 2px dashed #334155;
  border-radius: 12px;
  margin: 24px auto 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #475569;
  font-size: 0.72rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

/* ── Spacers ── */
.vspace-sm { height: 24px; }
.vspace-md { height: 48px; }
.vspace-lg { height: 80px; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


# ── Synthetic data ────────────────────────────────────────────────────────────

_LAYERS = ["Smart Money", "Quality", "Momentum", "Value", "Earnings"]

_LAYER_COLORS = {
    "Smart Money": "#3b82f6",
    "Quality":     "#6366f1",
    "Momentum":    "#8b5cf6",
    "Value":       "#ec4899",
    "Earnings":    "#10b981",
}

_DEMO_CANDIDATES = [
    {
        "ticker": "DEMO_NVDA",
        "scores": {"Smart Money": 0.91, "Quality": 0.78, "Momentum": 0.85, "Value": 0.62, "Earnings": 0.88},
    },
    {
        "ticker": "DEMO_MSFT",
        "scores": {"Smart Money": 0.80, "Quality": 0.85, "Momentum": 0.70, "Value": 0.68, "Earnings": 0.75},
    },
    {
        "ticker": "DEMO_AMZN",
        "scores": {"Smart Money": 0.72, "Quality": 0.90, "Momentum": 0.65, "Value": 0.55, "Earnings": 0.82},
    },
]

_DEMO_SHAP = [
    {"label": "Institutional Buying", "value": +0.28},
    {"label": "Momentum Signal",      "value": +0.19},
    {"label": "Earnings Quality",     "value": +0.14},
    {"label": "Value Premium",        "value": -0.11},
    {"label": "Market Risk",          "value": -0.08},
]

_TIER_S_TICKERS = [
    {"ticker": "DEMO_NIO",  "hit_rate": "100%"},
    {"ticker": "DEMO_NVDA", "hit_rate": "83%"},
    {"ticker": "DEMO_T",    "hit_rate": "83%"},
    {"ticker": "DEMO_META", "hit_rate": "67%"},
    {"ticker": "DEMO_ZM",   "hit_rate": "67%"},
]

_TIER_COUNTS = [
    ("S", 5,  "#10b981"),
    ("A", 6,  "#3b82f6"),
    ("B", 58, "#64748b"),
    ("C", 10, "#f59e0b"),
    ("D", 17, "#ef4444"),
]


def _backtest_equity() -> list[float]:
    rng = np.random.default_rng(42)
    n = 156  # ~3yr weekly
    rets = rng.normal(0.0045, 0.018, n)
    rets[:10] = rng.normal(-0.018, 0.025, 10)   # 2022 crash
    rets[10:28] = rng.normal(0.009, 0.015, 18)  # recovery
    equity = [100_000.0]
    for r in rets:
        equity.append(equity[-1] * (1 + r))
    return equity


def _composite(candidate: dict, active: set[str]) -> float:
    scores = candidate["scores"]
    active_scores = [scores[l] for l in _LAYERS if l in active]
    return sum(active_scores) / max(len(active_scores), 1) if active_scores else 0.0


# ── Scene 1 — Hook (iframe with JS counter) ──────────────────────────────────

def render_scene_1_hook() -> None:
    components.html(
        """
        <!DOCTYPE html>
        <html>
        <head><meta charset="utf-8">
        <style>
          * { margin:0; padding:0; box-sizing:border-box; }
          body {
            min-height: 92vh;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            background: transparent;
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif;
            color: #fff;
            text-align: center;
            padding: 48px 24px 40px;
          }
          .tag {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.16em;
            color: #475569;
            margin-bottom: 20px;
          }
          .hero {
            font-size: 4.5rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1;
            color: #fff;
          }
          .sub {
            font-size: 1.05rem;
            color: #94a3b8;
            margin-top: 16px;
            max-width: 320px;
            line-height: 1.5;
            letter-spacing: 0.01em;
          }
          @keyframes bounce {
            0%,100% { transform: translateY(0); }
            50%      { transform: translateY(10px); }
          }
          .chevron {
            animation: bounce 1.6s ease-in-out infinite;
            font-size: 2rem;
            color: #475569;
            margin-top: 36px;
            display: block;
          }
        </style>
        </head>
        <body>
          <div class="tag">Personal trading system &middot; Built in code</div>
          <div class="hero" id="counter">$0</div>
          <div class="sub">portfolio value &mdash; demo account</div>
          <span class="chevron">&#x2C5;</span>
          <script>
            (function () {
              const el = document.getElementById("counter");
              const target = 355000;
              const dur = 2400;
              const start = performance.now();
              function easeOut(t) { return 1 - Math.pow(1 - t, 3); }
              function tick() {
                const pct = Math.min((performance.now() - start) / dur, 1);
                const val = Math.round(easeOut(pct) * target);
                el.textContent = "$" + val.toLocaleString();
                if (pct < 1) requestAnimationFrame(tick);
              }
              requestAnimationFrame(tick);
            })();
          </script>
        </body>
        </html>
        """,
        height=960,
        scrolling=False,
    )


# ── Scene 2 — Crash Risk Gauge ────────────────────────────────────────────────

def render_scene_2_gauge() -> None:
    st.markdown(
        f'<div class="scene-header">'
        f'<div class="scene-tag" style="display:flex;align-items:center;gap:8px;justify-content:center;">'
        f'{animated_icon("alert-triangle", size=16, color="#f59e0b", always_on=True)}'
        f'Market Crash Risk</div></div>',
        unsafe_allow_html=True,
    )

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=49,
        number={
            "font": {"size": 56, "color": "#fff", "family": "SF Pro Display"},
            "suffix": "",
        },
        title={"text": "ELEVATED", "font": {"size": 22, "color": "#f59e0b"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickcolor": "#334155",
                "tickfont": {"color": "#64748b", "size": 11},
                "nticks": 6,
            },
            "bar": {"color": "#f59e0b", "thickness": 0.22},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  25],  "color": "rgba(16,185,129,0.25)"},
                {"range": [25, 50],  "color": "rgba(59,130,246,0.25)"},
                {"range": [50, 65],  "color": "rgba(245,158,11,0.25)"},
                {"range": [65, 80],  "color": "rgba(249,115,22,0.25)"},
                {"range": [80, 100], "color": "rgba(239,68,68,0.25)"},
            ],
            "threshold": {
                "line": {"color": "#f59e0b", "width": 3},
                "thickness": 0.75,
                "value": 49,
            },
        },
        domain={"x": [0, 1], "y": [0, 1]},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#fff",
        height=340,
        margin=dict(t=40, b=10, l=20, r=20),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("""
    <div style="text-align:center">
      <div class="small-caps">
        16 macro indicators &middot; 39 years of crisis history &middot; 79 recessions modeled
      </div>
      <div class="caption">When the needle swings, the system defends.</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="vspace-lg"></div>', unsafe_allow_html=True)


# ── Scene 3 — Multi-Factor Radar ──────────────────────────────────────────────

def render_scene_3_radar() -> None:
    st.markdown(
        f'<div class="scene-header">'
        f'<div class="scene-tag" style="display:flex;align-items:center;gap:8px;justify-content:center;">'
        f'{animated_icon("target", size=16, color="#06b6d4", always_on=True)}'
        f'Multi-Factor Scoring</div></div>',
        unsafe_allow_html=True,
    )

    labels = _LAYERS
    values = [0.91, 0.78, 0.85, 0.62, 0.88]

    fig = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=labels + [labels[0]],
        fill="toself",
        fillcolor="rgba(59,130,246,0.20)",
        line=dict(color="#3b82f6", width=2.5),
        marker=dict(size=7, color="#3b82f6"),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                color="#475569",
                gridcolor="rgba(255,255,255,0.07)",
                tickfont=dict(color="#64748b", size=9),
                tickvals=[0.25, 0.5, 0.75, 1.0],
            ),
            angularaxis=dict(
                color="#94a3b8",
                gridcolor="rgba(255,255,255,0.08)",
                tickfont=dict(
                    color="#94a3b8", size=12,
                    family="-apple-system, BlinkMacSystemFont, sans-serif"
                ),
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=330,
        margin=dict(t=20, b=20, l=40, r=40),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("""
    <div style="text-align:center">
      <div class="hero" style="font-size:2.6rem">DEMO_NVDA &mdash; 92/100</div>
      <div class="caption">5 layers. 1 score. Every stock.</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="vspace-lg"></div>', unsafe_allow_html=True)


# ── Scene 4 — Layer Toggles ───────────────────────────────────────────────────

def render_scene_4_toggles() -> None:
    st.markdown("""
    <div class="scene-header" style="padding-bottom:0">
      <div class="scene-tag">Layer Control</div>
      <div class="caption" style="margin-top:0;margin-bottom:16px">
        Toggle any layer. See the system think.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Session state init
    if "active_layers" not in st.session_state:
        st.session_state["active_layers"] = set(_LAYERS)

    # Toggle buttons — custom-styled via Streamlit columns
    cols = st.columns(len(_LAYERS))
    for i, layer in enumerate(_LAYERS):
        is_on = layer in st.session_state.get("active_layers", set(_LAYERS))
        label = layer

        st.markdown(f"""
        <style>
        div[data-testid="column"]:nth-child({i+1}) button {{
          background: {"rgba(59,130,246,0.85)" if is_on else "rgba(255,255,255,0.06)"} !important;
          color: {"#fff" if is_on else "#64748b"} !important;
          border: {"none" if is_on else "1px solid #334155"} !important;
          border-radius: 24px !important;
          font-size: 0.78rem !important;
          font-weight: 600 !important;
          padding: 8px 4px !important;
        }}
        </style>
        """, unsafe_allow_html=True)

        with cols[i]:
            if st.button(label, key=f"layer_toggle_{layer}", use_container_width=True):
                active = st.session_state.get("active_layers", set(_LAYERS))
                if layer in active:
                    active.discard(layer)
                else:
                    active.add(layer)
                st.session_state["active_layers"] = active
                st.rerun()

    # Ranked bar chart — updates on toggle
    candidates = sorted(
        _DEMO_CANDIDATES,
        key=lambda c: -_composite(c, st.session_state.get("active_layers", set(_LAYERS))),
    )[:3]

    tickers = [c["ticker"] for c in candidates]
    comps   = [_composite(c, st.session_state.get("active_layers", set(_LAYERS))) for c in candidates]

    fig = go.Figure(go.Bar(
        x=comps,
        y=tickers,
        orientation="h",
        marker_color=["#3b82f6", "#6366f1", "#8b5cf6"],
        text=[f"{v:.2f}" for v in comps],
        textposition="inside",
        textfont=dict(color="#fff", size=13),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=210,
        margin=dict(t=12, b=12, l=10, r=10),
        xaxis=dict(range=[0, 1], color="#475569", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(color="#94a3b8", tickfont=dict(size=11, color="#e2e8f0")),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('<div class="vspace-md"></div>', unsafe_allow_html=True)


# ── Scene 5 — Backtest Replay ─────────────────────────────────────────────────

def render_scene_5_backtest() -> None:
    equity = _backtest_equity()
    n = len(equity)

    st.markdown("""
    <div class="scene-header" style="padding-bottom:8px">
      <div class="scene-tag">Backtest Replay — 2022 → 2025</div>
    </div>
    """, unsafe_allow_html=True)

    if "play_frame" not in st.session_state:
        st.session_state["play_frame"] = n - 1
    if "is_playing" not in st.session_state:
        st.session_state["is_playing"] = False

    cur_frame = st.session_state.get("play_frame", n-1)
    current_val = equity[cur_frame]

    # Hero tile — design-system tile with count-up value + equity sparkline
    _spk = sparkline(
        equity[: cur_frame + 1] if cur_frame >= 1 else equity[:2],
        width=120, height=34, color="#06b6d4",
    )
    st.markdown(
        hero_tile(
            label="PORTFOLIO VALUE — DEMO REPLAY",
            value=f"${current_val:,.0f}",
            sub="Apr 2022 → Apr 2025 &bull; synthetic",
            sparkline_html=_spk,
        ),
        unsafe_allow_html=True,
    )

    # Chart placeholder
    chart_slot = st.empty()

    def _make_chart(frame: int) -> go.Figure:
        x = list(range(frame + 1))
        y = equity[: frame + 1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode="lines",
            line=dict(color="#3b82f6", width=2.5),
            fill="toself",
            fillcolor="rgba(59,130,246,0.10)",
        ))
        # SPY baseline
        spy_end = 100_000 * (1.075 ** (frame / 52))
        fig.add_hline(
            y=spy_end, line_dash="dot", line_color="#475569",
            annotation_text="SPY", annotation_font_color="#475569",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=240,
            margin=dict(t=10, b=10, l=10, r=10),
            xaxis=dict(color="#334155", gridcolor="rgba(255,255,255,0.04)", showticklabels=False),
            yaxis=dict(color="#475569", gridcolor="rgba(255,255,255,0.04)",
                       tickformat="$,.0f", tickfont=dict(size=10)),
            showlegend=False,
        )
        return fig

    chart_slot.plotly_chart(
        _make_chart(st.session_state.get("play_frame", n-1)),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # Play / Reset buttons
    col_play, col_reset = st.columns([2, 1])
    with col_play:
        play_label = "⏸ Pause" if st.session_state["is_playing"] else "▶ Play"
        if st.button(play_label, use_container_width=True, key="backtest_play"):
            st.session_state["is_playing"] = not st.session_state["is_playing"]
            if st.session_state["is_playing"] and st.session_state["play_frame"] >= n - 1:
                st.session_state["play_frame"] = 0
            st.rerun()
    with col_reset:
        if st.button("↺ Reset", use_container_width=True, key="backtest_reset"):
            st.session_state["play_frame"] = n - 1
            st.session_state["is_playing"] = False
            st.rerun()

    # Animation loop — runs synchronously (OK for demo recording)
    if st.session_state["is_playing"]:
        start_frame = st.session_state["play_frame"]
        for frame in range(start_frame, n):
            st.session_state["play_frame"] = frame
            val = equity[frame]
            chart_slot.plotly_chart(
                _make_chart(frame),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            time.sleep(0.04)
        st.session_state["is_playing"] = False

    st.markdown(
        f'<div style="display:flex;align-items:baseline;gap:10px;justify-content:center;margin-top:6px;">'
        f'<span style="color:#94a3b8;font-size:0.8rem;text-transform:uppercase;'
        f'letter-spacing:0.12em;font-weight:600;">Sharpe</span>'
        f'{count_up_number(1.67, decimals=2, size=40, color="#06b6d4")}'
        f'</div>'
        f'<div style="text-align:center"><div class="caption">'
        f'CAGR 23.6% &middot; beats SPY 6/6</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="vspace-md"></div>', unsafe_allow_html=True)


# ── Scene 6 — Per-Stock Explainability ────────────────────────────────────────

def render_scene_6_explain() -> None:
    st.markdown(
        f'<div class="scene-header" style="padding-bottom:8px">'
        f'<div class="scene-tag" style="display:flex;align-items:center;gap:8px;justify-content:center;">'
        f'{animated_icon("search", size=16, color="#06b6d4")}'
        f'Signal Explainability</div>'
        f'<div class="ticker-badge">DEMO_NVDA</div></div>',
        unsafe_allow_html=True,
    )

    bars = _DEMO_SHAP
    labels = [b["label"] for b in bars]
    values = [b["value"] for b in bars]
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{'+' if v>=0 else ''}{v:+.2f}" for v in values],
        textposition="outside",
        textfont=dict(color="#e2e8f0", size=12),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=260,
        margin=dict(t=10, b=10, l=10, r=50),
        xaxis=dict(
            range=[-0.4, 0.45],
            color="#334155",
            gridcolor="rgba(255,255,255,0.05)",
            zeroline=True,
            zerolinecolor="#334155",
            zerolinewidth=1.5,
            showticklabels=False,
        ),
        yaxis=dict(color="#94a3b8", tickfont=dict(size=11, color="#e2e8f0")),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("""
    <div style="text-align:center">
      <div class="buy-score">BUY 0.82</div>
      <div class="caption">Pick any ticker. See why.</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="vspace-lg"></div>', unsafe_allow_html=True)


# ── Scene 7 — High-Edge Tier Cards ────────────────────────────────────────────

def render_scene_7_tiers() -> None:
    st.markdown("""
    <div class="scene-header">
      <div class="scene-tag">Edge Tiers — 3-Year Holdout</div>
    </div>
    """, unsafe_allow_html=True)

    # Tier count cards (pure HTML for precise layout control)
    tier_html = '<div class="tier-row">'
    for label, count, color in _TIER_COUNTS:
        tier_html += f"""
        <div class="tier-card">
          <div class="tier-dot" style="background:{color}"></div>
          <div class="tier-count">{count}</div>
          <div class="tier-label">TIER {label}</div>
        </div>"""
    tier_html += "</div>"
    st.markdown(tier_html, unsafe_allow_html=True)

    st.markdown(
        '<div class="caption" style="text-align:center">'
        'Per-ticker edge measured on 3-year holdout'
        '</div>',
        unsafe_allow_html=True,
    )

    # TIER_S ticker list
    st.markdown(
        '<div class="card"><div class="scene-tag" style="margin-bottom:8px">TIER S — TOP PICKS</div>'
        '<div class="ticker-list">',
        unsafe_allow_html=True,
    )
    for t in _TIER_S_TICKERS:
        st.markdown(
            f'<div class="ticker-list-row">'
            f'  <span class="ticker-sym">{t["ticker"]}</span>'
            f'  <span class="ticker-rate">✓ {t["hit_rate"]} hit rate</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="vspace-lg"></div>', unsafe_allow_html=True)


# ── Scene 8 — Outro / Share Card ──────────────────────────────────────────────

def render_scene_8_outro() -> None:
    st.markdown("""
    <div class="scene-header">
      <div class="scene-tag">About</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="end-card">
      <div class="end-logo" style="display:flex;align-items:center;gap:10px;justify-content:center;">
        """ + animated_icon("rocket", size=22, color="#67e8f9") + """ pocket-quant</div>

      <div class="end-stat"><strong>22 + 12</strong> ML experiments</div>
      <div class="end-stat"><strong>39 years</strong> macro brain</div>
      <div class="end-stat"><strong>Multi-account · Live orders · Real safety</strong></div>

      <div class="qr-placeholder">QR code</div>
      <div class="small-caps" style="margin-top:4px">scan to learn more</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="vspace-lg"></div>', unsafe_allow_html=True)


# ── Scene divider helper ──────────────────────────────────────────────────────

def _divider() -> None:
    st.markdown('<div class="scene-divider" style="margin:32px auto"></div>', unsafe_allow_html=True)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    # Demo watermark at very top (collapsed — minimal)
    st.markdown(
        '<div style="text-align:center;padding:8px 0 0;font-size:0.68rem;'
        'color:#334155;letter-spacing:0.1em;text-transform:uppercase">'
        '📊 pocket-quant &nbsp;·&nbsp; DEMO</div>',
        unsafe_allow_html=True,
    )

    # Scene 1 — Hook (fullscreen iframe)
    render_scene_1_hook()

    _divider()

    # Scene 2 — Crash Risk Gauge
    render_scene_2_gauge()

    _divider()

    # Scene 3 — Multi-Factor Radar
    render_scene_3_radar()

    _divider()

    # Scene 4 — Layer Toggles
    render_scene_4_toggles()

    _divider()

    # Scene 5 — Backtest Replay
    render_scene_5_backtest()

    _divider()

    # Scene 6 — Per-Stock Explainability
    render_scene_6_explain()

    _divider()

    # Scene 7 — High-Edge Tier Cards
    render_scene_7_tiers()

    _divider()

    # Scene 8 — Outro / Share Card
    render_scene_8_outro()


import os as _os

_in_pytest = "PYTEST_CURRENT_TEST" in _os.environ
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx as _get_ctx
    _has_ctx = _get_ctx() is not None
except Exception:
    _has_ctx = False

if not _in_pytest and _has_ctx:
    main()
