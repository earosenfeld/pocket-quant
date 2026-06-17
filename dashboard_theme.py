"""
pocket-quant dashboard design system.

Single source of truth for visual identity:
- Design tokens (colors, typography, spacing, radius, shadows, transitions)
- `inject_global_css()` — emits the unified <style> block (called once near top of dashboard)
- Reusable Python component helpers (metric_card, status_pill_html, section_header,
  brand_header, action_caption, plotly_theme)

Icons are owned by ui_icons.py (Lucide SVG set). This module re-exports `icon`
for convenience so dashboard code only needs to import from one place.
"""
from __future__ import annotations

import streamlit as st

from ui_icons import icon as icon, status_pill as _ui_status_pill  # re-export

# ── Design tokens ─────────────────────────────────────────────────────────────

COLORS = {
    # Backgrounds
    "bg_primary":   "#0a0f1c",
    "bg_secondary": "#0f172a",
    "bg_tertiary":  "#1e293b",
    "bg_elevated":  "#334155",
    # Borders
    "border":        "#1e293b",
    "border_subtle": "#334155",
    # Accent (cyan brand)
    "accent_primary":         "#0891b2",
    "accent_primary_hover":   "#06b6d4",
    "accent_primary_pressed": "#0e7490",
    # Semantic accents
    "accent_success": "#10b981",
    "accent_warning": "#f59e0b",
    "accent_danger":  "#ef4444",
    "accent_info":    "#6366f1",
    # Text
    "text_primary":   "#f1f5f9",
    "text_secondary": "#cbd5e1",
    "text_tertiary":  "#94a3b8",
    "text_disabled":  "#64748b",
}

# Light-mode palette — same accents (cyan brand stays), inverted backgrounds + text.
# Activated via `@media (prefers-color-scheme: light)` in _global_css().
COLORS_LIGHT = {
    "bg_primary":   "#ffffff",
    "bg_secondary": "#f8fafc",
    "bg_tertiary":  "#f1f5f9",
    "bg_elevated":  "#e2e8f0",
    "border":        "#e2e8f0",
    "border_subtle": "#cbd5e1",
    "accent_primary":         "#0891b2",
    "accent_primary_hover":   "#06b6d4",
    "accent_primary_pressed": "#0e7490",
    "accent_success": "#059669",
    "accent_warning": "#d97706",
    "accent_danger":  "#dc2626",
    "accent_info":    "#4f46e5",
    "text_primary":   "#0f172a",
    "text_secondary": "#334155",
    "text_tertiary":  "#64748b",
    "text_disabled":  "#94a3b8",
}


class _CssVarPalette:
    """Read-only mapping that returns `var(--pq-<key>)` for any color key.

    Used inside _global_css() so the emitted CSS references CSS custom properties
    instead of hard-coded hex values. Lets `@media (prefers-color-scheme: light)`
    swap the entire palette by overriding the :root vars — no f-string duplication.
    """
    def __getitem__(self, key: str) -> str:
        return f"var(--pq-{key.replace('_', '-')})"

TYPOGRAPHY = {
    "font_family":  "'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif",
    "font_mono":    "'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace",
    "display":      ("32px", "700", "-0.025em"),
    "h1":           ("24px", "600", "-0.02em"),
    "h2":           ("20px", "600", "-0.015em"),
    "h3":           ("18px", "600", "0"),
    "body":         ("14px", "400", "0"),
    "small":        ("12px", "400", "0"),
}

SPACING = {
    "xs":  "4px", "sm":  "8px", "md":  "12px", "lg":  "16px",
    "xl":  "24px", "2xl": "32px", "3xl": "48px", "4xl": "64px",
}

RADIUS = {"sm": "6px", "md": "8px", "lg": "12px", "xl": "16px", "pill": "9999px"}

SHADOWS = {
    "sm":        "0 1px 2px rgba(0,0,0,0.3)",
    "md":        "0 4px 6px rgba(0,0,0,0.35), 0 2px 4px rgba(0,0,0,0.2)",
    "lg":        "0 10px 15px rgba(0,0,0,0.4), 0 4px 6px rgba(0,0,0,0.2)",
    "glow_cyan": "0 0 24px rgba(8,145,178,0.35)",
}

TRANSITIONS = {
    "fast": "150ms cubic-bezier(0.4, 0, 0.2, 1)",
    "base": "200ms cubic-bezier(0.4, 0, 0.2, 1)",
}


# ── Global CSS ────────────────────────────────────────────────────────────────

def _global_css() -> str:
    c = COLORS
    return f"""
<style>
  /* Inter + JetBrains Mono via Google Fonts */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

  /* Streamlit chrome — hide ONLY the deploy/menu/toolbar items.
     DO NOT hide <header> or [data-testid="stHeader"] — they contain the
     sidebar collapse chevron. Hiding them kills the only way to open the sidebar. */
  [data-testid="stToolbar"],[data-testid="stDecoration"],
  [data-testid="stStatusWidget"],
  [data-testid="stAppDeployButton"],[data-testid="stMainMenu"],
  footer,#MainMenu,button[kind="header"] {{ display:none!important; }}
  /* Keep stHeader visible but transparent + ensure the sidebar chevron sits on top */
  [data-testid="stHeader"] {{ background:transparent!important; }}
  [data-testid="stSidebarCollapseButton"],
  [data-testid="stSidebarCollapsedControl"],
  button[kind="headerNoPadding"][aria-label*="sidebar" i] {{
    display:flex!important; visibility:visible!important; opacity:1!important;
    z-index:999999!important; position:relative!important;
  }}
  [aria-label*="Deploy" i],[title*="Deploy" i] {{ display:none!important; }}

  /* Body / base */
  html, body, [class*="css"] {{
    font-family: {TYPOGRAPHY["font_family"]};
    color: {c["text_primary"]};
  }}
  .main .block-container {{ padding:0.6rem 1.6rem 1.2rem; max-width:1400px; }}

  /* ── Card primitives ─────────────────────────────────────────────────── */
  .card {{ background:{c["bg_secondary"]}; border:1px solid {c["border"]}; border-radius:{RADIUS["lg"]};
          padding:14px 16px; margin-bottom:10px; }}
  .card-title {{ color:{c["text_tertiary"]}; font-size:12px; text-transform:uppercase;
                letter-spacing:0.06em; margin-bottom:6px; font-weight:500; }}
  .card-value {{ color:{c["text_primary"]}; font-size:22px; font-weight:600; }}
  .card-sub   {{ color:{c["text_tertiary"]}; font-size:13px; margin-top:4px; }}

  /* ── Metric card (Fitbit/Apple-Health) ────────────────────────────────── */
  .pq-metric-card {{
    background: {c["bg_secondary"]}; border:1px solid {c["border"]};
    border-radius: {RADIUS["lg"]}; padding: 20px 22px;
    transition: background {TRANSITIONS["base"]}, border-color {TRANSITIONS["base"]}, transform {TRANSITIONS["base"]};
    position: relative;
  }}
  .pq-metric-card:hover {{
    background: {c["bg_tertiary"]}; border-color:{c["border_subtle"]};
    transform: translateY(-1px);
  }}
  .pq-metric-card .pq-metric-icon {{
    position:absolute; top:16px; right:18px;
    color:{c["text_tertiary"]}; opacity:0.85;
  }}
  .pq-metric-card .pq-metric-label {{
    color:{c["text_tertiary"]}; font-size:11px; font-weight:600;
    text-transform:uppercase; letter-spacing:0.08em; margin-bottom:10px;
  }}
  .pq-metric-card .pq-metric-value {{
    color:{c["text_primary"]}; font-size:32px; font-weight:700;
    letter-spacing:-0.02em; line-height:1.1; font-family:{TYPOGRAPHY["font_mono"]};
  }}
  .pq-metric-card .pq-metric-delta {{
    font-size:12px; font-weight:500; margin-top:6px;
  }}
  .pq-metric-card .pq-metric-band {{ margin-top:10px; }}

  /* ── Badges (legacy BUY/SELL/HOLD) ───────────────────────────────────── */
  .badge      {{ display:inline-block; padding:3px 10px; border-radius:{RADIUS["pill"]};
                font-size:11px; font-weight:600; letter-spacing:0.3px; }}
  .badge-buy  {{ background:rgba(16,185,129,0.12); color:{c["accent_success"]}; border:1px solid rgba(16,185,129,0.35); }}
  .badge-sell {{ background:rgba(239,68,68,0.12);  color:{c["accent_danger"]};  border:1px solid rgba(239,68,68,0.35); }}
  .badge-hold {{ background:rgba(245,158,11,0.12); color:{c["accent_warning"]}; border:1px solid rgba(245,158,11,0.35); }}

  /* ── Status pill (success/warning/danger/info/neutral) ───────────────── */
  .pq-pill {{
    display:inline-flex; align-items:center; gap:6px;
    padding:4px 12px; border-radius:{RADIUS["pill"]};
    font-size:12px; font-weight:500; line-height:1.4;
  }}
  .pq-pill .pq-dot {{ width:8px; height:8px; border-radius:50%; box-shadow:0 0 6px currentColor; }}
  .pq-pill.success {{ background:rgba(16,185,129,0.12); color:{c["accent_success"]}; }}
  .pq-pill.warning {{ background:rgba(245,158,11,0.12); color:{c["accent_warning"]}; }}
  .pq-pill.danger  {{ background:rgba(239,68,68,0.12);  color:{c["accent_danger"]};  }}
  .pq-pill.info    {{ background:rgba(99,102,241,0.12); color:{c["accent_info"]};    }}
  .pq-pill.neutral {{ background:rgba(148,163,184,0.12); color:{c["text_tertiary"]}; }}

  /* ── Section header (consistent page sectioning) ─────────────────────── */
  .pq-section-header {{ margin: 22px 0 10px; }}
  .pq-section-header .pq-section-title {{
    color:{c["text_primary"]}; font-size:20px; font-weight:600;
    letter-spacing:-0.015em; display:flex; align-items:center; gap:10px;
  }}
  .pq-section-header .pq-section-subtitle {{
    color:{c["text_tertiary"]}; font-size:13px; margin-top:2px;
  }}
  .pq-section-header .pq-section-icon {{ color:{c["accent_primary_hover"]}; }}

  /* ── Position rows ───────────────────────────────────────────────────── */
  .pos-row    {{ display:flex; justify-content:space-between; align-items:center;
                padding:10px 12px; border-bottom:1px solid {c["border"]}; }}
  .pos-tkr    {{ color:{c["text_primary"]}; font-weight:600; font-size:15px;
                font-family:{TYPOGRAPHY["font_mono"]}; }}
  .pos-meta   {{ color:{c["text_tertiary"]}; font-size:12px; margin-top:2px; }}
  .pos-reason {{ color:{c["text_tertiary"]}; font-size:12px; flex:1; padding-left:14px;
                font-style:italic; }}

  /* ── Crash banner (legacy compatibility) ─────────────────────────────── */
  .crash-banner {{ background:linear-gradient(135deg,#0e3d24,#0a2a1a);
                  border:1px solid #1f6e3a; border-radius:{RADIUS["lg"]};
                  padding:18px 20px; margin-bottom:12px; }}
  .crash-banner.warn   {{ background:linear-gradient(135deg,#3d2c0e,#2a1a00); border-color:#6e521f; }}
  .crash-banner.danger {{ background:linear-gradient(135deg,#3d0e0e,#2a0a0a); border-color:#6e1f1f; }}
  .crash-num    {{ font-size:42px; font-weight:700; line-height:1; color:{c["accent_success"]};
                  font-family:{TYPOGRAPHY["font_mono"]}; letter-spacing:-0.02em; }}
  .crash-label  {{ color:{c["text_tertiary"]}; font-size:13px; text-transform:uppercase;
                  letter-spacing:0.08em; margin-top:6px; }}
  .crash-trend  {{ font-size:13px; margin-top:6px; }}
  .posture-bar  {{ background:{c["bg_primary"]}; border:1px solid {c["border"]}; border-radius:{RADIUS["md"]};
                  padding:10px 16px; margin-bottom:10px;
                  font-size:14px; color:{c["text_primary"]}; font-weight:500;
                  position:relative; overflow:hidden; }}
  .posture-bar::before {{ content:""; position:absolute; top:0; left:-100%; height:100%; width:60%;
                          background:linear-gradient(90deg, transparent, {c["accent_primary"]}33, transparent);
                          animation: pq-posture-shimmer 5.5s ease-in-out infinite; pointer-events:none; }}
  @keyframes pq-posture-shimmer {{
    0%   {{ left:-60%; }}
    60%  {{ left:120%; }}
    100% {{ left:120%; }}
  }}

  /* ── Cinematic SVG ring + gauge animations (load-in + idle pulse) ─────── */
  /* Hero crash-score number: subtle entrance fade+rise so it lands cleanly on demo recordings */
  .crash-num {{ animation: pq-num-rise 0.9s cubic-bezier(.16,1,.3,1) both; }}
  @keyframes pq-num-rise {{
    0%   {{ opacity:0; transform:translateY(8px); letter-spacing:0.06em; }}
    100% {{ opacity:1; transform:translateY(0);  letter-spacing:-0.02em; }}
  }}

  /* Progress ring: sweep the stroke in on load, then idle glow pulse */
  .pq-ring-progress {{
    transform-origin: center;
    animation: pq-ring-sweep 1.1s cubic-bezier(.16,1,.3,1) both,
               pq-ring-glow  3.2s ease-in-out 1.1s infinite;
  }}
  @keyframes pq-ring-sweep {{
    0%   {{ stroke-dashoffset: 999; opacity:0.2; }}
    100% {{ stroke-dashoffset: 0;   opacity:1;   }}
  }}
  @keyframes pq-ring-glow {{
    0%, 100% {{ filter: drop-shadow(0 0 4px var(--ring-glow, #0891b2)55); }}
    50%      {{ filter: drop-shadow(0 0 12px var(--ring-glow, #0891b2)cc); }}
  }}

  /* VIX gauge: arc sweep in, then needle settle into position */
  .pq-gauge-progress {{ animation: pq-ring-sweep 1.2s cubic-bezier(.16,1,.3,1) both; }}
  .pq-gauge-needle {{
    transform-origin: center;
    animation: pq-needle-settle 1.4s cubic-bezier(.34,1.56,.64,1) both;
  }}
  @keyframes pq-needle-settle {{
    0%   {{ transform: rotate(-65deg); opacity:0; }}
    40%  {{ opacity:1; }}
    70%  {{ transform: rotate(8deg); }}
    100% {{ transform: rotate(0deg); }}
  }}

  /* TODAY'S BUYS / SELLS pos-rows: stagger in so the eye lands one-at-a-time on demos */
  .pos-row {{ animation: pq-row-in 0.5s cubic-bezier(.16,1,.3,1) both; }}
  .pos-row:nth-of-type(1) {{ animation-delay: 0.05s; }}
  .pos-row:nth-of-type(2) {{ animation-delay: 0.15s; }}
  .pos-row:nth-of-type(3) {{ animation-delay: 0.25s; }}
  .pos-row:nth-of-type(4) {{ animation-delay: 0.35s; }}
  @keyframes pq-row-in {{
    0%   {{ opacity:0; transform:translateX(-6px); }}
    100% {{ opacity:1; transform:translateX(0);    }}
  }}

  /* ── Crash-score count-up (0 → target on render) ──────────────────────── */
  /* Uses CSS @property so the integer custom prop animates; counter() prints it. */
  @property --crash-counter {{
    syntax: "<integer>";
    inherits: false;
    initial-value: 0;
  }}
  .crash-num-countup {{
    --crash-counter: 0;
    animation: pq-crash-count 1.6s cubic-bezier(.16,1,.3,1) 0.1s forwards,
               pq-num-rise 0.9s cubic-bezier(.16,1,.3,1) both;
    counter-reset: crash var(--crash-counter);
  }}
  .crash-num-countup .crash-num-counter::after {{ content: counter(crash); }}
  @keyframes pq-crash-count {{
    to {{ --crash-counter: var(--crash-target, 0); }}
  }}

  /* ── Animated gradient mesh behind hero crash-banner (Stripe-style) ───── */
  .crash-banner {{ position:relative; overflow:hidden; isolation:isolate; }}
  .crash-banner > * {{ position:relative; z-index:1; }}
  .crash-banner::before, .crash-banner::after {{
    content:""; position:absolute; z-index:0; border-radius:50%;
    filter: blur(48px); opacity:0.55; pointer-events:none;
  }}
  .crash-banner::before {{
    width:280px; height:280px; left:-60px; top:-80px;
    background: radial-gradient(circle, {c["accent_primary"]}99, transparent 70%);
    animation: pq-blob-drift-a 18s ease-in-out infinite;
  }}
  .crash-banner::after {{
    width:240px; height:240px; right:-50px; bottom:-70px;
    background: radial-gradient(circle, #3fb95080, transparent 70%);
    animation: pq-blob-drift-b 22s ease-in-out infinite;
  }}
  .crash-banner.warn::after  {{ background: radial-gradient(circle, #d2992280, transparent 70%); }}
  .crash-banner.danger::before {{ background: radial-gradient(circle, #f8514999, transparent 70%); }}
  .crash-banner.danger::after  {{ background: radial-gradient(circle, #d2992280, transparent 70%); }}
  @keyframes pq-blob-drift-a {{
    0%, 100% {{ transform: translate(0, 0)        scale(1); }}
    33%      {{ transform: translate(40px, 30px)  scale(1.15); }}
    66%      {{ transform: translate(-20px, 50px) scale(0.9); }}
  }}
  @keyframes pq-blob-drift-b {{
    0%, 100% {{ transform: translate(0, 0)         scale(1); }}
    33%      {{ transform: translate(-30px, -40px) scale(1.1); }}
    66%      {{ transform: translate(50px, -20px)  scale(0.95); }}
  }}

  /* ── VIX active-band pulse (the ● NOW cell breathes) ──────────────────── */
  .vix-band-now {{
    animation: pq-vix-pulse 2.6s ease-in-out infinite !important;
  }}
  @keyframes pq-vix-pulse {{
    0%, 100% {{ box-shadow: 0 0  6px var(--vix-band-color, #0891b2)55,
                            inset 0 0 0 1px var(--vix-band-color, #0891b2)44; }}
    50%      {{ box-shadow: 0 0 22px var(--vix-band-color, #0891b2)cc,
                            inset 0 0 0 1px var(--vix-band-color, #0891b2)88; }}
  }}

  /* ── Sparkline: draw the line in on load, end-dot pulses forever ──────── */
  .pq-sparkline-line {{
    stroke-dasharray: 600;
    stroke-dashoffset: 600;
    animation: pq-spk-draw 1.4s cubic-bezier(.16,1,.3,1) 0.25s forwards;
  }}
  @keyframes pq-spk-draw {{
    to {{ stroke-dashoffset: 0; }}
  }}
  .pq-anim-pulse-dot {{
    transform-origin: center;
    transform-box: fill-box;
    animation: pq-dot-pulse 1.7s ease-in-out 1.4s infinite;
  }}
  @keyframes pq-dot-pulse {{
    0%, 100% {{ transform: scale(1);   opacity: 1;   }}
    50%      {{ transform: scale(1.7); opacity: 0.55; }}
  }}

  /* ── Sector momentum tile heatmap (STRONG glow, stagger-in) ───────────── */
  .sector-tile-row {{
    display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 14px 0;
  }}
  .sector-tile {{
    flex: 1 1 90px; min-width:78px; padding:8px 6px; border-radius:6px;
    background: #0d1117;
    border: 1px solid var(--tile-color, #2a313a);
    text-align:center;
    animation: pq-tile-in 0.55s cubic-bezier(.16,1,.3,1) both;
    animation-delay: var(--tile-stagger, 0s);
    transition: transform 0.2s, box-shadow 0.2s;
    cursor: help;
  }}
  .sector-tile:hover {{
    transform: translateY(-2px);
    box-shadow: 0 4px 14px var(--tile-color, #0891b2)55;
  }}
  .sector-tile-ticker {{ font-size:11px; color:#8b949e; font-weight:600;
                         letter-spacing:0.04em; }}
  .sector-tile-score  {{ font-size:14px; font-weight:700; margin-top:2px;
                         font-family:{TYPOGRAPHY["font_mono"]}; }}
  .sector-tile-strong {{
    background: linear-gradient(135deg, #0e2418, #0a1a10);
    animation: pq-tile-in 0.55s cubic-bezier(.16,1,.3,1) both,
               pq-tile-glow 3.4s ease-in-out infinite;
    animation-delay: var(--tile-stagger, 0s), calc(var(--tile-stagger, 0s) + 0.6s);
  }}
  .sector-tile-weak {{
    background: linear-gradient(135deg, #241010, #1a0a0a);
  }}
  @keyframes pq-tile-in {{
    0%   {{ opacity:0; transform: translateY(6px) scale(0.96); }}
    100% {{ opacity:1; transform: translateY(0)   scale(1);    }}
  }}
  @keyframes pq-tile-glow {{
    0%, 100% {{ box-shadow: 0 0  4px var(--tile-color, #3fb950)33; }}
    50%      {{ box-shadow: 0 0 18px var(--tile-color, #3fb950)aa; }}
  }}

  /* ── Per-account portfolio cards (Portfolio Status) ───────────────────── */
  .pq-acct-card {{
    position:relative;
    border:1px solid #2a313a; border-radius:10px;
    padding:14px 14px 12px 14px; height:100%;
    background:linear-gradient(180deg, #0f1620 0%, #0a0f1c 100%);
    overflow:hidden;
    animation: pq-acct-rise 0.7s cubic-bezier(.16,1,.3,1) both;
    animation-delay: var(--acct-stagger, 0s);
    transition: border-color 0.2s, transform 0.2s, box-shadow 0.2s;
  }}
  .pq-acct-card::before {{
    content:""; position:absolute; top:-40px; left:-40px;
    width:140px; height:140px; border-radius:50%;
    background: radial-gradient(circle, var(--acct-glow, #0891b2)33, transparent 70%);
    filter: blur(20px); pointer-events:none; z-index:0;
    animation: pq-acct-orb 9s ease-in-out infinite;
  }}
  .pq-acct-card > * {{ position:relative; z-index:1; }}
  .pq-acct-card:hover {{
    transform: translateY(-3px);
    border-color: var(--acct-glow, #0891b2);
    box-shadow: 0 8px 24px var(--acct-glow, #0891b2)33;
  }}
  .pq-acct-label  {{ font-size:12px; color:#8b949e; font-weight:600;
                     letter-spacing:0.06em; text-transform:uppercase; }}
  .pq-acct-total  {{ font-size:26px; color:#e6edf3; font-weight:700;
                     margin:4px 0 2px 0; letter-spacing:-0.02em;
                     font-family:{TYPOGRAPHY["font_mono"]};
                     animation: pq-acct-money-zoom 0.9s cubic-bezier(.16,1,.3,1) both;
                     animation-delay: calc(var(--acct-stagger, 0s) + 0.15s); }}
  .pq-acct-meta   {{ color:#8b949e; font-size:11px; margin-bottom:8px; }}
  .pq-acct-pl     {{ font-size:13px; font-weight:600; margin-top:6px; }}
  .pq-acct-pl-pos {{ color:#3fb950; }}
  .pq-acct-pl-neg {{ color:#f85149; }}

  /* Cash allocation bar with animated fill */
  .pq-cash-bar {{
    position:relative; height:14px; background:#0d1117;
    border:1px solid #2a313a; border-radius:7px; overflow:hidden;
    margin-top:4px;
  }}
  .pq-cash-bar-fill {{
    position:absolute; top:0; left:0; height:100%;
    width: var(--cash-pct, 0%);
    background:linear-gradient(90deg, #0891b2 0%, #22d3ee 100%);
    border-radius:7px;
    transform-origin: left center;
    animation: pq-cash-fill 1.2s cubic-bezier(.16,1,.3,1) both;
    animation-delay: calc(var(--acct-stagger, 0s) + 0.35s);
    box-shadow: 0 0 8px #0891b266;
  }}
  .pq-cash-bar-label {{
    position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
    font-size:10px; color:#e6edf3; font-weight:600; letter-spacing:0.04em;
    text-shadow: 0 0 4px rgba(0,0,0,0.8);
  }}

  @keyframes pq-acct-rise {{
    0%   {{ opacity:0; transform: translateY(12px); }}
    100% {{ opacity:1; transform: translateY(0);    }}
  }}
  @keyframes pq-acct-money-zoom {{
    0%   {{ opacity:0; transform: scale(0.7);   filter: blur(4px); }}
    60%  {{ opacity:1; transform: scale(1.04);  filter: blur(0); }}
    100% {{ opacity:1; transform: scale(1);     filter: blur(0); }}
  }}
  @keyframes pq-cash-fill {{
    0%   {{ transform: scaleX(0); }}
    100% {{ transform: scaleX(1); }}
  }}
  @keyframes pq-acct-orb {{
    0%, 100% {{ transform: translate(0, 0)        scale(1); }}
    50%      {{ transform: translate(20px, 18px)  scale(1.15); }}
  }}

  /* ── Today's Action Items: animated card grid (replaces dataframe) ────── */
  .pq-cat-header {{
    display:flex; justify-content:space-between; align-items:baseline;
    margin: 14px 0 8px 0; padding-bottom:6px;
    border-bottom: 1px solid {c["border"]};
    animation: pq-cat-slide 0.5s cubic-bezier(.16,1,.3,1) both;
    animation-delay: var(--cat-stagger, 0s);
  }}
  .pq-cat-title {{ font-size:13px; color:#e6edf3; font-weight:700;
                   letter-spacing:0.04em; text-transform:uppercase; }}
  .pq-cat-count {{ font-size:11px; color:#8b949e; }}
  @keyframes pq-cat-slide {{
    0%   {{ opacity:0; transform: translateX(-8px); }}
    100% {{ opacity:1; transform: translateX(0);    }}
  }}

  .pq-action-grid {{
    display:grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap:10px; margin-bottom:8px;
  }}
  .pq-action-card {{
    position:relative; padding:12px 14px;
    background: linear-gradient(180deg, #0f1620, #0a0f1c);
    border:1px solid {c["border"]}; border-left: 3px solid var(--ac-color, #0891b2);
    border-radius:8px;
    animation: pq-acct-rise 0.55s cubic-bezier(.16,1,.3,1) both;
    animation-delay: var(--ac-stagger, 0s);
    transition: transform 0.18s, border-color 0.18s, box-shadow 0.18s;
  }}
  .pq-action-card:hover {{
    transform: translateY(-2px);
    border-color: var(--ac-color, #0891b2);
    box-shadow: 0 6px 18px var(--ac-glow, #0891b255);
  }}
  .pq-action-badge {{
    display:inline-block; padding:2px 8px; border-radius:4px;
    font-size:10px; font-weight:700; letter-spacing:0.06em;
    background: var(--ac-color, #0891b2); color:#0a0f1c;
  }}
  .pq-action-ticker {{ font-size:18px; font-weight:700; color:#e6edf3;
                       margin-top:6px; font-family:{TYPOGRAPHY["font_mono"]};
                       letter-spacing:-0.02em; }}
  .pq-action-meta {{ display:flex; justify-content:space-between; align-items:center;
                     margin-top:4px; font-size:11px; }}
  .pq-action-account {{ color:#8b949e; }}
  .pq-action-dollars {{ color:#e6edf3; font-weight:600;
                        font-family:{TYPOGRAPHY["font_mono"]}; }}
  .pq-action-why {{ color:#8b949e; font-size:11px; margin-top:8px;
                    line-height:1.4; font-style:italic; }}

  /* ── Crash scenario likelihood cards (rings) ──────────────────────────── */
  .pq-scen-card {{
    position:relative;
    background:linear-gradient(180deg,#0f1620,#0a0f1c);
    border:1px solid var(--scen-color, #2a313a);
    border-radius:10px; padding:14px 10px 12px 10px;
    text-align:center;
    animation: pq-acct-rise 0.6s cubic-bezier(.16,1,.3,1) both;
    animation-delay: var(--scen-stagger, 0s);
    transition: transform 0.18s, box-shadow 0.18s;
  }}
  .pq-scen-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 6px 20px var(--scen-color, #0891b2)55;
  }}
  .pq-scen-name {{ color:#e6edf3; font-size:11px; font-weight:700;
                   letter-spacing:0.08em; text-transform:uppercase;
                   margin-bottom:8px; }}
  .pq-scen-ring {{ display:flex; justify-content:center; align-items:center;
                   margin:4px 0; }}
  .pq-scen-sub  {{ color:#8b949e; font-size:10px; margin-top:6px;
                   letter-spacing:0.05em; }}

  /* ── Allocation Framework actual-vs-target bars ───────────────────────── */
  .pq-avt-grid {{ display:flex; flex-direction:column; gap:8px; margin:10px 0 14px 0; }}
  .pq-avt-row {{
    display:grid; grid-template-columns: 70px 1fr 60px;
    align-items:center; gap:10px;
    animation: pq-cat-slide 0.5s cubic-bezier(.16,1,.3,1) both;
    animation-delay: var(--avt-stagger, 0s);
  }}
  .pq-avt-label {{ font-size:12px; color:#e6edf3; font-weight:600;
                   letter-spacing:0.04em; text-transform:uppercase; }}
  .pq-avt-track {{
    position:relative; height:22px; background:#0d1117;
    border:1px solid {c["border"]}; border-radius:11px; overflow:hidden;
  }}
  .pq-avt-fill {{
    position:absolute; top:0; left:0; height:100%;
    width: var(--avt-w, 0%);
    background: linear-gradient(90deg, var(--avt-color, #0891b2)cc, var(--avt-color, #0891b2));
    border-radius:11px;
    transform-origin: left center;
    box-shadow: 0 0 10px var(--avt-color, #0891b2)55;
    animation: pq-cash-fill 1.0s cubic-bezier(.16,1,.3,1) both;
    animation-delay: calc(var(--avt-stagger, 0s) + 0.2s);
  }}
  .pq-avt-target {{
    position:absolute; top:-2px; bottom:-2px; width:2px;
    background:#e6edf3;
    box-shadow: 0 0 6px #e6edf388;
    z-index:2; pointer-events:none;
    animation: pq-target-drop 0.45s cubic-bezier(.34,1.56,.64,1) both;
    animation-delay: calc(var(--avt-stagger, 0s) + 0.9s);
  }}
  .pq-avt-actual-text {{
    position:absolute; top:0; right:8px; height:100%; display:flex;
    align-items:center; font-size:11px; color:#e6edf3; font-weight:700;
    font-family:{TYPOGRAPHY["font_mono"]}; z-index:3;
    text-shadow: 0 0 4px rgba(0,0,0,0.7);
  }}
  .pq-avt-drift {{ font-size:12px; font-weight:700; text-align:right;
                   font-family:{TYPOGRAPHY["font_mono"]}; }}
  @keyframes pq-target-drop {{
    0%   {{ opacity:0; transform: translateY(-10px) scaleY(0.5); }}
    100% {{ opacity:1; transform: translateY(0)     scaleY(1);   }}
  }}

  /* Net cash flow summary with animated bars */
  .pq-summary-card {{
    background: linear-gradient(180deg, #0f1620, #0a0f1c);
    border:1px solid {c["border"]}; border-radius:10px;
    padding:14px 18px; margin-top:10px;
    animation: pq-acct-rise 0.6s cubic-bezier(.16,1,.3,1) 0.4s both;
  }}
  .pq-summary-title {{ font-size:11px; color:#8b949e; font-weight:600;
                       letter-spacing:0.08em; text-transform:uppercase;
                       margin-bottom:10px; }}
  .pq-summary-bar-row {{ display:flex; align-items:center; gap:12px; margin:6px 0; }}
  .pq-summary-label {{ flex-shrink:0; width:140px; font-size:13px; font-weight:700;
                       font-family:{TYPOGRAPHY["font_mono"]}; }}
  .pq-summary-bar-track {{ flex:1; height:14px; background:#0d1117;
                           border:1px solid {c["border"]}; border-radius:7px;
                           overflow:hidden; }}
  .pq-summary-bar-fill {{ height:100%; width: var(--bar-pct, 0%);
                          border-radius:7px;
                          transform-origin: left center;
                          animation: pq-cash-fill 1.0s cubic-bezier(.16,1,.3,1) 0.55s both; }}
  .pq-summary-buy  {{ background: linear-gradient(90deg, #3fb95088, #3fb950); box-shadow: 0 0 8px #3fb95044; }}
  .pq-summary-sell {{ background: linear-gradient(90deg, #f8514988, #f85149); box-shadow: 0 0 8px #f8514944; }}
  .pq-summary-net {{ margin-top:10px; font-size:14px; font-weight:700;
                     text-align:right; font-family:{TYPOGRAPHY["font_mono"]}; }}

  /* Respect users who set reduce-motion */
  @media (prefers-reduced-motion: reduce) {{
    .crash-num, .crash-num-countup, .pq-ring-progress, .pq-gauge-progress,
    .pq-gauge-needle, .pos-row, .posture-bar::before, .vix-band-now,
    .crash-banner::before, .crash-banner::after,
    .pq-sparkline-line, .pq-anim-pulse-dot,
    .sector-tile, .sector-tile-strong,
    .pq-acct-card, .pq-acct-total, .pq-cash-bar-fill,
    .pq-acct-card::before,
    .pq-cat-header, .pq-action-card, .pq-summary-card,
    .pq-summary-bar-fill {{ animation: none !important; }}
    .pq-sparkline-line {{ stroke-dashoffset: 0 !important; }}
    .pq-cash-bar-fill, .pq-summary-bar-fill {{ transform: none !important; }}
  }}

  /* ── Signal card ─────────────────────────────────────────────────────── */
  .sig-card {{ border-radius:{RADIUS["md"]}; padding:12px 14px; margin-bottom:8px;
              background:{c["bg_secondary"]}; border:1px solid {c["border"]};
              transition: border-color {TRANSITIONS["fast"]}, background {TRANSITIONS["fast"]}; }}
  .sig-card:hover {{ border-color:{c["border_subtle"]}; background:{c["bg_tertiary"]}; }}
  .sig-ticker {{ font-size:18px; font-weight:700; color:{c["text_primary"]};
                font-family:{TYPOGRAPHY["font_mono"]}; letter-spacing:-0.01em; }}
  .sig-badge  {{ padding:3px 10px; border-radius:{RADIUS["pill"]}; font-size:11px; font-weight:600; }}
  .sig-detail {{ font-size:12px; color:{c["text_tertiary"]}; margin-top:4px; }}

  /* ── Tables / dataframes ─────────────────────────────────────────────── */
  table {{ color:{c["text_primary"]}!important; font-size:13px; }}
  [data-testid="stDataFrame"] {{
    border:1px solid {c["border"]}; border-radius:{RADIUS["md"]};
    background:{c["bg_secondary"]};
  }}

  /* ── Expanders ───────────────────────────────────────────────────────── */
  [data-testid="stExpander"] {{ border:1px solid {c["border"]}!important; border-radius:{RADIUS["md"]}!important;
                                background:{c["bg_primary"]}; }}
  [data-testid="stExpander"] summary {{ font-weight:500!important; color:{c["text_tertiary"]}!important; }}
  [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {{ display:none!important; }}
  [data-testid="stExpander"] summary::before {{ content:""; display:inline-block; width:16px; height:16px; margin-right:6px; background-color:{c["accent_primary"]}; opacity:0.7;
    -webkit-mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E") no-repeat center/contain;
    mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E") no-repeat center/contain;
    vertical-align:middle; transition:transform 0.2s; }}

  /* ── Sidebar ─────────────────────────────────────────────────────────── */
  [data-testid="stSidebar"] {{ background:{c["bg_primary"]}; border-right:1px solid {c["border"]}; }}

  hr {{ margin:0.8rem 0!important; opacity:0.3; }}

  /* ── st.metric override ──────────────────────────────────────────────── */
  [data-testid="stMetric"] {{
    background:{c["bg_secondary"]}; border:1px solid {c["border"]};
    border-radius:{RADIUS["md"]}; padding:14px 18px;
    box-shadow:{SHADOWS["sm"]};
    transition: border-color {TRANSITIONS["fast"]}, background {TRANSITIONS["fast"]};
  }}
  [data-testid="stMetric"]:hover {{
    border-color:{c["border_subtle"]}; background:{c["bg_tertiary"]};
  }}
  [data-testid="stMetricLabel"] {{ color:{c["text_tertiary"]}!important; }}
  [data-testid="stMetricValue"] {{ font-family:{TYPOGRAPHY["font_mono"]}!important; }}

  /* ── Tab styling (cyan underline on active) ──────────────────────────── */
  [data-testid="stTabs"] [data-baseweb="tab-list"] {{
    gap: 4px; border-bottom:1px solid {c["border"]};
  }}
  [data-testid="stTabs"] [data-baseweb="tab"] {{
    color:{c["text_tertiary"]}; font-weight:500; padding:10px 16px;
    background:transparent!important; border:none!important;
    transition: color {TRANSITIONS["fast"]};
  }}
  [data-testid="stTabs"] [data-baseweb="tab"]:hover {{
    color:{c["text_secondary"]};
  }}
  [data-testid="stTabs"] [aria-selected="true"] {{
    color:{c["accent_primary_hover"]}!important;
    border-bottom:2px solid {c["accent_primary"]}!important;
  }}

  /* ── Default button styling ──────────────────────────────────────────── */
  button[data-testid="stBaseButton-secondary"],
  button[data-testid="stBaseButton-primary"] {{
    background: linear-gradient(180deg, #21262d 0%, {c["bg_secondary"]} 100%) !important;
    border: 1px solid {c["border_subtle"]} !important;
    border-radius: {RADIUS["md"]} !important;
    color: {c["text_primary"]} !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    padding: 8px 16px !important;
    transition: all {TRANSITIONS["fast"]} !important;
    box-shadow: 0 1px 0 rgba(255,255,255,0.04) inset, 0 1px 0 rgba(0,0,0,0.1) !important;
  }}
  button[data-testid="stBaseButton-secondary"]:hover,
  button[data-testid="stBaseButton-primary"]:hover {{
    border-color: {c["accent_primary_hover"]} !important;
    background: linear-gradient(180deg, #2d333b 0%, #21262d 100%) !important;
    transform: translateY(-1px);
  }}
  button[data-testid="stBaseButton-secondary"]:active,
  button[data-testid="stBaseButton-primary"]:active {{
    transform: translateY(0);
  }}
  button[data-testid="stBaseButton-primary"] {{
    background: linear-gradient(180deg, {c["accent_success"]} 0%, #059669 100%) !important;
    border-color: {c["accent_success"]} !important;
    color: white !important;
  }}

  /* ── Icon wrapper ────────────────────────────────────────────────────── */
  .pq-icon {{
    display: inline-flex; vertical-align: middle;
    margin-right: 4px; color: currentColor;
  }}
  .pq-icon svg {{ display: block; }}

  /* ── Primary action bar (Refresh / Alert / Train) ────────────────────── */
  .st-key-btn_action_refresh button[kind="secondary"],
  .st-key-btn_action_alert   button[kind="secondary"],
  .st-key-btn_action_train   button[kind="secondary"] {{
    background: linear-gradient(135deg, {c["accent_primary"]} 0%, {c["accent_primary_pressed"]} 100%) !important;
    border: 1px solid {c["accent_primary_pressed"]} !important;
    border-radius: {RADIUS["lg"]} !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    letter-spacing: 0.2px !important;
    padding: 12px 22px !important;
    min-height: 48px !important;
    transition: background {TRANSITIONS["base"]}, transform {TRANSITIONS["base"]},
                box-shadow {TRANSITIONS["base"]}, border-color {TRANSITIONS["base"]} !important;
    box-shadow: 0 1px 0 rgba(255,255,255,0.08) inset, 0 2px 6px rgba(8,145,178,0.25) !important;
  }}
  .st-key-btn_action_refresh button[kind="secondary"]:hover,
  .st-key-btn_action_alert   button[kind="secondary"]:hover,
  .st-key-btn_action_train   button[kind="secondary"]:hover {{
    background: linear-gradient(135deg, #0aa7cc 0%, {c["accent_primary_pressed"]} 100%) !important;
    border-color: #22d3ee !important;
    color: #ffffff !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 1px 0 rgba(255,255,255,0.12) inset, {SHADOWS["glow_cyan"]} !important;
  }}
  .st-key-btn_action_refresh button[kind="secondary"]:active,
  .st-key-btn_action_alert   button[kind="secondary"]:active,
  .st-key-btn_action_train   button[kind="secondary"]:active {{
    transform: translateY(0) !important;
    box-shadow: 0 1px 0 rgba(255,255,255,0.05) inset, 0 1px 3px rgba(8,145,178,0.30) !important;
  }}
  .st-key-btn_action_refresh button[kind="secondary"]:focus-visible,
  .st-key-btn_action_alert   button[kind="secondary"]:focus-visible,
  .st-key-btn_action_train   button[kind="secondary"]:focus-visible {{
    outline: 2px solid #22d3ee !important; outline-offset: 2px !important;
  }}
  .st-key-btn_action_refresh button[kind="secondary"] p,
  .st-key-btn_action_alert   button[kind="secondary"] p,
  .st-key-btn_action_train   button[kind="secondary"] p {{
    color: #ffffff !important; font-weight: 600 !important;
    display: inline-flex !important; align-items: center !important;
    gap: 8px !important; margin: 0 !important;
  }}
  .st-key-btn_action_refresh button[kind="secondary"] p::before,
  .st-key-btn_action_alert   button[kind="secondary"] p::before,
  .st-key-btn_action_train   button[kind="secondary"] p::before {{
    content: ''; display: inline-block;
    width: 18px; height: 18px; flex-shrink: 0;
    background-color: currentColor;
    -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
    -webkit-mask-position: center; mask-position: center;
    -webkit-mask-size: contain; mask-size: contain;
  }}
  /* Lucide refresh-cw / bell / cpu */
  .st-key-btn_action_refresh button[kind="secondary"] p::before {{
    -webkit-mask-image: url("data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8'/%3E%3Cpath d='M21 3v5h-5'/%3E%3Cpath d='M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16'/%3E%3Cpath d='M8 16H3v5'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8'/%3E%3Cpath d='M21 3v5h-5'/%3E%3Cpath d='M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16'/%3E%3Cpath d='M8 16H3v5'/%3E%3C/svg%3E");
  }}
  .st-key-btn_action_alert button[kind="secondary"] p::before {{
    -webkit-mask-image: url("data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9'/%3E%3Cpath d='M10.3 21a1.94 1.94 0 0 0 3.4 0'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9'/%3E%3Cpath d='M10.3 21a1.94 1.94 0 0 0 3.4 0'/%3E%3C/svg%3E");
  }}
  .st-key-btn_action_train button[kind="secondary"] p::before {{
    -webkit-mask-image: url("data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='4' y='4' width='16' height='16' rx='2'/%3E%3Crect x='9' y='9' width='6' height='6'/%3E%3Cpath d='M15 2v2'/%3E%3Cpath d='M15 20v2'/%3E%3Cpath d='M2 15h2'/%3E%3Cpath d='M2 9h2'/%3E%3Cpath d='M20 15h2'/%3E%3Cpath d='M20 9h2'/%3E%3Cpath d='M9 2v2'/%3E%3Cpath d='M9 20v2'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='4' y='4' width='16' height='16' rx='2'/%3E%3Crect x='9' y='9' width='6' height='6'/%3E%3Cpath d='M15 2v2'/%3E%3Cpath d='M15 20v2'/%3E%3Cpath d='M2 15h2'/%3E%3Cpath d='M2 9h2'/%3E%3Cpath d='M20 15h2'/%3E%3Cpath d='M20 9h2'/%3E%3Cpath d='M9 2v2'/%3E%3Cpath d='M9 20v2'/%3E%3C/svg%3E");
  }}
  .pq-action-caption {{
    margin: -2px 0 10px; color: {c["text_tertiary"]};
    font-size: 12px; letter-spacing: 0.1px;
  }}
  .pq-action-bar {{ margin-top: 4px; }}
  .st-key-btn_action_refresh,
  .st-key-btn_action_alert,
  .st-key-btn_action_train {{
    max-width: 280px;
    margin-left: auto !important; margin-right: auto !important;
  }}
  /* Suppress any stray duplicated label from tooltip wrapper */
  .st-key-btn_action_train [data-testid="stTooltipHoverTarget"] + div:not([class*="st-key"]) {{
    display: none !important;
  }}

  /* ── Brand header ──────────────────────────────────────────────────────── */
  .pq-brand-header {{ margin: 0 0 14px; }}
  .pq-brand-row {{
    display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap;
  }}
  .pq-brand-mark {{
    display: inline-block; width: 6px; height: 28px;
    border-radius: 3px;
    background: linear-gradient(180deg, #22d3ee 0%, {c["accent_primary"]} 60%, {c["accent_primary_pressed"]} 100%);
    box-shadow: 0 0 10px rgba(34, 211, 238, 0.45);
    align-self: center;
  }}
  .pq-brand-name {{
    font-size: 28px; font-weight: 700; letter-spacing: -0.02em;
    background: linear-gradient(135deg, #e2e8f0 0%, #67e8f9 100%);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
  }}
  .pq-brand-tag {{
    font-size: 12px; font-weight: 600; color: {c["text_tertiary"]};
    text-transform: uppercase; letter-spacing: 0.14em;
  }}
  .pq-brand-rule {{
    height: 1px; margin-top: 10px;
    background: linear-gradient(90deg,
      rgba(8,145,178,0.55) 0%,
      rgba(8,145,178,0.15) 35%,
      rgba(8,145,178,0.00) 100%);
  }}

  /* ── Pipeline status pill (legacy class kept; mirrors .pq-pill) ──────── */
  .pq-status-pill {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: {RADIUS["pill"]};
    font-size: 12px; font-weight: 600; letter-spacing: 0.02em;
    margin: 4px 0 10px;
  }}
  .pq-status-pill .pq-dot {{
    width: 8px; height: 8px; border-radius: 50%;
    box-shadow: 0 0 6px currentColor;
  }}
  .pq-status-pill.green  {{ background: rgba(16,185,129,0.10); border: 1px solid rgba(16,185,129,0.40); color: {c["accent_success"]}; }}
  .pq-status-pill.yellow {{ background: rgba(245,158,11,0.10); border: 1px solid rgba(245,158,11,0.40); color: {c["accent_warning"]}; }}
  .pq-status-pill.red    {{ background: rgba(239,68,68,0.10);  border: 1px solid rgba(239,68,68,0.40); color: {c["accent_danger"]}; }}

  /* ──────────────────────────────────────────────────────────────────────
     ANIMATIONS — keyframes + hover triggers for ui_icons.py animated icons,
     sparklines, progress rings, gauges, live dots, and count-up numbers.
     All animations respect `prefers-reduced-motion: reduce`.
     ────────────────────────────────────────────────────────────────────── */

  /* Base animated-icon wrapper (smooth color/transform transitions on hover) */
  .pq-icon-animated svg {{
    transition: transform {TRANSITIONS["base"]}, color {TRANSITIONS["base"]},
                filter {TRANSITIONS["base"]};
    transform-origin: center;
  }}

  /* Keyframes — primitives */
  @keyframes pq-kf-spin       {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
  @keyframes pq-kf-ring       {{
    0%, 100% {{ transform: rotate(0deg); }}
    10%, 30% {{ transform: rotate(-14deg); }}
    20%, 40% {{ transform: rotate(14deg); }}
    50%      {{ transform: rotate(0deg); }}
  }}
  @keyframes pq-kf-flash      {{
    0%, 100% {{ filter: drop-shadow(0 0 0 transparent); transform: scale(1); }}
    50%      {{ filter: drop-shadow(0 0 8px {c["accent_warning"]}); transform: scale(1.15); }}
  }}
  @keyframes pq-kf-liftoff    {{
    0%   {{ transform: translateY(0) rotate(-12deg); }}
    100% {{ transform: translateY(-3px) rotate(-12deg) scale(1.08); }}
  }}
  @keyframes pq-kf-rise       {{
    0%   {{ transform: translateY(0) scale(1); }}
    100% {{ transform: translateY(-2px) scale(1.12); color: {c["accent_success"]}; }}
  }}
  @keyframes pq-kf-fall       {{
    0%   {{ transform: translateY(0) scale(1); }}
    100% {{ transform: translateY(2px) scale(1.12); color: {c["accent_danger"]}; }}
  }}
  @keyframes pq-kf-pulse-warn {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50%      {{ opacity: 0.75; transform: scale(1.06); }}
  }}
  @keyframes pq-kf-pulse-info {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50%      {{ opacity: 0.65; transform: scale(1.10); }}
  }}
  @keyframes pq-kf-zoom       {{
    0%   {{ transform: scale(1); }}
    100% {{ transform: scale(1.18); }}
  }}
  @keyframes pq-kf-flicker    {{
    0%, 100%  {{ opacity: 1;    transform: scale(1)    rotate(-2deg); filter: drop-shadow(0 0 4px {c["accent_warning"]}); }}
    20%       {{ opacity: 0.6;  transform: scale(0.96) rotate(3deg);  }}
    40%       {{ opacity: 0.9;  transform: scale(1.06) rotate(-1deg); filter: drop-shadow(0 0 7px {c["accent_warning"]}); }}
    60%       {{ opacity: 0.75; transform: scale(0.98) rotate(2deg);  }}
    80%       {{ opacity: 1;    transform: scale(1.04) rotate(-2deg); }}
  }}
  @keyframes pq-kf-shield-glow {{
    0%   {{ filter: drop-shadow(0 0 0 transparent); }}
    100% {{ filter: drop-shadow(0 0 8px {c["accent_info"]}); }}
  }}
  @keyframes pq-kf-draw       {{
    from {{ stroke-dasharray: 60; stroke-dashoffset: 60; }}
    to   {{ stroke-dasharray: 60; stroke-dashoffset: 0;  }}
  }}
  @keyframes pq-kf-search-nudge {{
    0%, 100% {{ transform: translate(0, 0)   rotate(0deg); }}
    50%      {{ transform: translate(2px, -2px) rotate(-8deg); }}
  }}
  @keyframes pq-kf-play       {{
    0%   {{ transform: scale(1); }}
    100% {{ transform: scale(1.20); color: {c["accent_primary_hover"]}; }}
  }}
  @keyframes pq-kf-pulse-dot  {{
    0%   {{ transform: scale(1);    opacity: 1;   box-shadow: 0 0 0 0 currentColor;       }}
    70%  {{ transform: scale(1.30); opacity: 0;   box-shadow: 0 0 0 8px transparent;       }}
    100% {{ transform: scale(1);    opacity: 1;   box-shadow: 0 0 0 0 transparent;         }}
  }}
  @keyframes pq-kf-sparkline-draw {{
    from {{ stroke-dasharray: 400; stroke-dashoffset: 400; }}
    to   {{ stroke-dasharray: 400; stroke-dashoffset: 0;   }}
  }}
  @keyframes pq-kf-ring-sweep {{
    from {{ stroke-dashoffset: 1000; }}
    to   {{ stroke-dashoffset: 0; }}
  }}
  @keyframes pq-kf-gauge-needle {{
    0%   {{ transform: rotate(-90deg); transform-origin: center; }}
    100% {{ transform: rotate(0deg);   transform-origin: center; }}
  }}
  @keyframes pq-kf-card-in {{
    from {{ opacity: 0; transform: translateY(6px); }}
    to   {{ opacity: 1; transform: translateY(0);   }}
  }}

  /* Class bindings — hover triggers (apply animations only on parent :hover) */
  .pq-icon-animated.pq-anim-spin-hover:hover svg     {{ animation: pq-kf-spin 1.2s cubic-bezier(0.4,0,0.2,1); }}
  .pq-icon-animated.pq-anim-ring-hover:hover svg     {{ animation: pq-kf-ring 0.7s ease-in-out; transform-origin: 50% 4px; }}
  .pq-icon-animated.pq-anim-flash-hover:hover svg    {{ animation: pq-kf-flash 0.7s ease-in-out; color: {c["accent_warning"]}; }}
  .pq-icon-animated.pq-anim-liftoff-hover:hover svg  {{ animation: pq-kf-liftoff 0.45s cubic-bezier(0.4,0,0.2,1) forwards; }}
  .pq-icon-animated.pq-anim-rise-hover:hover svg     {{ animation: pq-kf-rise 0.35s cubic-bezier(0.4,0,0.2,1) forwards; }}
  .pq-icon-animated.pq-anim-fall-hover:hover svg     {{ animation: pq-kf-fall 0.35s cubic-bezier(0.4,0,0.2,1) forwards; }}
  .pq-icon-animated.pq-anim-target-zoom:hover svg    {{ animation: pq-kf-zoom 0.5s cubic-bezier(0.4,0,0.2,1) forwards; }}
  .pq-icon-animated.pq-anim-shield-glow:hover svg    {{ animation: pq-kf-shield-glow 0.5s ease-in-out forwards; color: {c["accent_info"]}; }}
  .pq-icon-animated.pq-anim-draw-hover:hover svg path {{ animation: pq-kf-draw 0.9s ease-out; }}
  .pq-icon-animated.pq-anim-search-hover:hover svg   {{ animation: pq-kf-search-nudge 0.6s ease-in-out infinite; }}
  .pq-icon-animated.pq-anim-play-hover:hover svg     {{ animation: pq-kf-play 0.3s cubic-bezier(0.4,0,0.2,1) forwards; }}

  /* Always-on (continuous, no hover required) */
  .pq-icon-animated.pq-anim-pulse-warn svg {{ animation: pq-kf-pulse-warn 2.2s ease-in-out infinite; color: {c["accent_warning"]}; }}
  .pq-icon-animated.pq-anim-pulse-info svg {{ animation: pq-kf-pulse-info 1.8s ease-in-out infinite; color: {c["accent_info"]}; }}
  .pq-icon-animated.pq-anim-flicker svg    {{ animation: pq-kf-flicker 3.5s ease-in-out infinite; color: {c["accent_danger"]}; }}

  /* Pulsing live-status dot — used by ui_icons.live_dot() and sparkline end-dots */
  .pq-anim-pulse-dot {{ animation: pq-kf-pulse-dot 1.6s ease-in-out infinite; }}

  /* Sparkline path-draw on initial render */
  .pq-sparkline-line {{ animation: pq-kf-sparkline-draw 1.4s cubic-bezier(0.4,0,0.2,1); }}
  .pq-sparkline:hover .pq-sparkline-line {{
    filter: drop-shadow(0 0 4px currentColor);
  }}

  /* Progress ring + gauge initial sweep */
  .pq-ring-progress {{
    animation: pq-kf-ring-sweep 1.4s cubic-bezier(0.4,0,0.2,1);
    transition: stroke-dasharray 600ms ease-in-out;
  }}
  .pq-progress-ring:hover .pq-ring-progress {{
    filter: drop-shadow(0 0 12px currentColor) brightness(1.15);
  }}
  .pq-gauge-progress {{
    animation: pq-kf-ring-sweep 1.6s cubic-bezier(0.4,0,0.2,1);
  }}
  .pq-gauge-needle {{
    animation: pq-kf-gauge-needle 1.2s cubic-bezier(0.4,0,0.2,1);
    transform-origin: 50% 100%;
  }}
  .pq-gauge:hover .pq-gauge-needle {{
    filter: drop-shadow(0 0 3px #e6edf3);
  }}
  .pq-bar-chart rect {{
    transition: opacity {TRANSITIONS["fast"]}, transform {TRANSITIONS["fast"]};
  }}
  .pq-bar-chart:hover rect {{ opacity: 1; }}
  .pq-bar-chart rect:hover {{ transform: scaleY(1.10); transform-origin: bottom; }}

  /* Card entrance animation — applied to .pq-metric-card and .card via small delay-stagger */
  .pq-metric-card, .card {{
    animation: pq-kf-card-in 380ms cubic-bezier(0.4,0,0.2,1) both;
  }}

  /* ──────────────────────────────────────────────────────────────────────
     PREMIUM POLISH — custom scrollbars, empty states, card hover, selection
     ────────────────────────────────────────────────────────────────────── */

  /* Custom scrollbars — narrow, dark, cyan-tinted (matches brand) */
  ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
  ::-webkit-scrollbar-track {{ background: {c["bg_primary"]}; border-radius: 5px; }}
  ::-webkit-scrollbar-thumb {{
    background: linear-gradient(180deg, {c["bg_tertiary"]} 0%, {c["border_subtle"]} 100%);
    border-radius: 5px;
    border: 2px solid {c["bg_primary"]};
    transition: background {TRANSITIONS["fast"]};
  }}
  ::-webkit-scrollbar-thumb:hover {{
    background: linear-gradient(180deg, {c["accent_primary"]} 0%, {c["accent_primary_pressed"]} 100%);
  }}
  ::-webkit-scrollbar-corner {{ background: {c["bg_primary"]}; }}
  /* Firefox */
  * {{ scrollbar-width: thin; scrollbar-color: {c["border_subtle"]} {c["bg_primary"]}; }}

  /* Selection color — cyan-tinted, readable on dark bg */
  ::selection {{
    background: rgba(8, 145, 178, 0.40);
    color: {c["text_primary"]};
  }}
  ::-moz-selection {{
    background: rgba(8, 145, 178, 0.40);
    color: {c["text_primary"]};
  }}

  /* Empty-state component (used by pq_empty_state helper) */
  .pq-empty-state {{
    text-align: center;
    padding: 40px 24px;
    background: {c["bg_secondary"]};
    border: 1px dashed {c["border_subtle"]};
    border-radius: {RADIUS["lg"]};
    margin: 12px 0;
  }}
  .pq-empty-icon {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 64px; height: 64px;
    border-radius: 50%;
    background: linear-gradient(135deg, rgba(8,145,178,0.18) 0%, rgba(8,145,178,0.06) 100%);
    color: {c["accent_primary_hover"]};
    margin-bottom: 18px;
    box-shadow: 0 0 24px rgba(8,145,178,0.18);
  }}
  .pq-empty-title {{
    color: {c["text_primary"]};
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 6px;
    letter-spacing: -0.01em;
  }}
  .pq-empty-message {{
    color: {c["text_tertiary"]};
    font-size: 13px;
    max-width: 380px;
    margin: 0 auto;
    line-height: 1.5;
  }}

  /* Card hover elevation — subtle premium feel */
  .pq-metric-card, .card, .sig-card {{
    box-shadow: 0 1px 0 rgba(255,255,255,0.02) inset, 0 1px 3px rgba(0,0,0,0.18);
  }}
  .pq-metric-card:hover, .sig-card:hover {{
    box-shadow: 0 1px 0 rgba(255,255,255,0.04) inset,
                0 8px 24px rgba(0,0,0,0.32),
                0 0 0 1px rgba(8,145,178,0.18);
  }}

  /* Focus-visible rings — accessibility + polish */
  button:focus-visible,
  [role="tab"]:focus-visible,
  a:focus-visible,
  input:focus-visible,
  select:focus-visible {{
    outline: 2px solid {c["accent_primary_hover"]} !important;
    outline-offset: 2px !important;
    border-radius: {RADIUS["sm"]};
  }}

  /* Smooth font rendering */
  body, [class*="css"] {{
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    text-rendering: optimizeLegibility;
  }}

  /* Refined link styling — no underline by default, animated underline on hover */
  a {{ color: {c["accent_primary_hover"]}; text-decoration: none; }}
  a:hover {{
    color: #22d3ee;
    text-decoration: underline;
    text-decoration-thickness: 1.5px;
    text-underline-offset: 3px;
  }}

  /* Code/mono blocks — JetBrains Mono with subtle tinted background */
  code, kbd {{
    font-family: {TYPOGRAPHY["font_mono"]};
    font-size: 0.88em;
    background: {c["bg_tertiary"]};
    border: 1px solid {c["border"]};
    padding: 2px 6px;
    border-radius: {RADIUS["sm"]};
    color: {c["accent_primary_hover"]};
  }}

  /* Tabular nums — monospace alignment for any number block (no font swap needed) */
  .pq-num, [data-testid="stMetricValue"], .pq-metric-value, .crash-num,
  .pos-tkr, .sig-ticker {{
    font-variant-numeric: tabular-nums;
    font-feature-settings: "tnum" 1, "lnum" 1;
  }}

  /* ── Gradient divider — visual section break ─────────────────────────── */
  .pq-divider {{
    height: 1px;
    border: 0;
    margin: 28px 0 24px;
    background: linear-gradient(90deg,
      rgba(8,145,178,0.00) 0%,
      rgba(8,145,178,0.45) 20%,
      rgba(8,145,178,0.55) 50%,
      rgba(8,145,178,0.45) 80%,
      rgba(8,145,178,0.00) 100%);
  }}
  .pq-divider.subtle {{
    background: linear-gradient(90deg,
      rgba(148,163,184,0.00) 0%,
      rgba(148,163,184,0.20) 50%,
      rgba(148,163,184,0.00) 100%);
    margin: 18px 0 14px;
  }}

  /* ── Hero tile — for the absolute biggest metric on the page ─────────── */
  .pq-hero-tile {{
    position: relative;
    background: linear-gradient(135deg, {c["bg_secondary"]} 0%, {c["bg_primary"]} 100%);
    border: 1px solid {c["border_subtle"]};
    border-radius: {RADIUS["xl"]};
    padding: 28px 32px;
    overflow: hidden;
    transition: transform {TRANSITIONS["base"]}, box-shadow {TRANSITIONS["base"]}, border-color {TRANSITIONS["base"]};
  }}
  .pq-hero-tile::before {{
    /* Diagonal cyan gradient bloom in the top-right */
    content: "";
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(8,145,178,0.22) 0%, transparent 70%);
    pointer-events: none;
  }}
  .pq-hero-tile:hover {{
    transform: translateY(-2px);
    border-color: rgba(8,145,178,0.45);
    box-shadow: 0 12px 32px rgba(0,0,0,0.32), 0 0 0 1px rgba(8,145,178,0.18);
  }}
  .pq-hero-label {{
    position: relative;
    color: {c["text_tertiary"]};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 14px;
  }}
  .pq-hero-value {{
    position: relative;
    color: {c["text_primary"]};
    font-family: {TYPOGRAPHY["font_mono"]};
    font-size: 52px;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1;
    font-variant-numeric: tabular-nums;
  }}
  .pq-hero-sub {{
    position: relative;
    color: {c["text_secondary"]};
    font-size: 13px;
    margin-top: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .pq-hero-sparkline {{
    position: absolute;
    bottom: 24px; right: 24px;
    opacity: 0.92;
  }}

  /* ── Data table polish — gradient header + row hover ─────────────────── */
  [data-testid="stDataFrame"] table thead tr,
  [data-testid="stTable"] table thead tr {{
    background: linear-gradient(180deg, {c["bg_tertiary"]} 0%, {c["bg_secondary"]} 100%) !important;
  }}
  [data-testid="stDataFrame"] table thead th,
  [data-testid="stTable"] table thead th {{
    color: {c["text_tertiary"]} !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    border-bottom: 1px solid {c["border_subtle"]} !important;
    padding: 10px 14px !important;
  }}
  [data-testid="stDataFrame"] table tbody tr,
  [data-testid="stTable"] table tbody tr {{
    transition: background {TRANSITIONS["fast"]};
  }}
  [data-testid="stDataFrame"] table tbody tr:hover,
  [data-testid="stTable"] table tbody tr:hover {{
    background: {c["bg_tertiary"]} !important;
  }}
  [data-testid="stDataFrame"] table tbody td,
  [data-testid="stTable"] table tbody td {{
    border-bottom: 1px solid {c["border"]} !important;
    padding: 9px 14px !important;
    font-variant-numeric: tabular-nums;
  }}

  /* ── Tooltip override — replace Streamlit's plain tooltip ────────────── */
  [data-testid="stTooltipContent"], [role="tooltip"] {{
    background: {c["bg_elevated"]} !important;
    color: {c["text_primary"]} !important;
    border: 1px solid {c["border_subtle"]} !important;
    border-radius: {RADIUS["md"]} !important;
    padding: 8px 12px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    box-shadow: {SHADOWS["lg"]} !important;
    backdrop-filter: blur(8px);
  }}

  /* ── Pretty list bullets (used by feature lists, action items) ───────── */
  .pq-feature-list {{ list-style: none; padding-left: 0; }}
  .pq-feature-list li {{
    position: relative;
    padding-left: 22px;
    margin-bottom: 8px;
    color: {c["text_secondary"]};
    font-size: 14px;
  }}
  .pq-feature-list li::before {{
    content: "";
    position: absolute;
    left: 0; top: 8px;
    width: 8px; height: 8px;
    border-radius: 50%;
    background: linear-gradient(135deg, #22d3ee 0%, {c["accent_primary"]} 100%);
    box-shadow: 0 0 8px rgba(8,145,178,0.45);
  }}

  /* Respect users who prefer reduced motion */
  @media (prefers-reduced-motion: reduce) {{
    .pq-icon-animated svg,
    .pq-icon-animated.pq-anim-pulse-warn svg,
    .pq-icon-animated.pq-anim-pulse-info svg,
    .pq-icon-animated.pq-anim-flicker svg,
    .pq-anim-pulse-dot,
    .pq-sparkline-line,
    .pq-ring-progress,
    .pq-gauge-progress,
    .pq-gauge-needle,
    .pq-bar-chart rect,
    .pq-metric-card,
    .card {{
      animation: none !important;
      transition: none !important;
    }}
  }}

  /* ── Mobile responsive (≤768px) ──────────────────────────────────────── */
  @media (max-width: 768px) {{
    .main .block-container {{ padding:0.4rem 0.7rem 1rem!important; max-width:100%!important; }}
    [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap!important; gap:6px!important; }}
    [data-testid="column"] {{
      flex:1 1 100%!important; width:100%!important; min-width:100%!important;
    }}
    .card-value {{ font-size:20px!important; }}
    .card-sub, .sig-detail, .pos-meta, .pos-reason,
    .crash-label, .crash-trend {{ font-size:14px!important; }}
    .sig-ticker {{ font-size:16px!important; }}
    .posture-bar {{ font-size:15px!important; padding:10px 12px!important; }}
    .crash-num {{ font-size:36px!important; }}
    .crash-banner {{ padding:14px 16px!important; margin-bottom:10px!important; }}
    [data-testid="stMetric"] {{ padding:10px 12px!important; }}
    [data-testid="stMetricValue"] > div {{ font-size:2.5rem!important; }}
    h1, h2 {{ font-size:1.2em!important; }}
    h3 {{ font-size:1.15em!important; }}
    [data-testid="stMetricLabel"] > div {{ font-size:13px!important; }}
    [data-testid="stMetricDelta"] > div {{ font-size:12px!important; }}
    [data-testid="stButton"] > button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"] {{
      width:100%!important; min-height:44px!important; font-size:15px!important;
    }}
    table {{ display:block!important; overflow-x:auto!important; -webkit-overflow-scrolling:touch!important; }}
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {{ overflow-x:auto!important; max-width:100%!important; }}
    .sig-card {{ padding:10px 12px!important; }}
    .pos-row {{ flex-direction:column!important; align-items:flex-start!important; gap:4px; }}
    .pos-reason {{ padding-left:0!important; margin-top:2px!important; }}
    .posture-bar {{ margin-top:0!important; }}
    .pq-metric-card .pq-metric-value {{ font-size:26px!important; }}
  }}

  /* ── Mobile portrait (≤480px) ────────────────────────────────────────── */
  @media (max-width: 480px) {{
    .pq-brand-name {{ font-size: 24px; }}
    .pq-brand-mark {{ height: 22px; }}
    .st-key-btn_action_refresh,
    .st-key-btn_action_alert,
    .st-key-btn_action_train {{ max-width: 100%; }}
    .pq-metric-card {{ padding: 16px 18px; }}
    .pq-metric-card .pq-metric-value {{ font-size:24px!important; }}
  }}
</style>
"""


def inject_global_css() -> None:
    """Inject the unified pocket-quant design-system CSS into the Streamlit page.
    Call once near the top of signal_dashboard.py main()."""
    st.markdown(_global_css(), unsafe_allow_html=True)
    # Recording mode: when ?clean=1 is in the URL, the page is being captured
    # by the demo recorder (gtm/ops/tenants/pocketquant). Suppress the
    # force-visible sidebar CSS AND the hamburger button so the recorder
    # can render a clean, chrome-free portrait video. Real users + the live
    # 8502 dashboard never hit this branch.
    _is_recording = "clean" in st.query_params
    if _is_recording:
        st.markdown(
            """
<style>
  /* Nuke every chrome surface for clean recording. */
  [data-testid="stSidebar"],
  [data-testid="stHeader"],
  [data-testid="stSidebarCollapseButton"],
  [data-testid="stSidebarCollapsedControl"],
  [data-testid="collapsedControl"],
  #pq-menu-btn {
    display: none !important;
    visibility: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
    width: 0 !important; min-width: 0 !important;
    height: 0 !important;
    position: absolute !important;
    left: -99999px !important; top: -99999px !important;
  }
  /* Ensure the main column reclaims the sidebar's space. */
  [data-testid="stMain"],
  [data-testid="stAppViewContainer"] > section.main {
    margin-left: 0 !important; padding-left: 1rem !important;
  }
</style>
            """,
            unsafe_allow_html=True,
        )
        return  # Skip both the force-visible CSS and the hamburger iframe.
    # Sidebar access: (1) keep Streamlit's native chevron reachable, AND
    # (2) inject our own always-visible ☰ Menu button as a backup that clicks
    # whichever toggle the current Streamlit version exposes.
    st.markdown(
        """
<style>
  [data-testid="stSidebar"] { visibility: visible !important; opacity: 1 !important; }
  [data-testid="stSidebarCollapseButton"],
  [data-testid="stSidebarCollapsedControl"],
  [data-testid="collapsedControl"] {
    display: flex !important; visibility: visible !important; opacity: 1 !important;
    z-index: 2147483646 !important;
  }
</style>
        """,
        unsafe_allow_html=True,
    )
    try:
        from streamlit.components.v1 import html as _components_html
        _components_html(
            """
<script>
  (function() {
    function inject() {
      var doc = window.parent && window.parent.document;
      if (!doc || !doc.body) { setTimeout(inject, 200); return; }
      if (doc.getElementById('pq-menu-btn')) return;
      var btn = doc.createElement('button');
      btn.id = 'pq-menu-btn';
      btn.type = 'button';
      btn.innerHTML = '&#9776; Menu';
      btn.style.cssText =
        'position:fixed;top:8px;left:10px;z-index:2147483647;' +
        'background:#0e7490;color:#fff;border:1px solid rgba(255,255,255,0.25);' +
        'border-radius:8px;padding:7px 13px;font:600 13px/1 Inter,system-ui,sans-serif;' +
        'cursor:pointer;box-shadow:0 3px 10px rgba(8,145,178,0.45);user-select:none;';
      btn.addEventListener('mouseenter', function(){ btn.style.background = '#0891b2'; });
      btn.addEventListener('mouseleave', function(){ btn.style.background = '#0e7490'; });
      btn.addEventListener('click', function() {
        var sels = [
          '[data-testid="stSidebarCollapseButton"] button',
          '[data-testid="stSidebarCollapsedControl"] button',
          '[data-testid="collapsedControl"] button',
          '[data-testid="stSidebarCollapseButton"]',
          '[data-testid="stSidebarCollapsedControl"]',
          '[data-testid="collapsedControl"]',
          'button[aria-label*="sidebar" i]',
          'button[kind="headerNoPadding"]'
        ];
        for (var i = 0; i < sels.length; i++) {
          var el = doc.querySelector(sels[i]);
          if (el) { el.click(); return; }
        }
        var sb = doc.querySelector('[data-testid="stSidebar"]');
        if (sb) {
          var open = sb.getAttribute('data-pq-open') === '1';
          sb.style.transform = open ? 'translateX(-110%)' : 'translateX(0)';
          sb.style.transition = 'transform 220ms ease';
          sb.style.visibility = 'visible';
          sb.setAttribute('data-pq-open', open ? '0' : '1');
        }
      });
      doc.body.appendChild(btn);
    }
    inject();
  })();
</script>
            """,
            height=0,
        )
    except Exception:
        pass


# ── Reusable component helpers ────────────────────────────────────────────────

_PILL_VARIANT_MAP = {
    "success": ("dot",            COLORS["accent_success"]),
    "warning": ("alert-triangle", COLORS["accent_warning"]),
    "danger":  ("x-circle",       COLORS["accent_danger"]),
    "info":    ("info",           COLORS["accent_info"]),
    "neutral": ("dot",            COLORS["text_tertiary"]),
}


def status_pill(label: str, variant: str = "neutral", *, with_icon: bool = True) -> str:
    """Themed pill — variant ∈ {success, warning, danger, info, neutral}.
    Returns HTML string; render with `st.markdown(..., unsafe_allow_html=True)`."""
    variant = variant if variant in _PILL_VARIANT_MAP else "neutral"
    icon_name, color = _PILL_VARIANT_MAP[variant]
    inner = ""
    if with_icon:
        if icon_name == "dot":
            inner = f'<span class="pq-dot" style="background:{color}"></span>'
        else:
            inner = icon(icon_name, size=13, color=color)
    return f'<span class="pq-pill {variant}">{inner}{label}</span>'


def metric_card(
    label: str,
    value: str,
    delta: str | None = None,
    delta_positive: bool | None = None,
    band: tuple[str, str] | None = None,  # (label, variant)
    icon_name: str | None = None,
) -> str:
    """Fitbit/Apple-Health-style metric card. Returns HTML."""
    icon_html = ""
    if icon_name:
        icon_html = (
            f'<span class="pq-metric-icon">'
            f'{icon(icon_name, size=20, color=COLORS["text_tertiary"])}'
            f'</span>'
        )
    delta_html = ""
    if delta is not None:
        dcol = (
            COLORS["accent_success"] if delta_positive is True
            else COLORS["accent_danger"] if delta_positive is False
            else COLORS["text_tertiary"]
        )
        delta_html = f'<div class="pq-metric-delta" style="color:{dcol}">{delta}</div>'
    band_html = ""
    if band is not None:
        band_label, band_variant = band
        band_html = f'<div class="pq-metric-band">{status_pill(band_label, band_variant, with_icon=False)}</div>'
    return (
        f'<div class="pq-metric-card">'
        f'{icon_html}'
        f'<div class="pq-metric-label">{label}</div>'
        f'<div class="pq-metric-value">{value}</div>'
        f'{delta_html}{band_html}'
        f'</div>'
    )


def section_header(title: str, subtitle: str | None = None, icon_name: str | None = None) -> str:
    """Consistent page sectioning. Returns HTML."""
    icon_html = ""
    if icon_name:
        icon_html = (
            f'<span class="pq-section-icon">'
            f'{icon(icon_name, size=20, color=COLORS["accent_primary_hover"])}'
            f'</span>'
        )
    sub = f'<div class="pq-section-subtitle">{subtitle}</div>' if subtitle else ""
    return (
        f'<div class="pq-section-header">'
        f'<div class="pq-section-title">{icon_html}{title}</div>{sub}'
        f'</div>'
    )


def brand_header(name: str = "pocket-quant", tag: str = "ML stock-trading engine") -> str:
    """Top-of-dashboard brand block. Returns HTML.

    Combines: (a) the gradient bar mark, (b) a primary-cyan trending-up Lucide
    icon for instant visual identity, (c) gradient-text brand name, and
    (d) uppercase brand tag.
    """
    brand_icon = icon("trending-up", size=24, color=COLORS["accent_primary_hover"])
    return (
        f'<div class="pq-brand-header">'
        f'<div class="pq-brand-row">'
        f'<span class="pq-brand-mark"></span>'
        f'<span class="pq-brand-icon-wrap" style="display:inline-flex;align-items:center;'
        f'justify-content:center;width:36px;height:36px;border-radius:10px;'
        f'background:linear-gradient(135deg,rgba(8,145,178,0.18),rgba(8,145,178,0.06));'
        f'box-shadow:0 0 20px rgba(8,145,178,0.20);align-self:center;">'
        f'{brand_icon}'
        f'</span>'
        f'<span class="pq-brand-name">{name}</span>'
        f'<span class="pq-brand-tag">{tag}</span>'
        f'</div>'
        f'<div class="pq-brand-rule"></div>'
        f'</div>'
    )


def empty_state(title: str, message: str = "", icon_name: str = "info") -> str:
    """Premium empty-state component — circular gradient icon + title + message.

    Use when a section has no data (no BUYs today, no triggered stops, no alerts).
    Replaces bare "(no data)" text strings throughout the dashboard.

    Args:
        title:     Main heading (e.g. "No BUY signals today")
        message:   Optional subtext (e.g. "Crash risk ELEVATED — strategy in wait mode")
        icon_name: Lucide icon name; defaults to "info"
    """
    icon_html = icon(icon_name, size=28, color=COLORS["accent_primary_hover"])
    msg_html = f'<div class="pq-empty-message">{message}</div>' if message else ""
    return (
        f'<div class="pq-empty-state">'
        f'<div class="pq-empty-icon">{icon_html}</div>'
        f'<div class="pq-empty-title">{title}</div>'
        f'{msg_html}'
        f'</div>'
    )


def action_caption(text: str) -> str:
    return f'<p class="pq-action-caption">{text}</p>'


def plotly_theme() -> dict:
    """Layout dict to pass to `fig.update_layout(**plotly_theme())` for dark theme.

    Uses transparent plot_bgcolor so charts blend with the dark card background.
    Includes hover styling, cyan-tinted axis labels, and a subtle title style.
    """
    return {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor":  "rgba(0,0,0,0)",
        "font": {
            "family": "Inter, system-ui, sans-serif",
            "color":  COLORS["text_secondary"],
            "size":   12,
        },
        "title": {
            "text": "",
            "font": {"family": "Inter, system-ui, sans-serif", "color": COLORS["text_primary"], "size": 16},
            "x": 0.02, "xanchor": "left", "y": 0.95, "yanchor": "top",
        },
        "xaxis": {
            "gridcolor":      COLORS["border"],
            "zerolinecolor":  COLORS["border_subtle"],
            "linecolor":      COLORS["border"],
            "tickfont":       {"color": COLORS["text_tertiary"], "size": 11},
            "title":          {"font": {"color": COLORS["text_tertiary"], "size": 11}},
            "showspikes":     False,
        },
        "yaxis": {
            "gridcolor":      COLORS["border"],
            "zerolinecolor":  COLORS["border_subtle"],
            "linecolor":      COLORS["border"],
            "tickfont":       {"color": COLORS["text_tertiary"], "size": 11},
            "title":          {"font": {"color": COLORS["text_tertiary"], "size": 11}},
            "showspikes":     False,
        },
        "colorway": [
            COLORS["accent_primary_hover"], COLORS["accent_success"],
            COLORS["accent_warning"],       COLORS["accent_info"],
            COLORS["accent_danger"],
        ],
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor":     COLORS["bg_elevated"],
            "bordercolor": COLORS["border_subtle"],
            "font":        {"family": "Inter, system-ui, sans-serif", "color": COLORS["text_primary"], "size": 12},
        },
        "legend": {
            "bgcolor":     "rgba(0,0,0,0)",
            "bordercolor": "rgba(0,0,0,0)",
            "font":        {"color": COLORS["text_secondary"], "size": 11},
        },
        "margin": {"l": 50, "r": 20, "t": 36, "b": 40},
    }


def gradient_divider(subtle: bool = False) -> str:
    """Visual section separator — cyan-gradient horizontal rule.

    Args:
        subtle: If True, uses a neutral-gray gradient instead of cyan brand.
                Use cyan for major section breaks, subtle for minor ones.
    """
    cls = "pq-divider subtle" if subtle else "pq-divider"
    return f'<hr class="{cls}" />'


def hero_tile(
    label: str,
    value: str,
    sub: str | None = None,
    sparkline_html: str = "",
) -> str:
    """Hero metric tile — the biggest, most-emphasized number on the page.

    Use sparingly (1-3 per page). Combines:
    - Bold 52px monospace value with tabular nums
    - Uppercase label with 0.12em tracking
    - Optional sub-row (e.g. status pill + caption)
    - Optional sparkline in bottom-right (pre-rendered SVG from ui_icons.sparkline)
    - Diagonal cyan gradient bloom decorating the top-right
    - Hover lift + cyan ring

    Args:
        label:          Uppercase label (e.g. "30YR SHARPE")
        value:          Big number (e.g. "1.40")
        sub:            Optional sub-text or status pill HTML
        sparkline_html: Optional sparkline SVG from `ui_icons.sparkline(values)`
    """
    sub_html = f'<div class="pq-hero-sub">{sub}</div>' if sub else ""
    spk_html = f'<div class="pq-hero-sparkline">{sparkline_html}</div>' if sparkline_html else ""
    return (
        f'<div class="pq-hero-tile">'
        f'<div class="pq-hero-label">{label}</div>'
        f'<div class="pq-hero-value">{value}</div>'
        f'{sub_html}{spk_html}'
        f'</div>'
    )


def feature_list(items: list[str]) -> str:
    """Pretty bullet list with cyan-glow gradient dots — for action items / features."""
    lis = "".join(f'<li>{item}</li>' for item in items)
    return f'<ul class="pq-feature-list">{lis}</ul>'


def kpi_row(*tiles: str, gap: int = 14) -> str:
    """Wrap N hero tiles or metric cards in a responsive flex row.

    Use to lay out 2-4 KPIs side-by-side at the top of the dashboard.

    Args:
        tiles: HTML strings (typically `hero_tile()` or `metric_card()` outputs).
        gap:   Pixel gap between tiles.
    """
    cells = "".join(
        f'<div style="flex:1 1 0; min-width:200px">{t}</div>' for t in tiles
    )
    return (
        f'<div style="display:flex; gap:{gap}px; margin-bottom:16px; '
        f'flex-wrap:wrap; align-items:stretch">{cells}</div>'
    )


def spacer(px: int = 8) -> None:
    """Emit a vertical spacer of `px` pixels using st.markdown.

    Replaces inline `st.markdown("<div style='height:Npx'></div>", ...)` calls
    so the intent is self-documenting and the value is easy to change globally.
    """
    import streamlit as _st
    _st.markdown(f"<div style='height:{px}px'></div>", unsafe_allow_html=True)
