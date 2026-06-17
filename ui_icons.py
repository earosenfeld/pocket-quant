"""
Inline SVG icon system for pocket-quant dashboard.

All SVG paths are from Lucide (https://lucide.dev), MIT License.
Lucide © 2022 Lucide Contributors
"""
from __future__ import annotations

# ── SVG path data (Lucide, 24x24 viewBox, stroke-based) ───────────────────────

_PATHS: dict[str, str] = {
    # UI / Actions
    "refresh": (
        '<path d="M21 2v6h-6"/>'
        '<path d="M3 12a9 9 0 0 1 15-6.7L21 8"/>'
        '<path d="M3 22v-6h6"/>'
        '<path d="M21 12a9 9 0 0 1-15 6.7L3 16"/>'
    ),
    "refresh-cw": (
        '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/>'
        '<path d="M21 3v5h-5"/>'
        '<path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/>'
        '<path d="M8 16H3v5"/>'
    ),
    "play": '<polygon points="5 3 19 12 5 21 5 3"/>',
    "pause": (
        '<rect x="6" y="4" width="4" height="16"/>'
        '<rect x="14" y="4" width="4" height="16"/>'
    ),
    "send": (
        '<line x1="22" y1="2" x2="11" y2="13"/>'
        '<polygon points="22 2 15 22 11 13 2 9 22 2"/>'
    ),
    "plus": (
        '<path d="M5 12h14"/>'
        '<path d="M12 5v14"/>'
    ),
    "x": (
        '<path d="M18 6 6 18"/>'
        '<path d="m6 6 12 12"/>'
    ),
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "search": (
        '<circle cx="11" cy="11" r="8"/>'
        '<path d="m21 21-4.3-4.3"/>'
    ),
    "settings": (
        '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08'
        'a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74'
        'l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25'
        'a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25'
        'a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08'
        'a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38'
        'a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "download": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="7 10 12 15 17 10"/>'
        '<line x1="12" y1="15" x2="12" y2="3"/>'
    ),
    "upload": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/>'
        '<line x1="12" y1="3" x2="12" y2="15"/>'
    ),
    "copy": (
        '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/>'
        '<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>'
    ),
    "external-link": (
        '<path d="M15 3h6v6"/>'
        '<path d="M10 14 21 3"/>'
        '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'
    ),
    "chevron-right": '<path d="m9 18 6-6-6-6"/>',
    "chevron-down":  '<path d="m6 9 6 6 6-6"/>',
    "chevron-up":    '<path d="m18 15-6-6-6 6"/>',
    "arrow-up": (
        '<path d="m5 12 7-7 7 7"/>'
        '<path d="M12 19V5"/>'
    ),
    "arrow-down": (
        '<path d="m19 12-7 7-7-7"/>'
        '<path d="M12 5v14"/>'
    ),
    "arrow-right": (
        '<path d="M5 12h14"/>'
        '<path d="m12 5 7 7-7 7"/>'
    ),
    "arrow-left": (
        '<path d="M19 12H5"/>'
        '<path d="m12 19-7-7 7-7"/>'
    ),
    "more-horizontal": (
        '<circle cx="12" cy="12" r="1"/>'
        '<circle cx="19" cy="12" r="1"/>'
        '<circle cx="5" cy="12" r="1"/>'
    ),

    # State / Status
    "circle": '<circle cx="12" cy="12" r="10" fill="currentColor" stroke="currentColor"/>',
    "dot": '<circle cx="12" cy="12" r="4" fill="currentColor" stroke="none"/>',
    "check-circle": (
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
        '<path d="m9 11 3 3L22 4"/>'
    ),
    "alert-triangle": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
        '<path d="M12 9v4"/>'
        '<path d="M12 17h.01"/>'
    ),
    "alert-circle": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M12 8v4"/>'
        '<path d="M12 16h.01"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M12 16v-4"/>'
        '<path d="M12 8h.01"/>'
    ),
    "x-circle": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="m15 9-6 6"/>'
        '<path d="m9 9 6 6"/>'
    ),
    "shield": (
        '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6'
        'a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5'
        'a1 1 0 0 1 1 1z"/>'
    ),
    "lock": (
        '<rect width="18" height="11" x="3" y="11" rx="2" ry="2"/>'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
    ),
    "lock-open": (
        '<rect width="18" height="11" x="3" y="11" rx="2" ry="2"/>'
        '<path d="M7 11V7a5 5 0 0 1 9.9-1"/>'
    ),

    # Finance
    "trending-up": (
        '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>'
        '<polyline points="16 7 22 7 22 13"/>'
    ),
    "trending-down": (
        '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/>'
        '<polyline points="16 17 22 17 22 11"/>'
    ),
    "chart-line": (
        '<path d="M3 3v18h18"/>'
        '<path d="m19 9-5 5-4-4-3 3"/>'
    ),
    "bar-chart-3": (
        '<path d="M3 3v18h18"/>'
        '<path d="M18 17V9"/>'
        '<path d="M13 17V5"/>'
        '<path d="M8 17v-3"/>'
    ),
    "pie-chart": (
        '<path d="M21.21 15.89A10 10 0 1 1 8 2.83"/>'
        '<path d="M22 12A10 10 0 0 0 12 2v10z"/>'
    ),
    "dollar-sign": (
        '<line x1="12" y1="1" x2="12" y2="23"/>'
        '<path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>'
    ),
    "percent": (
        '<line x1="19" y1="5" x2="5" y2="19"/>'
        '<circle cx="6.5" cy="6.5" r="2.5"/>'
        '<circle cx="17.5" cy="17.5" r="2.5"/>'
    ),
    "calendar": (
        '<path d="M8 2v4"/>'
        '<path d="M16 2v4"/>'
        '<rect width="18" height="18" x="3" y="4" rx="2"/>'
        '<path d="M3 10h18"/>'
    ),
    "clock": (
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/>'
    ),
    "calendar-clock": (
        '<path d="M21 7.5V6a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h3.5"/>'
        '<path d="M16 2v4"/><path d="M8 2v4"/><path d="M3 10h5"/>'
        '<path d="M17.5 17.5 16 16.3V14"/>'
        '<circle cx="16" cy="16" r="6"/>'
    ),
    "briefcase": (
        '<path d="M16 20V4a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/>'
        '<rect width="20" height="14" x="2" y="6" rx="2"/>'
    ),
    "wallet": (
        '<path d="M21 12V7H5a2 2 0 0 1 0-4h14v4"/>'
        '<path d="M3 5v14a2 2 0 0 0 2 2h16v-5"/>'
        '<path d="M18 12a2 2 0 0 0 0 4h4v-4Z"/>'
    ),
    "target": (
        '<circle cx="12" cy="12" r="10"/>'
        '<circle cx="12" cy="12" r="6"/>'
        '<circle cx="12" cy="12" r="2"/>'
    ),
    "layers": (
        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91'
        'a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
        '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
        '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
    ),
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',

    # Data
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5V19A9 3 0 0 0 21 19V5"/>'
        '<path d="M3 12A9 3 0 0 0 21 12"/>'
    ),
    "file-text": (
        '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/>'
        '<path d="M14 2v4a2 2 0 0 0 2 2h4"/>'
        '<path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>'
    ),
    "table": (
        '<path d="M12 3v18"/>'
        '<rect width="18" height="18" x="3" y="3" rx="2"/>'
        '<path d="M3 9h18"/>'
        '<path d="M3 15h18"/>'
    ),
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "sliders": (
        '<line x1="4" y1="21" x2="4" y2="14"/>'
        '<line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/>'
        '<line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/>'
        '<line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/>'
    ),
    "eye": (
        '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "eye-off": (
        '<path d="M9.88 9.88a3 3 0 1 0 4.24 4.24"/>'
        '<path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c7 0 10 7 10 7'
        'a13.16 13.16 0 0 1-1.67 2.68"/>'
        '<path d="M6.61 6.61A13.526 13.526 0 0 0 2 12s3 7 10 7'
        'a9.74 9.74 0 0 0 5.39-1.61"/>'
        '<line x1="2" y1="2" x2="22" y2="22"/>'
    ),
    "bell": (
        '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/>'
        '<path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>'
    ),
    "bell-off": (
        '<path d="M8.7 3A6 6 0 0 1 18 8a21.3 21.3 0 0 0 .6 5"/>'
        '<path d="M17 17H3s3-2 3-9a4.67 4.67 0 0 1 .3-1.7"/>'
        '<path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>'
        '<path d="m2 2 20 20"/>'
    ),
    "bookmark": '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/>',
    "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    "flag": (
        '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/>'
        '<line x1="4" y1="22" x2="4" y2="15"/>'
    ),
    "tag": (
        '<path d="M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172'
        'a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 2.426 0 0 0 3.42 0l6.58-6.58'
        'a2.426 2.426 0 0 0 0-3.42z"/>'
        '<circle cx="7.5" cy="7.5" r=".5" fill="currentColor"/>'
    ),

    # Extra: Finance/portfolio-specific
    "flame": (
        '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3'
        '-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5'
        'a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 3z"/>'
    ),
    "clipboard-list": (
        '<rect width="8" height="4" x="8" y="2" rx="1" ry="1"/>'
        '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>'
        '<path d="M12 11h4"/><path d="M12 16h4"/>'
        '<path d="M8 11h.01"/><path d="M8 16h.01"/>'
    ),
    "film": (
        '<rect width="20" height="20" x="2" y="2" rx="2.18" ry="2.18"/>'
        '<line x1="7" y1="2" x2="7" y2="22"/>'
        '<line x1="17" y1="2" x2="17" y2="22"/>'
        '<line x1="2" y1="12" x2="22" y2="12"/>'
        '<line x1="2" y1="7" x2="7" y2="7"/>'
        '<line x1="2" y1="17" x2="7" y2="17"/>'
        '<line x1="17" y1="17" x2="22" y2="17"/>'
        '<line x1="17" y1="7" x2="22" y2="7"/>'
    ),
    "rocket": (
        '<path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91'
        'a2.18 2.18 0 0 0-2.91-.09z"/>'
        '<path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2'
        'c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2z"/>'
        '<path d="M9 12H4s.55-3.03 2-4c1.62-1.08 5 0 5 0"/>'
        '<path d="M12 15v5s3.03-.55 4-2c1.08-1.62 0-5 0-5"/>'
    ),
    "arrows-right-left": (
        '<path d="m16 3 4 4-4 4"/>'
        '<path d="M20 7H4"/>'
        '<path d="m8 21-4-4 4-4"/>'
        '<path d="M4 17h16"/>'
    ),
    "cpu": (
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/>'
        '<path d="M2 15h2"/><path d="M2 9h2"/>'
        '<path d="M20 15h2"/><path d="M20 9h2"/>'
        '<path d="M9 2v2"/><path d="M9 20v2"/>'
    ),
}

# Fallback icon when name is unknown
_FALLBACK = '<circle cx="12" cy="12" r="10"/><path d="M12 8h.01"/><path d="M12 12v4"/>'


# ── Theme palette ──────────────────────────────────────────────────────────────

THEME = {
    "success":    "#3fb950",
    "warning":    "#d29922",
    "danger":     "#f85149",
    "info":       "#58a6ff",
    "neutral":    "#8b949e",
    "bg_elevated":"#161b22",
    "bg_base":    "#0d1117",
    "border":     "#30363d",
}


# ── Core icon function ─────────────────────────────────────────────────────────

PRIMARY_COLOR = "#0891b2"  # cyan-600, the pocket-quant brand primary (matches dashboard_theme.py)


def icon(
    name: str,
    size: int = 18,
    color: str = "currentColor",
    *,
    margin_bottom: int = 0,
    vertical_align: str = "middle",
) -> str:
    """Return inline SVG HTML for a named Lucide icon.

    Matches changeus.org's Lucide-icon style — adds `lucide lucide-{name}` classes
    on the SVG itself for CSS targeting / theming consistency.

    Args:
        name:           Lucide icon name (e.g. 'refresh-cw', 'trending-up').
        size:           Pixel size (width = height).
        color:          CSS color or `currentColor` (default).
        margin_bottom:  Optional px margin below the icon (for section-header layouts).
        vertical_align: Wrapper vertical-align (default "middle" for inline-text use).

    Usage::
        st.markdown(icon('refresh') + ' Refresh signals', unsafe_allow_html=True)
        st.markdown(icon('users', size=24, color=PRIMARY_COLOR, margin_bottom=16), ...)
    """
    paths = _PATHS.get(name, _FALLBACK)
    stroke_attrs = 'stroke="currentColor" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
    color_style = f"color:{color};" if color != "currentColor" else ""
    mb_style = f"margin-bottom:{margin_bottom}px;" if margin_bottom else ""
    va_style = f"vertical-align:{vertical_align};"
    style = f' style="{color_style}{mb_style}{va_style}"' if (color_style or mb_style or va_style) else ""
    return (
        f'<span class="pq-icon"{style} aria-hidden="true">'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" {stroke_attrs} '
        f'class="lucide lucide-{name}">{paths}</svg>'
        f'</span>'
    )


def icon_primary(name: str, size: int = 24, *, margin_bottom: int = 0) -> str:
    """Icon in the pocket-quant brand primary color (cyan-600 #0891b2).

    Mirrors changeus.org's `text-primary-600 h-6 w-6` pattern: 24px sizing,
    primary brand color, no inherited text color. Use for prominent UI:
    section headers, card decorators, hero blocks.

    Usage::
        st.markdown(icon_primary('users', size=24, margin_bottom=16), ...)
    """
    return icon(name, size=size, color=PRIMARY_COLOR, margin_bottom=margin_bottom)


def icon_section(name: str) -> str:
    """Section-header icon — 24px primary color, aligned with H3 baseline.

    Drop-in for the `### Title` pattern. Replaces e.g.
        st.markdown(f"### {icon('target', size=20)} Today's Action Items", ...)
    with the more consistent:
        st.markdown(f"### {icon_section('target')} Today's Action Items", ...)
    """
    return icon(name, size=24, color=PRIMARY_COLOR, vertical_align="text-bottom")


def icon_feature(name: str, size: int = 32) -> str:
    """Larger feature-card icon — for hero metric tiles or marketing scenes.

    Defaults to 32px primary color. Use sparingly; one or two per page max.
    """
    return icon(name, size=size, color=PRIMARY_COLOR, vertical_align="middle")


def icon_inline(name: str, color: str = "currentColor") -> str:
    """Compact inline icon — 16px, inherits text color. For dense table rows / pill content.
    Replaces the old 13-16px ad-hoc sizes scattered through signal_dashboard.py."""
    return icon(name, size=16, color=color)


# ── Composite helpers ──────────────────────────────────────────────────────────

def status_pill(label: str, status: str = "neutral") -> str:
    """Return HTML for a colored pill badge with an SVG icon + label text.

    Args:
        label:  Display text.
        status: One of success | warning | danger | info | neutral.
    """
    _status_map: dict[str, tuple[str, str, str, str]] = {
        # status → (icon_name, bg, border, text_color)
        "success": ("check-circle", "#0e3d24", "#1f6e3a", THEME["success"]),
        "warning": ("alert-triangle", "#3d2c0e", "#6e521f", THEME["warning"]),
        "danger":  ("x-circle",      "#3d0e0e", "#6e1f1f", THEME["danger"]),
        "info":    ("info",           "#0c2340", "#1a4a80", THEME["info"]),
        "neutral": ("dot",            "#1c2128", THEME["border"], THEME["neutral"]),
    }
    icon_name, bg, border, color = _status_map.get(status, _status_map["neutral"])
    svg = icon(icon_name, size=13, color=color)
    return (
        f'<span style="display:inline-flex;align-items:center;gap:4px;'
        f'padding:3px 10px;border-radius:9999px;background:{bg};'
        f'border:1px solid {border};color:{color};'
        f'font-weight:600;font-size:0.82rem;line-height:1.4">'
        f'{svg}{label}</span>'
    )


def metric_with_icon(
    icon_name: str,
    value: str,
    label: str,
    delta: str | None = None,
    delta_positive: bool | None = None,
) -> str:
    """Return HTML for a card with icon + big number + label + optional delta.

    Args:
        icon_name:       Icon from the Lucide set.
        value:           Primary metric value string (e.g. "1.67").
        label:           Caption under the value.
        delta:           Optional delta string (e.g. "+0.21").
        delta_positive:  True = green, False = red, None = neutral.
    """
    delta_color = (
        THEME["success"] if delta_positive is True
        else THEME["danger"] if delta_positive is False
        else THEME["neutral"]
    )
    delta_html = ""
    if delta is not None:
        delta_html = (
            f'<div style="font-size:12px;color:{delta_color};margin-top:2px">'
            f'{delta}</div>'
        )
    return (
        f'<div style="background:{THEME["bg_elevated"]};border:1px solid {THEME["border"]};'
        f'border-radius:8px;padding:12px 14px">'
        f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">'
        f'{icon(icon_name, size=16, color=THEME["neutral"])}'
        f'<span style="font-size:11px;color:{THEME["neutral"]};text-transform:uppercase;'
        f'letter-spacing:0.5px">{label}</span></div>'
        f'<div style="font-size:22px;font-weight:600;color:#e6edf3">{value}</div>'
        f'{delta_html}'
        f'</div>'
    )


# ══════════════════════════════════════════════════════════════════════════════
# INTERACTIVE GRAPHICS — animated icons, sparklines, progress rings, gauges
# ══════════════════════════════════════════════════════════════════════════════
# All graphics here are pure inline SVG + CSS keyframes.
# Animations are defined in dashboard_theme.py (`@keyframes`); this file just
# attaches the right class names so the keyframes apply.

# Animation class assignments per icon name. Each maps to a keyframe defined in
# dashboard_theme.py global CSS (e.g. `@keyframes pq-spin`).
_ICON_ANIMATIONS: dict[str, str] = {
    # Continuous (always on)
    "refresh":     "pq-anim-spin-hover",       # spins on hover
    "refresh-cw":  "pq-anim-spin-hover",
    "bell":        "pq-anim-ring-hover",       # shakes on hover
    "bell-off":    "pq-anim-ring-hover",
    "zap":         "pq-anim-flash-hover",      # flashes on hover
    "rocket":      "pq-anim-liftoff-hover",    # rises on hover
    "trending-up":   "pq-anim-rise-hover",     # scales + lifts
    "trending-down": "pq-anim-fall-hover",
    "alert-triangle": "pq-anim-pulse-warn",    # always-on warn pulse (subtle)
    "alert-circle":   "pq-anim-pulse-warn",
    "activity":    "pq-anim-pulse-info",       # heartbeat
    "target":      "pq-anim-target-zoom",      # zoom in/out
    "flame":       "pq-anim-flicker",          # constant subtle flicker
    "shield":      "pq-anim-shield-glow",      # subtle shield glow on hover
    "chart-line":  "pq-anim-draw-hover",       # SVG path-draw on hover
    "search":      "pq-anim-search-hover",     # magnifier nudges on hover
    "play":        "pq-anim-play-hover",       # scales on hover
}


def animated_icon(
    name: str,
    size: int = 18,
    color: str = "currentColor",
    *,
    always_on: bool = False,
) -> str:
    """Return an SVG icon wrapped in an animation class.

    Hover animations apply on `:hover` of the parent `.pq-icon` element.
    Always-on animations (warning pulse, flicker) run continuously.

    Args:
        name:      Icon name in the Lucide set.
        size:      Pixel size.
        color:     CSS color (default `currentColor`).
        always_on: If True, force the always-on variant of the animation class.
    """
    anim_class = _ICON_ANIMATIONS.get(name, "")
    if always_on and anim_class.endswith("-hover"):
        anim_class = anim_class[: -len("-hover")]
    paths = _PATHS.get(name, _FALLBACK)
    stroke_attrs = (
        'stroke="currentColor" fill="none" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"'
    )
    cls = f"pq-icon pq-icon-animated {anim_class}".strip()
    color_style = f' style="color:{color}"' if color != "currentColor" else ""
    return (
        f'<span class="{cls}"{color_style}>'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" {stroke_attrs}>{paths}</svg>'
        f'</span>'
    )


# ── Sparkline ────────────────────────────────────────────────────────────────

def sparkline(
    values: list[float],
    *,
    width: int = 120,
    height: int = 32,
    color: str | None = None,
    fill_opacity: float = 0.15,
    show_end_dot: bool = True,
    show_baseline: bool = False,
) -> str:
    """Render an inline SVG sparkline from a numeric series.

    Color is auto-chosen by trend direction (last >= first → green,
    last < first → red) unless explicitly overridden.

    Args:
        values:        Series of floats (>=2 elements).
        width:         Total SVG width in px.
        height:        Total SVG height in px.
        color:         Override line color; defaults to trend-based.
        fill_opacity:  Area-under-the-line opacity (0 = no area).
        show_end_dot:  Draw a pulsing dot at the last point.
        show_baseline: Draw a faint horizontal line at the first value.
    """
    if not values or len(values) < 2:
        return f'<svg width="{width}" height="{height}"></svg>'

    vals = [float(v) for v in values]
    vmin, vmax = min(vals), max(vals)
    vrng = (vmax - vmin) or 1.0  # avoid div-by-zero on flat series
    pad_y = 3
    plot_h = height - 2 * pad_y

    def _y(v: float) -> float:
        return pad_y + (1 - (v - vmin) / vrng) * plot_h

    def _x(i: int) -> float:
        return (i / (len(vals) - 1)) * width

    pts = [(round(_x(i), 2), round(_y(v), 2)) for i, v in enumerate(vals)]
    path_d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
    area_d = path_d + f" L {pts[-1][0]} {height} L {pts[0][0]} {height} Z"

    trend_up = vals[-1] >= vals[0]
    line_color = color or (THEME["success"] if trend_up else THEME["danger"])
    grad_id = f"pq-spk-grad-{abs(hash(tuple(vals))) % 100000}"

    baseline_line = ""
    if show_baseline:
        y0 = _y(vals[0])
        baseline_line = (
            f'<line x1="0" y1="{y0}" x2="{width}" y2="{y0}" '
            f'stroke="{THEME["neutral"]}" stroke-width="0.5" '
            f'stroke-dasharray="2,2" opacity="0.5"/>'
        )

    end_dot = ""
    if show_end_dot:
        ex, ey = pts[-1]
        end_dot = (
            f'<circle cx="{ex}" cy="{ey}" r="2.5" fill="{line_color}" '
            f'class="pq-anim-pulse-dot"/>'
        )

    return (
        f'<svg class="pq-sparkline" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        f'<defs><linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{line_color}" stop-opacity="{fill_opacity}"/>'
        f'<stop offset="100%" stop-color="{line_color}" stop-opacity="0"/>'
        f'</linearGradient></defs>'
        f'{baseline_line}'
        f'<path d="{area_d}" fill="url(#{grad_id})" stroke="none"/>'
        f'<path d="{path_d}" fill="none" stroke="{line_color}" '
        f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" '
        f'class="pq-sparkline-line"/>'
        f'{end_dot}'
        f'</svg>'
    )


# ── Progress ring ────────────────────────────────────────────────────────────

def progress_ring(
    value: float,
    *,
    max_value: float = 100.0,
    size: int = 96,
    stroke: int = 8,
    label: str | None = None,
    sub_label: str | None = None,
    bands: tuple[float, float] | None = None,
) -> str:
    """Render an SVG progress ring (great for crash score 0–100).

    Args:
        value:     Current value.
        max_value: Maximum value (denominator).
        size:      Diameter in px.
        stroke:    Ring thickness.
        label:     Center text (defaults to the formatted value).
        sub_label: Smaller text under the center label.
        bands:     Optional (warn_threshold, danger_threshold) for auto-color.
                   For crash scores: (50, 75) — green <50, yellow 50-75, red >75.
    """
    pct = max(0.0, min(1.0, value / max_value)) if max_value else 0.0
    cx = cy = size / 2
    r = (size - stroke) / 2
    circ = 2 * 3.14159265 * r
    dash_filled = circ * pct
    dash_empty = circ - dash_filled

    if bands is not None:
        warn, danger = bands
        color = (
            THEME["danger"]  if value >= danger else
            THEME["warning"] if value >= warn else
            THEME["success"]
        )
    else:
        color = THEME["info"]

    center_text = label if label is not None else f"{value:.1f}"
    sub_html = (
        f'<text x="{cx}" y="{cy + size * 0.22}" text-anchor="middle" '
        f'font-size="{size * 0.10:.0f}" fill="{THEME["neutral"]}" '
        f'font-family="Inter, system-ui, sans-serif" font-weight="500" '
        f'letter-spacing="0.05em">{sub_label}</text>'
        if sub_label else ""
    )

    return (
        f'<svg class="pq-progress-ring" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg">'
        # Track
        f'<circle cx="{cx}" cy="{cy}" r="{r:.2f}" fill="none" '
        f'stroke="{THEME["border"]}" stroke-width="{stroke}"/>'
        # Filled portion (rotated -90deg so it starts at 12 o\'clock)
        f'<circle cx="{cx}" cy="{cy}" r="{r:.2f}" fill="none" '
        f'stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" '
        f'transform="rotate(-90 {cx} {cy})" '
        f'stroke-dasharray="{dash_filled:.2f} {dash_empty:.2f}" '
        f'class="pq-ring-progress" '
        f'style="--ring-glow:{color}; filter: drop-shadow(0 0 6px {color}55);"/>'
        # Center label
        f'<text x="{cx}" y="{cy + size * 0.05}" text-anchor="middle" '
        f'font-size="{size * 0.28:.0f}" fill="#e6edf3" '
        f'font-family="Inter, system-ui, sans-serif" font-weight="700" '
        f'letter-spacing="-0.02em">{center_text}</text>'
        f'{sub_html}'
        f'</svg>'
    )


# ── Semicircle gauge ─────────────────────────────────────────────────────────

def gauge_arc(
    value: float,
    *,
    max_value: float = 50.0,
    size: int = 160,
    stroke: int = 12,
    label: str | None = None,
    sub_label: str | None = None,
    bands: tuple[float, float] | None = None,
) -> str:
    """Render a semicircular gauge (perfect for VIX 0–50 scale).

    Args:
        value:     Current value.
        max_value: Max value (default 50, sensible for VIX).
        size:      Overall width in px (height ≈ size/2 + label area).
        stroke:    Arc thickness.
        label:     Center value text (defaults to formatted value).
        sub_label: Caption under the value.
        bands:     (warn_threshold, danger_threshold) for arc color.
    """
    pct = max(0.0, min(1.0, value / max_value)) if max_value else 0.0
    cx = size / 2
    cy = size * 0.62  # below center so semicircle fits with padding above
    r = (size - stroke) / 2 - 4

    if bands is not None:
        warn, danger = bands
        color = (
            THEME["danger"]  if value >= danger else
            THEME["warning"] if value >= warn else
            THEME["success"]
        )
    else:
        color = THEME["info"]

    # Semicircle arc length
    arc_len = 3.14159265 * r
    dash_filled = arc_len * pct
    dash_empty = arc_len - dash_filled

    # Track + progress arc (rotated -180deg so it sweeps left→right across the top)
    track = (
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" '
        f'fill="none" stroke="{THEME["border"]}" stroke-width="{stroke}" '
        f'stroke-linecap="round"/>'
    )
    progress = (
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" '
        f'fill="none" stroke="{color}" stroke-width="{stroke}" '
        f'stroke-linecap="round" '
        f'stroke-dasharray="{dash_filled:.2f} {dash_empty:.2f}" '
        f'class="pq-gauge-progress" '
        f'style="filter: drop-shadow(0 0 8px {color}55);"/>'
    )

    # Needle (rotates from -90deg at value=0 to +90deg at value=max)
    angle_deg = -90 + 180 * pct
    needle_len = r - 6
    nx = cx + needle_len * 0.7 * _cos(angle_deg)
    ny = cy + needle_len * 0.7 * _sin(angle_deg)
    needle = (
        f'<line x1="{cx}" y1="{cy}" x2="{nx:.2f}" y2="{ny:.2f}" '
        f'stroke="#e6edf3" stroke-width="2.5" stroke-linecap="round" '
        f'class="pq-gauge-needle"/>'
        f'<circle cx="{cx}" cy="{cy}" r="5" fill="{color}" '
        f'stroke="#0a0f1c" stroke-width="2"/>'
    )

    center_text = label if label is not None else f"{value:.1f}"
    label_block = (
        f'<text x="{cx}" y="{cy + size * 0.15:.0f}" text-anchor="middle" '
        f'font-size="{size * 0.18:.0f}" fill="#e6edf3" '
        f'font-family="Inter, system-ui, sans-serif" font-weight="700" '
        f'letter-spacing="-0.02em">{center_text}</text>'
    )
    sub_html = (
        f'<text x="{cx}" y="{cy + size * 0.25:.0f}" text-anchor="middle" '
        f'font-size="{size * 0.075:.0f}" fill="{THEME["neutral"]}" '
        f'font-family="Inter, system-ui, sans-serif" font-weight="500" '
        f'letter-spacing="0.08em" text-transform="uppercase">{sub_label}</text>'
        if sub_label else ""
    )

    return (
        f'<svg class="pq-gauge" width="{size}" height="{int(size * 0.85)}" '
        f'viewBox="0 0 {size} {int(size * 0.85)}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'{track}{progress}{needle}{label_block}{sub_html}'
        f'</svg>'
    )


# ── Pulsing live dot (e.g. "LIVE" indicator) ─────────────────────────────────

def live_dot(
    label: str = "LIVE",
    color: str | None = None,
    size: int = 8,
) -> str:
    """Pulsing dot + label, like a streaming "LIVE" tag.

    Args:
        label: Text next to the dot.
        color: Dot color (defaults to danger red — classic LIVE).
        size:  Dot diameter in px.
    """
    c = color or THEME["danger"]
    return (
        f'<span class="pq-live-tag" style="display:inline-flex;align-items:center;'
        f'gap:6px;font-size:11px;font-weight:700;letter-spacing:0.08em;'
        f'color:{c};text-transform:uppercase;font-family:Inter,system-ui,sans-serif">'
        f'<span class="pq-live-dot pq-anim-pulse-dot" '
        f'style="width:{size}px;height:{size}px;border-radius:50%;background:{c};'
        f'box-shadow:0 0 8px {c}cc"></span>'
        f'{label}</span>'
    )


# ── Mini bar chart (inline SVG) ──────────────────────────────────────────────

def mini_bar_chart(
    values: list[float],
    *,
    width: int = 120,
    height: int = 32,
    color: str | None = None,
    highlight_last: bool = True,
) -> str:
    """Inline SVG bar chart for small histograms / monthly returns / etc.

    Bars are auto-colored: positive values get the success color, negative
    values get the danger color, when no override is given.

    Args:
        values:         Series to plot.
        width:          SVG width in px.
        height:         SVG height in px.
        color:          Override (single color for all bars).
        highlight_last: If True, the last bar is rendered with extra opacity.
    """
    if not values:
        return f'<svg width="{width}" height="{height}"></svg>'

    n = len(values)
    gap = 1.5
    bar_w = max(1.0, (width - gap * (n - 1)) / n)
    vmax = max(abs(v) for v in values) or 1.0
    zero_y = height / 2

    bars: list[str] = []
    for i, v in enumerate(values):
        x = i * (bar_w + gap)
        bar_h = abs(v) / vmax * (height / 2 - 2)
        y = zero_y - bar_h if v >= 0 else zero_y
        bar_color = color or (THEME["success"] if v >= 0 else THEME["danger"])
        opacity = 1.0 if (highlight_last and i == n - 1) else 0.7
        bars.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" '
            f'fill="{bar_color}" opacity="{opacity}" rx="1"/>'
        )

    zero_line = (
        f'<line x1="0" y1="{zero_y}" x2="{width}" y2="{zero_y}" '
        f'stroke="{THEME["neutral"]}" stroke-width="0.5" opacity="0.4"/>'
    )

    return (
        f'<svg class="pq-bar-chart" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        f'{zero_line}{"".join(bars)}</svg>'
    )


# ── Animated count-up number ─────────────────────────────────────────────────

def count_up_number(
    target: float,
    *,
    decimals: int = 1,
    duration_ms: int = 900,
    size: int = 32,
    color: str = "#e6edf3",
    prefix: str = "",
    suffix: str = "",
) -> str:
    """Number that animates from 0 to `target` on mount.

    Pure-CSS count-up via a registered ``@property`` integer bound to a CSS
    counter (``counter-reset: c var(--n)``). The *integer* part ticks 0→value;
    the decimal part is rendered as static suffix text (CSS counters are
    integer-only). The number is emitted through ``::after`` so there is no
    duplicate literal text. Verified in Chromium/Edge/Safari/Firefox (all
    support ``@property`` since 2021/2024).

    Args:
        target:      Final value to count up to.
        decimals:    Number of decimal places.
        duration_ms: Animation duration.
        size:        Font-size in px.
        color:       Text color.
        prefix:      String before the number (e.g. "$").
        suffix:      String after the number (e.g. "%").
    """
    # Per-call unique name to avoid collisions when multiple numbers render.
    uniq = f"pqn{abs(hash((target, decimals, size, prefix, suffix))) % 1000000}"

    int_part = int(target) if target >= 0 else -int(-target)  # truncate toward 0
    frac_str = ""
    if decimals > 0:
        frac_str = f"{abs(target):.{decimals}f}"
        frac_str = frac_str[frac_str.index("."):]  # ".40", ".3", ".7"

    # Counter content: prefix + (ticking integer) + static fraction + suffix.
    # Quote literal segments per CSS counter() content syntax.
    after_content = f'"{prefix}" counter({uniq}c) "{frac_str}{suffix}"'

    return (
        f'<style>'
        f'@property --{uniq} {{ syntax: "<integer>"; inherits: false; initial-value: 0; }}'
        f'.{uniq} {{ '
        f'animation: {uniq}-up {duration_ms}ms cubic-bezier(0.4,0,0.2,1) forwards; '
        f'counter-reset: {uniq}c var(--{uniq}); '
        f'font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; '
        f'font-size: {size}px; font-weight: 700; color: {color}; '
        f'letter-spacing: -0.02em; line-height: 1; font-variant-numeric: tabular-nums; }}'
        f'.{uniq}::after {{ content: {after_content}; }}'
        f'@keyframes {uniq}-up {{ from {{ --{uniq}: 0; }} to {{ --{uniq}: {int_part}; }} }}'
        f'@media (prefers-reduced-motion: reduce) {{ .{uniq} {{ animation: none; }} '
        f'.{uniq} {{ counter-reset: {uniq}c {int_part}; }} }}'
        f'</style>'
        f'<span class="{uniq}" aria-label="{prefix}{target:.{decimals}f}{suffix}"></span>'
    )


# ── Internal trig helpers (avoid math import at module top for cheap startup) ──

def _cos(deg: float) -> float:
    import math
    return math.cos(math.radians(deg))


def _sin(deg: float) -> float:
    import math
    return math.sin(math.radians(deg))
