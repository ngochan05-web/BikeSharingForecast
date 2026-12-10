"""Local-only visual theme and CSS helpers."""

from __future__ import annotations

from pathlib import Path

import streamlit as st


CSS = """
<style>
:root { color-scheme: light; }
.stApp { background: #F1F5F9; }
[data-testid="stSidebar"] { background: #0F172A; }
[data-testid="stSidebar"] * { color: #E2E8F0; }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] { border-radius: 8px; }
[data-testid="stSidebar"] [aria-current="page"] { background: #1E293B; color: #FFFFFF; }
.block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1440px; }
.bf-eyebrow { color: #2563EB; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; font-size: .75rem; }
.bf-subtitle { color: #64748B; margin-top: -.5rem; }
.bf-logo-wordmark { color: #FFFFFF; font-size: 1.2rem; font-weight: 750; margin: .35rem 0 0; }
.bf-sidebar-copy { color: #CBD5E1; font-size: .78rem; line-height: 1.45; }
@media (max-width: 760px) { .block-container { padding-left: 1rem; padding-right: 1rem; } }
</style>
"""


def apply_local_styles(workspace_root: Path) -> None:
    css_path = workspace_root / "bikeflow_app" / "assets" / "styles.css"
    if css_path.is_file():
        # CSS is a version-controlled local constant, not user-provided content.
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    else:
        st.markdown(CSS, unsafe_allow_html=True)
