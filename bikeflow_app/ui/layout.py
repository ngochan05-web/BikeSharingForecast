"""Shared page layout and research-scope framing."""

from __future__ import annotations

from html import escape

import streamlit as st


def render_page_header(title: str, description: str, *, section: str = "BikeFlow AI") -> None:
    st.markdown(f'<div class="bf-eyebrow">{escape(section)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="bf-subtitle">{escape(description)}</div>', unsafe_allow_html=True)
    st.write("")


def render_research_scope_notice() -> None:
    st.info(
        "Nghiên cứu hồi cứu trên dữ liệu Capital Bikeshare tại Washington, D.C. (2011–2012). "
        "Giao diện này chưa xác nhận khả năng dự báo vận hành, chuyển giao sang TP. Hồ Chí Minh "
        "hoặc dự báo thực tế cho giai đoạn 2026–2028.",
        icon="ℹ️",
    )


def render_page_footer() -> None:
    st.divider()
    st.caption("BikeFlow AI · Bản shell nghiên cứu · Academic acceptance: pending · Operational readiness: false")
