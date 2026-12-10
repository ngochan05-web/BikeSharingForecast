"""Reusable, native Streamlit UI components."""

from __future__ import annotations

from pathlib import Path

import streamlit as st


def render_sidebar_brand() -> None:
    logo = Path(__file__).resolve().parents[1] / "assets" / "logo.svg"
    if logo.is_file():
        st.image(str(logo), width=46)
    st.markdown('<div class="bf-logo-wordmark">BikeFlow AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="bf-sidebar-copy">Phân tích và dự đoán nhu cầu thuê xe đạp công cộng</div>', unsafe_allow_html=True)


def render_sidebar_research_scope() -> None:
    st.caption("PHẠM VI NGHIÊN CỨU")
    st.markdown("**Washington, D.C.**  \nUCI Bike Sharing · 2011–2012")
    st.markdown("**Mô hình khóa**  \nRandom Forest Reference")


def section_header(title: str, description: str | None = None) -> None:
    st.subheader(title)
    if description:
        st.caption(description)


def info_card(title: str, body: str, *, icon: str = "ℹ️") -> None:
    with st.container(border=True):
        st.markdown(f"### {icon} {title}")
        st.write(body)


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    with st.container(border=True):
        st.metric(label, value, help=help_text)


def empty_state(title: str, detail: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(detail)


def artifact_unavailable(artifact_label: str, *, step: str) -> None:
    st.warning(f"{artifact_label} chưa được tích hợp vào trang này. Phần tích hợp thuộc {step}.", icon="🗂️")


def limitation_notice(text: str) -> None:
    st.warning(text, icon="⚠️")


def status_badge(label: str, state: str) -> None:
    messages = {
        "available": st.success,
        "pending": st.info,
        "warning": st.warning,
        "blocked": st.error,
    }
    renderer = messages.get(state)
    if renderer is None:
        raise ValueError(f"Trạng thái UI không được hỗ trợ: {state}")
    renderer(label, icon="●")


def error_state(title: str, detail: str) -> None:
    st.error(f"{title}: {detail}", icon="🚫")


def loading_state(message: str) -> None:
    # Informational only; this shell does not start background work.
    st.info(message, icon="⏳")


def section_divider() -> None:
    st.divider()


def responsive_grid(column_count: int = 2, *, gap: str = "large"):
    if column_count < 1 or column_count > 4:
        raise ValueError("responsive_grid hỗ trợ từ 1 đến 4 cột.")
    return st.columns(column_count, gap=gap)
