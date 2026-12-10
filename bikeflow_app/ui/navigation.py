"""Native Streamlit multipage navigation."""

from __future__ import annotations

import streamlit as st

from bikeflow_app.ui.components import render_sidebar_brand, render_sidebar_research_scope
from bikeflow_app.ui.page_registry import get_page_definitions, validate_page_registry


def build_navigation():
    pages = get_page_definitions()
    validate_page_registry(pages)
    streamlit_pages = [
        st.Page(page.render, title=page.title, url_path=page.page_id, icon=page.icon, default=index == 0)
        for index, page in enumerate(pages)
    ]
    navigation = st.navigation(
        {"BIKEFLOW AI": streamlit_pages},
        position="hidden",
    )
    with st.sidebar:
        render_sidebar_brand()
        st.divider()
        for page, streamlit_page in zip(pages, streamlit_pages):
            selected = getattr(navigation, "url_path", "") == page.page_id
            if st.button(
                page.navigation_label,
                icon=page.icon,
                type="primary" if selected else "secondary",
                use_container_width=True,
                key=f"bikeflow_nav_{page.page_id}",
            ):
                st.switch_page(streamlit_page)
        st.divider()
        render_sidebar_research_scope()
        st.divider()
        st.caption("Bản minh họa nghiên cứu · Chưa sẵn sàng vận hành")
    return navigation
