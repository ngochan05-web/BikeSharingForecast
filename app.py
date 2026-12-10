"""BikeFlow AI Streamlit shell. No model, dataset, or network access at import."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from bikeflow_app.ui.navigation import build_navigation
from bikeflow_app.ui.session_state import initialize_session_state
from bikeflow_app.ui.theme import apply_local_styles


def main() -> None:
    st.set_page_config(
        page_title="BikeFlow AI",
        page_icon="🚲",
        layout="wide",
        initial_sidebar_state="auto",
    )
    initialize_session_state(st.session_state)
    apply_local_styles(Path(__file__).parent)
    navigation = build_navigation()
    navigation.run()


if __name__ == "__main__":
    main()
