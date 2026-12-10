"""Minimal UI-only state defaults; never stores authorization or model objects."""

from __future__ import annotations


DEFAULTS = {
    "bikeflow_ui_version": "0.1-shell",
    "bikeflow_active_scenario": "",
    "bikeflow_show_research_scope": True,
}


def initialize_session_state(state) -> None:
    for key, value in DEFAULTS.items():
        state.setdefault(key, value)

    forbidden = {"model", "fitted_model", "model_loaded", "prediction_authorized"}
    if forbidden.intersection(state.keys()):
        # The shell must never inherit stale runtime capabilities in session state.
        for key in forbidden:
            state.pop(key, None)
