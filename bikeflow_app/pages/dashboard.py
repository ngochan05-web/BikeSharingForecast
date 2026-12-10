"""Dashboard page adapter; rendering is implemented in the UI view layer."""

from bikeflow_app.ui.dashboard_view import render_dashboard


def render() -> None:
    render_dashboard()
