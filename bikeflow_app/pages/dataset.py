"""Dataset page adapter; the view implementation lives in the UI package."""

from bikeflow_app.ui.dataset_view import render_dataset


def render() -> None:
    render_dataset()

