"""Navigation for the five currently usable BikeFlow AI pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class PageDefinition:
    page_id: str
    title: str
    navigation_label: str
    icon: str
    description: str
    render: Callable[[], None]


def get_page_definitions() -> tuple[PageDefinition, ...]:
    from bikeflow_app.pages.dashboard import render as dashboard
    from bikeflow_app.pages.data_analytics import render as data_analytics
    from bikeflow_app.pages.dataset import render as dataset
    from bikeflow_app.pages.demand_prediction import render as demand_prediction
    from bikeflow_app.pages.model_evaluation import render as model_evaluation

    return (
        PageDefinition("dashboard", "Tổng quan", "Tổng quan", "🏠", "Tóm tắt ứng dụng và phạm vi nghiên cứu.", dashboard),
        PageDefinition("dataset", "Dữ liệu", "Dữ liệu", "🗂️", "Nguồn dữ liệu và các nội dung dự kiến tích hợp.", dataset),
        PageDefinition("data-analytics", "Phân tích dữ liệu", "Phân tích dữ liệu", "📊", "Các phân tích khám phá đã lưu và phạm vi sử dụng.", data_analytics),
        PageDefinition("model-evaluation", "Đánh giá mô hình", "Đánh giá mô hình", "🧪", "Kết quả đánh giá được lưu và giới hạn diễn giải.", model_evaluation),
        PageDefinition("demand-prediction", "Dự đoán nhu cầu", "Dự đoán nhu cầu", "🚲", "Khung nhập liệu demo; runtime prediction hiện tắt.", demand_prediction),
    )


def validate_page_registry(pages: tuple[PageDefinition, ...] | None = None) -> None:
    pages = pages or get_page_definitions()
    ids = [page.page_id for page in pages]
    labels = [page.navigation_label for page in pages]
    if len(pages) != 5 or len(ids) != len(set(ids)) or len(labels) != len(set(labels)):
        raise ValueError("Page registry phải có đúng năm trang đang dùng với ID và nhãn duy nhất.")
    if pages[0].page_id != "dashboard":
        raise ValueError("Dashboard phải là trang mặc định đầu tiên.")
