"""Operations context shell without fabricated fleet or station outputs."""

import streamlit as st

from bikeflow_app.ui.components import empty_state, limitation_notice, section_header
from bikeflow_app.ui.layout import render_page_footer, render_page_header, render_research_scope_notice


def render() -> None:
    render_page_header("Hỗ trợ vận hành", "Khu vực thảo luận cách dùng thông tin nhu cầu ở cấp hệ thống.", section="07 · Bike Operations")
    render_research_scope_notice()
    limitation_notice("Mô hình hiện tại dự đoán tổng lượt thuê theo giờ ở mức hệ thống, không phải số xe duy nhất hoặc nhu cầu tại từng trạm.")
    for title, detail in [
        ("Tổng quan nhu cầu", "Chưa tích hợp kết quả hoặc số liệu vận hành."),
        ("Giai đoạn cao/thấp", "Chưa trình bày số liệu nhóm trong shell này."),
        ("Lập kế hoạch theo nhu cầu", "Mọi sử dụng cần human review và bối cảnh bổ sung."),
        ("Dữ liệu cần cho quyết định theo trạm", "Cần dữ liệu trạm, đội xe, tuyến, thời gian điều chuyển và ràng buộc vận hành."),
    ]:
        section_header(title)
        empty_state("Chưa tích hợp", detail)
    render_page_footer()
