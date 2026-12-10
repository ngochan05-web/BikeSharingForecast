"""Future scenario shell; no future predictions or weather API calls."""

import streamlit as st

from bikeflow_app.ui.components import empty_state, limitation_notice, section_header
from bikeflow_app.ui.layout import render_page_footer, render_page_header, render_research_scope_notice


def render() -> None:
    render_page_header("Kịch bản tương lai", "Khu vực dự kiến mô tả các giả định do người dùng cung cấp.", section="06 · Future Scenarios")
    render_research_scope_notice()
    limitation_notice("Chưa có dự báo được kiểm chứng cho 2026–2028 hoặc cho TP. Hồ Chí Minh. Không có weather API trong ứng dụng.")
    cols = st.columns(2, gap="large")
    for col, title, body in [
        (cols[0], "Giả định và chân trời", "Calendar, thời hạn và các biến đầu vào cần được xác nhận ở bước tích hợp."),
        (cols[1], "Thời tiết giả định", "Không tạo dữ liệu thời tiết tương lai hoặc presets thiếu nguồn."),
        (cols[0], "So sánh kịch bản", "Chưa tạo dự báo hay kết quả giả."),
        (cols[1], "Giới hạn", "Kết quả hồi cứu không tự chứng minh năng lực dự báo tương lai."),
    ]:
        with col:
            section_header(title)
            empty_state("Chưa tích hợp", body)
    render_page_footer()
