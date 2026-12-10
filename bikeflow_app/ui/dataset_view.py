"""Dataset page built from verified, previously saved research summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import json

from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.services.dataset_service import filter_dictionary, load_dataset_data
from bikeflow_app.ui.components import error_state, limitation_notice, metric_card, section_header
from bikeflow_app.ui.layout import render_page_footer, render_page_header, render_research_scope_notice


def _integer(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _number(value: float, digits: int = 2) -> str:
    return f"{float(value):,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _year_missing_figure(rows: list[dict]) -> go.Figure:
    frame = pd.DataFrame(rows)
    figure = go.Figure(go.Bar(
        x=frame["year"].astype(str), y=frame["missing_hour_count"],
        marker_color=["#2563EB", "#14B8A6"],
        text=frame["missing_hour_count"], textposition="outside",
        hovertemplate="Năm %{x}<br>Timestamp thiếu: %{y:,} giờ<extra></extra>",
    ))
    figure.update_layout(title="Timestamp giờ thiếu theo năm · số liệu đã lưu", xaxis_title="Năm", yaxis_title="Số timestamp thiếu", yaxis=dict(rangemode="tozero"), showlegend=False, height=310, margin=dict(l=10, r=15, t=50, b=10), template="plotly_white")
    return figure


def _split_figure(rows: list[dict]) -> go.Figure:
    frame = pd.DataFrame(rows)
    labels = {"train": "Train", "validation": "Validation", "test": "Test"}
    figure = go.Figure(go.Bar(
        x=[labels[name] for name in frame["split_name"]],
        y=frame["row_count"],
        marker_color=["#2563EB", "#14B8A6", "#F59E0B"],
        customdata=frame[["row_percentage", "start_timestamp", "end_timestamp"]],
        text=frame["row_count"], textposition="outside",
        hovertemplate="%{x}<br>Rows: %{y:,}<br>Tỷ lệ: %{customdata[0]:.3f}%<br>%{customdata[1]} → %{customdata[2]}<extra></extra>",
    ))
    figure.update_layout(title="Temporal split · summary đã nghiệm thu", xaxis_title="Tập", yaxis_title="Số bản ghi", yaxis=dict(rangemode="tozero"), showlegend=False, height=340, margin=dict(l=10, r=15, t=50, b=10), template="plotly_white")
    return figure


def _render_provenance(provenance: dict[str, dict]) -> None:
    with st.expander("Nguồn và kiểm chứng artifact"):
        frame = pd.DataFrame([
            {"Source ID": key, "Bước nghiên cứu": value["research_step"], "Phạm vi thống kê": value["statistical_scope"], "Trạng thái": value["verification_status"], "SHA-256": value["sha256"]}
            for key, value in provenance.items()
        ])
        st.dataframe(frame, hide_index=True, width="stretch")
        st.caption("Các nguồn là báo cáo/metadata đã lưu; trang không mở dữ liệu raw/processed hoặc mô hình.")


def render_dataset() -> None:
    render_page_header("Dữ liệu", "Nguồn, cấu trúc và chất lượng dữ liệu UCI Bike Sharing đã được ghi nhận.", section="02 · Dataset")
    st.markdown("**UCI Bike Sharing Dataset** · Capital Bikeshare · Washington D.C., Hoa Kỳ · giai đoạn lịch sử 2011–2012")
    render_research_scope_notice()
    st.caption("Trang chỉ tích hợp accepted research summary artifacts. Đây không phải nguồn dữ liệu trực tuyến hay giám sát thời gian thực.")
    try:
        data = load_dataset_data(Path(__file__).resolve().parents[2])
    except (ArtifactError, OSError, ValueError, KeyError, TypeError) as exc:
        error_state("Không thể xác minh summary dữ liệu", str(exc))
        st.caption("Không dùng số liệu dự phòng; artifact thiếu hoặc sai integrity sẽ không được thay bằng giá trị hardcode.")
        render_page_footer()
        return

    ds = data["dataset"]
    section_header("Quy mô và chất lượng tổng quan", "Số liệu được đọc từ báo cáo Bước 2/3; missing values trong hàng khác với timestamp giờ không có bản ghi.")
    kpis = [
        ("Bản ghi quan sát", _integer(ds["rows"]), "Summary Bước 2"),
        ("Cột raw", _integer(ds["raw_columns"]), "Trước khi bổ sung timestamp"),
        ("Cột sau cleaning", _integer(ds["cleaned_columns"]), "Có thêm cột timestamp metadata"),
        ("Missing values", _integer(ds["missing_values"]), "Trong các bản ghi quan sát"),
        ("Timestamp giờ thiếu", _integer(ds["missing_hours"]), f"{_number(ds['missing_ratio_pct'], 3)}% trên naive hourly timeline"),
    ]
    # Keep cards readable at laptop widths instead of forcing five narrow columns.
    for start in range(0, len(kpis), 3):
        row = kpis[start : start + 3]
        cols = st.columns(len(row), gap="small")
        for col, (label, value, help_text) in zip(cols, row):
            with col:
                metric_card(label, value, help_text)

    tabs = st.tabs(["Nguồn & cấu trúc", "Từ điển & thống kê", "Chất lượng & thời gian", "Làm sạch & outliers", "Features & preprocessing", "Temporal split"])
    with tabs[0]:
        section_header("Nguồn dữ liệu đã lưu")
        source = data["source_information"]
        st.write(f"**Tên:** {source.get('Tên chính thức', 'Chưa có evidence')}")
        st.write(f"**Người tạo/cung cấp:** {source.get('Người tạo/cung cấp', 'Chưa có evidence')}")
        st.write(f"**Repository:** {source.get('Nơi công bố', 'Chưa có evidence')} · **DOI:** {source.get('DOI bộ dữ liệu', 'Chưa có evidence')}")
        st.write(f"**Giấy phép:** {source.get('Giấy phép hiện tại', 'Chưa có evidence')}")
        st.write(f"**Phạm vi:** {ds['geography']} · **Khoảng dữ liệu:** {ds['period']}")
        st.write(f"**Mô tả nguồn:** {source.get('Phương pháp', '')}")
        st.link_button("Mở trang UCI (tùy chọn)", "https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset")
        st.caption("Metadata lấy từ docs/data_sources.md; ứng dụng không gửi HTTP request và không tải dataset.")
        unresolved = data["cleaning_report"].get("unresolved_issues", [])
        dimension_note = next((item for item in unresolved if "17379/17389" in item or "17.379/17.389" in item), None)
        if dimension_note:
            st.warning(f"Metadata count chưa được hòa giải: {dimension_note}. Số dòng trong summary dự án được báo cáo riêng là {_integer(ds['rows'])}; không tải lại nguồn để đối chiếu.")
        section_header("Kích thước trước và sau cleaning")
        before, after = data["cleaning_report"]["shape_before"], data["cleaning_report"]["shape_after"]
        st.dataframe(pd.DataFrame([
            {"Giai đoạn": "Báo cáo trước cleaning", "Rows": before[0], "Columns": before[1], "Nguồn": "Bước 2 / Bước 3"},
            {"Giai đoạn": "Sau cleaning có kiểm soát", "Rows": after[0], "Columns": after[1], "Nguồn": "Bước 3; thêm timestamp"},
        ]), hide_index=True, width="stretch")
        st.info("Tài liệu repository ghi metadata số instance riêng; trang trình bày số hàng quan sát của artifact dự án riêng, không tự hòa giải hai nguồn nếu khác nhau.")

    with tabs[1]:
        section_header("Data dictionary", "Bảng từ docs/data_dictionary.md; timestamp metadata được lấy từ báo cáo cleaning đã lưu.")
        dictionary = pd.DataFrame(data["dictionary"])
        groups = ["Tất cả", *sorted(dictionary["Nhóm / đơn vị"].dropna().astype(str).unique())]
        roles = ["Tất cả", *sorted(dictionary["Vai trò trong ứng dụng"].dropna().astype(str).unique())]
        search = st.text_input("Tìm tên biến hoặc mô tả", key="dataset_dictionary_search")
        left, right = st.columns(2)
        selected_group = left.selectbox("Nhóm biến", groups, key="dataset_dictionary_group")
        selected_role = right.selectbox("Vai trò", roles, key="dataset_dictionary_role")
        filtered = filter_dictionary(dictionary, search=search, group=selected_group, role=selected_role)
        st.dataframe(filtered, hide_index=True, width="stretch", height=440)
        st.caption(f"Hiển thị {len(filtered)} / {len(dictionary)} dòng từ data dictionary đã lưu; không truy vấn dataset.")

        section_header("Column summary · Bước 2")
        column_summary = pd.DataFrame(data["column_summary"])
        column_summary = column_summary.rename(columns={"column_name": "Cột", "data_type": "Kiểu", "total_rows": "Tổng dòng", "non_null_count": "Non-null", "missing_count": "Missing", "missing_percentage": "Missing (%)", "unique_count": "Số giá trị duy nhất"})
        st.dataframe(column_summary, hide_index=True, width="stretch", height=360)
        st.caption("Đây là full-dataset descriptive summary đã lưu ở Bước 2, không phải thống kê train-only của EDA Bước 4.")

        section_header("Descriptive statistics đã lưu")
        stats = pd.DataFrame(data["descriptive_statistics"])
        statistic_options = ["Tất cả", *sorted(stats["column_name"].astype(str).unique())]
        chosen = st.selectbox("Biến thống kê", statistic_options, key="dataset_descriptive_stat_column")
        if chosen != "Tất cả":
            stats = stats.loc[stats["column_name"].astype(str) == chosen]
        st.dataframe(stats, hide_index=True, width="stretch")
        st.caption("Count/mean/std/quantiles/min/max/zero/negative/missing được đọc nguyên trạng; trang không tính lại từ dữ liệu gốc.")

    with tabs[2]:
        section_header("Data quality checks đã lưu", "PASS/FAIL phản ánh các kiểm tra trong báo cáo; timestamp bị thiếu là OBSERVED, không bị coi là demand bằng 0.")
        quality = pd.DataFrame(data["quality_checks"])
        st.dataframe(quality, hide_index=True, width="stretch", height=440)
        time = data["quality_report"]["time_series"]
        st.write(f"**Khoảng timestamp:** {time['timestamp_min']} → {time['timestamp_max']} · **Observed:** {_integer(time['observed_valid_timestamp_count'])} / **Expected naive hours:** {_integer(time['expected_calendar_hour_count'])} · **Thiếu:** {_integer(time['missing_hour_count'])} ({_number(time['missing_hour_percentage'], 3)}%).")
        st.caption(data["quality_report"].get("report_scope", {}).get("time_convention", "Naive timestamp; không suy diễn timezone/DST."))
        year_rows = data["temporal_distribution_by_year"]
        if year_rows:
            st.plotly_chart(_year_missing_figure(year_rows), width="stretch", config={"displayModeBar": False})
        longest = data["cleaning_report"].get("missing_timestamps", {}).get("longest_consecutive_missing_hours")
        if longest is not None:
            st.metric("Khoảng thiếu liên tiếp dài nhất đã báo cáo", f"{_integer(longest)} giờ")
        quality_domains = data["quality_report"].get("domain_checks", {})
        st.caption(f"Kiểm tra miền lưu cho {len(quality_domains)} biến. Các trạng thái chưa kết luận trong unresolved issues vẫn là PENDING.")

    with tabs[3]:
        section_header("Cleaning workflow đã thực hiện")
        st.markdown("Raw source → kiểm tra cấu trúc → missing/duplicate checks → tạo timestamp → kiểm tra miền → chẩn đoán IQR → cleaned artifact.")
        report = data["cleaning_report"]
        st.dataframe(pd.DataFrame([
            {"Chỉ số": "Rows trước / sau", "Trước": str(report["shape_before"][0]), "Sau": str(report["shape_after"][0])},
            {"Chỉ số": "Columns trước / sau", "Trước": str(report["shape_before"][1]), "Sau": str(report["shape_after"][1])},
            {"Chỉ số": "Rows thêm / xóa", "Trước": "0", "Sau": f"+{report['rows_added']} / −{report['rows_removed']}"},
            {"Chỉ số": "Giá trị gốc thay đổi", "Trước": "—", "Sau": str(report["values_modified"])},
            {"Chỉ số": "Missing values", "Trước": str(report["missing_before"]), "Sau": str(report["missing_after"])},
        ]), hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame(data["cleaning_decisions"]), hide_index=True, width="stretch", height=320)
        st.info("Giờ thiếu không được thêm hoặc gán cnt=0; ứng viên IQR không tự động là lỗi dữ liệu; không sửa target hoặc chuẩn hóa thời tiết lần nữa.")

        section_header("Outlier diagnostics · summary IQR đã lưu")
        outliers = pd.DataFrame(data["outliers"])
        if not outliers.empty:
            outliers = outliers.rename(columns={"column_name": "Biến", "valid_count": "Số hợp lệ", "q1": "Q1", "q3": "Q3", "iqr": "IQR", "lower_bound": "Cận dưới", "upper_bound": "Cận trên", "below_lower_count": "Dưới cận", "above_upper_count": "Trên cận", "outlier_count": "Ứng viên IQR", "outlier_percentage": "Tỷ lệ (%)"})
            st.dataframe(outliers, hide_index=True, width="stretch")
        st.caption("Các candidate counts có thể chồng lấn giữa các biến; không cộng thành số bản ghi ngoại lai duy nhất. Nhóm nghiên cứu giữ lại observations hợp lệ.")

    with tabs[4]:
        schema = data["model_schema"]
        section_header("Final locked raw input schema", "Thứ tự và miền lấy từ canonical application input contract; không tạo feature values ở trang này.")
        input_rows = []
        for index, field in enumerate(data["raw_input_fields"], start=1):
            name = field["name"]
            input_rows.append({"Thứ tự": index, "Feature": name, "Kiểu": field["dtype"], "Miền đã lưu": json.dumps(field.get("domain", {}), ensure_ascii=False), "Required": "Có", "Vai trò": "Raw input của Random Forest Reference đã khóa"})
        st.dataframe(pd.DataFrame(input_rows), hide_index=True, width="stretch")
        st.caption("Season giữ mã trung tính do tài liệu mapping chưa thống nhất. Weather values là giá trị chuẩn hóa nguồn; không đổi sang đơn vị vật lý.")

        section_header("Feature engineering: lịch sử và schema cuối được tách riêng")
        st.write(f"**Final model:** {schema['raw_count']} raw + {len(schema['derived_features'])} derived = **{schema['parent_count']} parent features**; fitted preprocessing có **{schema['transformed_feature_count']} transformed features**. Số 114 là metadata biến đổi đã fit, không phải cột người dùng nhập.")
        feature_groups = schema["feature_groups"]
        group_columns = st.columns(3)
        for column, group_name in zip(group_columns, ("categorical", "binary", "numerical")):
            with column:
                st.markdown(f"**{group_name.title()}**")
                st.caption(", ".join(feature_groups.get(group_name, [])))
        derived_rows = []
        formulas = schema["derived_rules"]
        for name in schema["derived_features"]:
            formula = formulas.get(name, "Công thức không có trong canonical contract.")
            if isinstance(formula, dict):
                formula = "; ".join(f"{label}: {rule}" for label, rule in formula.items())
            derived_rows.append({"Feature": name, "Rule đã lưu": formula, "Final schema": "Có"})
        st.dataframe(pd.DataFrame(derived_rows), hide_index=True, width="stretch")
        st.caption(f"Schema lịch sử Bước 5 có {schema['historical_parent_count']} parent features, gồm ứng viên {', '.join(schema['historical_features'])}; đây không phải schema của model cuối.")
        st.warning(f"Hai historical features {', '.join(schema['excluded_from_final'])} không thuộc schema CV-compatible/model cuối.")

        section_header("Preprocessing đã khóa")
        preprocessing = schema["preprocessing"]
        st.write(f"Chiến lược: **{preprocessing.get('strategy', 'Chưa có evidence')}**. Categorical: OneHotEncoder (`handle_unknown={preprocessing.get('categorical_encoder', {}).get('handle_unknown', 'unavailable')}`, `drop={preprocessing.get('categorical_encoder', {}).get('drop', 'unavailable')}`); numeric và binary passthrough.")
        st.write(f"Ma trận đã lưu: {preprocessing.get('matrix_type', 'unavailable')} / {preprocessing.get('matrix_dtype', 'unavailable')} · fit scope: final refit trên Development set.")
        st.caption(f"Configuration fingerprint: `{schema['configuration_fingerprint']}`. Trang chỉ đọc metadata, không nạp model, fit hay transform.")
        st.markdown("**Leakage exclusions:** `cnt` là target; `casual` và `registered` bị loại vì `cnt = casual + registered`; `instant` là identifier; `yr` bị loại theo thiết kế schema cuối; `dteday`/`timestamp` chỉ phục vụ metadata và thứ tự thời gian.")
        st.caption("Historical Step 5 pipeline (20 features) không được trình bày như final Random Forest schema (18 parent features). Linear Regression StandardScaler không thuộc tree pipeline này.")

    with tabs[5]:
        section_header("Chia tập theo thời gian", "Summary đã xác nhận; không đọc membership rows hoặc chia lại dữ liệu.")
        st.plotly_chart(_split_figure(data["splits"]), width="stretch", config={"displayModeBar": False})
        split_frame = pd.DataFrame(data["splits"]).rename(columns={"split_name": "Tập", "row_count": "Số bản ghi", "row_percentage": "Tỷ lệ thực tế (%)", "start_timestamp": "Bắt đầu", "end_timestamp": "Kết thúc", "expected_hours": "Giờ naive kỳ vọng", "observed_hours": "Giờ quan sát", "missing_hours": "Giờ thiếu"})
        st.dataframe(split_frame, hide_index=True, width="stretch")
        split_map = {row["split_name"]: row for row in data["splits"]}
        development_rows = int(split_map["train"]["row_count"]) + int(split_map["validation"]["row_count"])
        st.write(f"Development refit scope theo hồ sơ cuối: Train + Validation = {_integer(development_rows)} rows. Test là holdout cuối; không dùng để tuning hoặc chọn mô hình.")

    section_header("Giới hạn nghiên cứu")
    for limitation in data["limitations"]:
        limitation_notice(limitation)
    _render_provenance(data["provenance"])
    st.caption(f"Nguồn verified trong lần render này: {data['artifact_reads']} summary artifacts · không có dataset/model execution.")
    render_page_footer()

