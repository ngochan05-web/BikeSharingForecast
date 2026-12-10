"""Dashboard built exclusively from SHA-verified, accepted summary artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.services.dashboard_service import load_dashboard_data
from bikeflow_app.ui.components import error_state, limitation_notice, metric_card, section_header
from bikeflow_app.ui.layout import render_page_footer, render_page_header, render_research_scope_notice


def build_test_comparison_figure(rows: list[dict]) -> go.Figure:
    frame = pd.DataFrame(rows)
    colors = ["#2563EB" if method == "Random Forest Reference" else "#94A3B8" for method in frame["method"]]
    figure = go.Figure(go.Bar(
        x=frame["mae"], y=frame["method"], orientation="h", marker_color=colors,
        customdata=frame[["rmse", "r2", "n_samples"]],
        hovertemplate="%{y}<br>MAE: %{x:.3f} lượt thuê/giờ<br>RMSE: %{customdata[0]:.3f}<br>R²: %{customdata[1]:.6f}<br>n: %{customdata[2]}<extra></extra>",
    ))
    figure.update_layout(title="MAE trên Final Test", xaxis_title="MAE (lượt thuê/giờ)", yaxis_title="Phương pháp", xaxis=dict(rangemode="tozero"), height=350, margin=dict(l=10, r=20, t=55, b=20), showlegend=False, template="plotly_white")
    return figure


def build_feature_family_figure(rows: list[dict]) -> go.Figure:
    frame = pd.DataFrame(rows)
    figure = go.Figure(go.Bar(
        x=frame["importance_percent"], y=frame["feature_family"], orientation="h",
        marker_color=["#2563EB", "#14B8A6", "#94A3B8"],
        hovertemplate="%{y}<br>MDI importance: %{x:.3f}%<extra></extra>",
    ))
    figure.update_layout(title="MDI importance theo nhóm đặc trưng", xaxis_title="Tỷ trọng importance (%)", yaxis_title="Nhóm đặc trưng", height=300, margin=dict(l=10, r=20, t=55, b=20), showlegend=False, template="plotly_white")
    return figure


def _format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _format_float(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def render_dashboard() -> None:
    render_page_header("Tổng quan hệ thống", "Hệ thống phân tích và minh họa nhu cầu thuê xe đạp công cộng.", section="01 · Tổng quan")
    st.markdown("**BikeFlow AI** · Nghiên cứu học thuật về UCI Bike Sharing tại Washington D.C., Hoa Kỳ · Dữ liệu lịch sử 2011–2012")
    render_research_scope_notice()
    try:
        data = load_dashboard_data(Path(__file__).resolve().parents[2])
    except (ArtifactError, OSError, ValueError, KeyError, TypeError) as exc:
        error_state("Không thể xác minh dữ liệu Dashboard", str(exc))
        st.caption("Dashboard chỉ hiển thị summary đã nghiệm thu; không có số liệu dự phòng được hardcode.")
        render_page_footer()
        return

    section_header("Chỉ số nghiên cứu", "Final Test được báo cáo riêng; các giá trị lấy từ artifact đã nghiệm thu và chỉ làm tròn khi hiển thị.")
    forest = next(row for row in data["metrics"] if row["method_id"] == "random_forest_reference")
    split_test = next(row for row in data["splits"] if row["name"] == "test")
    kpi_rows = [
        ("Bản ghi quan sát", _format_int(data["dataset"]["rows"]), "Tổng hàng trong summary chất lượng dữ liệu."),
        ("Final Test", _format_int(split_test["rows"]), "Số giờ quan sát thuộc Test; không gồm 40 giờ tự nhiên bị thiếu."),
        ("MAE · Final Test", f"{_format_float(forest['mae'])} lượt/giờ", "Metric chính của Random Forest Reference."),
        ("RMSE · Final Test", f"{_format_float(forest['rmse'])} lượt/giờ", "Metric bổ sung; không phải số chuyến dự đoán chính xác."),
        ("R² · Final Test", _format_float(forest["r2"], 4), "Hệ số xác định, không phải accuracy."),
        ("Cải thiện MAE", f"{_format_float(data['goal']['improvement_pct'])}%", "So với Hourly Mean trên cùng Final Test membership."),
    ]
    for offset in (0, 3):
        cols = st.columns(3, gap="medium")
        for col, (label, value, help_text) in zip(cols, kpi_rows[offset:offset + 3]):
            with col:
                metric_card(label, value, help_text)

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        section_header("So sánh mô hình", "Bốn phương pháp có kết quả Final Test; MAE thấp hơn là tốt hơn. Nguồn: báo cáo Final Test đã nghiệm thu.")
        st.plotly_chart(build_test_comparison_figure(data["metrics"]), width="stretch", config={"displayModeBar": False})
    with right:
        section_header("Mục tiêu nghiên cứu", "Mục tiêu được đánh giá bằng giảm MAE tối thiểu 20% so với Hourly Mean.")
        st.metric("Ngưỡng MAE", f"≤ {_format_float(data['goal']['threshold_mae'])} lượt/giờ")
        st.progress(min(max(data["goal"]["improvement_pct"] / data["goal"]["target_pct"], 0.0), 1.0), text=f"Cải thiện MAE: {_format_float(data['goal']['improvement_pct'])}% / mục tiêu {data['goal']['target_pct']:.0f}%")
        st.success("Đạt tiêu chí nghiên cứu đã đặt ra." if data["goal"]["criterion_met"] else "Chưa đạt tiêu chí nghiên cứu đã đặt ra.")
        st.caption("Đây không phải accuracy; không suy rộng sang địa điểm hoặc giai đoạn khác.")

    section_header("Dữ liệu và chia tập theo thời gian", "Tóm tắt từ báo cáo dữ liệu và metadata split đã lưu; không đọc lại dataset hay chia lại.")
    a, b = st.columns([1, 1.2], gap="large")
    with a:
        ds = data["dataset"]
        st.markdown(f"**{ds['name']}**  ·  {ds['geography']}  ·  {ds['period']}")
        st.write(f"Nguồn: {ds['source']} · {ds['rows']:,} bản ghi · {ds['raw_columns']} cột nguồn · {ds['cleaned_columns']} cột sau cleaning")
        st.write(f"Missing values trong bản ghi: {ds['missing_values']} · Bản ghi trùng: {ds['duplicates']} · Giờ timestamp thiếu tự nhiên: {ds['missing_hours']}")
        st.caption("Missing values trong hàng và timestamp theo giờ bị thiếu là hai khái niệm khác nhau; không nội suy giờ thiếu.")
    with b:
        split_frame = pd.DataFrame(data["splits"])
        split_labels = {"train": "Train", "validation": "Validation", "test": "Test"}
        split_fig = go.Figure(go.Pie(labels=[split_labels[name] for name in split_frame["name"]], values=split_frame["rows"], hole=0.55, marker_colors=["#2563EB", "#14B8A6", "#F59E0B"], hovertemplate="%{label}<br>%{value:,} bản ghi<br>%{percent}<extra></extra>"))
        split_fig.update_layout(title="Tỷ trọng số bản ghi theo temporal split", height=300, margin=dict(l=10, r=10, t=55, b=10), template="plotly_white")
        st.plotly_chart(split_fig, width="stretch", config={"displayModeBar": False})
    st.dataframe(pd.DataFrame(data["splits"])[["name", "rows", "percentage", "start", "end"]].rename(columns={"name": "Tập", "rows": "Số bản ghi", "percentage": "Tỷ lệ (%)", "start": "Bắt đầu", "end": "Kết thúc"}), hide_index=True, width="stretch")

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        section_header("Mô hình cuối đã khóa", "Metadata đã lưu; trang này không nạp model và không kích hoạt dự đoán.")
        model = data["model"]
        st.markdown(f"**Random Forest Reference** · {model['trees']} cây · random_state={model['random_state']}")
        st.write(f"Đầu vào: {model['raw_feature_count']} raw features → {model['parent_feature_count']} parent features → {model['transformed_feature_count']} transformed features.")
        st.caption(f"Configuration fingerprint: `{model['configuration_fingerprint']}`")
        st.info("Model artifact sẵn có và đã được xác minh trước đây; model hiện không được nạp. Tương tác dự đoán vẫn chưa được cấp quyền.")
    with right:
        section_header("Feature importance", "MDI theo nhóm từ artifact 8D đã nghiệm thu; không phải quan hệ nhân quả.")
        st.plotly_chart(build_feature_family_figure(data["feature_families"]), width="stretch", config={"displayModeBar": False})
        top = " · ".join(f"{r['parent_feature']} ({_format_float(float(r['importance_percent']), 1)}%)" for r in data["feature_groups"])
        st.caption(f"Ba parent features đứng đầu: {top}. Importance có thể bị ảnh hưởng bởi cấu trúc mô hình và đặc trưng tương quan.")

    section_header("Kịch bản demo đã lưu", "Ví dụ dùng hypothetical inputs; không có ground truth và không phải dự báo vận hành.")
    demo = data["demo"]
    daily = demo["daily"]
    demo_cols = st.columns(5, gap="small")
    values = [
        ("Một giờ", f"{_format_float(demo['single_prediction'])} lượt", demo["single_timestamp"]),
        ("Tổng 24 giờ", f"{_format_float(float(daily['predicted_total_rentals_24h']))} lượt", "Tổng dự đoán của kịch bản"),
        ("Trung bình/giờ", f"{_format_float(float(daily['mean_hourly_prediction']))}", "lượt dự đoán/giờ"),
        ("Giờ cao nhất", f"{int(daily['peak_predicted_hour']):02d}:00", f"{_format_float(float(daily['maximum_hourly_prediction']))} lượt"),
        ("Giờ thấp nhất", f"{int(daily['lowest_predicted_hour']):02d}:00", f"{_format_float(float(daily['minimum_hourly_prediction']))} lượt"),
    ]
    for col, (label, value, detail) in zip(demo_cols, values):
        with col:
            metric_card(label, value, detail)
    st.caption(f"{demo['assumption_label']} · Không tính MAE/RMSE/R² vì không có ground truth. Tổng là lượt thuê dự kiến toàn hệ thống, không phải số xe cần điều phối.")

    section_header("Giới hạn nghiên cứu", "Các giới hạn dưới đây lấy từ limitation register đã nghiệm thu.")
    for item in data["limitations"][:4]:
        limitation_notice(f"{item['limitation_id']} · {item['limitation']} — {item['potential_impact']}")
    with st.expander("Nguồn và provenance của số liệu Dashboard"):
        rows = [{"Nhóm": entry["artifact_id"], "Artifact": entry["relative_path"], "SHA-256": entry["sha256"][:16] + "…", "Phạm vi": entry["research_scope"]} for entry in data["provenance"].values()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Đã xác minh và đọc {data['artifact_reads']} summary artifacts theo allowlist. Không đọc dataset; không nạp model hay predict.")
    render_page_footer()
