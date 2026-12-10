"""Data Analytics page backed only by accepted Step 4 aggregate artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.services.analytics_service import load_analytics_data
from bikeflow_app.ui.components import error_state, limitation_notice, metric_card, section_header
from bikeflow_app.ui.layout import render_page_footer, render_page_header, render_research_scope_notice


WEEKDAY_LABELS = {
    0: "Chủ nhật", 1: "Thứ hai", 2: "Thứ ba", 3: "Thứ tư",
    4: "Thứ năm", 5: "Thứ sáu", 6: "Thứ bảy",
}


def _integer(value: Any) -> str:
    return f"{int(value):,}".replace(",", ".")


def _number(value: Any, digits: int = 2) -> str:
    return f"{float(value):,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _hourly_figure(hourly: pd.DataFrame) -> go.Figure:
    frame = hourly.sort_values("hour")
    figure = go.Figure(go.Scatter(
        x=frame["hour"], y=frame["mean"], mode="lines+markers",
        customdata=frame[["count", "median", "std"]],
        line={"color": "#2563EB", "width": 3}, marker={"size": 7},
        hovertemplate="Giờ %{x}:00<br>Mean: %{y:.2f} lượt/giờ<br>n=%{customdata[0]}<br>Median=%{customdata[1]:.2f}<br>SD=%{customdata[2]:.2f}<extra></extra>",
    ))
    figure.update_layout(title="Mean nhu cầu quan sát theo giờ · Train", xaxis_title="Giờ trong ngày", yaxis_title="Mean observed rentals (lượt/giờ)", xaxis={"dtick": 1}, yaxis={"rangemode": "tozero"}, height=390, margin={"l": 15, "r": 15, "t": 55, "b": 20}, template="plotly_white")
    return figure


def _weekday_heatmap(means: pd.DataFrame, counts: pd.DataFrame) -> go.Figure:
    mean_frame = means.set_index("weekday").sort_index()
    count_frame = counts.set_index("weekday").sort_index()
    hours = [str(hour) for hour in range(24)]
    z = mean_frame[hours].to_numpy(dtype=float)
    n = count_frame[hours].to_numpy(dtype=int)
    figure = go.Figure(go.Heatmap(
        x=list(range(24)), y=[WEEKDAY_LABELS[i] for i in range(7)], z=z, customdata=n,
        colorscale="Blues", colorbar={"title": "Mean rentals"},
        hovertemplate="%{y} · %{x}:00<br>Mean: %{z:.2f} lượt/giờ<br>n=%{customdata}<extra></extra>",
    ))
    figure.update_layout(title="Mean theo giờ và weekday · Train", xaxis_title="Giờ trong ngày", yaxis_title="Weekday (UCI: 0=Sunday)", height=420, margin={"l": 15, "r": 15, "t": 55, "b": 20}, template="plotly_white")
    return figure


def _bar_figure(frame: pd.DataFrame, x: str, y: str, title: str, x_label: str, y_label: str, *, count: str | None = None) -> go.Figure:
    custom = frame[[count]].to_numpy() if count else None
    hover = "%{x}<br>%{y:.2f} lượt/giờ" + ("<br>n=%{customdata[0]}" if count else "") + "<extra></extra>"
    figure = go.Figure(go.Bar(x=frame[x], y=frame[y], customdata=custom, marker_color="#2563EB", hovertemplate=hover))
    figure.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label, yaxis={"rangemode": "tozero"}, height=360, margin={"l": 15, "r": 15, "t": 55, "b": 20}, template="plotly_white")
    return figure


def _correlation_figure(matrix: pd.DataFrame, label: str) -> go.Figure:
    figure = go.Figure(go.Heatmap(
        z=matrix.to_numpy(dtype=float), x=list(matrix.columns), y=list(matrix.index),
        zmin=-1, zmax=1, zmid=0, colorscale="RdBu", reversescale=True,
        colorbar={"title": "Coefficient"},
        hovertemplate="%{y} × %{x}<br>Coefficient: %{z:.4f}<extra></extra>",
    ))
    figure.update_layout(title=f"Ma trận tương quan {label} · Train", xaxis_title="Biến", yaxis_title="Biến", height=430, margin={"l": 15, "r": 15, "t": 55, "b": 20}, template="plotly_white")
    return figure


def _render_figure_gallery(data: dict[str, Any]) -> None:
    observations = data["observations"].set_index("figure_id", drop=False)
    report_figures = data["report"]["figures"]
    observation_rows = [observations.loc[index + 1] for index in range(len(report_figures))]
    labels = [f"{index + 1:02d} · {row['figure_name']}" for index, row in enumerate(observation_rows)]
    chosen = st.selectbox("Chọn biểu đồ EDA đã lưu", labels, key="analytics_figure_selector")
    index = labels.index(chosen)
    item = report_figures[index]
    source_id = f"figure_{index + 1:02d}"
    record = observation_rows[index]
    st.image(data["figures"][source_id]["bytes"], caption=f"{record['figure_name']} · EDA gốc Bước 4 · phạm vi Train", width="stretch")
    st.caption(f"Phạm vi: {record['data_scope']} · n={int(record['sample_size']):,} · Nguồn bảng: {record['source_tables']}")
    st.write(f"**Bằng chứng đã lưu:** {record['calculated_evidence']}")
    st.write(f"**Giới hạn:** {record['limitation']}")
    student_text = str(record.get("student_observation", "")).strip()
    if student_text:
        st.write(f"**Nhận xét nhóm đã lưu:** {student_text}")
    else:
        st.info("Nhận xét của nhóm chưa được ghi nhận; trang không tự điền thay nhóm.")


def render() -> None:
    render_page_header("Phân tích dữ liệu", "Exploratory Data Analysis (EDA) trên các tổng hợp đã nghiệm thu.", section="03 · Data Analytics")
    st.markdown("**UCI Bike Sharing Dataset** · Washington D.C., Hoa Kỳ · phân tích nhu cầu thuê xe theo giờ")
    render_research_scope_notice()
    try:
        data = load_analytics_data(Path(__file__).resolve().parents[2])
    except (ArtifactError, OSError, ValueError, KeyError, TypeError) as exc:
        error_state("Không thể xác minh accepted EDA artifacts", str(exc))
        st.caption("Không dùng số liệu dự phòng và không chạy lại EDA khi nguồn thiếu hoặc sai integrity.")
        render_page_footer()
        return

    scope = data["scope"]
    report_scope = data["report"]["data_scope"]
    train_rows = int(scope["scope_row_count"])
    target = data["tables"]["target_statistics"].iloc[0]
    hourly = data["tables"]["hourly_demand"]
    top_hour = hourly.loc[hourly["mean"].idxmax()]
    lowest_hour = hourly.loc[hourly["mean"].idxmin()]
    section_header("Phạm vi EDA", "Các thống kê và bảng dưới đây được lưu từ EDA Bước 4 trên outer Train; không đọc lại observation rows.")
    scope_cols = st.columns(3, gap="small")
    for col, label, value, help_text in [
        (scope_cols[0], "Train observations", _integer(train_rows), "Summary train-only đã nghiệm thu"),
        (scope_cols[1], "Khoảng thời gian", f"{scope['scope_start'][:4]}–{scope['scope_end'][:4]}", "Thời điểm bắt đầu/kết thúc lấy từ eda_scope.json"),
        (scope_cols[2], "Giờ thiếu trong Train", _integer(report_scope["missing_hours"]), f"Timestamp thiếu trên lưới naive {_integer(report_scope['expected_hours'])} giờ"),
    ]:
        with col:
            metric_card(label, value, help_text)
    st.caption(f"Train: {scope['scope_start']} → {scope['scope_end']} · {report_scope['calendar_days']} ngày lịch · coverage {_number(report_scope['coverage'] * 100, 4)}% · ranh giới theo thời gian, không shuffle. Bước 2/3 đã có kiểm tra chất lượng trên toàn bộ dữ liệu; các số ở trang này được gắn nhãn riêng là Train-only EDA.")

    metrics = [
        ("Mean cnt", _number(target["mean"], 4), "Lượt thuê/giờ · Train"),
        ("Median cnt", _number(target["median"], 0), "Lượt thuê/giờ · Train"),
        ("SD cnt", _number(target["std"], 4), "Độ lệch chuẩn mẫu trong artifact EDA"),
        ("Min / Max cnt", f"{_integer(target['min'])} / {_integer(target['max'])}", "Lượt thuê/giờ · Train"),
        ("Giờ mean cao nhất", f"{int(top_hour['hour']):02d}:00", f"{_number(top_hour['mean'], 4)} lượt/giờ · n={_integer(top_hour['count'])}"),
        ("Giờ mean thấp nhất", f"{int(lowest_hour['hour']):02d}:00", f"{_number(lowest_hour['mean'], 4)} lượt/giờ · n={_integer(lowest_hour['count'])}"),
    ]
    for offset in (0, 3):
        cols = st.columns(3, gap="small")
        for col, (label, value, help_text) in zip(cols, metrics[offset:offset + 3]):
            with col:
                metric_card(label, value, help_text)

    tabs = st.tabs(["Tổng quan", "Thời gian", "Lịch", "Thời tiết", "Tương quan", "Đặc trưng & figures"])
    with tabs[0]:
        section_header("Phân bố mục tiêu cnt", "Tổng hợp số học và figure nguyên bản từ EDA; không dựng histogram từ thống kê tóm tắt.")
        st.dataframe(data["tables"]["target_statistics"], hide_index=True, width="stretch")
        st.image(data["figures"]["figure_01"]["bytes"], caption="Figure EDA 01 · Phân bố cnt · Train", width="stretch")
        st.write("Mô tả các mẫu hình lịch sử về giờ, lịch và môi trường trong phạm vi Train; đây không phải kết quả dự đoán.")

    with tabs[1]:
        section_header("Nhu cầu theo giờ", "Mean theo giờ lấy nguyên từ hourly_demand.csv; hover có sample count và thống kê đã lưu.")
        st.plotly_chart(_hourly_figure(hourly), width="stretch", config={"displayModeBar": False})
        st.dataframe(hourly.sort_values("hour"), hide_index=True, width="stretch")
        st.caption("Đường giờ là thống kê mô tả quan sát lịch sử, không phải forecast.")
        st.image(data["figures"]["figure_03"]["bytes"], caption="Figure EDA 03 · Nhu cầu theo giờ · bản nghiên cứu gốc", width="stretch")
        st.plotly_chart(_weekday_heatmap(data["tables"]["hour_weekday_mean"], data["tables"]["hour_weekday_count"]), width="stretch", config={"displayModeBar": False})
        st.caption("Mã weekday theo UCI: 0=Chủ nhật, 6=Thứ bảy. Ma trận chỉ dùng các hourly aggregates đã lưu.")
        st.image(data["figures"]["figure_04"]["bytes"], caption="Figure EDA 04 · Heatmap giờ–weekday · bản nghiên cứu gốc", width="stretch")

    with tabs[2]:
        section_header("Lịch, tháng và loại ngày", "Các giá trị là mô tả theo nhóm trong Train; không đại diện chắc chắn cho tương lai.")
        monthly = data["tables"]["monthly_demand"].copy()
        month_complete = monthly["is_complete_scope_month"].astype(str).str.lower().isin({"true", "1"})
        monthly["scope_status"] = month_complete.map({True: "Đủ tháng trong phạm vi Train", False: "Tháng cuối không đầy đủ"})
        fig = go.Figure(go.Bar(x=monthly["year_month"], y=monthly["observed_mean"], customdata=monthly[["observed_hours", "expected_hours", "missing_hours", "scope_status"]].to_numpy(), marker_color="#2563EB", hovertemplate="%{x}<br>Mean: %{y:.2f} lượt/giờ<br>Observed=%{customdata[0]} / expected=%{customdata[1]}<br>Missing=%{customdata[2]}<br>%{customdata[3]}<extra></extra>"))
        fig.update_layout(title="Mean quan sát theo tháng · Train", xaxis_title="Tháng", yaxis_title="Mean rentals (lượt/giờ)", yaxis={"rangemode": "tozero"}, height=360, template="plotly_white", margin={"t": 55, "b": 20, "l": 15, "r": 15})
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.dataframe(monthly, hide_index=True, width="stretch")
        st.caption("Tổng tháng không được xem là so sánh đủ coverage nếu observed_hours khác expected_hours; tháng cuối scope được gắn cờ từ artifact.")
        season = data["tables"]["seasonal_demand"]
        st.plotly_chart(_bar_figure(season, "group", "mean", "cnt theo season code · Train", "Season code (không gán tên mùa)", "Mean rentals (lượt/giờ)", count="count"), width="stretch", config={"displayModeBar": False})
        st.dataframe(season, hide_index=True, width="stretch")
        st.caption("Giữ nguyên mã 1–4 vì nguồn mô tả ánh xạ season chưa thống nhất.")
        for table_id, label in (("workingday_demand", "Ngày làm việc"), ("holiday_demand", "Ngày lễ")):
            st.markdown(f"**{label} · nhóm 0/1**")
            st.dataframe(data["tables"][table_id], hide_index=True, width="stretch")
        st.markdown("**Workingday × hour**")
        st.dataframe(data["tables"]["workingday_hourly_demand"], hide_index=True, width="stretch", height=300)
        st.caption("Cửa sổ lịch sử từng được nêu trong EDA: workingday 07–09 và 16–19; nonworkingday 12–16. Đây là nhóm mô tả hậu nghiệm, không thuộc schema CV18 cuối.")

    with tabs[3]:
        section_header("Thời tiết và biến môi trường", "Weather ở đây là mã nhóm lịch sử; temp/atemp/hum/windspeed giữ nguyên đơn vị normalized của nguồn.")
        weather = data["tables"]["weather_demand"]
        st.plotly_chart(_bar_figure(weather, "group", "mean", "cnt theo weather category · Train", "Weather category code", "Mean rentals (lượt/giờ)", count="count"), width="stretch", config={"displayModeBar": False})
        st.dataframe(weather, hide_index=True, width="stretch")
        rare = weather.loc[weather["group"].astype(int) == 4]
        if not rare.empty and int(rare.iloc[0]["count"]) < 30:
            limitation_notice(f"Weather category 4 chỉ có {_integer(rare.iloc[0]['count'])} observations trong Train; mean nhóm này có cảnh báo sample nhỏ và không được xếp hạng như nhóm lớn.")
        st.caption("Weather category không phải lượng mưa tính bằng mm; mô tả nhóm không xác lập quan hệ nhân quả.")
        variable = st.selectbox("Biến normalized đã có binned aggregates", ["temp", "hum", "windspeed"], key="analytics_environment_variable")
        table_id = {"temp": "temperature_demand", "hum": "humidity_demand", "windspeed": "windspeed_demand"}[variable]
        binned = data["tables"][table_id].copy()
        binned["interval"] = binned.apply(lambda row: f"[{row['bin_lower']:.4g}, {row['bin_upper']:.4g}]", axis=1)
        st.plotly_chart(_bar_figure(binned, "interval", "mean_cnt", f"Mean cnt theo bin normalized · {variable}", f"{variable} bin theo EDA đã lưu", "Mean rentals (lượt/giờ)", count="count"), width="stretch", config={"displayModeBar": False})
        st.dataframe(binned, hide_index=True, width="stretch")
        st.caption("Các bins được lấy nguyên từ EDA; không đổi temperature sang Celsius, humidity sang %, hoặc windspeed sang đơn vị vật lý.")
        for source_id, caption in (("figure_05", "Season codes"), ("figure_06", "Weather categories"), ("figure_07", "Normalized temp"), ("figure_08", "Normalized hum"), ("figure_09", "Normalized windspeed")):
            st.image(data["figures"][source_id]["bytes"], caption=f"{caption} · saved EDA figure", width="stretch")

    with tabs[4]:
        section_header("Tương quan Pearson và Spearman", "Ma trận gốc đã lưu cho 5 biến; hệ số mô tả liên hệ, không chứng minh nguyên nhân.")
        method = st.radio("Phương pháp tương quan", ["Pearson", "Spearman"], horizontal=True, key="analytics_correlation_method")
        matrix_key = method.lower()
        matrix = data["correlations"][matrix_key]
        st.plotly_chart(_correlation_figure(matrix, method), width="stretch", config={"displayModeBar": False})
        st.dataframe(matrix.reset_index(names="feature"), hide_index=True, width="stretch")
        st.dataframe(data["tables"]["weather_correlations"], hide_index=True, width="stretch")
        st.caption("Pearson phản ánh liên hệ tuyến tính; Spearman phản ánh liên hệ đơn điệu dựa trên thứ hạng. Không tính lại corr() hoặc p-value tại trang.")
        st.image(data["figures"]["figure_12"]["bytes"], caption="Figure EDA 12 · Ma trận tương quan gốc", width="stretch")
        st.write("`temp` và `atemp` có tương quan cao trong ma trận đã lưu; hệ số tương quan không phải tác động nhân quả.")

    with tabs[5]:
        section_header("Feature evidence và nhận xét EDA", "Các trường quyết định/nhận xét do sinh viên sở hữu được giữ nguyên; trang không tự phê duyệt.")
        schema = data["model_schema"]
        final_features = schema["derived_features"]
        historical_only = schema["excluded_from_final"]
        st.write(f"**Final CV-compatible:** {len(schema['raw_features'])} raw + {len(final_features)} derived = {len(schema['parent_features'])} parent features; fitted preprocessing có {schema['transformed_feature_count']} transformed features. **Historical Step 5:** {schema['historical_parent_count']} parent features.")
        st.caption("Các feature bị loại khỏi schema cuối theo rationale leakage đã lưu: được định nghĩa bằng target-informed outer-train EDA, có thể đưa thông tin target của khoảng sau vào các fold CV sớm. Danh sách final: " + ", ".join(final_features) + ". Historical-only: " + ", ".join(historical_only))
        evidence = data["feature_evidence"]
        st.dataframe(evidence, hide_index=True, width="stretch", height=360)
        observations = data["observations"]
        st.markdown("**Observation register**")
        st.dataframe(observations, hide_index=True, width="stretch", height=320)
        review = data["student_review"]
        st.info(f"Student observation approved: {review.get('observations_approved', 'unavailable')} / {review.get('observations_required', len(observations))}; feature decisions pending: {review.get('feature_decisions_pending', 'unavailable')}. Các nhận định học thuật cần nhóm tự hoàn thiện.")
        _render_figure_gallery(data)

    with st.expander("Giới hạn và provenance"):
        for limitation in data["report"].get("limitations", []):
            st.markdown(f"- {limitation}")
        st.caption("EDA là mô tả Train 2011–2012 tại Washington D.C.; observed weather không phải forecast, category nhỏ cần thận trọng, thiếu giờ không được gán demand=0, và không có bằng chứng chuyển giao sang TP. Hồ Chí Minh/2026–2028.")
        provenance = pd.DataFrame([{"Artifact ID": key, "Research step": value["research_step"], "Statistical scope": value["statistical_scope"], "Access mode": value["access_mode"], "Verification": "SHA-256 matched protected 9D.3 pre-edit snapshot"} for key, value in data["provenance"].items()])
        st.dataframe(provenance, hide_index=True, width="stretch")
        st.caption("Daily per-date aggregate CSV bị loại khỏi content access của trang. Báo cáo nghiệm thu ghi nhận một lần thăm dò ban đầu đã đọc 2 dòng; không dùng cho UI/analysis và không đọc lại. Figure 02 được hiển thị từ PNG EDA đã lưu.")
    with st.expander("Liên hệ câu hỏi nghiên cứu"):
        st.markdown("""
        - **RQ2 — đặc trưng và leakage:** feature evidence cùng schema metadata cho thấy các lựa chọn đã được ghi nhận; EDA page không tạo feature-selection decision mới.
        - **RQ4 — thời gian và thời tiết:** các aggregate tables/figures cung cấp mô tả Train-only; các liên hệ không phải bằng chứng nhân quả.
        - **RQ1 và RQ3:** quy trình chia theo thời gian và kết quả so sánh dự đoán được đánh giá ở các bước CV/model evaluation, không được kết luận từ EDA.
        - **RQ5 và RQ6:** điều phối cấp trạm và chuyển giao địa lý/thời gian chưa được kiểm chứng bởi các artifact EDA này.

        Đây là bản đồ phạm vi bằng chứng theo câu hỏi nghiên cứu đã xác nhận, không phải kết luận học thuật thay nhóm.
        """)
    render_page_footer()
