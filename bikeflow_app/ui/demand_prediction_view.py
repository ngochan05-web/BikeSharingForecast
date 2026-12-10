"""Giao diện dự đoán nhu cầu bằng các lựa chọn dễ hiểu."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from bikeflow_app.contracts.contract_loader import load_canonical_contract
from bikeflow_app.exceptions import ApplicationServiceError
from bikeflow_app.services.export_service import CsvExportService
from bikeflow_app.services.friendly_prediction_adapter import (
    SEASON_CODES,
    WEATHER_CODES,
    season_code,
    weather_inputs,
    weekday_name,
    workingday_code,
)
from bikeflow_app.services.local_demo_authorization import LocalDemoAuthorization
from bikeflow_app.services.model_service import ModelService
from bikeflow_app.services.prediction_request_service import PredictionRequestService
from bikeflow_app.services.prediction_service import PredictionService, build_output_service
from bikeflow_app.ui.components import empty_state, metric_card
from bikeflow_app.ui.layout import render_page_footer, render_page_header


@st.cache_resource(show_spinner=False)
def _cached_model_service(root: str, model_sha256: str, config_fingerprint: str,
                          preprocessing_fingerprint: str) -> ModelService:
    """Giữ model đã xác minh trong bộ nhớ; không nạp khi mở trang."""
    del model_sha256, config_fingerprint, preprocessing_fingerprint
    workspace = Path(root)
    return ModelService(workspace, authorization=LocalDemoAuthorization(workspace))


def _weather_card(prefix: str) -> dict[str, Any]:
    st.markdown("#### Điều kiện thời tiết")
    first, second = st.columns(2)
    condition = first.selectbox(
        "Tình trạng bầu trời",
        list(WEATHER_CODES),
        key=f"{prefix}_condition",
    )
    temperature = second.selectbox(
        "Nhiệt độ không khí", ["Mát", "Ôn hòa", "Ấm"], index=1,
        key=f"{prefix}_temperature",
    )
    third, fourth = st.columns(2)
    feels_like = third.selectbox(
        "Nhiệt độ cảm nhận", ["Mát", "Ôn hòa", "Ấm"], index=1,
        key=f"{prefix}_feels_like",
    )
    humidity = fourth.slider(
        "Độ ẩm (%)", min_value=0, max_value=100, value=50, step=1,
        key=f"{prefix}_humidity",
    )
    wind = st.selectbox(
        "Gió", ["Nhẹ", "Vừa", "Mạnh"], index=1, key=f"{prefix}_wind",
    )
    with st.expander("Thông tin về các mức thời tiết"):
        st.caption(
            "Do tài liệu còn khác nhau về công thức nhiệt độ, các mức Mát/Ôn hòa/Ấm dùng giá trị nguồn "
            "giả định 0,25 / 0,50 / 0,75, không phải °C. Độ ẩm được nhập theo % và đổi theo tài liệu "
            "Readme.txt (chia 100). Gió dùng mức tương đối vì đơn vị gốc chưa được xác minh."
        )
    return {
        "condition": condition,
        "temperature": temperature,
        "feels_like": feels_like,
        "humidity": humidity,
        "wind": wind,
    }


def _canonical_weather(values: dict[str, Any]) -> dict[str, Any]:
    return weather_inputs(**values)


def _calendar_card(prefix: str) -> dict[str, Any]:
    st.markdown("#### Thời gian")
    first, second = st.columns(2)
    selected_date = first.date_input("Ngày dự đoán", value=None, key=f"{prefix}_date")
    hour: int | None = None
    if prefix == "single":
        hour = second.selectbox("Giờ tại Washington, D.C.", range(24), index=8, key="single_hour")
    season_name = st.selectbox(
        "Mùa trong năm", list(SEASON_CODES), index=None, placeholder="Chọn mùa",
        key=f"{prefix}_season",
        help="Tên mùa theo Readme.txt đi kèm bộ dữ liệu của đề tài.",
    )
    holiday = st.checkbox("Có phải ngày lễ không?", value=False, key=f"{prefix}_holiday")
    if selected_date is None:
        st.caption("Thứ trong tuần và ngày làm việc sẽ tự cập nhật theo ngày đã chọn.")
    else:
        workday_label = "Ngày làm việc" if workingday_code(selected_date, holiday) else "Ngày nghỉ"
        st.caption(
            f"Tháng {selected_date.month} · {weekday_name(selected_date)} · {workday_label} "
            "(lịch Washington, D.C.)"
        )
    return {
        "selected_date": selected_date,
        "hour": hour,
        "season": season_name,
        "holiday": holiday,
    }


def _prepare_request(contract: dict[str, Any], mode: str, values: dict[str, Any]):
    selected_date = values["calendar"]["selected_date"]
    if selected_date is None:
        raise ValueError("Vui lòng chọn ngày dự đoán.")
    holiday = values["calendar"]["holiday"]
    season = season_code(values["calendar"]["season"])
    workingday = workingday_code(selected_date, holiday)
    weather_rows = values["weather_rows"]
    hourly_weather = [_canonical_weather(row) for row in weather_rows]
    service = PredictionRequestService(contract)

    if mode == "single_hour":
        hour = values["calendar"]["hour"]
        label = f"Minh họa {selected_date:%d/%m/%Y} {hour:02d}:00"
        return service.prepare_single_hour(
            selected_date=selected_date,
            hour=hour,
            season=season,
            holiday=int(holiday),
            workingday=workingday,
            weather=hourly_weather[0],
            scenario_label=label,
            assumption_label="Điều kiện thời tiết giả định do người dùng chọn.",
        )

    if len(hourly_weather) == 1:
        hourly_weather *= 24
    label = f"Minh họa cả ngày {selected_date:%d/%m/%Y}"
    return service.prepare_fixed_origin_24_hour(
        selected_date=selected_date,
        season=season,
        holiday=int(holiday),
        workingday=workingday,
        hourly_weather=hourly_weather,
        scenario_label=label,
        assumption_label="Điều kiện thời tiết giả định do người dùng chọn; không phải dự báo thời tiết.",
    )


def _request_fingerprint(request: Any) -> str:
    payload = {
        "rows": request.raw_inputs.to_dict(orient="records"),
        "metadata": request.metadata,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _run_prediction(root: Path, contract: dict[str, Any], request: Any) -> pd.DataFrame:
    model = contract["model"]
    model_service = _cached_model_service(
        str(root), model["artifact_sha256"], model["configuration_fingerprint"],
        model["preprocessing_fingerprint"],
    )
    model_service.load_verified_model()
    service = PredictionService(
        contract, LocalDemoAuthorization(root), model_service, build_output_service(root),
    )
    return service.predict(
        request.raw_inputs.to_dict("records"), request.metadata, mode=request.mode,
    )


def _render_result(mode: str, current_fingerprint: str | None) -> None:
    results = st.session_state.get("bikeflow_demo_results")
    saved_fingerprint = st.session_state.get("bikeflow_demo_result_fingerprint")
    if results is None or saved_fingerprint != current_fingerprint or current_fingerprint is None:
        empty_state("Chưa có kết quả", "Chọn điều kiện phù hợp rồi bấm nút dự đoán.")
        return

    st.markdown("### Kết quả dự đoán")
    if mode == "single_hour":
        row = results.iloc[0]
        st.metric("Lượt thuê xe dự kiến", f"{row['clipped_prediction']:,.0f}")
        st.caption(f"{pd.Timestamp(row['timestamp']):%d/%m/%Y · %H:%M} · Theo điều kiện giả định bạn đã chọn.")
    else:
        values = results["clipped_prediction"]
        peak, low = results.loc[values.idxmax()], results.loc[values.idxmin()]
        columns = st.columns(4)
        with columns[0]:
            metric_card("Tổng trong ngày", f"{values.sum():,.0f} lượt")
        with columns[1]:
            metric_card("Trung bình mỗi giờ", f"{values.mean():,.0f} lượt")
        with columns[2]:
            metric_card("Giờ cao điểm", f"{pd.Timestamp(peak['timestamp']):%H:%M}")
        with columns[3]:
            metric_card("Giờ thấp điểm", f"{pd.Timestamp(low['timestamp']):%H:%M}")
        chart_data = results.assign(
            gio=results["timestamp"].map(lambda value: pd.Timestamp(value).strftime("%H:%M")),
            luot=values,
        )
        chart = px.line(
            chart_data, x="gio", y="luot", markers=True,
            labels={"gio": "Giờ tại Washington, D.C.", "luot": "Lượt thuê dự kiến"},
            title="Nhu cầu dự kiến trong 24 giờ",
        )
        chart.update_layout(showlegend=False)
        st.plotly_chart(chart, width="stretch")
        st.dataframe(
            pd.DataFrame({"Giờ": chart_data["gio"], "Lượt thuê dự kiến": values.round(0).astype(int)}),
            hide_index=True, width="stretch",
        )

    try:
        csv_bytes = CsvExportService(Path(__file__).resolve().parents[2]).to_csv_bytes(results)
        st.download_button(
            "Tải kết quả CSV", data=csv_bytes, file_name="bikeflow_du_doan.csv",
            mime="text/csv; charset=utf-8", key=f"download_{mode}",
        )
    except ApplicationServiceError:
        st.info("Chưa thể tạo tệp tải xuống lúc này.")


def render_demand_prediction_page() -> None:
    root = Path(__file__).resolve().parents[2]
    render_page_header(
        "Dự đoán nhu cầu thuê xe",
        "Chọn ngày và điều kiện thời tiết để xem kết quả minh họa.",
        section="Dự đoán nhu cầu",
    )
    st.caption(
        "Đây là ứng dụng demo nghiên cứu dựa trên dữ liệu thuê xe tại Washington, D.C. giai đoạn 2011–2012. "
        "Kết quả mang tính tham khảo theo điều kiện giả định."
    )
    try:
        contract = load_canonical_contract(root)
    except ApplicationServiceError:
        st.error("Biểu mẫu dự đoán hiện chưa dùng được. Vui lòng thử lại sau.")
        render_page_footer()
        return

    mode_label = st.radio(
        "Chọn thời lượng dự đoán", ["Một giờ", "Cả ngày (24 giờ)"],
        horizontal=True, key="demand_mode_simple",
    )
    mode = "single_hour" if mode_label == "Một giờ" else "fixed_origin_24_hour"
    calendar = _calendar_card("single" if mode == "single_hour" else "daily")
    weather_rows: list[dict[str, Any]]

    if mode == "single_hour":
        weather_rows = [_weather_card("single_weather")]
    else:
        weather_mode = st.radio(
            "Điều kiện thời tiết trong ngày",
            ["Một bộ điều kiện cho cả ngày", "Tùy chỉnh từng giờ (nâng cao)"],
            horizontal=True, key="daily_weather_mode",
        )
        if weather_mode == "Một bộ điều kiện cho cả ngày":
            weather_rows = [_weather_card("daily_weather")]
        else:
            st.caption("Nhập điều kiện giả định cho từng giờ trong ngày.")
            weather_rows = []
            for hour in range(24):
                with st.expander(f"{hour:02d}:00", expanded=hour == 0):
                    weather_rows.append(_weather_card(f"daily_{hour:02d}_weather"))

    values = {"calendar": calendar, "weather_rows": weather_rows}
    request = None
    request_error = None
    try:
        request = _prepare_request(contract, mode, values)
    except (ApplicationServiceError, TypeError, ValueError) as exc:
        request_error = str(exc)
    fingerprint = _request_fingerprint(request) if request is not None else None

    if st.button("DỰ ĐOÁN NHU CẦU THUÊ XE", type="primary", key="run_demo_prediction"):
        st.session_state.pop("bikeflow_demo_results", None)
        st.session_state.pop("bikeflow_demo_result_fingerprint", None)
        if request is None:
            st.error(request_error if request_error == "Vui lòng chọn ngày dự đoán." else "Vui lòng kiểm tra lại các lựa chọn.")
        else:
            try:
                with st.spinner("Đang tạo kết quả dự đoán…"):
                    results = _run_prediction(root, contract, request)
                st.session_state["bikeflow_demo_results"] = results
                st.session_state["bikeflow_demo_result_fingerprint"] = fingerprint
            except (ApplicationServiceError, TypeError, ValueError):
                st.error("Chưa thể tạo dự đoán lúc này. Vui lòng thử lại hoặc kiểm tra các lựa chọn.")

    if st.session_state.get("bikeflow_demo_result_fingerprint") != fingerprint:
        st.session_state.pop("bikeflow_demo_results", None)
        st.session_state.pop("bikeflow_demo_result_fingerprint", None)
    _render_result(mode, fingerprint)
    render_page_footer()
