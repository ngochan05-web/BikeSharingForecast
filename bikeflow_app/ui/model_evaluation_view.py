"""Read-only presentation of accepted model-evaluation evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.services.model_evaluation_service import ModelEvaluationService
from bikeflow_app.ui.components import section_header
from bikeflow_app.ui.layout import render_page_footer, render_page_header, render_research_scope_notice


_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_IDS = [
    "baseline_report", "baseline_metrics", "baseline_improvement", "baseline_cv_summary", "baseline_cv_fold",
    "baseline_cv_report", "temporal_fold_summary", "rf_cv_fold_metrics", "rf_cv_summary",
    "rf_cv_fold_comparison", "rf_cv_candidate_summary", "rf_tuning_summary", "rf_tuning_ranking",
    "tuning_report", "rf_hyperparameter_summary", "selection_decision", "configuration_lock",
    "selection_comparison", "selection_report", "final_test_metrics", "final_baseline_comparison",
    "final_success_assessment", "residual_metrics", "residual_statistics", "prediction_direction",
    "error_concentration", "residual_report", "group_hourly", "group_weekday", "group_workingday",
    "group_holiday", "group_day_period", "group_peak_hour", "group_month", "group_season",
    "group_weather", "grouped_report", "feature_family", "parent_importance", "transformed_importance",
    "importance_report", "limitations_report", "selection_acceptance", "final_acceptance", "step8_acceptance",
    "gb_reference_summary", "gb_cv_method_comparison", "gb_tuning_ranking", "gb_tuning_summary", "gb_tuning_report",
    "initial_model_metrics", "initial_model_report",
    "figure_final_mae", "figure_final_rmse", "figure_final_r2", "figure_residual_hist",
    "figure_grouped_hourly", "figure_importance_family",
]


def _service_data() -> tuple[dict[str, Any], dict[str, str], ModelEvaluationService | None]:
    try:
        service = ModelEvaluationService(_ROOT)
    except ArtifactError as exc:
        return {}, {"allowlist": str(exc)}, None
    values, unavailable = service.read_available(_SOURCE_IDS)
    return values, unavailable, service


def _frame(data: dict[str, Any], source_id: str) -> pd.DataFrame | None:
    value = data.get(source_id)
    return value if isinstance(value, pd.DataFrame) else None


def _record(data: dict[str, Any], source_id: str) -> dict[str, Any] | None:
    value = data.get(source_id)
    return value if isinstance(value, dict) else None


def _numeric_metric(data: dict[str, Any], source_id: str, key: str, *, filters: dict[str, Any] | None = None) -> float | None:
    frame = _frame(data, source_id)
    if frame is None or key not in frame.columns:
        return None
    selected = frame
    for column, value in (filters or {}).items():
        if column not in selected.columns:
            return None
        selected = selected.loc[selected[column].astype(str).str.lower() == str(value).lower()]
    if selected.empty:
        return None
    try:
        value = float(selected.iloc[0][key])
    except (TypeError, ValueError):
        return None
    return value if pd.notna(value) and value not in (float("inf"), float("-inf")) else None


def _format(value: float | None, digits: int = 6) -> str:
    return "Chưa có dữ liệu được xác minh" if value is None else f"{value:,.{digits}f}"


def _show_table(frame: pd.DataFrame | None, *, columns: list[str] | None = None, height: int = 360) -> None:
    if frame is None or frame.empty:
        st.info("Summary artifact được duyệt chưa khả dụng trong allowlist hiện tại.")
        return
    shown = frame.loc[:, [column for column in (columns or list(frame.columns)) if column in frame.columns]]
    st.dataframe(shown, width="stretch", hide_index=True, height=height)


def _chart(frame: pd.DataFrame, *, x: str, y: str, title: str, color: str | None = None) -> None:
    if frame.empty or x not in frame.columns or y not in frame.columns:
        st.info("Không đủ trường trong artifact đã duyệt để dựng biểu đồ này.")
        return
    fig = px.bar(frame, x=x, y=y, color=color if color in frame.columns else None, title=title)
    fig.update_layout(xaxis_title=x.replace("_", " ").title(), yaxis_title=y.replace("_", " ").title(),
                      margin=dict(l=12, r=12, t=56, b=12), legend_title_text="Phạm vi")
    st.plotly_chart(fig, width="stretch", theme="streamlit", key=f"me_chart_{x}_{y}")


def _show_figure(data: dict[str, Any], source_id: str) -> None:
    image_bytes = data.get(source_id)
    if isinstance(image_bytes, bytes):
        st.image(image_bytes, caption=f"Hình nghiên cứu đã lưu · {source_id}", width="stretch")
    else:
        st.info("Hình đã duyệt chưa có trong source registry; không tạo lại hình nghiên cứu.")


def _overview(data: dict[str, Any]) -> None:
    section_header("Tổng quan kết quả", "Washington D.C. · UCI Bike Sharing · 2011–2012 · phân tích hồi cứu")
    lock = _record(data, "configuration_lock") or {}
    success = _frame(data, "final_success_assessment")
    row = success.iloc[0].to_dict() if success is not None and not success.empty else {}
    method = str(lock.get("selected_method_id", "random_forest_reference"))
    filters = {"method_id": method, "prediction_type": "clipped"}
    # The canonical metric table separates raw and clipped rows. The application shows the accepted clipped result.
    mae = _numeric_metric(data, "final_test_metrics", "mae", filters=filters)
    rmse = _numeric_metric(data, "final_test_metrics", "rmse", filters=filters)
    r2 = _numeric_metric(data, "final_test_metrics", "r2", filters=filters)
    n_test = _numeric_metric(data, "final_test_metrics", "n_samples", filters=filters)
    final_acceptance = _record(data, "final_acceptance") or {}
    refit = final_acceptance.get("refit_verification", {})
    development = refit.get("development_membership", {}) if isinstance(refit, dict) else {}
    cols = st.columns(4)
    cards = [("Mô hình được chọn", method.replace("_", " ").title()),
             ("Final Test MAE", _format(mae, 3) + " lượt/giờ" if mae is not None else _format(mae)),
             ("Final Test RMSE", _format(rmse, 3) + " lượt/giờ" if rmse is not None else _format(rmse)),
             ("Final Test R²", _format(r2, 6))]
    for col, (label, value) in zip(cols, cards):
        with col:
            st.metric(label, value)
    cols = st.columns(3)
    with cols[0]:
        dev_rows = development.get("rows") if isinstance(development, dict) else None
        st.metric("Development rows", f"{int(dev_rows):,}" if dev_rows is not None else "Chưa xác minh")
    with cols[1]:
        st.metric("Final Test rows", f"{int(n_test):,}" if n_test is not None else "Chưa có dữ liệu")
    with cols[2]:
        st.metric("MAE improvement so với Hourly Mean", _format(float(row["improvement_pct"]), 3) + "%" if pd.notna(row.get("improvement_pct")) else "Chưa có dữ liệu")
    st.caption("R² là hệ số xác định, có thể âm; đây không phải accuracy. MAE/RMSE dùng đơn vị lượt thuê mỗi giờ.")
    threshold = row.get("target_mae_threshold")
    if pd.notna(row.get("improvement_pct")):
        st.progress(min(max(float(row["improvement_pct"]) / 20.0, 0.0), 1.0),
                    text=f"Mục tiêu nghiên cứu: cải thiện MAE ít nhất 20% so với Hourly Mean · đã lưu: {float(row['improvement_pct']):.3f}%")
    if pd.notna(threshold):
        st.caption(f"Ngưỡng MAE tương ứng theo hồ sơ đã duyệt: {float(threshold):,.6f} lượt/giờ.")
    st.info("Bản minh họa học thuật. Kết quả Final Test thuộc giai đoạn lịch sử; không xác nhận khả năng dự báo vận hành, chuyển giao địa lý hay giai đoạn 2026–2028.")
    _show_table(_frame(data, "selection_comparison"), columns=["method_id", "display_name", "outer_validation_clipped_mae", "outer_validation_clipped_rmse", "outer_validation_clipped_r2", "selection_status"])


def _initial_comparison(data: dict[str, Any]) -> None:
    section_header("Baseline và mô hình ban đầu", "Step 6 · train/validation metrics được hiển thị theo scope lưu sẵn.")
    frame = _frame(data, "baseline_metrics")
    _show_table(frame, columns=["baseline_name", "split", "n_samples", "mae", "rmse", "r2", "evaluation_scope", "fit_scope"])
    if frame is not None and {"baseline_name", "split", "mae"}.issubset(frame.columns):
        split = st.selectbox("Phạm vi đánh giá", sorted(frame["split"].dropna().astype(str).unique()), key="me_step6_split")
        _chart(frame.loc[frame["split"].astype(str) == split], x="baseline_name", y="mae", title=f"MAE theo baseline · {split}")
    initial = _frame(data, "initial_model_metrics")
    if initial is not None:
        st.markdown("**Mô hình ML ban đầu · Step 6**")
        initial_split = st.selectbox("Phạm vi mô hình ban đầu", sorted(initial["split"].dropna().astype(str).unique()), key="me_initial_model_split") if "split" in initial else None
        visible = initial.loc[initial["split"].astype(str) == initial_split] if initial_split and "split" in initial else initial
        _show_table(visible)
        x_col = next((c for c in ("model", "model_name", "method", "method_id") if c in visible.columns), None)
        if x_col and "mae" in visible.columns:
            _chart(visible, x=x_col, y="mae", title=f"Initial models · MAE · {initial_split or 'saved scope'}")
    report = _record(data, "baseline_report") or {}
    st.caption(f"Baseline fit scope: {report.get('baseline_fit_scope', 'chưa có metadata')}. Báo cáo Step 6 ghi academic review pending; nhóm cần tự hoàn thiện phần nhận định.")
    initial_report = _record(data, "initial_model_report") or {}
    st.caption(f"Initial model comparison completion: {initial_report.get('initial_comparison_completed', 'chưa xác minh')}; academic acceptance vẫn PENDING theo Step 6.")


def _cross_validation(data: dict[str, Any]) -> None:
    section_header("Temporal Cross-validation", "Five expanding-window folds · outer-train scope · retrospective observed weather.")
    baseline = _frame(data, "baseline_cv_summary")
    rf = _frame(data, "rf_cv_summary")
    parts = []
    if baseline is not None:
        cols = [c for c in ["method", "n_folds", "mean_fold_mae", "std_fold_mae", "mean_fold_rmse", "mean_fold_r2", "evaluation_scope"] if c in baseline]
        parts.append(baseline[cols])
    if rf is not None:
        rf_normalized = rf.rename(columns={"model": "method"})
        cols = [c for c in ["method", "n_folds", "mean_fold_mae", "std_fold_mae", "mean_fold_rmse", "mean_fold_r2", "evaluation_scope"] if c in rf_normalized]
        parts.append(rf_normalized[cols])
    gb = _frame(data, "gb_cv_method_comparison")
    if gb is not None:
        gb_normalized = gb.copy()
        method_col = "method" if "method" in gb_normalized else "model" if "model" in gb_normalized else None
        if method_col:
            gb_normalized["method"] = gb_normalized[method_col].astype(str)
            cols = [c for c in ["method", "n_folds", "mean_fold_mae", "std_fold_mae", "mean_fold_rmse", "mean_fold_r2", "evaluation_scope"] if c in gb_normalized]
            parts.append(gb_normalized[cols])
    summary = pd.concat(parts, ignore_index=True, sort=False) if parts else None
    _show_table(summary)
    if summary is not None and "mean_fold_mae" in summary:
        metric = st.selectbox("Metric CV", [c for c in ["mean_fold_mae", "mean_fold_rmse", "mean_fold_r2"] if c in summary], key="me_cv_metric")
        _chart(summary.dropna(subset=[metric]), x="method", y=metric, title=f"Temporal CV · {metric}")
    folds = _frame(data, "rf_cv_fold_metrics")
    if folds is not None:
        fold_values = folds[folds["prediction_type"].astype(str).str.contains("clip", case=False)] if "prediction_type" in folds else folds
        st.caption("Độ lệch chuẩn giữa các fold mô tả độ biến thiên fold; không phải khoảng tin cậy.")
        _show_table(fold_values, columns=["fold_id", "train_rows", "validation_rows", "train_start", "train_end", "validation_start", "validation_end", "mae", "rmse", "r2", "evaluation_scope"])
    report = _record(data, "baseline_cv_report") or {}
    st.warning("Gap=0 và weather quan sát lịch sử phản ánh protocol hồi cứu đã lưu; không tương đương thời tiết dự báo tại forecast origin.")
    st.caption(f"Outer-train rows theo report: {report.get('outer_train_rows_read', 'chưa có metadata'):,} · không chạy lại CV.")


def _tuning(data: dict[str, Any]) -> None:
    section_header("Hyperparameter Tuning", "Chỉ xem candidate-level summaries đã lưu; không chạy tìm kiếm mới.")
    family = st.selectbox("Model family", ["Random Forest", "Gradient Boosting"], key="me_tuning_family")
    source_id = "rf_tuning_ranking" if family == "Random Forest" else "gb_tuning_ranking"
    frame = _frame(data, source_id)
    if frame is not None and not frame.empty:
        if family == "Gradient Boosting":
            frame = frame.rename(columns={"mean_fold_clipped_mae": "mean_fold_mae", "population_sd_clipped_mae": "std_fold_mae"})
        order_col = "rank" if "rank" in frame.columns else None
        if order_col:
            frame = frame.sort_values(order_col, kind="stable")
        id_col = "candidate_id" if "candidate_id" in frame.columns else None
        if id_col:
            ids = frame[id_col].dropna().astype(str).tolist()
            preferred = "rf_cv_017" if family == "Random Forest" else "gb_cv_023"
            selected = st.selectbox(f"{family} candidate", ids, index=ids.index(preferred) if preferred in ids else 0, key="me_tuning_candidate")
            row = frame.loc[frame[id_col].astype(str) == selected]
            _show_table(row)
        metric = "mean_fold_mae" if "mean_fold_mae" in frame.columns else None
        if id_col and metric:
            top = frame.head(20)
            _chart(top, x=id_col, y=metric, title=f"{family} tuning candidates · mean fold MAE")
        st.caption("Logical candidate/fold evaluations và actual fit/predict counts là các khái niệm riêng; xem execution summary đã lưu bên dưới.")
        report = _record(data, "tuning_report" if family == "Random Forest" else "gb_tuning_report") or {}
        if family == "Gradient Boosting":
            accounting = report.get("actual_execution_summary", {})
            summary = {"candidate_count": report.get("search_space", {}).get("candidate_count"),
                       "logical_candidate_fold_evaluations": accounting.get("logical_evaluations"),
                       "new_fit_evaluations": accounting.get("successful_tuning_research_fits_total"),
                       "new_predict_evaluations": accounting.get("successful_tuning_research_predicts_total"),
                       "reference_evaluations_reused": accounting.get("reference_checkpoint_reuses"),
                       "best_candidate": report.get("best_searched_candidate", {}).get("best_searched_candidate_id"),
                       "scope": "outer-train temporal CV"}
        else:
            accounting = report.get("artifact_verification", {})
            execution = report.get("execution_log", {})
            params = report.get("best_parameters", {})
            ranking = frame.sort_values(order_col, kind="stable") if order_col else frame
            ranked_best = ranking.iloc[0].get(id_col) if id_col and not ranking.empty else None
            summary = {"candidate_count": accounting.get("candidate_count"),
                       "logical_candidate_fold_evaluations": accounting.get("fold_evaluation_count"),
                       "new_fit_evaluations": execution.get("new_research_fit_calls"),
                       "new_predict_evaluations": execution.get("new_research_predict_calls"),
                       "checkpoint_evaluations_reused": execution.get("reused_checkpoint_evaluations"),
                       "best_candidate": params.get("candidate_id") if isinstance(params, dict) and params.get("candidate_id") else ranked_best,
                       "scope": "outer-train temporal CV"}
        _show_table(pd.DataFrame([summary]))
    else:
        st.info("Candidate ranking summary chưa được xác minh.")
    st.caption("RF Tuned / Gradient Boosting Tuned là kết quả tuning hồi cứu; không đại diện cho final selected model.")


def _selection(data: dict[str, Any]) -> None:
    section_header("Model Selection và cấu hình khóa", "Quyết định được đưa ra trên Outer Validation, không dùng Final Test để chọn lại.")
    decision = _record(data, "selection_decision") or {}
    lock = _record(data, "configuration_lock") or {}
    st.success(f"Selected: {decision.get('selected_method_id', 'chưa xác minh')} · Runner-up: {decision.get('runner_up_method_id', 'chưa xác minh')}")
    comp = _frame(data, "selection_comparison")
    _show_table(comp, columns=["method_id", "display_name", "outer_validation_clipped_mae", "outer_validation_clipped_rmse", "outer_validation_clipped_r2", "selection_status", "selection_eligible"])
    fields = lock.get("estimator_configuration", {})
    transformed = _frame(data, "transformed_importance")
    raw_count = len(lock.get("raw_feature_schema", []))
    engineered_count = len(lock.get("engineered_feature_schema", []))
    st.markdown("**Cấu hình Random Forest Reference đã khóa**")
    st.json({"model_family": lock.get("model_family"), "candidate_id": lock.get("candidate_id"),
             "configuration_fingerprint": lock.get("configuration_fingerprint"),
             "estimator_configuration": fields,
             "raw_features": raw_count,
             "engineered_features": engineered_count,
             "parent_features": raw_count + engineered_count,
             "transformed_features": len(transformed) if transformed is not None else None})
    st.caption("Selection rule: clipped Outer Validation MAE thấp nhất; tie-break bằng RMSE rồi R². Không dùng composite score; research improvement goal không phải selection gate.")
    if decision.get("top_two_clipped_mae_absolute_difference") is not None:
        st.caption(f"Sai khác MAE giữa hai ứng viên đứng đầu theo decision artifact: {float(decision['top_two_clipped_mae_absolute_difference']):.10f} lượt/giờ; không suy luận statistical significance.")


def _final_test(data: dict[str, Any]) -> None:
    section_header("Final Test", "Canonical aggregate metrics · locked evaluation · không tính lại từ predictions.")
    frame = _frame(data, "final_test_metrics")
    if frame is None:
        st.info("Canonical Final Test summary chưa khả dụng.")
        return
    metric = st.selectbox("Metric", ["mae", "rmse", "r2"], key="me_final_metric")
    if "prediction_type" in frame.columns:
        clipped = frame.loc[frame["prediction_type"].astype(str).str.contains("clip", case=False)]
    else:
        clipped = frame
    _show_table(clipped, columns=["method_id", "prediction_type", "evaluation_scope", "n_samples", "mae", "rmse", "r2", "r2_status"])
    _chart(clipped, x="method_id", y=metric, title=f"Final Test · {metric.upper()} (R² âm được giữ nguyên)")
    _show_figure(data, {"mae": "figure_final_mae", "rmse": "figure_final_rmse", "r2": "figure_final_r2"}[metric])
    acceptance = _record(data, "final_acceptance") or {}
    st.caption(f"Final evaluation technical acceptance: {acceptance.get('technical_acceptance', 'chưa xác minh')} · academic acceptance: {acceptance.get('academic_acceptance', 'chưa xác minh')}.")
    st.warning("Final Test chỉ đánh giá theo protocol đã khóa. Không dùng các kết quả này để mở lại lựa chọn hoặc tuning.")


def _error_analysis(data: dict[str, Any]) -> None:
    section_header("Error Analysis", "Final Test error summaries và group aggregates đã được nghiệm thu; không hiển thị từng observation.")
    metrics = _frame(data, "residual_metrics")
    if metrics is not None and "method_id" in metrics:
        method_ids = metrics["method_id"].dropna().astype(str).tolist()
        method = st.selectbox("Model", method_ids, index=method_ids.index("random_forest_reference") if "random_forest_reference" in method_ids else 0, key="me_error_model")
        row = metrics.loc[metrics["method_id"].astype(str) == method]
        _show_table(row, columns=["method_id", "n_samples", "mae", "rmse", "r2", "bias", "median_absolute_error", "wape_percent", "underprediction_count", "overprediction_count", "near_exact_count"])
        if method == "random_forest_reference":
            st.caption("Residual = actual − clipped prediction. Underprediction chiếm tỷ trọng lớn trong Final Test summary; đây là mô tả, không xác định nguyên nhân.")
    group_sources = {"Giờ": "group_hourly", "Thứ trong tuần": "group_weekday", "Working day": "group_workingday", "Ngày lễ": "group_holiday", "Day period": "group_day_period", "Peak period": "group_peak_hour", "Tháng": "group_month", "Mùa": "group_season", "Weather category": "group_weather"}
    available = [label for label, sid in group_sources.items() if _frame(data, sid) is not None]
    if available:
        label = st.selectbox("Nhóm tổng hợp đã duyệt", available, key="me_error_group")
        grouped = _frame(data, group_sources[label])
        if grouped is not None:
            if "method_id" in grouped:
                grouped = grouped[grouped["method_id"].astype(str) == "random_forest_reference"]
            group_col = next((c for c in ("hour", "weekday", "day_period", "peak_group", "month", "season", "weathersit") if c in grouped), None)
            if group_col and "mae" in grouped:
                _chart(grouped, x=group_col, y="mae", title=f"MAE theo nhóm · {label}")
            _show_table(grouped, columns=[group_col, "n", "mae", "rmse", "r2", "bias", "median_absolute_error", "wape", "underprediction_count", "overprediction_count", "low_sample_size_warning"])
    _show_figure(data, "figure_residual_hist")
    _show_figure(data, "figure_grouped_hourly")
    st.caption("Group results dùng các định nghĩa đã khóa ở 8C. Không tạo bins mới; các nhóm nhỏ cần được đọc cùng low-sample warning.")


def _feature_importance(data: dict[str, Any]) -> None:
    section_header("Feature Importance", "MDI aggregates của fitted Random Forest Reference đã lưu tại Step 8D.")
    family = _frame(data, "feature_family")
    parent = _frame(data, "parent_importance")
    transformed = _frame(data, "transformed_importance")
    level = st.radio("Mức tổng hợp", ["Nhóm feature", "Parent features", "Transformed features"], horizontal=True, key="me_importance_level")
    if level == "Nhóm feature" and family is not None:
        _show_table(family, columns=["feature_family", "parent_feature_count", "transformed_column_count", "importance_percent", "cumulative_importance"])
        _chart(family, x="feature_family", y="importance_percent", title="MDI theo nhóm feature")
        _show_figure(data, "figure_importance_family")
    elif level == "Parent features" and parent is not None:
        top = parent.head(20)
        _show_table(top, columns=["rank", "parent_feature", "importance_percent", "cumulative_importance", "feature_family", "feature_type"])
        _chart(top, x="parent_feature", y="importance_percent", title="Top parent features · MDI")
    elif level == "Transformed features" and transformed is not None:
        top = transformed.head(20)
        _show_table(top, columns=["rank", "transformed_feature_name", "source_feature", "importance_percent", "cumulative_importance", "parent_feature", "transformer_group"])
        _chart(top, x="transformed_feature_name", y="importance_percent", title="Top transformed features · MDI")
    else:
        st.info("Summary MDI ở mức đã chọn chưa khả dụng.")
    report = _record(data, "importance_report") or {}
    model = report.get("model", {})
    lock = _record(data, "configuration_lock") or {}
    raw_count = len(lock.get("raw_feature_schema", []))
    engineered_count = len(lock.get("engineered_feature_schema", []))
    transformed_count = len(transformed) if transformed is not None else None
    st.caption(f"Model: {model.get('selected_method_id', 'Random Forest Reference')} · MDI là impurity-based importance, không phải quan hệ nhân quả; đặc trưng tương quan có thể chia sẻ mức importance.")
    parent_count = raw_count + engineered_count
    st.caption(f"Feature stages theo artifacts: {raw_count} raw + {engineered_count} engineered = {parent_count} parent → {transformed_count if transformed_count is not None else 'unavailable'} transformed. Đây không phải số cột người dùng cần nhập.")


def render() -> None:
    render_page_header(
        "Đánh giá mô hình",
        "Kết quả huấn luyện, kiểm định, lựa chọn mô hình và phân tích sai số từ các summary đã duyệt.",
        section="04 · Model Evaluation",
    )
    render_research_scope_notice()
    st.caption("Nguồn: Washington D.C. · UCI Bike Sharing 2011–2012 · nghiên cứu hồi cứu, không phải giám sát thời gian thực.")
    try:
        service = ModelEvaluationService(_ROOT)
        data, unavailable = service.read_available(_SOURCE_IDS)
    except ArtifactError as exc:
        st.error(f"Không thể xác minh allowlist summary: {exc}")
        render_page_footer()
        return
    tabs = st.tabs(["Tổng quan", "Baseline & ban đầu", "Cross-validation", "Tuning", "Lựa chọn", "Final Test", "Error Analysis", "Feature Importance"])
    renderers = [_overview, _initial_comparison, _cross_validation, _tuning, _selection, _final_test, _error_analysis, _feature_importance]
    for tab, renderer in zip(tabs, renderers):
        with tab:
            renderer(data)
    with st.expander("Nguồn và giới hạn truy cập"):
        st.write(f"Đọc summary/figure được allowlist: {sum(event['content_io_completed'] for event in service.audit)}.")
        st.write("Raw/processed dataset, OOF/Test predictions, row-level residuals và top-error records bị loại khỏi allowlist. Model Service không được gọi.")
        if unavailable:
            st.warning(f"Một số nguồn không khả dụng hoặc lỗi integrity: {len(unavailable)}")
            st.json(unavailable)
        st.caption("Metadata nguồn đã được allowlist, ghim SHA-256 và kiểm tra lại trước mỗi lần đọc. Đường dẫn hiển thị là đường dẫn tương đối trong workspace.")
        st.dataframe(pd.DataFrame(service.source_registry()), width="stretch", hide_index=True)
    with st.expander("Giới hạn nghiên cứu"):
        st.markdown("""
        - Kết quả dùng dữ liệu lịch sử Washington D.C. giai đoạn 2011–2012; chưa xác nhận khả năng chuyển sang TP. Hồ Chí Minh hoặc dự báo 2026–2028.
        - Thời tiết quan sát hồi cứu không phải dự báo thời tiết đã biết tại thời điểm dự báo; gap bằng 0 phụ thuộc giả định nhãn có sẵn.
        - Outer Validation đã tham gia phát triển; tuning trên các fold có selection bias. Final Test chỉ được đánh giá theo protocol đã khóa.
        - MDI không chứng minh quan hệ nhân quả. Kết quả là tổng lượt thuê theo giờ, không phải nhu cầu tại từng trạm hay số xe điều phối.
        - Historical access incident ANA-47 vẫn được giữ là FAIL; hồ sơ đóng incident có documented exception trong phạm vi giới hạn SHA lịch sử.
        """)
    render_page_footer()
