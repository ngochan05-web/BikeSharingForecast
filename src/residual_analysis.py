"""Post-hoc analysis of the frozen Final Test evaluation artifacts (Step 8B)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.metrics import calculate_regression_metrics


ROOT = Path(__file__).resolve().parents[1]
OUT = Path("outputs/error_analysis/residual")
PREDICTIONS = Path("outputs/final_evaluation/test/final_test_predictions_frozen.csv")
ACTUALS = Path("outputs/final_evaluation/test/final_test_actual_targets.csv")
METRICS = Path("outputs/final_evaluation/test/final_test_metrics.csv")
EVALUATION_REPORT = Path("outputs/final_evaluation/test/final_test_evaluation_report.json")
ACCEPTANCE_METRICS = Path("outputs/final_evaluation/acceptance/final_evaluation_recomputed_metrics.csv")
CONFIRMATION = OUT / "error_analysis_protocol_confirmation.json"
AUTHORIZATION = OUT / "residual_analysis_execution_authorization.json"
METHODS = ("global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference")
RF = "random_forest_reference"
DIRECTION_TOLERANCE = 1e-10
RTOL = 0.0
METRIC_RTOL = 1e-10
METRIC_ATOL = 1e-10


class ResidualAnalysisError(ValueError):
    """Raised when frozen analysis inputs violate the approved contract."""


def _json_read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ResidualAnalysisError(f"Required JSON is missing: {path.as_posix()}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResidualAnalysisError(f"Invalid JSON: {path.as_posix()}") from exc
    if not isinstance(value, dict):
        raise ResidualAnalysisError(f"JSON object expected: {path.as_posix()}")
    return value


def _strict_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def preflight(root: Path = ROOT) -> dict[str, Any]:
    """Validate saved authorization and metadata without reading evaluation rows."""
    confirmation = _json_read(root / CONFIRMATION)
    authorization = _json_read(root / AUTHORIZATION)
    handoff = _json_read(root / "outputs/error_analysis/preparation/step8b_handoff.json")
    lock = _json_read(root / "outputs/model_selection/final_selection/final_model_configuration_lock.json")
    refit = _json_read(root / "outputs/final_evaluation/refit/final_refit_configuration.json")
    report = _json_read(root / EVALUATION_REPORT)
    source_paths = [PREDICTIONS, ACTUALS, METRICS, ACCEPTANCE_METRICS, EVALUATION_REPORT]
    checks: list[dict[str, Any]] = []
    def check(name: str, passed: bool, evidence: Any, blocking: bool = True) -> None:
        checks.append({"check_id": name, "status": "PASS" if passed else "FAIL", "blocking": blocking, "evidence": str(evidence)})
    check("user_protocol_confirmation", confirmation.get("confirmation_status") == "CONFIRMED" and bool(confirmation.get("confirmation_fingerprint")), confirmation.get("confirmation_fingerprint"))
    check("scoped_saved_artifact_authorization", authorization.get("authorized") is True and authorization.get("saved_evaluation_artifact_access_authorized") is True and authorization.get("research_dataset_access_authorized") is False, authorization.get("authorized_scope"))
    check("execution_prohibitions", all(authorization.get(k) is False for k in ("research_fit_authorized", "research_predict_authorized", "refit_authorized", "tuning_authorized", "model_selection_reopened", "test_evaluation_reopened")), "fit/predict/refit/tuning/reselection/test reopening false")
    check("step7_handoff", handoff.get("step7_technical_acceptance") is True and handoff.get("ready_for_residual_analysis_protocol_review") is True, "8A handoff ready for review")
    check("selected_model_lock", lock.get("selected_method_id") == RF and lock.get("reference_or_tuned") == "reference", lock.get("selected_method_id"))
    check("configuration_and_preprocessing_fingerprints", lock.get("configuration_fingerprint") == refit.get("configuration_fingerprint") and bool(refit.get("preprocessing_fingerprint")), {"configuration": lock.get("configuration_fingerprint"), "preprocessing": refit.get("preprocessing_fingerprint")})
    check("dataset_fingerprint", lock.get("dataset_fingerprint") == report.get("dataset_fingerprint"), report.get("dataset_fingerprint"))
    membership = report.get("test_membership", {})
    check("test_membership_metadata", membership.get("rows") == 3464 and membership.get("observed_hours") == 3464 and membership.get("missing_hours") == 40 and membership.get("start", "").startswith("2012-08-08") and membership.get("end", "").startswith("2012-12-31"), membership)
    expected_hashes = authorization.get("source_artifact_sha256", {})
    current_hashes = {}
    for rel in source_paths:
        path = root / rel
        current_hashes[rel.as_posix()] = _sha256(path) if path.is_file() else None
    check("authorized_source_checksums", all(current_hashes.get(k) == v for k, v in expected_hashes.items()) and len(expected_hashes) == len(source_paths), current_hashes)
    return {"checks": checks, "blocking_failures": [x for x in checks if x["status"] != "PASS" and x["blocking"]], "source_sha256": current_hashes, "test_membership": membership, "dataset_fingerprint": report.get("dataset_fingerprint"), "configuration_fingerprint": lock.get("configuration_fingerprint"), "preprocessing_fingerprint": refit.get("preprocessing_fingerprint"), "confirmation_fingerprint": confirmation.get("confirmation_fingerprint"), "authorized": not any(x["status"] != "PASS" and x["blocking"] for x in checks)}


def classify_direction(residual: Any, *, atol: float = DIRECTION_TOLERANCE, rtol: float = RTOL) -> np.ndarray:
    values = np.asarray(residual, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or atol < 0 or rtol < 0:
        raise ValueError("residual must be finite 1D values and tolerances nonnegative")
    tolerance = atol + rtol * np.abs(values)
    return np.where(values > tolerance, "underprediction", np.where(values < -tolerance, "overprediction", "near_exact"))


def calculate_extended_metrics(actual: Any, raw_prediction: Any, clipped_prediction: Any, *, atol: float = DIRECTION_TOLERANCE, rtol: float = RTOL) -> dict[str, Any]:
    y = np.asarray(actual, dtype=float); raw = np.asarray(raw_prediction, dtype=float); clipped = np.asarray(clipped_prediction, dtype=float)
    if y.ndim != 1 or raw.shape != y.shape or clipped.shape != y.shape or not len(y):
        raise ValueError("actual/raw/clipped inputs must be aligned nonempty vectors")
    if not all(np.isfinite(a).all() for a in (y, raw, clipped)):
        raise ValueError("actual and predictions must be finite")
    residual = y - clipped; ae = np.abs(residual); sq = residual ** 2
    dirs = classify_direction(residual, atol=atol, rtol=rtol)
    core = calculate_regression_metrics(y, clipped)
    denom = float(np.abs(y).sum())
    return {
        "n_samples": int(len(y)), "actual_mean": float(y.mean()), "predicted_mean": float(clipped.mean()),
        "mae": core["mae"], "rmse": core["rmse"], "r2": core["r2"], "r2_status": core["r2_status"],
        "bias": float(residual.mean()), "residual_mean": float(residual.mean()), "residual_median": float(np.median(residual)),
        "residual_std_population": float(np.std(residual, ddof=0)), "minimum_residual": float(residual.min()), "maximum_residual": float(residual.max()),
        "median_absolute_error": float(np.median(ae)), "wape": (float(ae.sum() / denom) if denom else None),
        "wape_status": "defined" if denom else "undefined: sum(abs(actual)) is zero",
        "maximum_absolute_error": float(ae.max()), "underprediction_count": int(np.sum(dirs == "underprediction")),
        "overprediction_count": int(np.sum(dirs == "overprediction")), "near_exact_count": int(np.sum(dirs == "near_exact")),
        "underprediction_rate": float(np.mean(dirs == "underprediction")), "overprediction_rate": float(np.mean(dirs == "overprediction")),
        "near_exact_rate": float(np.mean(dirs == "near_exact")), "direction_tolerance_absolute": atol, "direction_tolerance_relative": rtol,
        "raw_prediction_metrics": calculate_regression_metrics(y, raw),
        "clipped_prediction_metrics": core,
    }


def error_quantiles(values: Any) -> list[dict[str, Any]]:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError("quantile input must be finite nonempty vector")
    return [{"percentile": int(q), "value": float(np.quantile(arr, q / 100.0, method="linear")), "interpolation": "linear"} for q in (0, 25, 50, 75, 90, 95, 99, 100)]


def prepare_records(actuals: pd.DataFrame, predictions: pd.DataFrame, *, membership: dict[str, Any]) -> pd.DataFrame:
    required_actual = {"row_identifier", "timestamp", "actual"}
    required_pred = {"method_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "raw_prediction", "clipped_prediction"}
    if not required_actual.issubset(actuals.columns) or not required_pred.issubset(predictions.columns):
        raise ResidualAnalysisError("Frozen artifact schema does not satisfy the required join and metric contract")
    a = actuals.copy(); p = predictions.copy()
    if a[list(required_actual)].isna().any().any() or p[list(required_pred)].isna().any().any():
        raise ResidualAnalysisError("Missing values found in required frozen identity/metric fields")
    a["timestamp"] = pd.to_datetime(a["timestamp"], errors="raise")
    for col in ("timestamp", "forecast_origin"):
        p[col] = pd.to_datetime(p[col], errors="raise")
    if a["row_identifier"].duplicated().any() or a["timestamp"].duplicated().any():
        raise ResidualAnalysisError("Actual identities and timestamps must be unique")
    if p.duplicated(["method_id", "row_identifier"]).any() or p.duplicated(["method_id", "timestamp"]).any():
        raise ResidualAnalysisError("Duplicate method-row or method-timestamp identity in frozen predictions")
    if set(p["method_id"].unique()) != set(METHODS):
        raise ResidualAnalysisError("Frozen predictions do not contain exactly the four approved methods")
    if len(a) != int(membership["rows"]) or len(p) != len(a) * len(METHODS):
        raise ResidualAnalysisError("Frozen evaluation rows differ from accepted Test membership")
    joined = p.merge(a, on=["row_identifier", "timestamp"], how="left", validate="many_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ResidualAnalysisError("Frozen prediction identity/timestamp is absent from actual target artifact")
    joined = joined.drop(columns="_merge")
    if joined["actual"].isna().any() or not np.isfinite(joined[["actual", "raw_prediction", "clipped_prediction"]].to_numpy(dtype=float)).all():
        raise ResidualAnalysisError("Non-finite or missing actual/prediction")
    expected_clipped = np.maximum(joined["raw_prediction"].to_numpy(dtype=float), 0.0)
    if not np.allclose(joined["clipped_prediction"], expected_clipped, rtol=0.0, atol=1e-12):
        raise ResidualAnalysisError("Clipped prediction does not equal max(0, raw prediction)")
    joined["forecast_origin"] = pd.to_datetime(joined["forecast_origin"])
    expected_origin = joined["timestamp"].dt.normalize()
    if not joined["forecast_origin"].equals(expected_origin):
        raise ResidualAnalysisError("Forecast origin is not daily 00:00 for its timestamp")
    expected_index = ((joined["timestamp"] - joined["forecast_origin"]).dt.total_seconds() / 3600).astype(int)
    if not joined["forecast_hour_index"].astype(int).equals(expected_index) or not joined["forecast_hour_index"].between(0, 23).all():
        raise ResidualAnalysisError("Forecast hour index is not aligned to 0..23")
    joined["residual"] = joined["actual"] - joined["clipped_prediction"]
    joined["absolute_error"] = joined["residual"].abs()
    joined["squared_error"] = joined["residual"] ** 2
    joined["prediction_direction"] = classify_direction(joined["residual"], atol=DIRECTION_TOLERANCE, rtol=RTOL)
    if "clipping_applied" not in joined.columns:
        joined["clipping_applied"] = ~np.isclose(joined["raw_prediction"], joined["clipped_prediction"], rtol=0.0, atol=1e-12)
    else:
        joined["clipping_applied"] = joined["clipping_applied"].astype(str).str.lower().isin(("true", "1"))
    joined = joined.sort_values(["method_id", "timestamp", "row_identifier"], kind="mergesort").reset_index(drop=True)
    return joined[["method_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index", "actual", "raw_prediction", "clipped_prediction", "residual", "absolute_error", "squared_error", "prediction_direction", "clipping_applied"]]


def _metric_rows_from_saved(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    data = pd.read_csv(root / METRICS)
    return {(r.method_id, r.prediction_type): r._asdict() for r in data.itertuples(index=False)}


def _make_tables(records: pd.DataFrame, saved_metrics: dict[tuple[str, str], dict[str, Any]]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    ext_rows=[]; resid_rows=[]; ae_rows=[]; resid_q=[]; ae_q=[]; coverage=[]; direction=[]; clipping=[]; canonical=[]
    thresholds=(25,50,100,150,200,300)
    for method in METHODS:
        frame=records[records.method_id.eq(method)].copy(); y=frame.actual.to_numpy(); raw=frame.raw_prediction.to_numpy(); pred=frame.clipped_prediction.to_numpy()
        m=calculate_extended_metrics(y,raw,pred)
        ext_rows.append({"method_id":method,**{k:v for k,v in m.items() if k not in ("raw_prediction_metrics","clipped_prediction_metrics")},"wape_percent":None if m["wape"] is None else m["wape"]*100})
        resid_rows.append({"method_id":method,"n_samples":len(frame),"residual_mean":float(frame.residual.mean()),"residual_median":float(frame.residual.median()),"residual_std_ddof0":float(frame.residual.std(ddof=0)),"minimum_residual":float(frame.residual.min()),"maximum_residual":float(frame.residual.max())})
        ae_rows.append({"method_id":method,"n_samples":len(frame),"mean_absolute_error":float(frame.absolute_error.mean()),"median_absolute_error":float(frame.absolute_error.median()),"maximum_absolute_error":float(frame.absolute_error.max()),"total_absolute_error":float(frame.absolute_error.sum()),"total_squared_error":float(frame.squared_error.sum())})
        for q in error_quantiles(frame.residual): resid_q.append({"method_id":method,**q})
        for q in error_quantiles(frame.absolute_error): ae_q.append({"method_id":method,**q})
        for threshold in thresholds:
            count=int(frame.absolute_error.le(threshold).sum()); coverage.append({"method_id":method,"absolute_error_threshold":threshold,"unit":"rentals per observed hour","count":count,"denominator":len(frame),"percentage":count/len(frame)*100,"interpretation":"descriptive empirical coverage; not predictive interval coverage or SLA"})
        dirs=frame.prediction_direction.value_counts()
        direction.append({"method_id":method,"n_samples":len(frame),"underprediction_count":int(dirs.get("underprediction",0)),"overprediction_count":int(dirs.get("overprediction",0)),"near_exact_count":int(dirs.get("near_exact",0)),"underprediction_rate":float((frame.prediction_direction=="underprediction").mean()),"overprediction_rate":float((frame.prediction_direction=="overprediction").mean()),"near_exact_rate":float((frame.prediction_direction=="near_exact").mean()),"absolute_tolerance":DIRECTION_TOLERANCE,"relative_tolerance":RTOL,"near_exact_is_accuracy":False})
        raw_m=calculate_regression_metrics(y,raw); clip_m=calculate_regression_metrics(y,pred)
        clipping.append({"method_id":method,"negative_raw_prediction_count":int((raw<0).sum()),"clipping_changed_count":int((~np.isclose(raw,pred,rtol=0,atol=1e-12)).sum()),"raw_mae":raw_m["mae"],"clipped_mae":clip_m["mae"],"raw_mae_minus_clipped":raw_m["mae"]-clip_m["mae"],"raw_rmse":raw_m["rmse"],"clipped_rmse":clip_m["rmse"],"raw_rmse_minus_clipped":raw_m["rmse"]-clip_m["rmse"],"raw_r2":raw_m["r2"],"clipped_r2":clip_m["r2"],"raw_r2_status":raw_m["r2_status"],"clipped_r2_status":clip_m["r2_status"]})
        for variant, vector in (("raw",raw),("clipped",pred)):
            calc=calculate_regression_metrics(y,vector); key=(method,variant); saved=saved_metrics.get(key)
            if saved is None: raise ResidualAnalysisError(f"Canonical metric row missing: {key}")
            differences={name:abs(calc[name]-float(saved[name])) for name in ("mae","rmse")}
            if calc["r2"] is None or pd.isna(saved["r2"]): differences["r2"]=0.0 if calc["r2"] is None and pd.isna(saved["r2"]) else math.inf
            else: differences["r2"]=abs(calc["r2"]-float(saved["r2"]))
            max_diff=max(differences.values()); passed=bool(np.isclose(calc["mae"],float(saved["mae"]),rtol=METRIC_RTOL,atol=METRIC_ATOL) and np.isclose(calc["rmse"],float(saved["rmse"]),rtol=METRIC_RTOL,atol=METRIC_ATOL) and ((calc["r2"] is None and pd.isna(saved["r2"])) or (calc["r2"] is not None and np.isclose(calc["r2"],float(saved["r2"]),rtol=METRIC_RTOL,atol=METRIC_ATOL))))
            canonical.append({"method_id":method,"prediction_type":variant,"n_samples":calc["n_samples"],"calculated_mae":calc["mae"],"saved_mae":float(saved["mae"]),"calculated_rmse":calc["rmse"],"saved_rmse":float(saved["rmse"]),"calculated_r2":calc["r2"],"saved_r2":None if pd.isna(saved["r2"]) else float(saved["r2"]),"max_absolute_difference":max_diff,"rtol":METRIC_RTOL,"atol":METRIC_ATOL,"status":"PASS" if passed else "FAIL"})
    tables["extended_error_metrics.csv"]=pd.DataFrame(ext_rows)
    tables["residual_statistics.csv"]=pd.DataFrame(resid_rows)
    tables["absolute_error_statistics.csv"]=pd.DataFrame(ae_rows)
    tables["residual_quantiles.csv"]=pd.DataFrame(resid_q)
    tables["absolute_error_quantiles.csv"]=pd.DataFrame(ae_q)
    tables["absolute_error_coverage.csv"]=pd.DataFrame(coverage)
    tables["prediction_direction_summary.csv"]=pd.DataFrame(direction)
    tables["clipping_diagnostics.csv"]=pd.DataFrame(clipping)
    tables["canonical_metric_verification.csv"]=pd.DataFrame(canonical)
    return tables


def _comparison_tables(records: pd.DataFrame) -> dict[str,pd.DataFrame]:
    wide=records.pivot(index=["row_identifier","timestamp","forecast_origin","forecast_hour_index","actual"],columns="method_id",values=["absolute_error","residual","clipped_prediction"])
    rf_error=wide[("absolute_error",RF)]
    pair_rows=[]; summaries=[]; wtl=[]
    for method in METHODS:
        if method==RF: continue
        baseline_error=wide[("absolute_error",method)]
        diff=baseline_error-rf_error
        pair=pd.DataFrame({"row_identifier":diff.index.get_level_values("row_identifier"),"timestamp":diff.index.get_level_values("timestamp"),"forecast_origin":diff.index.get_level_values("forecast_origin"),"forecast_hour_index":diff.index.get_level_values("forecast_hour_index"),"actual":diff.index.get_level_values("actual"),"baseline_method":method,"baseline_absolute_error":baseline_error.to_numpy(),"random_forest_absolute_error":rf_error.to_numpy(),"paired_error_difference":diff.to_numpy()})
        pair_rows.append(pair)
        vals=diff.to_numpy(); summaries.append({"baseline_method":method,"comparison_method":RF,"n_samples":len(vals),"mean_paired_error_difference":float(np.mean(vals)),"median_paired_error_difference":float(np.median(vals)),"p25":float(np.quantile(vals,.25,method="linear")),"p75":float(np.quantile(vals,.75,method="linear")),"p90":float(np.quantile(vals,.90,method="linear")),"minimum":float(vals.min()),"maximum":float(vals.max()),"baseline_mae_minus_rf_mae":float(baseline_error.mean()-rf_error.mean()),"mean_difference_mae_identity_status":"PASS" if np.isclose(np.mean(vals),baseline_error.mean()-rf_error.mean(),rtol=METRIC_RTOL,atol=METRIC_ATOL) else "FAIL"})
        win=int((vals>DIRECTION_TOLERANCE).sum()); loss=int((vals< -DIRECTION_TOLERANCE).sum()); tie=len(vals)-win-loss
        wtl.append({"baseline_method":method,"comparison_method":RF,"n_samples":len(vals),"win_count":win,"tie_count":tie,"loss_count":loss,"win_percentage":win/len(vals)*100,"tie_percentage":tie/len(vals)*100,"loss_percentage":loss/len(vals)*100,"absolute_tolerance":DIRECTION_TOLERANCE,"relative_tolerance":RTOL,"count_reconciliation":"PASS" if win+tie+loss==len(vals) else "FAIL","win_rate_is_accuracy":False})
    return {"paired_baseline_error_records.csv":pd.concat(pair_rows,ignore_index=True),"paired_baseline_error_summary.csv":pd.DataFrame(summaries),"baseline_win_tie_loss.csv":pd.DataFrame(wtl)}


def _extreme_tables(records: pd.DataFrame) -> dict[str,pd.DataFrame]:
    rf=records[records.method_id.eq(RF)].copy()
    sort_cols=["absolute_error","timestamp","row_identifier"]
    absolute=rf.sort_values(sort_cols,ascending=[False,True,True],kind="mergesort").head(20).copy()
    under=rf[rf.residual>DIRECTION_TOLERANCE].sort_values(["residual","timestamp","row_identifier"],ascending=[False,True,True],kind="mergesort").head(20).copy()
    over=rf[rf.residual< -DIRECTION_TOLERANCE].sort_values(["residual","timestamp","row_identifier"],ascending=[True,True,True],kind="mergesort").head(20).copy()
    fields=["method_id","row_identifier","timestamp","forecast_origin","forecast_hour_index","actual","raw_prediction","clipped_prediction","residual","absolute_error","squared_error","prediction_direction"]
    for frame in (absolute,under,over): frame.insert(0,"rank",np.arange(1,len(frame)+1))
    abs_share=float(rf.absolute_error.sum()); sq_share=float(rf.squared_error.sum()); n=len(rf)
    concentration=[]
    for label,count in [("top20",min(20,n)),("top1pct",math.ceil(n*.01)),("top5pct",math.ceil(n*.05)),("top10pct",math.ceil(n*.10))]:
        top=rf.sort_values(sort_cols,ascending=[False,True,True],kind="mergesort").head(count)
        concentration.append({"method_id":RF,"group":label,"fraction":None if label=="top20" else float(label[3:-3])/100 if label in ("top1pct","top5pct","top10pct") else None,"selected_rows":len(top),"selection_rule":"fixed 20" if label=="top20" else "ceil(n*p)","n_samples":n,"absolute_error_sum":float(top.absolute_error.sum()),"total_absolute_error":abs_share,"absolute_error_share_pct":float(top.absolute_error.sum()/abs_share*100) if abs_share else None,"squared_error_sum":float(top.squared_error.sum()),"total_squared_error":sq_share,"squared_error_share_pct":float(top.squared_error.sum()/sq_share*100) if sq_share else None,"ranking":"absolute_error descending, timestamp ascending, row_identifier ascending"})
    # fix fraction values explicitly to avoid parsing labels as a source of truth
    for row in concentration:
        row["fraction"]={"top1pct":.01,"top5pct":.05,"top10pct":.10}.get(row["group"])
    return {"top20_absolute_errors.csv":absolute[["rank",*fields]].copy(),"top20_underpredictions.csv":under[["rank",*fields]].copy(),"top20_overpredictions.csv":over[["rank",*fields]].copy(),"error_concentration_summary.csv":pd.DataFrame(concentration)}


def _plot_figures(records: pd.DataFrame, tables: dict[str,pd.DataFrame], out: Path) -> list[dict[str,Any]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    figdir=out/"figures"; figdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":"white","axes.facecolor":"white","axes.grid":True,"grid.alpha":.22})
    method_labels={"global_mean":"Global Mean","hourly_mean":"Hourly Mean","hour_workingday_mean":"Hour × Workingday Mean","random_forest_reference":"Random Forest Reference"}
    specs=[]
    def save(fid,title,draw,xlabel,ylabel):
        fig,ax=plt.subplots(figsize=(11,6.5),layout="constrained"); draw(fig,ax); ax.set_title(title,fontsize=14); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); path=figdir/f"{fid}.png"; fig.savefig(path,dpi=300,facecolor="white"); plt.close(fig)
        from PIL import Image
        with Image.open(path) as im: width,height=im.size; dpi=im.info.get("dpi",(None,None))[0]
        specs.append({"figure_id":fid,"figure_title":title,"file_path":path.relative_to(ROOT).as_posix(),"source_artifact":"residual_analysis_records.csv and derived summary tables","status":"new","width":width,"height":height,"dpi":round(float(dpi or 0)),"file_size_bytes":path.stat().st_size,"sha256":_sha256(path),"visual_review_status":"PENDING"})
    colors={m:c for m,c in zip(METHODS,plt.cm.tab10.colors)}
    def f1(fig,ax):
        for m in METHODS: ax.hist(records.loc[records.method_id==m,"residual"],bins=45,density=True,histtype="step",linewidth=1.8,label=method_labels[m],color=colors[m])
        ax.axvline(0,color="black",lw=1); ax.legend(fontsize=8)
    save("01_residual_histogram","Phân phối residual theo phương pháp",f1,"Residual (lượt/giờ; actual − clipped prediction)","Mật độ")
    def f2(fig,ax):
        ax.boxplot([records.loc[records.method_id==m,"residual"] for m in METHODS],tick_labels=[method_labels[m] for m in METHODS],showfliers=False); ax.axhline(0,color="black",lw=1); ax.tick_params(axis="x",rotation=12)
    save("02_residual_boxplot","Độ phân tán residual theo phương pháp",f2,"Phương pháp","Residual (lượt/giờ)")
    def f3(fig,ax):
        for m in METHODS: ax.hist(records.loc[records.method_id==m,"absolute_error"],bins=45,density=True,histtype="step",linewidth=1.8,label=method_labels[m],color=colors[m])
        ax.legend(fontsize=8)
    save("03_absolute_error_histogram","Phân phối absolute error theo phương pháp",f3,"Absolute error (lượt/giờ)","Mật độ")
    def f4(fig,ax):
        ax.boxplot([records.loc[records.method_id==m,"absolute_error"] for m in METHODS],tick_labels=[method_labels[m] for m in METHODS],showfliers=False); ax.tick_params(axis="x",rotation=12)
    save("04_absolute_error_boxplot","Độ phân tán absolute error theo phương pháp",f4,"Phương pháp","Absolute error (lượt/giờ)")
    rf=records[records.method_id==RF]
    def f5(fig,ax):
        ax.scatter(rf.actual,rf.clipped_prediction,s=9,alpha=.28); lo=min(rf.actual.min(),rf.clipped_prediction.min()); hi=max(rf.actual.max(),rf.clipped_prediction.max()); ax.plot([lo,hi],[lo,hi],color="red",linestyle="--",label="y=x"); ax.legend()
    save("05_actual_vs_predicted","Random Forest Reference: actual và prediction",f5,"Actual (lượt/giờ)","Clipped prediction (lượt/giờ)")
    def f6(fig,ax): ax.scatter(rf.clipped_prediction,rf.residual,s=9,alpha=.28); ax.axhline(0,color="red",linestyle="--")
    save("06_residual_vs_predicted","Random Forest Reference: residual theo prediction",f6,"Clipped prediction (lượt/giờ)","Residual (lượt/giờ)")
    def f7(fig,ax): ax.scatter(rf.actual,rf.residual,s=9,alpha=.28); ax.axhline(0,color="red",linestyle="--")
    save("07_residual_vs_actual","Random Forest Reference: residual theo actual",f7,"Actual (lượt/giờ)","Residual (lượt/giờ)")
    def f8(fig,ax):
        for m in METHODS:
            v=np.sort(records.loc[records.method_id==m,"absolute_error"].to_numpy()); ax.step(v,np.arange(1,len(v)+1)/len(v),where="post",label=method_labels[m],color=colors[m])
        ax.set_ylim(0,1); ax.legend(fontsize=8)
    save("08_absolute_error_ecdf","ECDF absolute error trên các giờ quan sát",f8,"Absolute error (lượt/giờ)","Tỷ lệ quan sát có sai số ≤ x")
    qdf=tables["absolute_error_quantiles.csv"]
    def f9(fig,ax):
        for m in METHODS:
            d=qdf[qdf.method_id==m].sort_values("percentile"); ax.plot(np.arange(len(d)),d.value,marker="o",label=method_labels[m],color=colors[m])
        percentiles=sorted(qdf.percentile.unique().tolist())
        ax.set_xticks(np.arange(len(percentiles)),[str(value) for value in percentiles]); ax.set_xlabel("Mốc phân vị (%) — các mốc cách đều"); ax.legend(fontsize=8)
    save("09_error_quantile_comparison","Phân vị absolute error theo phương pháp",f9,"Mốc phân vị (%) — các mốc cách đều","Absolute error (lượt/giờ)")
    ddf=tables["prediction_direction_summary.csv"]
    def f10(fig,ax):
        x=np.arange(len(METHODS)); width=.24
        for j,(col,label,color) in enumerate([("underprediction_rate","Dự đoán thiếu","#d95f02"),("near_exact_rate","Gần khớp","#7570b3"),("overprediction_rate","Dự đoán thừa","#1b9e77")]): ax.bar(x+(j-1)*width,ddf.set_index("method_id").loc[list(METHODS),col]*100,width,label=label,color=color)
        ax.set_xticks(x, [method_labels[m] for m in METHODS],rotation=12); ax.legend(fontsize=8)
    save("10_prediction_direction","Tỷ lệ hướng sai số theo phương pháp",f10,"Phương pháp","Tỷ lệ (%)")
    for fid,title,top,colname,mag in [
        ("11_top20_absolute_errors","Top 20 absolute errors — Random Forest Reference",tables["top20_absolute_errors.csv"],"absolute_error",False),
        ("12_top20_underpredictions","Top 20 underpredictions — Random Forest Reference",tables["top20_underpredictions.csv"],"residual",False),
        ("13_top20_overpredictions","Top 20 overpredictions — Random Forest Reference",tables["top20_overpredictions.csv"],"residual",True)]:
        def draw(fig,ax,top=top,colname=colname,mag=mag):
            vals=top[colname].abs() if mag else top[colname]; ax.bar(top["rank"],vals,color="#4472c4"); ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.set_xticks(top["rank"]); ax.tick_params(axis="x",rotation=0); ax.set_xlabel("Thứ hạng (dòng quan sát được)");
            for x,v in zip(top["rank"],vals): ax.annotate(f"{v:.0f}",(x,v),xytext=(0,3),textcoords="offset points",ha="center",fontsize=7)
        save(fid,title,draw,"Rank theo quy tắc đã xác nhận","Sai số (lượt/giờ)")
    pair=tables["paired_baseline_error_records.csv"]
    def f14(fig,ax):
        labels=[method_labels[m] for m in METHODS if m!=RF]; vals=[pair.loc[pair.baseline_method==m,"paired_error_difference"] for m in METHODS if m!=RF]; ax.boxplot(vals,tick_labels=labels,showfliers=False); ax.axhline(0,color="red",linestyle="--"); ax.tick_params(axis="x",rotation=12)
    save("14_paired_error_difference","Chênh lệch absolute error ghép cặp (baseline − RF)",f14,"Baseline","Chênh lệch sai số (lượt/giờ)")
    win=tables["baseline_win_tie_loss.csv"]
    def f15(fig,ax):
        x=np.arange(len(win)); bottom=np.zeros(len(win))
        for col,label,color in [("win_percentage","RF sai số thấp hơn","#1b9e77"),("tie_percentage","Hòa trong tolerance","#7570b3"),("loss_percentage","RF sai số cao hơn","#d95f02")]:
            ax.bar(x,win[col],bottom=bottom,label=label,color=color); bottom+=win[col].to_numpy()
        ax.set_xticks(x,[method_labels[m] for m in win.baseline_method],rotation=12); ax.set_ylim(0,100); ax.legend(fontsize=8)
    save("15_baseline_win_tie_loss","So sánh ghép cặp với baseline",f15,"Baseline","Tỷ lệ số giờ (%)")
    return specs


def _make_observations(tables: dict[str,pd.DataFrame], figures: list[dict[str,Any]]) -> pd.DataFrame:
    rows=[]
    ext=tables["extended_error_metrics.csv"].set_index("method_id")
    for method in METHODS:
        for metric in ("bias","underprediction_rate","overprediction_rate","near_exact_rate","mae","rmse","r2","median_absolute_error","wape"):
            rows.append({"observation_id":f"OBS-{method}-{metric}","analysis_question":f"Mô tả {metric} của {method}","source_artifact":"extended_error_metrics.csv","figure_id":"10_prediction_direction" if "rate" in metric else "09_error_quantile_comparison" if metric in ("mae","rmse","r2") else "residual_analysis_records.csv","evidence_metric":metric,"evidence_value":ext.loc[method,metric],"technical_observation":f"{metric}={ext.loc[method,metric]}","limitation":"Mô tả hậu nghiệm trên giờ Test quan sát; không dùng để mở lại lựa chọn mô hình.","student_interpretation":"","student_reviewer":"","academic_review_status":"PENDING"})
    pairs=tables["paired_baseline_error_summary.csv"]
    for row in pairs.to_dict("records"):
        rows.append({"observation_id":f"OBS-paired-{row['baseline_method']}","analysis_question":"Mô tả paired error difference so với baseline","source_artifact":"paired_baseline_error_summary.csv","figure_id":"14_paired_error_difference","evidence_metric":"mean_paired_error_difference","evidence_value":row["mean_paired_error_difference"],"technical_observation":f"win/tie/loss counts verified for {row['baseline_method']}","limitation":"Giờ có phụ thuộc thời gian; không diễn giải như significance test.","student_interpretation":"","student_reviewer":"","academic_review_status":"PENDING"})
    for row in tables["error_concentration_summary.csv"].to_dict("records"):
        rows.append({"observation_id":f"OBS-concentration-{row['group']}","analysis_question":"Mô tả phần sai số đóng góp bởi nhóm xếp hạng cao","source_artifact":"error_concentration_summary.csv","figure_id":"11_top20_absolute_errors","evidence_metric":"absolute_error_share_pct","evidence_value":row["absolute_error_share_pct"],"technical_observation":f"selected_rows={row['selected_rows']} theo quy tắc đã xác nhận","limitation":"Sai số lớn không tự giải thích nguyên nhân.","student_interpretation":"","student_reviewer":"","academic_review_status":"PENDING"})
    return pd.DataFrame(rows)


def _notebook(out: Path, report: dict[str,Any]) -> Path:
    import nbformat as nbf
    nb=nbf.v4.new_notebook(); nb.metadata={"kernelspec":{"display_name":"Python (.venv)","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.13"}}
    cells=[
        nbf.v4.new_markdown_cell("# Bước 8B — Residual analysis và extreme error cases\n\nNotebook này chỉ đọc các bảng đã tạo từ actual và frozen predictions được xác nhận. Không fit, predict, nạp model hoặc truy cập dataset nguồn. Phần diễn giải học thuật do nhóm bổ sung."),
        nbf.v4.new_markdown_cell("## Phạm vi và phương pháp\nFinal model: Random Forest Reference đã khóa. Baseline đối chứng: Global Mean, Hourly Mean và Hour × Workingday Mean. Residual = actual − clipped prediction. Phân tích mô tả hậu nghiệm; không mở lại lựa chọn mô hình/Test."),
        nbf.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display\nOUT = Path('../outputs/error_analysis/residual')\nreport = pd.read_json(OUT / 'residual_analysis_report.json', typ='series')\nprint('Observed identities:', report['test_membership']['rows'], '| Methods:', report['method_count'])"),
        nbf.v4.new_markdown_cell("## Extended error metrics"),
        nbf.v4.new_code_cell("metrics = pd.read_csv(OUT / 'extended_error_metrics.csv')\ndisplay(metrics[['method_id','n_samples','mae','rmse','r2','bias','median_absolute_error','wape','underprediction_rate','overprediction_rate','near_exact_rate']])"),
        nbf.v4.new_markdown_cell("## Sai số và phân vị"),
        nbf.v4.new_code_cell("display(pd.read_csv(OUT / 'absolute_error_quantiles.csv').query(\"method_id == 'random_forest_reference'\"))\ndisplay(pd.read_csv(OUT / 'absolute_error_coverage.csv').query(\"method_id == 'random_forest_reference'\"))"),
        nbf.v4.new_markdown_cell("## Các trường hợp cực trị"),
        nbf.v4.new_code_cell("display(pd.read_csv(OUT / 'top20_absolute_errors.csv').head(5))\ndisplay(pd.read_csv(OUT / 'top20_underpredictions.csv').head(5))\ndisplay(pd.read_csv(OUT / 'top20_overpredictions.csv').head(5))"),
        nbf.v4.new_markdown_cell("## So sánh ghép cặp"),
        nbf.v4.new_code_cell("display(pd.read_csv(OUT / 'paired_baseline_error_summary.csv'))\ndisplay(pd.read_csv(OUT / 'baseline_win_tie_loss.csv'))"),
        nbf.v4.new_markdown_cell("## Biểu đồ đã lưu"),
        nbf.v4.new_code_cell("from IPython.display import Image, display\nfor path in sorted((OUT / 'figures').glob('*.png')):\n    print(path.name)\n    display(Image(filename=str(path)))"),
        nbf.v4.new_markdown_cell("## Technical observations và giới hạn\nObservation register chỉ ghi số liệu/bằng chứng. Nhóm cần tự bổ sung interpretation và reviewer. 40 giờ thiếu không được nội suy; kết quả Test là post-hoc và không dùng để tối ưu cấu hình."),
        nbf.v4.new_code_cell("obs = pd.read_csv(OUT / 'residual_analysis_observations.csv')\ndisplay(obs[['observation_id','evidence_metric','evidence_value','student_interpretation','academic_review_status']].head(12))\nprint('Notebook reads reporting artifacts only; no model or source dataset is loaded.')")]
    nb.cells=cells; path=ROOT/'notebooks/08_error_analysis.ipynb'; path.parent.mkdir(parents=True,exist_ok=True); nbf.write(nb,path); return path


def run_analysis(root: Path = ROOT) -> dict[str,Any]:
    check=preflight(root)
    if not check["authorized"]: raise ResidualAnalysisError(f"Preflight blocked: {check['blocking_failures']}")
    out=root/OUT; out.mkdir(parents=True,exist_ok=True)
    actuals=pd.read_csv(root/ACTUALS,dtype={"row_identifier":"string"})
    predictions=pd.read_csv(root/PREDICTIONS,dtype={"row_identifier":"string"})
    eval_report=_json_read(root/EVALUATION_REPORT); membership=eval_report["test_membership"]
    records=prepare_records(actuals,predictions,membership=membership)
    saved_metrics=_metric_rows_from_saved(root)
    tables=_make_tables(records,saved_metrics)
    tables.update(_comparison_tables(records)); tables.update(_extreme_tables(records))
    # Direction and alignment assertions are derived from the complete shared Test identity set.
    direction=tables["prediction_direction_summary.csv"]
    direction["count_reconciliation"]=(direction.underprediction_count+direction.overprediction_count+direction.near_exact_count==direction.n_samples).map({True:"PASS",False:"FAIL"})
    tables["prediction_direction_summary.csv"]=direction
    wtl=tables["baseline_win_tie_loss.csv"]
    if not wtl.count_reconciliation.eq("PASS").all(): raise ResidualAnalysisError("Win/tie/loss counts do not reconcile")
    canonical=tables["canonical_metric_verification.csv"]
    max_metric_diff=float(canonical.max_absolute_difference.max())
    # Add derived error columns to an export; original frozen files remain untouched.
    tables["residual_analysis_records.csv"]=records.copy()
    figures=_plot_figures(records,tables,out)
    observations=_make_observations(tables,figures)
    tables["residual_analysis_observations.csv"]=observations
    # CSV files use full precision; missing values are represented as empty fields.
    for name,frame in tables.items():
        frame.to_csv(out/name,index=False,encoding="utf-8-sig",float_format="%.17g")
    # Figure manifest written after figures exist; visual review is a separate QA status.
    pd.DataFrame(figures).to_csv(out/"residual_analysis_figure_manifest.csv",index=False,encoding="utf-8-sig")
    stats=tables["extended_error_metrics.csv"].to_dict("records")
    warnings=[]
    if len(actuals)!=int(membership["rows"]): warnings.append("membership row count mismatch")
    if max_metric_diff>max(METRIC_ATOL,METRIC_RTOL): warnings.append("canonical metric recomputation mismatch")
    report={
        "step":"8B","technical_analysis_complete":not warnings,"protocol_confirmation":"CONFIRMED","confirmation_fingerprint":check["confirmation_fingerprint"],
        "authorization_scope":"saved canonical evaluation artifacts only","saved_evaluation_artifact_access_authorized":True,"research_dataset_access_authorized":False,
        "selected_method_id":RF,"configuration_fingerprint":check["configuration_fingerprint"],"preprocessing_fingerprint":check["preprocessing_fingerprint"],
        "dataset_fingerprint":check["dataset_fingerprint"],"test_membership":membership,"method_count":len(METHODS),"methods":list(METHODS),
        "prediction_identity_count":int(len(records)),"unique_test_rows":int(actuals.row_identifier.nunique()),"all_methods_same_membership":True,
        "extended_metrics":stats,"maximum_canonical_metric_difference":max_metric_diff,"canonical_metric_mismatch_count":int((canonical.status!="PASS").sum()),
        "direction_tolerances":{"absolute":DIRECTION_TOLERANCE,"relative":RTOL},"quantile_interpolation":"linear","residual_std_ddof":0,
        "error_coverage_thresholds":[25,50,100,150,200,300],"error_concentration_rule":"ceil(n*p), deterministic absolute-error ranking",
        "baseline_comparison":tables["paired_baseline_error_summary.csv"].to_dict("records"),"win_tie_loss":wtl.to_dict("records"),
        "clipping_diagnostics":tables["clipping_diagnostics.csv"].to_dict("records"),"top_case_counts":{"absolute":len(tables['top20_absolute_errors.csv']),"under":len(tables['top20_underpredictions.csv']),"over":len(tables['top20_overpredictions.csv'])},
        "figures":figures,"figure_visual_review":"PENDING until images are opened and reviewed","notebook_path":"notebooks/08_error_analysis.ipynb",
        "research_fit_count":0,"research_predict_count":0,"source_dataset_access_count":0,"model_deserialized":False,
        "known_limitations":["Capital Bikeshare, Washington D.C., 2011–2012.","Only observed Test hours are analyzed; 40 naturally missing hours are not imputed.","Post-hoc descriptive analysis cannot reopen selection or tune the model.","Observed weather is not forecast weather.","Test hours are temporally dependent; no significance test is performed.","R², WAPE, win rate and near-exact rate are not accuracy.","Historical 7F SHA before-digest limitation and Gradient Boosting temporary-log provenance remain inherited nonblocking items."],
        "academic_acceptance":False,"operational_readiness":False,"blocking_warnings":warnings,
    }
    (out/"residual_analysis_report.json").write_text(_strict_json(report),encoding="utf-8")
    execution={"step":"8B","research_fit_calls":0,"research_predict_calls":0,"refit_calls":0,"tuning_runs":0,"dataset_source_parses":0,"saved_actual_artifact_rows_read":int(len(actuals)),"saved_frozen_prediction_rows_read":int(len(predictions)),"actuals_sha256":check["source_sha256"][ACTUALS.as_posix()],"predictions_sha256":check["source_sha256"][PREDICTIONS.as_posix()],"confirmation_fingerprint":check["confirmation_fingerprint"],"authorization_scope":"canonical saved artifacts only","analysis_run_count":1}
    (out/"residual_analysis_execution_log.json").write_text(_strict_json(execution),encoding="utf-8")
    notebook=_notebook(out,report)
    # Output manifest intentionally excludes itself to avoid a checksum cycle.
    artifact_paths=[p for p in out.rglob("*") if p.is_file() and p.name!="residual_analysis_artifact_manifest.csv"]+[notebook]
    manifest=[]
    for p in sorted(set(artifact_paths)):
        manifest.append({"relative_path":p.relative_to(root).as_posix(),"size_bytes":p.stat().st_size,"sha256":_sha256(p),"artifact_type":p.suffix.lstrip("."),"verification_status":"created; verify in acceptance"})
    pd.DataFrame(manifest).to_csv(out/"residual_analysis_artifact_manifest.csv",index=False,encoding="utf-8-sig")
    return report


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--run-analysis",action="store_true")
    parser.add_argument("--verify-analysis",action="store_true")
    args=parser.parse_args()
    if args.run_analysis:
        result=run_analysis(); print(f"Step 8B analysis generated for {result['prediction_identity_count']} frozen method-row records")
    elif args.preflight:
        result=preflight(); print(json.dumps({"authorized":result["authorized"],"checks":result["checks"]},ensure_ascii=False,indent=2))
        return 0 if result["authorized"] else 2
    elif args.verify_analysis:
        p=ROOT/OUT/"residual_analysis_report.json"
        report=_json_read(p)
        print(f"Analysis report present; records={report.get('prediction_identity_count')}; warnings={len(report.get('blocking_warnings',[]))}")
    else:
        print("Residual analysis module ready. Use --preflight or --run-analysis; no fit/predict code path is provided.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
