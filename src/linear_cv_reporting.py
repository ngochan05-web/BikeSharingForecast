"""Artifact-only reporting for the completed Linear Regression temporal CV.

This module reads saved 7C.2 outputs. It never loads research data or fits/predicts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.metrics import calculate_mae_improvement, calculate_regression_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cross_validation/linear_regression"
BASE = ROOT / "outputs/cross_validation/baselines"
SOURCE_FILES = [
    "linear_cv_fold_metrics.csv", "linear_cv_summary_metrics.csv", "linear_cv_oof_predictions.csv",
    "linear_cv_prediction_diagnostics.csv", "linear_cv_preprocessing_diagnostics.csv",
    "linear_cv_encoder_categories.csv", "linear_cv_unknown_category_diagnostics.csv",
    "linear_cv_scaler_statistics.csv", "linear_cv_transformed_feature_names.csv",
    "linear_cv_baseline_comparison.csv", "linear_cv_target_assessment.csv", "linear_cv_coefficients.csv",
    "linear_cv_training_diagnostics.csv", "linear_cv_integrity_checks.csv", "linear_cv_execution_log.json",
    "linear_cv_training_report.json", "step7c3_handoff.json",
]
FIGURES = [
    "01_mean_fold_mae_comparison.png", "02_fold_mae_comparison.png", "03_raw_vs_clipped_mae.png",
    "04_fold_rmse_and_r2.png", "05_mae_stability.png", "06_oof_actual_vs_predicted.png",
    "07_oof_time_series.png", "08_oof_residual_distribution.png", "09_negative_prediction_rate.png",
    "10_transformed_feature_dimensions.png", "11_unknown_category_diagnostics.png",
    "12_coefficient_stability.png",
]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.facecolor": "white", "figure.facecolor": "white"})


def _strict_json(path: Path) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError(f"Non-finite JSON constant {value} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    def convert(value: Any) -> Any:
        if isinstance(value, (np.integer,)): return int(value)
        if isinstance(value, (np.floating,)): return float(value)
        if isinstance(value, (np.bool_,)): return bool(value)
        if isinstance(value, (pd.Timestamp,)): return value.isoformat(sep=" ")
        raise TypeError(f"Cannot serialize {type(value).__name__}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=convert) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv(name: str, directory: Path = OUT) -> pd.DataFrame:
    p = directory / name
    if not p.is_file() or p.stat().st_size == 0:
        raise ValueError(f"Required artifact missing or empty: {p}")
    return pd.read_csv(p)


def _numeric(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    val = float(value)
    return val if np.isfinite(val) else None


def _metric(actual: pd.Series, prediction: pd.Series) -> dict[str, Any]:
    return calculate_regression_metrics(actual.to_numpy(dtype=float), prediction.to_numpy(dtype=float))


def validate_saved_predictions(frame: pd.DataFrame) -> None:
    """Validate saved OOF rows without fitting or predicting an estimator."""
    required = {"timestamp", "fold_id", "actual", "raw_prediction", "clipped_prediction"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Saved OOF schema is missing: {sorted(required - set(frame.columns))}")
    if frame["timestamp"].duplicated().any():
        raise ValueError("OOF timestamps must be unique")
    values = frame[["actual", "raw_prediction", "clipped_prediction"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("OOF predictions and actuals must be finite")
    if not np.allclose(frame["clipped_prediction"], np.maximum(frame["raw_prediction"], 0), rtol=0, atol=1e-12):
        raise ValueError("Clipped predictions must equal max(0, raw)")


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.text(0.01, 0.008, "Source: saved 7C.2 temporal CV artifacts; outer-train OOF only", fontsize=7, color="#555555")
    fig.savefig(OUT / "figures" / name, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _source_inventory() -> list[dict[str, Any]]:
    result = []
    for name in SOURCE_FILES:
        path = OUT / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Source artifact missing or empty: {name}")
        result.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"), "size_bytes": path.stat().st_size, "sha256": _sha(path)})
    handoff = _strict_json(OUT / "step7c3_handoff.json")
    expected = {item["path"].split("/")[-1]: item["sha256"].lower() for item in handoff.get("artifact_inventory", [])}
    for item in result:
        short = item["path"].split("/")[-1]
        if short in expected and item["sha256"].lower() != expected[short]:
            raise ValueError(f"7C.2 source checksum mismatch: {short}")
    if handoff.get("ready_for_7c3_reporting") is not True or handoff.get("fit_again_needed_for_reporting") is not False:
        raise ValueError("7C.2 handoff does not permit artifact-only reporting")
    return result


def _notebook_evidence() -> dict[str, Any]:
    notebook = ROOT / "notebooks/06_cross_validation_and_tuning.ipynb"
    snapshot = ROOT / "outputs/verification/linear_cv_7c3_notebook_sources_before.json"
    if not notebook.is_file() or not snapshot.is_file():
        return {"status": "PENDING", "reason": "Notebook or pre-edit source snapshot is missing"}
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    before = _strict_json(snapshot)
    cells = nb.get("cells", [])
    old = cells[:before["cell_count"]]
    actual = []
    errors = []
    for i, cell in enumerate(old):
        source = "".join(cell.get("source", []))
        actual.append({"index": i, "cell_type": cell.get("cell_type"), "source_sha256": hashlib.sha256(source.encode()).hexdigest()})
    for i, cell in enumerate(cells):
        errors.extend({"cell": i, "ename": out.get("ename"), "evalue": out.get("evalue")} for out in cell.get("outputs", []) if out.get("output_type") == "error")
    codes = [cell for cell in cells if cell.get("cell_type") == "code"]
    executed = sum(cell.get("execution_count") is not None for cell in codes)
    preserved = actual == [{k: rec[k] for k in ("index", "cell_type", "source_sha256")} for rec in before["cells"]]
    return {"status": "PASS" if preserved and not errors and executed == len(codes) else "FAIL", "code_cells": len(codes), "executed_code_cells": executed, "error_outputs": errors, "old_cell_source_preserved": preserved, "old_cell_count": before["cell_count"], "total_cells": len(cells)}


def _build_tables(oof: pd.DataFrame, folds: pd.DataFrame, summary: pd.DataFrame,
                  baseline_summary: pd.DataFrame, prep: pd.DataFrame, unknown: pd.DataFrame,
                  coeff: pd.DataFrame, names: pd.DataFrame) -> dict[str, pd.DataFrame]:
    oof = oof.copy()
    oof["timestamp"] = pd.to_datetime(oof["timestamp"], errors="raise")
    for col in ["actual", "raw_prediction", "clipped_prediction", "global_mean_prediction", "hourly_mean_prediction", "hour_workingday_mean_prediction"]:
        oof[col] = pd.to_numeric(oof[col], errors="raise")
    if len(oof) != 5251 or oof.timestamp.duplicated().any():
        raise ValueError("OOF predictions must contain 5,251 unique observed timestamps")
    validate_saved_predictions(oof)

    # Align the baseline CV rows to the exact saved OOF timestamp/actual pairs.
    base_oof = _csv("baseline_cv_oof_predictions.csv", BASE)
    base_oof["timestamp"] = pd.to_datetime(base_oof.timestamp, errors="raise")
    if len(base_oof) != 15753 or base_oof.duplicated(["method", "timestamp"]).any():
        raise ValueError("Baseline OOF inventory is inconsistent")
    pivot = base_oof.pivot(index="timestamp", columns="method", values="actual")
    if not pivot.index.sort_values().equals(pd.Index(oof.timestamp).sort_values()):
        raise ValueError("Baseline and Linear Regression OOF timestamps differ")
    for c in pivot.columns:
        if not np.array_equal(pivot[c].reindex(oof.timestamp).to_numpy(), oof.actual.to_numpy()):
            raise ValueError(f"Actual alignment differs for baseline {c}")
    baseline_recomputed = {}
    baseline_artifact_map = {"global_mean": "Global Mean", "hourly_mean": "Hourly Mean", "hour_workingday_mean": "Hour × Workingday Mean"}
    for method, display in baseline_artifact_map.items():
        part = base_oof.loc[base_oof.method.eq(method)].copy()
        if len(part) != len(oof) or part.timestamp.duplicated().any():
            raise ValueError(f"Invalid OOF rows for baseline method {method}")
        part = part.set_index("timestamp").reindex(oof.timestamp)
        if not np.array_equal(part.actual.to_numpy(dtype=float), oof.actual.to_numpy(dtype=float)):
            raise ValueError(f"Baseline actual alignment differs for {method}")
        pooled = _metric(part.actual, part.prediction)
        by_fold = {}
        for fid, group in part.groupby("fold_id", sort=True):
            by_fold[fid] = _metric(group.actual, group.prediction)
        saved = baseline_summary.loc[baseline_summary.method.eq(method)].iloc[0]
        for key, value in [("pooled_oof_mae", pooled["mae"]), ("pooled_oof_rmse", pooled["rmse"]), ("pooled_oof_r2", pooled["r2"])]:
            if not np.isclose(float(saved[key]), float(value), rtol=1e-10, atol=1e-10):
                raise ValueError(f"Baseline {method} {key} does not recompute from saved OOF predictions")
        for metric in ("mae", "rmse", "r2"):
            vals = np.asarray([m[metric] for m in by_fold.values()], dtype=float)
            if not np.isclose(float(saved[f"mean_fold_{metric}"]), float(vals.mean()), rtol=1e-10, atol=1e-10):
                raise ValueError(f"Baseline {method} mean_fold_{metric} does not match fold OOF predictions")
        baseline_recomputed[display] = {"pooled": pooled, "folds": by_fold, "mean_fold_mae": float(np.mean([m["mae"] for m in by_fold.values()])), "std_fold_mae": float(np.std([m["mae"] for m in by_fold.values()], ddof=0)), "mean_fold_rmse": float(np.mean([m["rmse"] for m in by_fold.values()])), "mean_fold_r2": float(np.mean([m["r2"] for m in by_fold.values()])), "n_folds": len(by_fold), "n_samples": len(part)}

    methods = [
        ("Global Mean", "global_mean", "prediction", "global_mean_prediction"),
        ("Hourly Mean", "hourly_mean", "prediction", "hourly_mean_prediction"),
        ("Hour × Workingday Mean", "hour_workingday_mean", "prediction", "hour_workingday_mean_prediction"),
        ("Linear Regression Raw", "linear_regression", "raw", "raw_prediction"),
        ("Linear Regression Clipped", "linear_regression", "clipped", "clipped_prediction"),
    ]
    base_map = {"global_mean": "global_mean_prediction", "hourly_mean": "hourly_mean_prediction", "hour_workingday_mean": "hour_workingday_mean_prediction"}
    fold_rows = []
    pooled_metrics = {}
    method_fold_maes = {}
    for display, method, policy, col in methods:
        preds = oof[col]
        pooled_metrics[display] = _metric(oof.actual, preds)
        method_fold_maes[display] = []
        for fold_id, group in oof.groupby("fold_id", sort=True):
            met = _metric(group.actual, group[col])
            method_fold_maes[display].append((fold_id, met["mae"]))
            fold_rows.append({"method": display, "fold_id": fold_id, "prediction_policy": policy, **met})
    fold_eval = pd.DataFrame(fold_rows)
    summary_rows = []
    for display in [m[0] for m in methods]:
        if display in baseline_recomputed:
            src = baseline_recomputed[display]
            summary_rows.append({"method": display, "method_type": "baseline", "prediction_policy": "prediction (nonnegative baseline)", "n_folds": src["n_folds"], "total_oof_samples": src["n_samples"], "mean_fold_mae": src["mean_fold_mae"], "std_fold_mae": src["std_fold_mae"], "mean_fold_rmse": src["mean_fold_rmse"], "mean_fold_r2": src["mean_fold_r2"], "pooled_oof_mae": src["pooled"]["mae"], "pooled_oof_rmse": src["pooled"]["rmse"], "pooled_oof_r2": src["pooled"]["r2"]})
        else:
            policy = "raw" if display.endswith("Raw") else "clipped"
            src = summary.loc[summary.prediction_policy.eq(policy)].iloc[0]
            met = pooled_metrics[display]
            summary_rows.append({"method": display, "method_type": "diagnostic policy" if policy == "raw" else "model", "prediction_policy": policy, "n_folds": int(src.n_folds), "total_oof_samples": int(src.total_oof_samples), "mean_fold_mae": float(src.mean_fold_mae), "std_fold_mae": float(src.std_fold_mae), "mean_fold_rmse": float(src.mean_fold_rmse), "mean_fold_r2": float(src.mean_fold_r2), "pooled_oof_mae": met["mae"], "pooled_oof_rmse": met["rmse"], "pooled_oof_r2": met["r2"]})
    sm = pd.DataFrame(summary_rows)
    hourly = sm.loc[sm.method.eq("Hourly Mean")].iloc[0]
    strongest = sm.loc[sm.method.eq("Hour × Workingday Mean")].iloc[0]
    for _, row in sm.iterrows():
        sm.loc[sm.method.eq(row.method), "improvement_vs_hourly_mean_pct"] = calculate_mae_improvement(float(hourly.mean_fold_mae), float(row.mean_fold_mae))["improvement_pct"]
        sm.loc[sm.method.eq(row.method), "improvement_vs_strongest_baseline_pct"] = calculate_mae_improvement(float(strongest.mean_fold_mae), float(row.mean_fold_mae))["improvement_pct"]
    target = float(hourly.mean_fold_mae) * 0.8
    sm["target_achieved"] = sm.mean_fold_mae <= target
    sm["evaluation_scope"] = "retrospective outer-train temporal CV; observed fold-validation rows"

    prediction_diag = _csv("linear_cv_prediction_diagnostics.csv")
    fold_analysis = []
    for fold_id, group in oof.groupby("fold_id", sort=True):
        fm = {r.prediction_policy: r for r in folds.loc[folds.fold_id.eq(fold_id)].itertuples(index=False)}
        global_mae = _metric(group.actual, group.global_mean_prediction)["mae"]
        hourly_mae = _metric(group.actual, group.hourly_mean_prediction)["mae"]
        hw_mae = _metric(group.actual, group.hour_workingday_mean_prediction)["mae"]
        neg = int((group.raw_prediction < 0).sum())
        strongest_fold = min(global_mae, hourly_mae, hw_mae)
        fold_analysis.append({"fold_id": fold_id, "train_rows": int(fm["clipped"].train_rows), "validation_rows": len(group), "validation_start": group.timestamp.min(), "validation_end": group.timestamp.max(), "actual_mean": group.actual.mean(), "actual_median": group.actual.median(), "actual_std": group.actual.std(ddof=0), "actual_min": group.actual.min(), "actual_max": group.actual.max(), "raw_mae": fm["raw"].mae, "clipped_mae": fm["clipped"].mae, "clipped_rmse": fm["clipped"].rmse, "clipped_r2": fm["clipped"].r2, "global_mean_mae": global_mae, "hourly_mean_mae": hourly_mae, "hour_workingday_mean_mae": hw_mae, "improvement_vs_hourly_mean_pct": calculate_mae_improvement(hourly_mae, fm["clipped"].mae)["improvement_pct"], "improvement_vs_strongest_baseline_pct": calculate_mae_improvement(strongest_fold, fm["clipped"].mae)["improvement_pct"], "negative_prediction_count": neg, "negative_prediction_pct": neg / len(group) * 100})
    fa = pd.DataFrame(fold_analysis)
    clip_rows = []
    for scope, fid, group in [("fold", fid, g) for fid, g in oof.groupby("fold_id", sort=True)] + [("pooled_oof", "all", oof)]:
        raw = _metric(group.actual, group.raw_prediction); clipped = _metric(group.actual, group.clipped_prediction)
        neg = int((group.raw_prediction < 0).sum())
        clip_rows.append({"aggregation_scope": scope, "fold_id": fid, "n_samples": len(group), "negative_prediction_count": neg, "negative_prediction_pct": neg/len(group)*100, "changed_prediction_count": int((group.raw_prediction != group.clipped_prediction).sum()), "raw_mae": raw["mae"], "clipped_mae": clipped["mae"], "mae_reduction": raw["mae"]-clipped["mae"], "mae_reduction_pct": (raw["mae"]-clipped["mae"])/raw["mae"]*100 if raw["mae"] else None, "raw_rmse": raw["rmse"], "clipped_rmse": clipped["rmse"], "rmse_reduction": raw["rmse"]-clipped["rmse"], "raw_r2": raw["r2"], "clipped_r2": clipped["r2"], "r2_change": (clipped["r2"]-raw["r2"]) if raw["r2"] is not None and clipped["r2"] is not None else None})
    clipping = pd.DataFrame(clip_rows)
    stable = []
    for display, _, policy, col in methods:
        vals = pd.Series(dict(method_fold_maes[display]))
        stable.append({"method": display, "mean_fold_mae": vals.mean(), "population_std_mae": vals.std(ddof=0), "min_fold_mae": vals.min(), "max_fold_mae": vals.max(), "mae_range": vals.max()-vals.min(), "coefficient_of_variation": vals.std(ddof=0)/vals.mean() if vals.mean() else None, "best_fold_id": vals.idxmin(), "worst_fold_id": vals.idxmax(), "n_folds": len(vals), "spread_note": "population SD (ddof=0), not a confidence interval"})
    stability = pd.DataFrame(stable)

    residual_rows=[]
    for scope,fid,g in [("fold",fid,g) for fid,g in oof.groupby("fold_id",sort=True)]+[("pooled_oof","all",oof)]:
        for policy,col in [("raw","raw_prediction"),("clipped","clipped_prediction")]:
            residual=g.actual-g[col]
            residual_rows.append({"aggregation_scope":scope,"fold_id":fid,"prediction_policy":policy,"n_samples":len(g),"mean_residual":residual.mean(),"median_residual":residual.median(),"std_residual":residual.std(ddof=0),"min_residual":residual.min(),"max_residual":residual.max(),"residual_q1":residual.quantile(.25),"residual_q3":residual.quantile(.75),"mean_absolute_error":residual.abs().mean(),"underprediction_count":int((residual>0).sum()),"overprediction_count":int((residual<0).sum()),"exact_prediction_count":int((residual==0).sum())})
    residuals=pd.DataFrame(residual_rows)
    unknown_group=unknown.groupby("fold_id",sort=True).agg(total_unknown_category_occurrences=("unknown_category_count","sum"),unknown_row_feature_occurrences=("unknown_row_count","sum"),unknown_category_feature_count=("unknown_category_count",lambda x:int((x>0).sum()))).reset_index()
    ps=prep.merge(unknown_group,on="fold_id",how="left")
    ps=ps.rename(columns={"matrix_dtype":"matrix_dtype","engineered_feature_count":"engineered_feature_count"})
    ps["categorical_encoded_count"]=ps.transformed_feature_count-11
    ps["numerical_feature_count"]=8; ps["binary_feature_count"]=3
    ps["unique_validation_rows_with_unknown_category"]="unavailable from saved artifact without row-level category map"
    ps=ps.rename(columns={"transformed_feature_count":"transformed_feature_count","train_matrix_type":"matrix_type"})

    coeff=coeff.merge(names[["fold_id","transformed_feature_name","feature_group"]].drop_duplicates(),on=["fold_id","transformed_feature_name"],how="left",validate="one_to_one")
    crows=[]
    for feature,g in coeff.groupby("transformed_feature_name",sort=True):
        vals=g.coefficient.astype(float)
        pos=int((vals>0).sum()); neg=int((vals<0).sum()); zero=int((vals==0).sum()); n=len(vals)
        crows.append({"transformed_feature_name":feature,"feature_group":g.feature_group.dropna().iloc[0] if g.feature_group.notna().any() else "unknown","folds_present":n,"folds_missing":5-n,"mean_coefficient_when_present":vals.mean(),"mean_absolute_coefficient_when_present":vals.abs().mean(),"std_coefficient_when_present":vals.std(ddof=0),"min_coefficient":vals.min(),"max_coefficient":vals.max(),"positive_count":pos,"negative_count":neg,"zero_count":zero,"sign_consistency":max(pos,neg,zero)/n if n else None})
    cs=pd.DataFrame(crows)

    # Preserve any student-authored text from an earlier reporting run.
    topics=["Overall model results","Comparison with Global Mean","Comparison with Hourly Mean","Comparison with Hour × Workingday Mean","20% MAE target","Mean fold and pooled OOF MAE","Best fold","Worst fold","Fold stability","Negative predictions","Effect of clipping","OOF residuals","Transformed dimensions","Unknown categories","Coefficient stability","Retrospective evaluation limits"]
    base_metrics = {row.method: row for row in sm.loc[sm.method_type.eq("baseline")].itertuples(index=False)}
    evidence=[f"Clipped mean-fold MAE={float(sm.loc[sm.method.eq('Linear Regression Clipped'),'mean_fold_mae'].iloc[0]):.6f}; pooled OOF MAE={pooled_metrics['Linear Regression Clipped']['mae']:.6f}.",f"Global Mean mean-fold MAE={float(base_metrics['Global Mean'].mean_fold_mae):.6f}.",f"Hourly Mean mean-fold MAE={float(hourly.mean_fold_mae):.6f}.",f"Hour × Workingday Mean mean-fold MAE={float(strongest.mean_fold_mae):.6f}.",f"20% threshold={target:.6f}; achieved={bool(float(sm.loc[sm.method.eq('Linear Regression Clipped'),'mean_fold_mae'].iloc[0])<=target)}.","Both aggregations are reported separately; see summary metrics.",f"{fa.loc[fa.clipped_mae.idxmin(),'fold_id']} has the lowest clipped MAE.",f"{fa.loc[fa.clipped_mae.idxmax(),'fold_id']} has the highest clipped MAE.","Five expanding-window folds; train sections overlap, and SD is descriptive.",f"{int((oof.raw_prediction<0).sum())}/{len(oof)} raw predictions are negative.",f"Pooled raw MAE={pooled_metrics['Linear Regression Raw']['mae']:.6f}; clipped MAE={pooled_metrics['Linear Regression Clipped']['mae']:.6f}.","Residual is actual minus prediction; positive means underprediction.",f"Fold transformed widths: {', '.join(map(str,prep.transformed_feature_count.tolist()))}.","Unknown category occurrences are counted by feature; unique rows are unavailable.",f"{len(cs)} transformed feature names aligned across saved coefficients.","Retrospective scoring uses observed historical weather and an assumed zero label delay; operational availability is unverified."]
    obs_path=OUT/"linear_cv_observations.csv"
    previous=pd.read_csv(obs_path).set_index("observation_id") if obs_path.exists() else pd.DataFrame()
    obs=[]
    for i,(topic,ev) in enumerate(zip(topics,evidence),1):
        oid=f"LR-CV-{i:02d}"; old=previous.loc[oid] if len(previous) and oid in previous.index else {}
        obs.append({"observation_id":oid,"topic":topic,"evidence":ev,"evidence_source":"saved 7C.2 OOF/metrics/preprocessing artifacts","evaluation_scope":"retrospective outer-train temporal CV","interpretation_question":f"What does the evidence suggest about {topic.lower()}, and what alternative explanation or limitation should be considered?","caution":"Group interpretation required; evidence is descriptive and does not establish causality or final model choice.","student_observation":old.get("student_observation","") if hasattr(old,"get") else "","student_status":old.get("student_status","PENDING") if hasattr(old,"get") else "PENDING"})
    observations=pd.DataFrame(obs)
    return {"method":sm,"fold_analysis":fa,"clipping":clipping,"stability":stability,"residuals":residuals,"preprocessing":ps,"coefficient_stability":cs,"observations":observations,"fold_eval":fold_eval,"pooled_metrics":pooled_metrics,"oof":oof,"baseline_summary":baseline_summary,"baseline_recomputed":baseline_recomputed}


def _figures(t: dict[str,pd.DataFrame], folds: pd.DataFrame, summary: pd.DataFrame, diag: pd.DataFrame, unknown: pd.DataFrame) -> list[dict[str,Any]]:
    fdir=OUT/"figures"; fdir.mkdir(parents=True,exist_ok=True)
    scope="Retrospective CV • outer-train folds • observed validation hours"
    m=t["method"]; labels=m.method.tolist(); means=m.mean_fold_mae.to_numpy(float)
    fig,ax=plt.subplots(figsize=(10,5)); bars=ax.bar(labels,means,color=["#78909c","#4c78a8","#59a14f","#f28e2b","#e15759"]); target=float(m.loc[m.method.eq('Hourly Mean'),'mean_fold_mae'].iloc[0])*.8; ax.axhline(target,color="#b22222",ls="--",label="Hourly Mean 20% reduction target")
    for i,(bar,value) in enumerate(zip(bars,means)):
        if i==2 and abs(value-target)<max(means)*.03:
            ax.annotate(f"{value:.2f}",(bar.get_x()+bar.get_width()/2,value),xytext=(0,8),textcoords="offset points",ha="center",va="bottom",fontsize=8,color="#2f5d27",fontweight="bold")
        else:
            ax.annotate(f"{value:.2f}",(bar.get_x()+bar.get_width()/2,value),xytext=(0,3),textcoords="offset points",ha="center",va="bottom",fontsize=8)
    ax.set_ylabel("Mean fold MAE (rentals/hour)"); ax.set_title("Mean Fold MAE Comparison\n"+scope); ax.tick_params(axis="x",rotation=20); ax.legend(); _save(fig,FIGURES[0])
    fig,ax=plt.subplots(figsize=(10,5)); use=["Global Mean","Hourly Mean","Hour × Workingday Mean","Linear Regression Clipped"]
    for method in use:
        sub=t["fold_eval"].loc[t["fold_eval"].method.eq(method)].sort_values("fold_id"); ax.plot(sub.fold_id,sub.mae,marker="o",label=method)
    ax.set_ylabel("Validation MAE (rentals/hour)"); ax.set_title("Fold MAE Comparison\n"+scope); ax.legend(fontsize=8); _save(fig,FIGURES[1])
    raw=folds.loc[folds.prediction_policy.eq("raw")].sort_values("fold_id"); clip=folds.loc[folds.prediction_policy.eq("clipped")].sort_values("fold_id")
    fig,ax=plt.subplots(figsize=(8,5)); x=np.arange(len(raw)); ax.bar(x-.18,raw.mae,.36,label="Raw",color="#4c78a8"); ax.bar(x+.18,clip.mae,.36,label="Clipped",color="#f28e2b"); ax.set_xticks(x,raw.fold_id); ax.set_ylabel("MAE (rentals/hour)"); ax.set_title("Raw vs Clipped MAE\n"+scope); ax.legend();
    for j,(r,c) in enumerate(zip(raw.mae,clip.mae)): ax.annotate(f"reduction {(r-c)/r*100:.1f}%",(j+.18,c),xytext=(0,4),textcoords="offset points",ha="center",fontsize=7)
    _save(fig,FIGURES[2])
    fig,(a,b)=plt.subplots(2,1,figsize=(9,7),sharex=True); 
    for pol,c in [("raw","#4c78a8"),("clipped","#f28e2b")]:
        sub=folds[folds.prediction_policy.eq(pol)].sort_values("fold_id"); a.plot(sub.fold_id,sub.rmse,marker="o",label=f"Linear {pol}",color=c); b.plot(sub.fold_id,sub.r2,marker="o",label=f"Linear {pol}",color=c)
    for rawname,method in [("global_mean","Global"),("hourly_mean","Hourly"),("hour_workingday_mean","Hour x Workingday")]:
        grouped=t["oof"].groupby("fold_id",sort=True)
        metrics=[_metric(group.actual,group[rawname+"_prediction"]) for _,group in grouped]
        folds_order=sorted(grouped.groups)
        a.plot(folds_order,[m["rmse"] for m in metrics],marker=".",label=method)
        b.plot(folds_order,[m["r2"] for m in metrics],marker=".",label=method)
    a.set_ylabel("RMSE (rentals/hour)"); b.set_ylabel("R-squared"); b.set_xlabel("Fold"); a.legend(ncol=3,fontsize=7); b.legend(ncol=3,fontsize=7); a.set_title("Fold RMSE and R-squared\n"+scope); _save(fig,FIGURES[3])
    fig,ax=plt.subplots(figsize=(10,5)); ax.bar(labels,means,yerr=m.std_fold_mae.to_numpy(float),capsize=4,color=["#78909c","#4c78a8","#59a14f","#f28e2b","#e15759"]); ax.set_ylabel("Mean fold MAE ± population SD"); ax.set_title("MAE Stability (SD is not a confidence interval)\n"+scope); ax.tick_params(axis="x",rotation=20); _save(fig,FIGURES[4])
    o=t["oof"]; fig,ax=plt.subplots(figsize=(7,7)); sc=ax.scatter(o.actual,o.clipped_prediction,c=o.fold_id.astype("category").cat.codes,s=9,alpha=.35,cmap="viridis"); lim=max(o.actual.max(),o.clipped_prediction.max()); ax.plot([0,lim],[0,lim],"k--",lw=1); ax.set(xlabel="Actual rentals/hour",ylabel="Clipped prediction (rentals/hour)",title=f"OOF Actual vs Predicted (n={len(o):,})\n{scope}"); _save(fig,FIGURES[5])
    fig,ax=plt.subplots(figsize=(12,5))
    for series,color,label in [("actual","#555555","Actual"),("clipped_prediction","#1f77b4","Linear Regression clipped OOF")]:
        label_used=False
        for _,g in o.sort_values("timestamp").groupby("fold_id",sort=True):
            g=g.sort_values("timestamp").copy()
            g["segment"]=(g.timestamp.diff().dt.total_seconds().fillna(3600).ne(3600)).cumsum()
            first=True
            for _,seg in g.groupby("segment",sort=True):
                ax.plot(seg.timestamp,seg[series],color=color,alpha=.72 if series=="actual" else .9,lw=.75,label=label if not label_used else None)
                label_used=True
                first=False
    ax.set_ylabel("Rentals/hour"); ax.set_title("OOF Time Series — observed hourly rows; gaps are not interpolated\n"+scope); ax.legend(ncol=2,fontsize=8); _save(fig,FIGURES[6])
    fig,ax=plt.subplots(figsize=(9,5)); bins=np.histogram_bin_edges(np.r_[o.raw_residual,o.clipped_residual],bins=40); ax.hist(o.raw_residual,bins=bins,alpha=.5,label="Raw residual"); ax.hist(o.clipped_residual,bins=bins,alpha=.5,label="Clipped residual"); ax.axvline(0,color="black",ls="--"); ax.set(xlabel="Residual = actual − prediction (rentals/hour)",ylabel="Observed OOF rows",title=f"OOF Residual Distribution (n={len(o):,})\n{scope}"); ax.legend(); _save(fig,FIGURES[7])
    d=diag.sort_values("fold_id"); fig,ax=plt.subplots(figsize=(8,5)); bars=ax.bar(d.fold_id,d.negative_prediction_pct,color="#e15759"); ax.bar_label(bars,labels=[f"{int(n)}/{int(total)}" for n,total in zip(d.negative_prediction_count,d.n_samples)]); ax.set_ylabel("Negative raw predictions (%)"); ax.set_title(f"Negative Prediction Rate • pooled {int(d.negative_prediction_count.sum())}/{int(d.n_samples.sum())}\n{scope}"); _save(fig,FIGURES[8])
    p=t["preprocessing"].sort_values("fold_id"); fig,ax=plt.subplots(figsize=(8,5)); ax.bar(p.fold_id,p.categorical_encoded_count,label="One-hot categorical columns",color="#4c78a8"); ax.bar(p.fold_id,p.numerical_feature_count,bottom=p.categorical_encoded_count,label="Numeric (8)",color="#f28e2b"); ax.bar(p.fold_id,p.binary_feature_count,bottom=p.categorical_encoded_count+p.numerical_feature_count,label="Binary (3)",color="#59a14f"); ax.set_ylabel("Transformed columns"); ax.set_title("Transformed Feature Dimensions (category coverage varies by fold)\n"+scope); ax.legend(); _save(fig,FIGURES[9])
    piv=unknown.pivot(index="categorical_feature",columns="fold_id",values="unknown_row_pct").fillna(0); fig,ax=plt.subplots(figsize=(9,5)); im=ax.imshow(piv.to_numpy(),aspect="auto",cmap="Blues",vmin=0); ax.set_xticks(range(len(piv.columns)),piv.columns); ax.set_yticks(range(len(piv.index)),piv.index); ax.set_title("Unknown Category Validation Rows by Feature (%)\n"+scope); ax.set_xlabel("Fold"); fig.colorbar(im,ax=ax,label="Unknown rows for feature (%)"); _save(fig,FIGURES[10])
    cs=t["coefficient_stability"]
    selected=cs.sort_values(["folds_present","mean_absolute_coefficient_when_present"],ascending=[False,False]).head(15).transformed_feature_name.tolist()
    sub=_csv("linear_cv_coefficients.csv"); sub=sub[sub.transformed_feature_name.isin(selected)]
    fig,ax=plt.subplots(figsize=(12,7))
    fold_names=[f"fold_{i}" for i in range(1,6)]
    for feature,g in sub.groupby("transformed_feature_name",sort=False):
        aligned=g.set_index("fold_id").coefficient.reindex(fold_names)
        ax.plot(range(1,6),aligned.to_numpy(dtype=float),marker="o",lw=1,label=feature)
    ax.axhline(0,color="black",lw=.7); ax.set_xticks(range(1,6),fold_names); ax.set_ylabel("Coefficient (fold-local preprocessing scale)"); ax.set_xlabel("Fold; absent categories are left blank"); ax.set_title("Coefficient Stability - descriptive, not importance, causality, or selection\n"+scope); ax.legend(bbox_to_anchor=(1.02,1),loc="upper left",fontsize=7); _save(fig,FIGURES[11])
    records=[]
    for name in FIGURES:
        p=fdir/name
        with Image.open(p) as im: w,h=im.size; dpi=im.info.get("dpi",(None,None))
        records.append({"path":str(p.relative_to(ROOT)).replace("\\","/"),"format":"PNG","width":w,"height":h,"dpi_x":dpi[0],"dpi_y":dpi[1],"size_bytes":p.stat().st_size,"metadata_status":"PASS" if w>0 and h>0 and dpi[0] and abs(float(dpi[0])-300)<1.5 else "FAIL","visual_qa":"PENDING until opened and reviewed"})
    return records


def build_report() -> dict[str,Any]:
    OUT.mkdir(parents=True,exist_ok=True)
    sources=_source_inventory()
    folds=_csv("linear_cv_fold_metrics.csv"); summary=_csv("linear_cv_summary_metrics.csv"); oof=_csv("linear_cv_oof_predictions.csv")
    prep=_csv("linear_cv_preprocessing_diagnostics.csv"); unknown=_csv("linear_cv_unknown_category_diagnostics.csv"); coeff=_csv("linear_cv_coefficients.csv"); names=_csv("linear_cv_transformed_feature_names.csv")
    base_summary=_csv("baseline_cv_summary_metrics.csv",BASE)
    baseline_oof=_csv("baseline_cv_oof_predictions.csv",BASE)
    baseline_oof["timestamp"] = pd.to_datetime(baseline_oof.timestamp, errors="raise")
    oof_for_checks = oof.copy()
    oof_for_checks["timestamp"] = pd.to_datetime(oof_for_checks.timestamp, errors="raise")
    baseline_prediction_alignment = True
    for method_name, column in [("global_mean","global_mean_prediction"),("hourly_mean","hourly_mean_prediction"),("hour_workingday_mean","hour_workingday_mean_prediction")]:
        saved = baseline_oof.loc[baseline_oof.method.eq(method_name)].set_index("timestamp").reindex(oof_for_checks.timestamp)
        baseline_prediction_alignment &= bool(np.array_equal(saved.prediction.to_numpy(dtype=float), oof_for_checks[column].to_numpy(dtype=float)))
    if not baseline_prediction_alignment:
        raise ValueError("Baseline predictions do not align with saved Linear Regression OOF predictions")
    residual_consistency = all(np.allclose(oof_for_checks[stored], oof_for_checks.actual-oof_for_checks[pred], rtol=0, atol=1e-12) for stored,pred in [("raw_residual","raw_prediction"),("clipped_residual","clipped_prediction")])
    error_consistency = all(np.allclose(oof_for_checks[stored], np.abs(oof_for_checks[resid]), rtol=0, atol=1e-12) for stored,resid in [("raw_absolute_error","raw_residual"),("clipped_absolute_error","clipped_residual")])
    square_consistency = all(np.allclose(oof_for_checks[stored], oof_for_checks[resid]**2, rtol=0, atol=1e-10) for stored,resid in [("raw_squared_error","raw_residual"),("clipped_squared_error","clipped_residual")])
    if not (residual_consistency and error_consistency and square_consistency):
        raise ValueError("Saved residual or error columns are inconsistent with saved OOF values")
    baseline_handoff=_strict_json(BASE/"step7c_handoff.json")
    if baseline_handoff.get("ready_for_ml_cv") is not False:
        raise ValueError("Baseline CV handoff no longer records ML CV as not yet ready")
    report_source=_strict_json(OUT/"linear_cv_training_report.json")
    test_inventory = _strict_json(ROOT/"outputs/verification/linear_cv_7c3_test_inventory.json") if (ROOT/"outputs/verification/linear_cv_7c3_test_inventory.json").exists() else {"status":"PENDING"}
    test_results = _strict_json(ROOT/"outputs/verification/linear_cv_7c3_test_results.json") if (ROOT/"outputs/verification/linear_cv_7c3_test_results.json").exists() else {"status":"PENDING"}
    protected_verification = _strict_json(ROOT/"outputs/verification/linear_cv_7c3_protected_sha256.json") if (ROOT/"outputs/verification/linear_cv_7c3_protected_sha256.json").exists() else {"unique_protected_file_count":None,"unexpected_changes":["verification missing"],"missing_files":[]}
    tables=_build_tables(oof,folds,summary,base_summary,prep,unknown,coeff,names)
    expected_feature_counts = names.groupby("fold_id").transformed_feature_name.nunique().to_dict()
    coefficient_name_alignment = len(coeff)==len(names) and set(zip(coeff.fold_id,coeff.transformed_feature_name,coeff.transformed_feature_index))==set(zip(names.fold_id,names.transformed_feature_name,names.transformed_feature_index))
    preprocessing_dimensions_match = all(int(row.transformed_feature_count)==int(expected_feature_counts[row.fold_id]) for row in prep.itertuples(index=False))
    if not coefficient_name_alignment or not preprocessing_dimensions_match:
        raise ValueError("Feature name/coefficient or preprocessing dimension alignment failed")
    files={"linear_cv_method_comparison.csv":tables["method"],"linear_cv_fold_analysis.csv":tables["fold_analysis"],"linear_cv_clipping_analysis.csv":tables["clipping"],"linear_cv_stability_analysis.csv":tables["stability"],"linear_cv_residual_summary.csv":tables["residuals"],"linear_cv_preprocessing_summary.csv":tables["preprocessing"],"linear_cv_coefficient_stability.csv":tables["coefficient_stability"],"linear_cv_observations.csv":tables["observations"]}
    for name,frame in files.items(): frame.to_csv(OUT/name,index=False,encoding="utf-8")
    figures=_figures(tables,folds,summary,_csv("linear_cv_prediction_diagnostics.csv"),unknown)
    visual_review_path=ROOT/"outputs/verification/linear_cv_7c3_visual_review.json"
    visual_review=_strict_json(visual_review_path) if visual_review_path.is_file() else {}
    reviewed={item.get("figure"):item.get("status") for item in visual_review.get("figures",[]) if isinstance(item,dict)}
    visual_qa_pass=visual_review.get("reviewed_all") is True and set(reviewed)==set(FIGURES) and all(reviewed.get(name)=="PASS" for name in FIGURES)
    for figure in figures:
        figure["visual_qa"]="PASS" if visual_qa_pass else "PENDING"
    # Recomputed metrics, compared to 7C.2 saved metrics using strict numeric tolerance.
    checks=[]
    def add(cid,actual,expected,status=None,note=""):
        checks.append({"check_id":cid,"actual":str(actual),"expected":str(expected),"status":status or ("PASS" if actual==expected else "FAIL"),"evidence":note})
    add("source_artifacts",len(sources),17,note="All 17 source artifacts exist and match handoff hashes where present")
    add("oof_rows",len(tables["oof"]),5251)
    add("negative_predictions",int((tables["oof"].raw_prediction<0).sum()),858)
    add("baseline_rows",len(baseline_oof),15753)
    for pol,col in [("raw","raw_prediction"),("clipped","clipped_prediction")]:
        saved=summary.loc[summary.prediction_policy.eq(pol)].iloc[0]
        for metric in ["mae","rmse","r2"]:
            actual=tables["pooled_metrics"]["Linear Regression "+pol.capitalize()][metric]
            exp=float(saved["pooled_oof_"+metric])
            match=np.isclose(actual,exp,rtol=1e-10,atol=1e-10,equal_nan=False)
            add(f"pooled_{pol}_{metric}",actual,exp,"PASS" if match else "FAIL","recomputed from saved OOF rows; rtol=atol=1e-10")
        for fid,g in tables["oof"].groupby("fold_id",sort=True):
            m=_metric(g.actual,g[col]); savedrow=folds.loc[folds.fold_id.eq(fid)&folds.prediction_policy.eq(pol)].iloc[0]
            for metric in ["mae","rmse","r2"]:
                actual=m[metric]; exp=float(savedrow[metric]); match=actual is not None and np.isclose(actual,exp,rtol=1e-10,atol=1e-10)
                add(f"{fid}_{pol}_{metric}",actual,exp,"PASS" if match else "FAIL","recomputed from saved OOF rows; rtol=atol=1e-10")
    add("baseline_actual_alignment",True,True)
    add("baseline_prediction_alignment",baseline_prediction_alignment,True)
    add("saved_residual_consistency",residual_consistency,True)
    add("saved_error_consistency",error_consistency,True)
    add("saved_squared_error_consistency",square_consistency,True)
    add("coefficient_rows",len(coeff),560)
    add("transformed_feature_rows",len(names),560)
    add("coefficient_feature_name_alignment",coefficient_name_alignment,True)
    add("preprocessing_dimensions_match_feature_names",preprocessing_dimensions_match,True)
    add("integrity_7c2_pass",int(_csv("linear_cv_integrity_checks.csv").status.eq("PASS").sum()),54)
    checks += [{"check_id":"figure_metadata_"+Path(x["path"]).stem,"actual":x["metadata_status"],"expected":"PASS","status":x["metadata_status"],"evidence":x["path"]} for x in figures]
    checks += [
        {"check_id":"figure_visual_qa","actual":"all 12 figures visually reviewed" if visual_qa_pass else "not all figures have recorded visual review","expected":"review all 12 figures","status":"PASS" if visual_qa_pass else "PENDING","evidence":str(visual_review_path.relative_to(ROOT)).replace("\\","/") if visual_qa_pass else "Pillow metadata is not visual review"},
        {"check_id":"research_fit_or_predict","actual":False,"expected":False,"status":"PASS","evidence":"module contains only artifact readers and reporting computations"},
        {"check_id":"academic_acceptance","actual":False,"expected":False,"status":"PASS","evidence":"group interpretation remains pending"},
    ]
    checkdf=pd.DataFrame(checks); checkdf.to_csv(OUT/"linear_cv_reporting_checks.csv",index=False,encoding="utf-8")
    notebook_evidence = _notebook_evidence()
    checkdf = pd.concat([checkdf, pd.DataFrame([
        {"check_id":"notebook_execution", "actual":f"{notebook_evidence.get('executed_code_cells',0)}/{notebook_evidence.get('code_cells',0)} code cells; {len(notebook_evidence.get('error_outputs',[]))} error outputs", "expected":"all code cells executed successfully", "status":notebook_evidence["status"], "evidence":"notebooks/06_cross_validation_and_tuning.ipynb"},
        {"check_id":"old_notebook_source_preservation", "actual":notebook_evidence.get("old_cell_source_preserved",False), "expected":True, "status":"PASS" if notebook_evidence.get("old_cell_source_preserved") else "FAIL", "evidence":"pre-edit cell source SHA-256 snapshot"},
        {"check_id":"pytest_inventory_reconciliation", "actual":f"{test_inventory.get('before_count')} to {test_inventory.get('after_count')}; {len(test_inventory.get('added_node_ids',[]))} added; {len(test_inventory.get('removed_node_ids',[]))} removed", "expected":"no old nodes removed", "status":"PASS" if test_inventory.get("before_count") is not None and not test_inventory.get("removed_node_ids") else "FAIL", "evidence":"outputs/verification/linear_cv_7c3_test_inventory.json"},
        {"check_id":"full_test_suite", "actual":f"{test_results.get('passed')} passed, {test_results.get('failed')} failed, {test_results.get('skipped')} skipped", "expected":"0 failures", "status":"PASS" if test_results.get("failed")==0 and test_results.get("passed") is not None else "PENDING", "evidence":"outputs/verification/linear_cv_7c3_test_results.json"},
        {"check_id":"protected_sha256", "actual":f"{protected_verification.get('matched_count')} matched; {len(protected_verification.get('allowed_in_scope_changes',[]))} allowed in-scope change; {len(protected_verification.get('unexpected_changes',[]))} unexpected", "expected":"no unexpected changes or missing protected files", "status":"PASS" if not protected_verification.get("unexpected_changes") and not protected_verification.get("missing_files") else "FAIL", "evidence":"outputs/verification/linear_cv_7c3_protected_sha256.json"},
    ])], ignore_index=True)
    checkdf.to_csv(OUT/"linear_cv_reporting_checks.csv",index=False,encoding="utf-8")
    method=tables["method"].to_dict(orient="records")
    payload={"dataset_fingerprint_sha256":report_source["dataset_fingerprint_sha256"],"source_artifacts":sources,"evaluation_contract":{"scope":"retrospective temporal CV on outer-train only","fold_count":5,"forecast_origin":"00:00 local daily","horizon_hours":24,"gap_hours":0,"prediction_policy":"clipped=max(0,raw); raw retained for diagnostics","metric_policy":"MAE primary; RMSE/R² supplementary; no rounding"},"model_configuration":report_source.get("model_configuration"),"fold_metrics":tables["fold_analysis"].replace({np.nan:None}).to_dict(orient="records"),"summary_metrics":method,"pooled_oof_metrics":tables["pooled_metrics"],"baseline_cv_recomputed_from_oof":tables["baseline_recomputed"],"target_assessment":_csv("linear_cv_target_assessment.csv").to_dict(orient="records"),"clipping_analysis":tables["clipping"].replace({np.nan:None}).to_dict(orient="records"),"stability_analysis":tables["stability"].replace({np.nan:None}).to_dict(orient="records"),"residual_summary":tables["residuals"].replace({np.nan:None}).to_dict(orient="records"),"preprocessing_summary":tables["preprocessing"].replace({np.nan:None}).to_dict(orient="records"),"coefficient_limitations":["Coefficients aligned by transformed_feature_name; absent categories are missing, not zero.","Fold-local scaling changes coefficient scale; full one-hot encoding plus intercept may create linear dependence.","Correlated features can destabilize coefficients; coefficients are not causal effects or absolute feature importance."],"figure_inventory":figures,"visual_qa_status":"PASS" if visual_qa_pass else "PENDING","visual_review_evidence":str(visual_review_path.relative_to(ROOT)).replace("\\","/") if visual_qa_pass else None,"notebook_execution":notebook_evidence,"test_inventory":test_inventory,"test_results":test_results,"protected_file_verification":protected_verification,"reporting_checks":checkdf.to_dict(orient="records"),"known_limitations":["Observed historical weather is used retrospectively; forecast weather is not verified.","Gap=0 depends on the group-confirmed label availability assumption.","The 18-feature schema is CV policy, not final feature selection.","Expanding-window fold training sections overlap; fold spread is descriptive, not a confidence interval."],"pending_student_work":["Interpret the evidence and complete academic review.","Review feature decisions and operational data availability."],"retrospective_linear_cv_completed":True,"reporting_completed":True,"operational_readiness":False,"research_refit_performed":False,"research_prediction_recomputed":False,"random_forest_cv_completed":False,"gradient_boosting_cv_completed":False,"tuning_completed":False,"test_evaluated":False,"final_model_selected":False,"academic_acceptance":False}
    _write_json(OUT/"linear_cv_report.json",payload)
    # Do not checksum the report/handoff in their own inventories (no loops).
    handoff={"dataset_fingerprint_sha256":payload["dataset_fingerprint_sha256"],"confirmed_contract":"outputs/cross_validation/temporal_cv_contract_confirmed.json","feature_schema_reference":"outputs/cross_validation/cv_feature_schema_confirmed.json","source_artifacts":sources,"reporting_artifacts":[{"path":f"outputs/cross_validation/linear_regression/{n}","sha256":_sha(OUT/n)} for n in files]+[{"path":f"outputs/cross_validation/linear_regression/figures/{x['path'].split('/')[-1]}","sha256":_sha(ROOT/x["path"])} for x in figures]+[{"path":"outputs/cross_validation/linear_regression/linear_cv_reporting_checks.csv","sha256":_sha(OUT/"linear_cv_reporting_checks.csv")},{"path":"outputs/cross_validation/linear_regression/linear_cv_report.json","sha256":_sha(OUT/"linear_cv_report.json")}],"summary_metrics":method,"reporting_checks":{"pass":int(checkdf.status.eq("PASS").sum()),"fail":int(checkdf.status.eq("FAIL").sum()),"pending":int(checkdf.status.eq("PENDING").sum())},"visual_qa_status":"PASS" if visual_qa_pass else "PENDING","notebook_execution_status":notebook_evidence["status"],"notebook_execution":notebook_evidence,"readiness_for_7c4":"READY_FOR_TECHNICAL_REVIEW" if visual_qa_pass and not checkdf.status.eq("FAIL").any() else "PENDING until visual review is complete or checks pass","research_refit_performed":False,"research_prediction_recomputed":False,"operational_readiness":False,"test_evaluated":False,"tuning_completed":False,"final_model_selected":False,"academic_acceptance":False,"limitations":payload["known_limitations"],"student_work":payload["pending_student_work"]}
    handoff["test_inventory"] = test_inventory
    handoff["test_results"] = test_results
    handoff["protected_file_verification"] = protected_verification
    _write_json(OUT/"step7c4_handoff.json",handoff)
    return {"report":payload,"checks":checkdf,"handoff":handoff}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-report",action="store_true")
    args=parser.parse_args()
    if not args.build_report:
        print("Linear CV reporting module ready; use --build-report to read verified saved artifacts.")
        return 0
    result=build_report()
    print("Reporting artifacts written.")
    print(result["checks"].status.value_counts().to_dict())
    return 1 if result["checks"].status.eq("FAIL").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
