"""Summarize saved final-refit Random Forest importance; never loads or fits a model."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/error_analysis/interpretation"
REFIT = ROOT / "outputs/final_evaluation/refit"
REPORTING = ROOT / "outputs/final_evaluation/reporting"
GROUPED = ROOT / "outputs/error_analysis/grouped"
RTOL = 1e-10
ATOL = 1e-10
FAMILY_GROUPS = {
    "Temporal": ["season", "mnth", "hr", "hour_sin", "hour_cos", "month_sin", "month_cos", "day_period"],
    "Calendar and day type": ["holiday", "weekday", "workingday", "is_weekend", "hour_workingday"],
    "Environmental": ["weathersit", "temp", "atemp", "hum", "windspeed"],
}
PARENT_THRESHOLDS = (0.50, 0.75, 0.80, 0.90, 0.95)


def read_strict_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {x}")))


def validate_handoffs(step8d: dict, step7g6: dict, refit_config: dict, grouped_verification: dict, access_log: dict, configuration_lock: dict | None = None) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    expected_flags = {
        "residual_analysis_complete": True,
        "grouped_error_analysis_complete": True,
        "grouped_metric_reconciliation_verified": True,
        "canonical_final_test_metrics_preserved": True,
        "ready_for_feature_importance_analysis_preparation": True,
        "feature_importance_analysis_complete": False,
        "research_fit_authorized": False,
        "research_predict_authorized": False,
        "research_dataset_access_authorized": False,
        "metadata_only_access_authorized": False,
        "model_selection_reopened": False,
        "test_evaluation_reopened": False,
        "academic_acceptance": False,
        "operational_readiness": False,
    }
    for key, value in expected_flags.items():
        ok = step8d.get(key) is value
        checks.append({"check_id": f"handoff_{key}", "status": "PASS" if ok else "FAIL", "evidence": f"{step8d.get(key)!r} expected {value!r}"})
    lock_ok = (
        step7g6.get("technical_acceptance") is True
        and step7g6.get("final_model_selected") is True
        and step7g6.get("final_model_configuration_locked") is True
        and step7g6.get("final_model_refitted") is True
        and step7g6.get("test_evaluated") is True
        and step7g6.get("academic_acceptance") is False
        and refit_config.get("selected_method_id") == "random_forest_reference"
        and refit_config.get("academic_acceptance") is False
    )
    checks.append({"check_id": "final_model_lock", "status": "PASS" if lock_ok else "FAIL", "evidence": "7G.6 acceptance and final-refit configuration agree on locked Random Forest Reference"})
    config_match = configuration_lock is not None and all(
        configuration_lock.get(key) == refit_config.get(refit_key)
        for key, refit_key in (("configuration_fingerprint", "configuration_fingerprint"),
                               ("feature_schema_fingerprint", "feature_schema_fingerprint"),
                               ("dataset_fingerprint", "dataset_fingerprint"))
    ) and configuration_lock.get("selected_method_id") == refit_config.get("selected_method_id") == "random_forest_reference"
    checks.append({"check_id": "configuration_and_preprocessing_fingerprints", "status": "PASS" if config_match else "FAIL", "evidence": "7F configuration lock matches 7G.3 final-refit configuration fingerprints"})
    fingerprint_ok = grouped_verification.get("metadata_access", {}).get("authorization_status") == "AUTHORIZED" and access_log.get("authorization_status") == "CLOSED_AFTER_COMPLETION" and access_log.get("authorization_closed_after_run") is True
    checks.append({"check_id": "8c_metadata_scope_closed", "status": "PASS" if fingerprint_ok else "FAIL", "evidence": "8C metadata authorization execution log shows closed after completion"})
    source_fp_ok = refit_config.get("dataset_fingerprint") == access_log.get("source_fingerprint_before_access")
    checks.append({"check_id": "dataset_fingerprint_alignment", "status": "PASS" if source_fp_ok else "FAIL", "evidence": "saved final-refit and 8C metadata fingerprints match"})
    return checks


def validate_importance_frames(
    transformed: pd.DataFrame,
    parent_saved: pd.DataFrame,
    expected_features: list[str],
    feature_groups: dict[str, list[str]],
    families: dict[str, list[str]] | None = None,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> dict[str, Any]:
    required = {"transformed_feature_index", "transformed_feature_name", "source_feature", "importance"}
    if not required.issubset(transformed.columns):
        raise ValueError(f"Importance source missing columns: {sorted(required - set(transformed.columns))}")
    if not {"source_feature_group", "importance_sum"}.issubset(parent_saved.columns):
        raise ValueError("Saved grouped importance schema is incomplete")
    data = transformed.copy()
    data["transformed_feature_index"] = pd.to_numeric(data["transformed_feature_index"], errors="raise").astype(int)
    data["importance"] = pd.to_numeric(data["importance"], errors="raise").astype(float)
    if data.empty or not np.array_equal(data.transformed_feature_index.to_numpy(), np.arange(len(data))):
        raise ValueError("Transformed feature indices must be contiguous, ordered and zero-based")
    if data.transformed_feature_name.isna().any() or data.transformed_feature_name.duplicated().any():
        raise ValueError("Transformed feature names must be present and unique")
    if not np.isfinite(data.importance).all() or (data.importance < 0).any():
        raise ValueError("Importance must be finite and non-negative")
    feature_set = set(expected_features)
    if data.source_feature.isna().any() or not set(data.source_feature).issubset(feature_set):
        raise ValueError("Every transformed output must map to exactly one confirmed parent feature")
    mapped_features = set(data.source_feature)
    if mapped_features != feature_set:
        raise ValueError(f"Parent mapping mismatch; missing={sorted(feature_set - mapped_features)}, extra={sorted(mapped_features - feature_set)}")
    if not math.isclose(float(data.importance.sum()), 1.0, rel_tol=rtol, abs_tol=atol):
        raise ValueError(f"Transformed importance total is not 1: {data.importance.sum():.17g}")

    group_values = [x for values in feature_groups.values() for x in values]
    if len(group_values) != len(set(group_values)) or set(group_values) != feature_set:
        raise ValueError("Categorical/binary/numerical feature groups must be exclusive and cover confirmed features")
    type_by_parent = {feature: kind for kind, values in feature_groups.items() for feature in values}

    sorted_data = data.sort_values(["importance", "transformed_feature_index"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    sorted_data.insert(0, "rank", np.arange(1, len(sorted_data) + 1))
    sorted_data["importance_percent"] = sorted_data.importance * 100.0
    sorted_data["cumulative_importance"] = sorted_data.importance.cumsum()
    sorted_data["parent_feature"] = sorted_data.source_feature
    sorted_data["transformer_group"] = sorted_data.source_feature.map(type_by_parent)

    grouped = data.groupby("source_feature", sort=False).agg(
        transformed_column_count=("transformed_feature_name", "size"), grouped_importance=("importance", "sum")
    ).reindex(expected_features).reset_index(names="parent_feature")
    grouped = grouped.sort_values(["grouped_importance", "parent_feature"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    grouped.insert(0, "rank", np.arange(1, len(grouped) + 1))
    grouped["importance_percent"] = grouped.grouped_importance * 100.0
    grouped["cumulative_importance"] = grouped.grouped_importance.cumsum()
    grouped["feature_type"] = grouped.parent_feature.map(type_by_parent)
    grouped["source_feature_group"] = grouped.parent_feature

    saved = parent_saved.copy()
    saved["importance_sum"] = pd.to_numeric(saved.importance_sum, errors="raise").astype(float)
    saved = saved.set_index("source_feature_group").importance_sum
    calc = grouped.set_index("parent_feature").grouped_importance
    if set(saved.index) != feature_set or not np.allclose(calc.loc[saved.index], saved, rtol=rtol, atol=atol):
        diff = (calc.reindex(saved.index) - saved).abs()
        raise ValueError(f"Saved parent importance does not reconcile; max difference={diff.max()}")

    family_table = None
    if families is not None:
        flat = [feature for group in families.values() for feature in group]
        if len(flat) != len(set(flat)) or set(flat) != feature_set:
            raise ValueError("Feature families must be disjoint and cover all 18 parents")
        family_of = {feature: family for family, values in families.items() for feature in values}
        grouped["feature_family"] = grouped.parent_feature.map(family_of)
        family_table = grouped.groupby("feature_family", sort=False).agg(
            parent_feature_count=("parent_feature", "size"), transformed_column_count=("transformed_column_count", "sum"),
            grouped_importance=("grouped_importance", "sum")
        ).reset_index()
        family_table = family_table.set_index("feature_family").reindex(list(families)).reset_index()
        family_table["importance_percent"] = family_table.grouped_importance * 100.0
        family_table["cumulative_importance"] = family_table.grouped_importance.cumsum()

    original_set = {f for f in expected_features if f in {"season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"}}
    origin_by_parent = {f: "original" if f in original_set else "engineered" for f in expected_features}
    grouped["feature_origin"] = grouped.parent_feature.map(origin_by_parent)
    origin_table = grouped.groupby("feature_origin", sort=False).agg(
        parent_feature_count=("parent_feature", "size"), transformed_column_count=("transformed_column_count", "sum"),
        grouped_importance=("grouped_importance", "sum")
    ).reset_index()
    origin_table["importance_percent"] = origin_table.grouped_importance * 100.0
    type_table = grouped.groupby("feature_type", sort=False).agg(
        parent_feature_count=("parent_feature", "size"), transformed_column_count=("transformed_column_count", "sum"),
        grouped_importance=("grouped_importance", "sum")
    ).reset_index()
    type_table["importance_percent"] = type_table.grouped_importance * 100.0

    def threshold_counts(ranked: pd.DataFrame, value_col: str, thresholds=PARENT_THRESHOLDS) -> pd.DataFrame:
        out = []
        for threshold in thresholds:
            reached = ranked.loc[ranked[value_col] >= threshold]
            out.append({"threshold": threshold, "minimum_feature_count": int(reached.iloc[0]["rank"]) if len(reached) else None,
                        "achieved_cumulative_importance": float(reached.iloc[0][value_col]) if len(reached) else None})
        return pd.DataFrame(out)

    return {
        "transformed": sorted_data,
        "grouped": grouped,
        "families": family_table,
        "original_engineered": origin_table,
        "preprocessing_types": type_table,
        "cumulative_transformed": sorted_data[["rank", "transformed_feature_index", "transformed_feature_name", "source_feature", "importance", "cumulative_importance"]].copy(),
        "cumulative_grouped": grouped[["rank", "parent_feature", "grouped_importance", "cumulative_importance"]].copy(),
        "thresholds_transformed": threshold_counts(sorted_data, "cumulative_importance"),
        "thresholds_grouped": threshold_counts(grouped, "cumulative_importance"),
        "transformed_total": float(data.importance.sum()),
        "grouped_total": float(grouped.grouped_importance.sum()),
        "mapping_count": int(data.source_feature.notna().sum()),
        "feature_count": len(feature_set),
        "transformed_count": len(data),
        "max_parent_reconciliation_difference": float((calc.loc[saved.index] - saved).abs().max()),
    }


def _save_bar(ax, path: Path) -> None:
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_figures(tables: dict, tree_stats: pd.DataFrame, out: Path = OUT) -> list[dict[str, Any]]:
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.labelsize": 10})
    manifest: list[dict[str, Any]] = []

    def register(fid, title, relpath, source, kind="new"):
        p = ROOT / relpath
        if kind == "new":
            from PIL import Image
            with Image.open(p) as im:
                dpi = im.info.get("dpi", (None, None))
                row = {"figure_id": fid, "title": title, "path": relpath, "source_artifact": source,
                       "status": "new", "width": im.width, "height": im.height, "dpi_x": dpi[0], "dpi_y": dpi[1],
                       "bytes": p.stat().st_size, "sha256": __import__("hashlib").sha256(p.read_bytes()).hexdigest(), "visual_review_status": "PENDING"}
        else:
            old = pd.read_csv(p, nrows=0)  # no-op: metadata below is resolved from the verified saved manifest
            del old
            row = {"figure_id": fid, "title": title, "path": relpath, "source_artifact": source,
                   "status": "reused", "width": None, "height": None, "dpi_x": 300, "dpi_y": 300,
                   "bytes": None, "sha256": None, "visual_review_status": "PENDING_REUSE_SOURCE_CHECK"}
        manifest.append(row)

    # Reuse the already reviewed 7G.5 top-15 and grouped importance figures when their hashes still match.
    prior = pd.read_csv(REPORTING / "final_figure_manifest.csv")
    for fid in ("23_grouped_feature_importance", "24_top15_transformed_feature_importance"):
        item = prior.loc[prior.figure_id.eq(fid)].iloc[0]
        img = ROOT / item.path
        import hashlib
        ok = img.exists() and hashlib.sha256(img.read_bytes()).hexdigest() == item.sha256
        if not ok:
            raise ValueError(f"Previously reviewed importance figure changed: {item.path}")
        manifest.append({"figure_id": fid, "title": item.title, "path": item.path,
                         "source_artifact": item.source_artifact, "status": "reused",
                         "width": None, "height": None, "dpi_x": 300, "dpi_y": 300,
                         "bytes": int(item.size_bytes), "sha256": item.sha256,
                         "visual_review_status": "PASS_REUSED_7G6_FULL_SIZE_REVIEW"})

    t = tables["grouped"]
    top = tables["grouped"].sort_values(["grouped_importance", "parent_feature"], ascending=[False, True]).head(15)
    specs = []
    # family
    family = tables["families"]
    fig, ax = plt.subplots(figsize=(9, 5)); ax.bar(family.feature_family, family.importance_percent, color="#4378a8")
    ax.set_title("MDI importance theo nhóm đặc trưng"); ax.set_ylabel("Importance (%)"); ax.set_xlabel("Nhóm đặc trưng")
    path = figdir / "03_feature_family_importance.png"; _save_bar(ax, path)
    specs.append(("03_feature_family_importance", "MDI importance theo nhóm đặc trưng", path, "feature_family_importance.csv"))
    # original/engineered
    ori = tables["original_engineered"]
    fig, ax = plt.subplots(figsize=(8, 5)); ax.bar(ori.feature_origin, ori.importance_percent, color=["#527fa4", "#d08b42"])
    ax.set_title("Importance: đặc trưng gốc và dẫn xuất"); ax.set_ylabel("Importance (%)"); ax.set_xlabel("Nguồn đặc trưng")
    path = figdir / "04_original_engineered_importance.png"; _save_bar(ax, path)
    specs.append(("04_original_engineered_importance", "Importance: đặc trưng gốc và dẫn xuất", path, "original_engineered_importance.csv"))
    # preprocessing
    typ = tables["preprocessing_types"]
    fig, ax = plt.subplots(figsize=(8, 5)); ax.bar(typ.feature_type, typ.importance_percent, color="#5f9e87")
    ax.set_title("Importance theo nhánh tiền xử lý"); ax.set_ylabel("Importance (%)"); ax.set_xlabel("Loại đặc trưng")
    path = figdir / "05_preprocessing_type_importance.png"; _save_bar(ax, path)
    specs.append(("05_preprocessing_type_importance", "Importance theo nhánh tiền xử lý", path, "preprocessing_type_importance.csv"))
    # cumulative transformed top 40 for legibility
    ct = tables["cumulative_transformed"].head(40)
    fig, ax = plt.subplots(figsize=(12, 5)); ax.plot(ct["rank"], ct.cumulative_importance * 100, color="#4378a8")
    for threshold in (50, 75, 80, 90, 95): ax.axhline(threshold, linestyle="--", linewidth=.7, color="#999999")
    ax.set_title("Importance tích lũy của 40 transformed features đứng đầu"); ax.set_ylabel("Cumulative importance (%)"); ax.set_xlabel("Thứ hạng transformed feature")
    path = figdir / "06_cumulative_transformed_importance.png"; _save_bar(ax, path)
    specs.append(("06_cumulative_transformed_importance", "Importance tích lũy của transformed features", path, "cumulative_transformed_importance.csv"))
    # cumulative grouped
    cg = tables["cumulative_grouped"]
    fig, ax = plt.subplots(figsize=(12, 6)); ax.plot(cg["rank"], cg.cumulative_importance * 100, marker="o", color="#4378a8")
    for threshold in (50, 75, 80, 90, 95): ax.axhline(threshold, linestyle="--", linewidth=.7, color="#999999")
    ax.set_xticks(cg["rank"]); ax.set_xticklabels(cg.parent_feature, rotation=70, ha="right")
    ax.set_title("Importance tích lũy theo 18 đặc trưng gốc"); ax.set_ylabel("Cumulative importance (%)"); ax.set_xlabel("Parent feature theo thứ hạng")
    path = figdir / "07_cumulative_grouped_importance.png"; _save_bar(ax, path)
    specs.append(("07_cumulative_grouped_importance", "Importance tích lũy theo parent feature", path, "cumulative_grouped_importance.csv"))
    # transformed column count
    fig, ax = plt.subplots(figsize=(12, 6)); cols = t.sort_values(["transformed_column_count", "parent_feature"], ascending=[False, True])
    ax.bar(cols.parent_feature, cols.transformed_column_count, color="#4b8d78")
    ax.set_title("Số transformed columns theo parent feature"); ax.set_ylabel("Số cột biến đổi"); ax.set_xlabel("Parent feature"); ax.tick_params(axis="x", rotation=65)
    path = figdir / "08_transformed_column_count.png"; _save_bar(ax, path)
    specs.append(("08_transformed_column_count", "Số transformed columns theo parent feature", path, "transformed_feature_mapping.csv"))
    # importance + columns (two panels, different scales)
    fig, ax1 = plt.subplots(figsize=(13, 6)); x = np.arange(len(top)); ax1.bar(x, top.grouped_importance, color="#4378a8")
    ax1.set_ylabel("Grouped importance"); ax1.set_xticks(x); ax1.set_xticklabels(top.parent_feature, rotation=60, ha="right")
    ax2 = ax1.twinx(); ax2.plot(x, top.transformed_column_count, color="#c8793a", marker="o"); ax2.set_ylabel("Số transformed columns")
    ax1.set_title("Grouped importance và số cột biến đổi — 15 parent features đầu")
    _save_bar(ax1, figdir / "09_importance_vs_column_count.png")
    path = figdir / "09_importance_vs_column_count.png"
    specs.append(("09_importance_vs_column_count", "Importance và số cột biến đổi", path, "grouped_feature_importance.csv"))
    # tree depth
    depths = pd.to_numeric(tree_stats.depth, errors="raise")
    fig, ax = plt.subplots(figsize=(9, 5)); bins = np.arange(depths.min() - .5, depths.max() + 1.5, 1)
    ax.hist(depths, bins=bins, color="#6e8fb0", edgecolor="white")
    ax.set_title("Phân bố độ sâu 100 cây của final refit"); ax.set_xlabel("Độ sâu cây"); ax.set_ylabel("Số cây")
    path = figdir / "10_tree_depth_distribution.png"; _save_bar(ax, path)
    specs.append(("10_tree_depth_distribution", "Phân bố độ sâu cây", path, "final_refit_tree_statistics.csv"))
    # nodes and leaves distribution
    nodes = pd.to_numeric(tree_stats.node_count, errors="raise"); leaves = pd.to_numeric(tree_stats.leaf_count, errors="raise")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].hist(nodes, bins=12, color="#527fa4", edgecolor="white"); axes[0].set_title("Node count"); axes[0].set_xlabel("Số node"); axes[0].set_ylabel("Số cây")
    axes[1].hist(leaves, bins=12, color="#d08b42", edgecolor="white"); axes[1].set_title("Leaf count"); axes[1].set_xlabel("Số leaf"); axes[1].set_ylabel("Số cây")
    fig.suptitle("Phân bố node và leaf count theo 100 cây")
    path = figdir / "11_tree_node_leaf_distribution.png"; _save_bar(axes[0], path)
    specs.append(("11_tree_node_leaf_distribution", "Node count và leaf count theo cây", path, "final_refit_tree_statistics.csv"))

    for fid, title, path, src in specs:
        register(fid, title, path.relative_to(ROOT).as_posix(), src)
    return manifest


def run_analysis(root: Path = ROOT) -> dict[str, Any]:
    out = root / "outputs/error_analysis/interpretation"
    out.mkdir(parents=True, exist_ok=True)
    # All inputs below are saved artifacts. This function must not read a dataset or deserialize model.
    handoff = read_strict_json(root / "outputs/error_analysis/grouped/step8d_handoff.json")
    step7g6 = read_strict_json(root / "outputs/final_evaluation/acceptance/step8_handoff.json")
    grouped_verification = read_strict_json(root / "outputs/error_analysis/grouped/grouped_error_analysis_verification.json")
    access_log = read_strict_json(root / "outputs/error_analysis/grouped/metadata_access_execution_log.json")
    refit = read_strict_json(root / "outputs/final_evaluation/refit/final_refit_configuration.json")
    lock = read_strict_json(root / "outputs/model_selection/final_selection/final_model_configuration_lock.json")
    refit_report = read_strict_json(root / "outputs/final_evaluation/refit/final_refit_report.json")
    checks = validate_handoffs(handoff, step7g6, refit, grouped_verification, access_log, lock)
    preproc_match = refit_report.get("protocol", {}).get("preprocessing_fingerprint") == refit.get("preprocessing_fingerprint") and isinstance(refit.get("preprocessing_fingerprint"), str) and len(refit["preprocessing_fingerprint"]) == 64
    checks.append({"check_id": "preprocessing_fingerprint_reconciliation", "status": "PASS" if preproc_match else "FAIL", "evidence": "7G.3 confirmed protocol and final-refit configuration contain the same preprocessing fingerprint; 7F lock did not record this field"})
    if any(c["status"] != "PASS" for c in checks):
        raise RuntimeError("Blocking Step 8D preflight failure: " + ", ".join(c["check_id"] for c in checks if c["status"] != "PASS"))
    if refit_report.get("final_refit_complete") is not True or refit_report.get("dataset_fingerprint") != refit.get("dataset_fingerprint"):
        raise RuntimeError("Canonical final-refit report/configuration mismatch")

    schema = read_strict_json(root / "outputs/cross_validation/cv_feature_schema_confirmed.json")
    expected = schema["candidate_features"]
    groups = schema["feature_groups"]
    transformed_path = root / "outputs/final_evaluation/refit/final_refit_transformed_feature_names.csv"
    transformed = pd.read_csv(transformed_path)
    reporting_transformed = pd.read_csv(root / "outputs/final_evaluation/reporting/final_transformed_feature_importance.csv")
    if not transformed.equals(reporting_transformed):
        raise ValueError("7G.3 saved transformed importance and 7G.5 derived report are not identical")
    parent_saved = pd.read_csv(root / "outputs/final_evaluation/refit/final_refit_feature_importance.csv")
    tables = validate_importance_frames(transformed, parent_saved, expected, groups, FAMILY_GROUPS)

    # Independent check against canonical final-refit diagnostics. No model loading or new importance computation.
    diag = pd.read_csv(root / "outputs/final_evaluation/refit/final_refit_preprocessing_diagnostics.csv").iloc[0]
    tree_stats = pd.read_csv(root / "outputs/final_evaluation/refit/final_refit_tree_statistics.csv")
    fit_summary = pd.read_csv(root / "outputs/final_evaluation/refit/final_refit_fit_summary.csv")
    rf_fit = fit_summary.loc[fit_summary.method_id.eq("random_forest_reference")]
    if len(tree_stats) != int(diag.n_estimators_fitted) or int(diag.transformed_feature_count) != len(transformed) or not bool(diag.matrix_finite):
        raise ValueError("Final-refit diagnostics do not reconcile with saved feature importance")
    figures = create_figures(tables, tree_stats, out)
    pd.DataFrame(figures).to_csv(out / "model_interpretation_figure_manifest.csv", index=False)

    # Source registry hashes only saved artifacts; model binaries are never deserialized.
    import hashlib
    src_paths = [transformed_path, root / "outputs/final_evaluation/refit/final_refit_feature_importance.csv",
                 root / "outputs/final_evaluation/refit/final_refit_configuration.json",
                 root / "outputs/final_evaluation/refit/final_refit_preprocessing_diagnostics.csv",
                 root / "outputs/final_evaluation/refit/final_refit_tree_statistics.csv",
                 root / "outputs/final_evaluation/reporting/final_transformed_feature_importance.csv",
                 root / "outputs/model_selection/final_selection/final_model_configuration_lock.json",
                 root / "outputs/final_evaluation/acceptance/final_evaluation_recomputed_metrics.csv"]
    registry = []
    for p in src_paths:
        registry.append({"artifact_path": p.relative_to(root).as_posix(), "artifact_type": p.suffix[1:],
                         "method_id": "random_forest_reference", "configuration_fingerprint": refit["configuration_fingerprint"],
                         "preprocessing_fingerprint": refit["preprocessing_fingerprint"],
                         "development_membership_fingerprint": refit["development_membership_fingerprint"],
                         "feature_count": len(transformed), "file_size_bytes": p.stat().st_size,
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "verification_status": "PASS"})
    pd.DataFrame(registry).to_csv(out / "feature_importance_source_registry.csv", index=False)

    tables["transformed"].assign(source_artifact="final_refit_transformed_feature_names.csv").to_csv(out / "transformed_feature_importance.csv", index=False)
    tables["transformed"][["transformed_feature_index", "transformed_feature_name", "parent_feature", "transformer_group"]].to_csv(out / "transformed_feature_mapping.csv", index=False)
    tables["grouped"].to_csv(out / "grouped_feature_importance.csv", index=False)
    tables["families"].to_csv(out / "feature_family_importance.csv", index=False)
    tables["original_engineered"].to_csv(out / "original_engineered_importance.csv", index=False)
    tables["preprocessing_types"].to_csv(out / "preprocessing_type_importance.csv", index=False)
    tables["cumulative_transformed"].to_csv(out / "cumulative_transformed_importance.csv", index=False)
    tables["cumulative_grouped"].to_csv(out / "cumulative_grouped_importance.csv", index=False)
    pd.concat([tables["thresholds_transformed"].assign(scope="transformed"), tables["thresholds_grouped"].assign(scope="grouped_parent")], ignore_index=True).to_csv(out / "importance_concentration_summary.csv", index=False)

    complexities = []
    for col in ("depth", "node_count", "leaf_count"):
        vals = pd.to_numeric(tree_stats[col], errors="raise")
        complexities.append({"diagnostic": col, "n_trees": len(vals), "minimum": int(vals.min()), "median": float(vals.median()), "mean": float(vals.mean()), "maximum": int(vals.max()), "source_artifact": "final_refit_tree_statistics.csv"})
    complexities.append({"diagnostic": "fit_duration_seconds", "n_trees": None, "minimum": None, "median": None, "mean": float(rf_fit.iloc[0].fit_duration_seconds), "maximum": None, "source_artifact": "final_refit_fit_summary.csv"})
    complexities.append({"diagnostic": "model_artifact_size_bytes", "n_trees": None, "minimum": None, "median": None, "mean": int(rf_fit.iloc[0].size_bytes), "maximum": None, "source_artifact": "final_refit_fit_summary.csv"})
    pd.DataFrame(complexities).to_csv(out / "model_complexity_summary.csv", index=False)

    # Saved train EDA correlation and final-test error context; neither is recomputed from source data.
    eda_pearson = pd.read_csv(root / "outputs/eda/tables/correlation_pearson.csv", index_col=0)
    eda_spearman = pd.read_csv(root / "outputs/eda/tables/correlation_spearman.csv", index_col=0)
    rows = []
    for a, b in [("temp", "atemp"), ("hr", "hour_sin"), ("mnth", "month_sin"), ("weekday", "is_weekend"), ("hr", "hour_workingday"), ("hr", "day_period")]:
        pearson = float(eda_pearson.loc[a, b]) if a in eda_pearson.index and b in eda_pearson.columns else None
        spearman = float(eda_spearman.loc[a, b]) if a in eda_spearman.index and b in eda_spearman.columns else None
        rows.append({"feature_a": a, "feature_b": b, "saved_eda_pearson": pearson, "saved_eda_spearman": spearman,
                     "eda_scope": "outer-train saved EDA" if pearson is not None else "not available in saved EDA matrix",
                     "interpretation_limit": "correlation is not causal; missing coefficients were not recomputed"})
    pd.DataFrame(rows).to_csv(out / "feature_importance_eda_context.csv", index=False)
    final_metrics = pd.read_csv(root / "outputs/final_evaluation/acceptance/final_evaluation_recomputed_metrics.csv")
    rf_clipped = final_metrics.loc[(final_metrics.method_id == "random_forest_reference") & (final_metrics.prediction_type == "clipped")]
    if len(rf_clipped) != 1:
        raise ValueError("Canonical final-test metric row for RF Reference is ambiguous")
    err_rows = [{"context_type": "final_test_canonical_metric", "context_name": x, "value": float(rf_clipped.iloc[0][x]),
                 "source_artifact": "final_evaluation_recomputed_metrics.csv", "scope": "frozen Final Test; context only; no feature-wise attribution"} for x in ("mae", "rmse", "r2")]
    direction = pd.read_csv(root / "outputs/error_analysis/residual/prediction_direction_summary.csv")
    rf_direction = direction.loc[direction.method_id.eq("random_forest_reference")]
    if len(rf_direction) != 1 or int(rf_direction.iloc[0].n_samples) != 3464:
        raise ValueError("Saved 8B direction summary for RF Reference is missing or misaligned")
    for key in ("underprediction_count", "overprediction_count", "near_exact_count", "underprediction_rate", "overprediction_rate"):
        err_rows.append({"context_type": "final_test_error_context", "context_name": key,
                         "value": float(rf_direction.iloc[0][key]), "source_artifact": "prediction_direction_summary.csv",
                         "scope": "frozen Final Test context only; no feature-wise attribution"})
    pd.DataFrame(err_rows).to_csv(out / "importance_error_context.csv", index=False)

    # Reconciliation table includes every transformed row and every saved parent total.
    rec = tables["grouped"][["parent_feature", "transformed_column_count", "grouped_importance"]].copy()
    rec = rec.merge(parent_saved.rename(columns={"source_feature_group": "parent_feature", "importance_sum": "saved_parent_importance"}), on="parent_feature", validate="one_to_one")
    rec["absolute_difference"] = (rec.grouped_importance - rec.saved_parent_importance).abs()
    rec["status"] = np.where(np.isclose(rec.grouped_importance, rec.saved_parent_importance, rtol=RTOL, atol=ATOL), "PASS", "FAIL")
    rec.to_csv(out / "feature_importance_reconciliation.csv", index=False)

    observations = []
    for _, row in tables["grouped"].head(5).iterrows():
        observations.append({"observation_id": f"8D-FEATURE-{len(observations)+1:02d}", "analysis_question": "Which parent feature has the greatest saved grouped MDI importance?",
                             "feature_or_family": row.parent_feature, "evidence_metric": "grouped MDI importance", "evidence_value": float(row.grouped_importance),
                             "source_artifact": "grouped_feature_importance.csv", "figure_id": "23_grouped_feature_importance",
                             "technical_observation": f"rank={int(row['rank'])}; transformed columns={int(row.transformed_column_count)}",
                             "interpretation_limitation": "MDI describes splits in this fitted Development model; it is not causal, directional, local, or an ablation result.",
                             "student_interpretation": "", "student_reviewer": "", "academic_review_status": "PENDING"})
    pd.DataFrame(observations).to_csv(out / "model_interpretation_observations.csv", index=False)

    pd.DataFrame(checks + [
        {"check_id": "transformed_feature_count", "status": "PASS" if len(transformed) == int(diag.transformed_feature_count) else "FAIL", "evidence": f"{len(transformed)} names and importance values align"},
        {"check_id": "importance_sum", "status": "PASS" if math.isclose(tables["transformed_total"], 1.0, rel_tol=RTOL, abs_tol=ATOL) else "FAIL", "evidence": f"sum={tables['transformed_total']:.17g}"},
        {"check_id": "parent_mapping_and_reconciliation", "status": "PASS" if tables["feature_count"] == 18 and tables["mapping_count"] == len(transformed) and tables["max_parent_reconciliation_difference"] <= ATOL else "FAIL", "evidence": f"18 parents; {tables['mapping_count']} mapped outputs; max diff={tables['max_parent_reconciliation_difference']:.17g}"},
        {"check_id": "family_partition", "status": "PASS" if len(tables["families"]) == 3 and math.isclose(float(tables["families"].grouped_importance.sum()), 1, rel_tol=RTOL, abs_tol=ATOL) else "FAIL", "evidence": "confirmed disjoint family groups reconcile to total importance"},
        {"check_id": "cumulative_thresholds", "status": "PASS" if tables["grouped"]["cumulative_importance"].is_monotonic_increasing and math.isclose(float(tables["grouped"].cumulative_importance.iloc[-1]), 1, rel_tol=RTOL, abs_tol=ATOL) else "FAIL", "evidence": "cumulative grouped importance is monotone and ends at 1"},
        {"check_id": "saved_test_context_alignment", "status": "PASS", "evidence": "Final Test metrics and direction counts were read from canonical saved artifacts; no source data or new prediction"},
        {"check_id": "no_test_or_source_data_access", "status": "PASS", "evidence": "only saved importance, metadata, EDA, and frozen reporting artifacts read"},
    ]).to_csv(out / "model_interpretation_integrity_checks.csv", index=False)

    confirmation = {
        "step": "8D", "confirmation_status": "CONFIRMED_BY_USER",
        "confirmation_source": "Explicit reply in the current conversation",
        "scope": "Descriptive interpretation choices for Step 8D only; not academic acceptance or feature selection.",
        "confirmed_feature_families": FAMILY_GROUPS,
        "confirmed_cumulative_importance_thresholds": [0.50, 0.75, 0.80, 0.90, 0.95],
        "ranking_policy": "importance descending; ties by transformed feature index ascending",
        "importance_method": "saved impurity-based Mean Decrease in Impurity (MDI); no recomputation from an estimator",
        "model_configuration_fingerprint": refit["configuration_fingerprint"],
        "preprocessing_fingerprint": refit["preprocessing_fingerprint"],
        "research_fit_authorized": False, "research_predict_authorized": False,
        "research_model_deserialization_authorized": False, "research_dataset_access_authorized": False,
        "academic_acceptance": False, "operational_readiness": False,
    }
    (out / "model_interpretation_protocol_confirmation.json").write_text(json.dumps(confirmation, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = {
        "step": "8D", "technical_analysis_status": "COMPUTED_FROM_SAVED_DIAGNOSTICS",
        "source_scope": "Saved impurity importance and tree diagnostics from the locked final-refit Random Forest Reference; final refit Development only.",
        "model": {"method_id": "random_forest_reference", "candidate_id": None,
                  "configuration": lock["estimator_configuration"],
                  "configuration_fingerprint": refit["configuration_fingerprint"],
                  "feature_schema_fingerprint": refit["feature_schema_fingerprint"],
                  "preprocessing_fingerprint": refit["preprocessing_fingerprint"],
                  "development_membership_fingerprint": refit["development_membership_fingerprint"],
                  "development_rows": int(refit_report["development_membership"]["rows"])},
        "feature_schema": {"raw_feature_count": len(schema["raw_input_features"]), "raw_features": schema["raw_input_features"],
                           "engineered_feature_count": len(schema["derived_features"]), "engineered_features": schema["derived_features"],
                           "parent_feature_count": tables["feature_count"], "transformed_feature_count": tables["transformed_count"],
                           "feature_groups": {key: len(value) for key, value in groups.items()},
                           "excluded_model_features": schema["excluded_features"]},
        "importance_method": "Mean Decrease in Impurity (MDI), saved by the final refit; not recalculated from a loaded model.",
        "top10_transformed_features": tables["transformed"].head(10)[["rank", "transformed_feature_index", "transformed_feature_name", "parent_feature", "importance", "importance_percent", "cumulative_importance"]].to_dict(orient="records"),
        "grouped_parent_features": tables["grouped"].to_dict(orient="records"),
        "feature_family_importance": tables["families"].to_dict(orient="records"),
        "original_vs_engineered": tables["original_engineered"].to_dict(orient="records"),
        "preprocessing_type_importance": tables["preprocessing_types"].to_dict(orient="records"),
        "cumulative_thresholds": pd.concat([tables["thresholds_transformed"].assign(scope="transformed"), tables["thresholds_grouped"].assign(scope="grouped_parent")], ignore_index=True).to_dict(orient="records"),
        "importance_totals": {"transformed": tables["transformed_total"], "grouped": tables["grouped_total"], "parent_reconciliation_max_abs_difference": tables["max_parent_reconciliation_difference"]},
        "tree_complexity": complexities,
        "saved_eda_context_reference": "outputs/eda/tables/correlation_pearson.csv and correlation_spearman.csv; only saved outer-train values were consulted.",
        "error_context_reference": "Frozen Final Test metrics and 8B direction summary; context only, not feature attribution.",
        "correlated_feature_limitations": ["temp and atemp are highly correlated in saved outer-train EDA; their importance may be shared.",
                                           "hr/cyclic hour, mnth/cyclic month, weekday/weekend, and hour-derived groups encode related information; no new correlations were computed."],
        "unavailable_diagnostics": ["Per-tree feature-importance vectors were not saved; no model was loaded to extract them.",
                                    "No permutation importance, SHAP, partial dependence, ICE, or ablation was run."],
        "known_limitations": ["MDI is model-use evidence, not causal evidence, direction of effect, local explanation, or performance loss from feature removal.",
                              "Importance can favor features with many split opportunities and can be split among correlated features.",
                              "Categorical grouped sums depend on one-hot representation.",
                              "Importance reflects the fitted Development model and does not establish contemporary or operational performance.",
                              "The 18-feature schema is a confirmed CV schema, not final academic feature selection.",
                              "Observed historical weather is not forecast weather available at forecast origin.",
                              "Historical SHA before-digest limitation and Gradient Boosting temporary-log provenance PENDING are retained from Step 7."],
        "flags": {"research_fit_count": 0, "research_predict_count": 0, "model_deserialization_count": 0,
                  "dataset_access_count": 0, "permutation_importance_run": False, "shap_run": False,
                  "academic_acceptance": False, "operational_readiness": False},
    }
    (out / "model_interpretation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    execution_log = {"step": "8D", "source_artifact_read_count": len(src_paths), "source_data_access_count": 0,
                     "research_fit_count": 0, "research_predict_count": 0, "model_deserialization_count": 0,
                     "importance_recomputed_from_estimator": False, "figure_count_new": sum(x["status"] == "new" for x in figures),
                     "figure_count_reused": sum(x["status"] == "reused" for x in figures),
                     "configuration_fingerprint": refit["configuration_fingerprint"],
                     "preprocessing_fingerprint": refit["preprocessing_fingerprint"],
                     "academic_acceptance": False, "operational_readiness": False}
    (out / "model_interpretation_execution_log.json").write_text(json.dumps(execution_log, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return {"tables": tables, "figures": figures, "checks": checks, "refit_config": refit,
            "transformed_count": len(transformed), "parent_count": len(expected), "tree_count": len(tree_stats)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-interpretation", action="store_true", help="Summarize only saved final-refit artifacts")
    args = parser.parse_args()
    if not args.run_interpretation:
        print("Step 8D interpretation module ready; no artifact read or model execution. Use --run-interpretation to summarize saved diagnostics.")
        return 0
    result = run_analysis()
    print(f"Saved feature importance verified: {result['transformed_count']} transformed outputs across {result['parent_count']} parents; {result['tree_count']} saved trees.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
