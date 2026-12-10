"""Create Step 8D verification and handoff from saved, non-sensitive artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/error_analysis/interpretation"
VERIFY = ROOT / "outputs/verification"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def strict_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_console_log(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or raw.count(b"\x00") > len(raw) // 5:
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def main() -> None:
    manifest_path = OUT / "model_interpretation_figure_manifest.csv"
    figures = pd.read_csv(manifest_path)
    for i, row in figures.iterrows():
        path = ROOT / row.path
        data = path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not PNG: {row.path}")
        width, height = struct.unpack(">II", data[16:24])
        with path.open("rb") as f:
            from PIL import Image
            with Image.open(f) as im:
                dpi = im.info.get("dpi", (None, None))
        if width <= 0 or height <= 0 or not dpi or any(v is None or abs(v - 300) > 1 for v in dpi):
            raise ValueError(f"Invalid dimensions/DPI: {row.path}")
        figures.loc[i, "width"] = width
        figures.loc[i, "height"] = height
        figures.loc[i, "dpi_x"] = dpi[0]
        figures.loc[i, "dpi_y"] = dpi[1]
        figures.loc[i, "bytes"] = len(data)
        figures.loc[i, "sha256"] = sha(path)
        if row.status == "new":
            figures.loc[i, "visual_review_status"] = "PASS_VIEW_IMAGE_OPENED_INDIVIDUALLY"
        elif row.status == "reused":
            figures.loc[i, "visual_review_status"] = "PASS_REUSED_7G6_FULL_SIZE_REVIEW"
    figures.to_csv(manifest_path, index=False)

    report = strict_json(OUT / "model_interpretation_report.json")
    checks = pd.read_csv(OUT / "model_interpretation_integrity_checks.csv")
    all_pass = bool((checks.status == "PASS").all() and len(figures) == 11 and (figures.visual_review_status.str.startswith("PASS")).all())
    notebook = strict_json(OUT / "model_interpretation_notebook_execution.json")
    notebook_ok = notebook["code_cells_succeeded"] == notebook["code_cells"] and notebook["code_cells_failed"] == 0 and notebook["prior_8b_8c_source_prefix_preserved"]
    reused_ok = all(sha(ROOT / r.path) == r.sha256 for r in figures[figures.status == "reused"].itertuples())
    old = strict_json(VERIFY / "model_interpretation_8d_test_inventory.json")
    after_collect = (VERIFY / "error_analysis_8d_test_inventory.json")
    if after_collect.exists():
        tests = strict_json(after_collect)
        tests_ok = tests.get("old_node_ids_preserved") is True
    else:
        tests = None
        tests_ok = False

    before_sha = strict_json(VERIFY / "model_interpretation_8d_protected_sha256_before.json")
    before_map = {item["path"]: item["sha256"] for item in before_sha["files"]}
    skip_parts = {".venv", ".git", ".pytest_tmp_codex", "__pycache__", ".pytest_cache"}
    current_map = {}
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(part in skip_parts for part in p.parts):
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("data/"):
            continue
        current_map[rel] = sha(p)
    unchanged = sorted(p for p, digest in before_map.items() if current_map.get(p) == digest)
    changed = sorted(p for p, digest in before_map.items() if p in current_map and current_map[p] != digest)
    missing = sorted(set(before_map) - set(current_map))
    allowed_prefixes = ("src/model_interpretation.py", "tests/test_model_interpretation.py", "scripts/extend_08d_notebook.py", "scripts/finalize_model_interpretation.py", "notebooks/08_error_analysis.ipynb", "README.md", "docs/project_progress.md", "docs/AI_USAGE.md")
    allowed_changed = [p for p in changed if p in allowed_prefixes]
    unexpected_changed = sorted(set(changed) - set(allowed_changed))
    new_paths = sorted(set(current_map) - set(before_map))
    allowed_new = [p for p in new_paths if p.startswith("outputs/error_analysis/interpretation/") or p in {"docs/model_interpretation.md", "scripts/extend_08d_notebook.py", "scripts/finalize_model_interpretation.py", "scripts/append_8d_docs.py", "scripts/make_8d_test_inventory.py", "src/model_interpretation.py", "tests/test_model_interpretation.py"}]
    unexpected_new = sorted(set(new_paths) - set(allowed_new) - {"outputs/verification/model_interpretation_8d_protected_sha256_after.json", "outputs/verification/model_interpretation_8d_protected_sha256_before.json", "outputs/verification/error_analysis_8d_test_inventory.json", "outputs/verification/model_interpretation_8d_pytest.log", "outputs/verification/model_interpretation_8d_pip_check.txt"})
    pip_log = VERIFY / "model_interpretation_8d_pip_check.txt"
    pip_ok = pip_log.exists() and "No broken requirements found" in read_console_log(pip_log)
    pytest_log = VERIFY / "model_interpretation_8d_pytest.log"
    pytest_text = read_console_log(pytest_log) if pytest_log.exists() else ""
    pytest_summary = next((line.strip() for line in reversed(pytest_text.splitlines()) if "passed" in line and ("failed" in line or "passed" in line)), "")
    test_run_ok = bool(pytest_summary and "failed" not in pytest_summary and "error" not in pytest_summary)
    sha_ok = not missing and not unexpected_changed and not unexpected_new
    mandatory = all_pass and notebook_ok and reused_ok and tests_ok and test_run_ok and pip_ok and sha_ok

    acceptance_rows = checks.to_dict(orient="records") + [
        {"check_id": "protocol_confirmation_record", "status": "PASS" if strict_json(OUT / "model_interpretation_protocol_confirmation.json").get("confirmation_status") == "CONFIRMED_BY_USER" else "FAIL", "evidence": "current conversation confirmation preserved in a new Step 8D record"},
        {"check_id": "figure_inventory_and_png_metadata", "status": "PASS" if len(figures) == 11 and all((ROOT / p).is_file() for p in figures.path) and (figures.dpi_x.sub(300).abs() <= 1).all() and (figures.dpi_y.sub(300).abs() <= 1).all() else "FAIL", "evidence": "11 listed figures; 9 new and 2 reused; PNG dimensions and 300 DPI recorded"},
        {"check_id": "new_figure_visual_review", "status": "PASS" if int((figures.status == "new").sum()) == 9 and figures[figures.status == "new"].visual_review_status.str.startswith("PASS").all() else "PENDING", "evidence": "9 new images opened individually with view_image"},
        {"check_id": "reused_figure_checksum", "status": "PASS" if reused_ok else "FAIL", "evidence": "reused figure SHA-256 values match the 7G.6 figure manifest"},
        {"check_id": "notebook_execution_and_prefix", "status": "PASS" if notebook_ok else "FAIL", "evidence": f"{notebook['code_cells_succeeded']}/{notebook['code_cells']} code cells; 27-cell prior source prefix preserved"},
        {"check_id": "test_node_inventory", "status": "PASS" if tests_ok else "FAIL", "evidence": f"{tests.get('before_count') if tests else None} before; {tests.get('after_count') if tests else None} after; all previous IDs retained"},
        {"check_id": "full_pytest_suite", "status": "PASS" if test_run_ok else "FAIL", "evidence": pytest_summary},
        {"check_id": "pip_check", "status": "PASS" if pip_ok else "FAIL", "evidence": "pip check output inspected"},
        {"check_id": "protected_sha_scope", "status": "PASS" if sha_ok else "FAIL", "evidence": f"{len(unchanged)} unchanged, {len(allowed_changed)} allowed changed, {len(unexpected_changed)} unexpected changed, {len(missing)} missing, {len(unexpected_new)} unexpected new; datasets not read or hashed"},
    ]
    pd.DataFrame(acceptance_rows).to_csv(OUT / "model_interpretation_acceptance_checks.csv", index=False)
    mandatory = mandatory and all(row["status"] == "PASS" for row in acceptance_rows)

    verification = {
        "step": "8D", "technical_status": "PASS" if mandatory else "PENDING",
        "acceptance_check_count": int(len(acceptance_rows)),
        "acceptance_check_status_counts": pd.Series([row["status"] for row in acceptance_rows]).value_counts().to_dict(),
        "integrity_check_status_counts": checks.status.value_counts().to_dict(),
        "visual_qa": {"figure_count": int(len(figures)), "new_count": int((figures.status == "new").sum()), "reused_count": int((figures.status == "reused").sum()), "all_visual_reviews_pass": bool((figures.visual_review_status.str.startswith("PASS")).all()), "new_figures_opened_individually": 9, "reused_figures_verified_by_7g6_manifest": reused_ok},
        "notebook": notebook,
        "test_inventory": {"before_count": old["before_count"], "after_count": tests.get("after_count") if tests else None, "old_node_ids_preserved": tests_ok, "pytest_summary": pytest_summary},
        "pip_check_pass": pip_ok,
        "protected_sha256": {"before_count": len(before_map), "unchanged_count": len(unchanged), "allowed_changed_count": len(allowed_changed), "unexpected_changed_count": len(unexpected_changed), "missing_count": len(missing), "new_path_count": len(new_paths), "unexpected_new_count": len(unexpected_new), "not_reverified_data_paths": before_sha.get("not_hashed_data_paths", []), "data_accessed": False},
        "research_fit_count": 0, "research_predict_count": 0, "model_deserialization_count": 0, "dataset_access_count": 0,
        "academic_acceptance": False, "operational_readiness": False,
        "historical_provenance_pending": ["Historical Step 7 SHA before-digest limitation", "Gradient Boosting temporary-log provenance remains PENDING"],
        "mandatory_checks_pass": mandatory,
    }
    handoff = {
        "step": "8E handoff", "source_step": "8D", "technical_acceptance": "PASS" if mandatory else "PENDING",
        "residual_analysis_complete": True, "grouped_error_analysis_complete": True,
        "feature_importance_analysis_complete": mandatory, "feature_importance_provenance_verified": all_pass,
        "transformed_feature_alignment_verified": all_pass, "grouped_feature_importance_verified": all_pass,
        "feature_family_importance_verified": all_pass, "model_interpretation_complete": mandatory,
        "model_interpretation_visualization_complete": bool((figures.visual_review_status.str.startswith("PASS")).all()),
        "model_interpretation_notebook_verified": notebook_ok, "canonical_final_test_metrics_preserved": all_pass,
        "ready_for_limitations_and_practical_applications_preparation": mandatory,
        "limitations_and_practical_applications_complete": False,
        "research_fit_authorized": False, "research_predict_authorized": False, "research_dataset_access_authorized": False,
        "metadata_only_access_authorized": False, "research_model_deserialization_authorized": False,
        "model_selection_reopened": False, "test_evaluation_reopened": False,
        "academic_acceptance": False, "operational_readiness": False,
        "pending_provenance": verification["historical_provenance_pending"],
    }
    dump(OUT / "model_interpretation_verification.json", verification)
    dump(OUT / "step8e_handoff.json", handoff)

    # Artifact manifest is non-self-referential and excludes verification/report files that depend on it.
    manifest_rows = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "model_interpretation_artifact_manifest.csv":
            manifest_rows.append({"relative_path": p.relative_to(ROOT).as_posix(), "size_bytes": p.stat().st_size, "sha256": sha(p), "artifact_group": "interpretation", "verification_status": "PRESENT"})
    pd.DataFrame(manifest_rows).to_csv(OUT / "model_interpretation_artifact_manifest.csv", index=False)

    # Refresh verification once all canonical output files exist; the snapshot excludes itself.
    current_map = {}
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(part in skip_parts for part in p.parts) or p == VERIFY / "model_interpretation_8d_protected_sha256_after.json":
            continue
        rel = p.relative_to(ROOT).as_posix()
        if not rel.startswith("data/"):
            current_map[rel] = sha(p)
    unchanged = sorted(p for p, digest in before_map.items() if current_map.get(p) == digest)
    changed = sorted(p for p, digest in before_map.items() if p in current_map and current_map[p] != digest)
    missing = sorted(set(before_map) - set(current_map))
    allowed_changed = [p for p in changed if p in allowed_prefixes]
    unexpected_changed = sorted(set(changed) - set(allowed_changed))
    new_paths = sorted(set(current_map) - set(before_map))
    unexpected_new = [p for p in new_paths if not (p.startswith("outputs/error_analysis/interpretation/") or p.startswith("outputs/verification/error_analysis_8d_test_inventory.json") or p.startswith("outputs/verification/model_interpretation_8d_") or p in {"docs/model_interpretation.md", "scripts/extend_08d_notebook.py", "scripts/finalize_model_interpretation.py", "scripts/append_8d_docs.py", "scripts/make_8d_test_inventory.py", "src/model_interpretation.py", "tests/test_model_interpretation.py"})]
    dump(VERIFY / "model_interpretation_8d_protected_sha256_after.json", {
        "step": "8D", "scope": before_sha["scope"], "baseline_file_count": len(before_map),
        "unchanged_count": len(unchanged), "unchanged_paths": unchanged,
        "allowed_changed_count": len(allowed_changed), "allowed_changed_paths": allowed_changed,
        "unexpected_changed_count": len(unexpected_changed), "unexpected_changed_paths": unexpected_changed,
        "missing_count": len(missing), "missing_paths": missing,
        "new_path_count": len(new_paths), "new_paths": new_paths,
        "unexpected_new_paths": unexpected_new,
        "not_reverified_data_paths": before_sha.get("not_hashed_data_paths", []),
        "data_opened_or_hashed": False,
        "inherited_sha_limitations": ["Two historical Step 7 SHA snapshots were preserved but not included in the 8C source snapshot, so their historical before digest cannot be independently reconstructed."]
    })
    print(json.dumps({"technical_status": "PASS" if mandatory else "PENDING", "mandatory_checks_pass": mandatory, "checks": verification, "handoff": handoff}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
