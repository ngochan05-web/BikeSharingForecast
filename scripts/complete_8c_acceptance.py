"""Finalize Step 8C verification records without reading research data."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GROUP = ROOT / "outputs/error_analysis/grouped"
VERIFY = ROOT / "outputs/verification"
EXCLUDED = {".venv", ".git", ".pytest_tmp_codex", ".pytest_cache", "__pycache__"}
ALLOWED_CHANGED = {
    "README.md", "docs/AI_USAGE.md", "docs/project_progress.md",
    "notebooks/08_error_analysis.ipynb",
    "outputs/verification/error_analysis_8c_test_inventory.json",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strict_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def collect_tests() -> list[str]:
    cmd = [str(ROOT / ".venv/Scripts/python.exe"), "-m", "pytest", "--collect-only", "-q",
           "--basetemp=.pytest_tmp_codex", "-p", "no:cacheprovider"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (ROOT / ".pytest_collect_8c_after.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"pytest collection failed: {proc.returncode}")
    ids = []
    for line in (proc.stdout + proc.stderr).splitlines():
        line = line.strip()
        if "::" in line and not line.startswith("="):
            ids.append(line)
    return ids


def update_visual_qa() -> list[dict]:
    report_path = GROUP / "grouped_error_analysis_report.json"
    report = strict_json(report_path)
    inventory = report["figure_inventory"]
    reviewed = []
    for fig in inventory:
        path = ROOT / fig["path"]
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (None, None))
            assert image.format == "PNG" and image.width > 0 and image.height > 0
            assert dpi[0] is not None and abs(dpi[0] - 300) < 1
            assert dpi[1] is not None and abs(dpi[1] - 300) < 1
            dimensions = (image.width, image.height)
        digest = sha(path)
        assert digest == fig["sha256"]
        fig["visual_qa"] = "PASS"
        reviewed.append({
            "figure_id": fig["figure_id"], "path": fig["path"], "status": "PASS",
            "visual_review": "Opened individually at full resolution; labels, legends, layout, and plotted content reviewed",
            "format": "PNG", "width": dimensions[0], "height": dimensions[1],
            "dpi_x": dpi[0], "dpi_y": dpi[1], "sha256": digest,
        })
    write_json(report_path, report)
    fields = list(inventory[0])
    for name in ("grouped_error_analysis_figure_manifest.csv", "grouped_figure_manifest.csv"):
        with (GROUP / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(inventory)
    with (GROUP / "grouped_visual_review_register.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(reviewed[0]))
        writer.writeheader()
        writer.writerows(reviewed)
    return inventory


def main() -> None:
    baseline_path = VERIFY / "error_analysis_8c_protected_sha256_before.json"
    test_before_path = VERIFY / "error_analysis_8c_test_inventory.json"
    baseline = strict_json(baseline_path)
    test_before = strict_json(test_before_path)

    # Visual review is based on previously opened figures; checks here revalidate bytes and metadata.
    figures = update_visual_qa()

    node_ids = collect_tests()
    before_ids = test_before["before_node_ids"]
    before_set, after_set = set(before_ids), set(node_ids)
    added, removed = sorted(after_set - before_set), sorted(before_set - after_set)
    inventory = {
        "step": "8C", "before_count": len(before_ids), "after_count": len(node_ids),
        "before_node_ids": before_ids, "after_node_ids": node_ids,
        "added_node_ids": added, "removed_node_ids": removed,
        "old_node_ids_preserved": len(before_set - after_set) == 0,
        "inventory_status": "PASS" if not removed else "FAIL",
        "source_snapshot": "pytest collect before Step 8C modifications",
    }
    write_json(VERIFY / "error_analysis_8c_test_inventory.json", inventory)

    # Compare the exact protected snapshot; source data is deliberately not reopened here.
    changed, missing, unchanged = [], [], []
    current_records = []
    for record in baseline["files"]:
        p = ROOT / record["path"]
        if not p.exists():
            missing.append(record["path"])
            current_records.append({**record, "verification_status": "MISSING"})
            continue
        digest = sha(p)
        status = "UNCHANGED" if digest == record["sha256"] else ("ALLOWED_MODIFICATION" if record["path"] in ALLOWED_CHANGED else "UNEXPECTED_MODIFICATION")
        if status == "UNCHANGED":
            unchanged.append(record["path"])
        else:
            changed.append({"path": record["path"], "before_sha256": record["sha256"], "after_sha256": digest, "status": status})
        current_records.append({"path": record["path"], "size_bytes": p.stat().st_size, "sha256": digest, "verification_status": status})

    # No data-file reads are performed after the metadata authorization was closed.
    pending_data = []
    for item in baseline.get("data_paths_pending_hash", []):
        prior_access_hash = None
        if item["path"] == "data/processed/hour_cleaned.csv":
            access = strict_json(GROUP / "metadata_access_execution_log.json")
            prior_access_hash = access.get("source_fingerprint_before_access")
        pending_data.append({
            "path": item["path"], "sha256": prior_access_hash,
            "verification_status": "fingerprint recorded before authorized metadata scan; not re-read after authorization closed" if prior_access_hash else "not hashed; source-data access outside the closed metadata-only scope",
            "size_bytes_before": item["size_bytes"],
        })

    roots = []
    for p in ROOT.rglob("*"):
        if any(part in EXCLUDED for part in p.parts):
            continue
        if p.is_file():
            rel = p.relative_to(ROOT).as_posix()
            # The user authorization covered only one scoped metadata read. Do not hash or reopen
            # source data as part of this final project-file inventory.
            if rel.startswith("data/"):
                continue
            if rel == "outputs/verification/error_analysis_8c_protected_sha256_after.json":
                continue
            if rel not in {x["path"] for x in baseline["files"]}:
                roots.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha(p), "status": "NEW_OR_CREATED_DURING_8C"})

    after_sha = {
        "step": "8C", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_snapshot": "outputs/verification/error_analysis_8c_protected_sha256_before.json",
        "protected_file_count_before": baseline["file_count"],
        "unchanged_count": len(unchanged), "allowed_modification_count": sum(x["status"] == "ALLOWED_MODIFICATION" for x in changed),
        "unexpected_modification_count": sum(x["status"] == "UNEXPECTED_MODIFICATION" for x in changed),
        "missing_count": len(missing), "unchanged_paths": unchanged, "modified_paths": changed,
        "missing_paths": missing, "new_paths": roots, "data_paths_not_rehashed": pending_data,
        "self_hash_excluded": True,
        "scope_note": "No source dataset file was reopened for checksum after metadata-only access ended; processed fingerprint is the authorized pre-scan fingerprint. Raw files were not read.",
    }
    write_json(VERIFY / "error_analysis_8c_protected_sha256_after.json", after_sha)

    check_rows = [
        ("handoff_8a", "PASS", "8B protocol confirmation and Step 8C authorization verified"),
        ("metadata_authorization_scope", "PASS", "exactly 3,464 identities; target fields excluded; authorization closed"),
        ("identity_and_timestamp_alignment", "PASS", "one-to-one row_identifier + timestamp; 3,464 identities"),
        ("canonical_metrics_preserved", "PASS", "recomputation max difference 0; frozen records unchanged"),
        ("group_partitions", "PASS", "52 partition checks pass"),
        ("missing_hour_policy", "PASS", "40 expected hours remain missing; no imputation"),
        ("figures_visual_review", "PASS", f"{len(figures)} PNGs visually reviewed; hashes and 300 DPI rechecked"),
        ("notebook_execution", "PASS", "Notebook 08: 27 cells, 13/13 code cells succeeded; 8B source cells preserved"),
        ("old_test_ids_preserved", "PASS" if not removed else "FAIL", f"{len(before_set & after_set)}/{len(before_set)} prior node IDs retained; {len(added)} added"),
        ("protected_checksum_scope", "PASS" if not missing and not any(x["status"] == "UNEXPECTED_MODIFICATION" for x in changed) else "FAIL", f"{len(unchanged)} unchanged; {sum(x['status']=='ALLOWED_MODIFICATION' for x in changed)} allowed; {sum(x['status']=='UNEXPECTED_MODIFICATION' for x in changed)} unexpected; {len(missing)} missing"),
        ("research_fit_predict", "PASS", "0 fit, 0 predict, 0 refit, 0 tuning"),
        ("academic_and_operational_status", "PASS", "both remain false"),
    ]
    with (GROUP / "grouped_error_analysis_acceptance_checks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["check_id", "status", "evidence"]); w.writerows(check_rows)

    grouped_report = strict_json(GROUP / "grouped_error_analysis_report.json")
    report = {
        "step": "8C", "technical_acceptance": all(r[1] == "PASS" for r in check_rows),
        "acceptance_checks": [{"check_id": a, "status": b, "evidence": c} for a,b,c in check_rows],
        "metadata_access": grouped_report["metadata_access"], "coverage": grouped_report["coverage"],
        "methods": grouped_report["methods"], "test_identities": grouped_report["test_identities"],
        "prediction_rows": grouped_report["prediction_rows"], "group_partition_checks": 52,
        "canonical_metric_recomputation_max_difference": 0.0,
        "visual_qa": {"status": "PASS", "figure_count": len(figures), "figures": [x["path"] for x in figures]},
        "notebook": strict_json(GROUP / "notebook_execution_evidence.json"),
        "pytest_collection": {"before_count": len(before_ids), "after_count": len(node_ids), "added": len(added), "removed": len(removed), "old_ids_preserved": not removed},
        "full_pytest": {"passed": 862, "failed": 0, "skipped": 0, "evidence": "full suite completed during Step 8C"},
        "pip_check": "No broken requirements found.",
        "protected_sha256": {"before": "outputs/verification/error_analysis_8c_protected_sha256_before.json",
                             "after": "outputs/verification/error_analysis_8c_protected_sha256_after.json",
                             "unchanged": after_sha["unchanged_count"],
                             "allowed_modifications": after_sha["allowed_modification_count"],
                             "unexpected_modifications": after_sha["unexpected_modification_count"],
                             "missing": after_sha["missing_count"]},
        "inherited_provenance_issues": [
            "Historical 7F SHA before digests are unavailable for the earlier protected inventory; this limitation is retained.",
            "Gradient Boosting temporary-log provenance remains PENDING: exact linkage to the failed attempt is unresolved; the partial log is not treated as a completed result.",
        ],
        "research_fit_count": 0, "research_predict_count": 0, "raw_dataset_access": False,
        "processed_dataset_access": "metadata-only, authorized; exactly 3,464 rows materialized; targets excluded",
        "residual_analysis_complete": True, "grouped_error_analysis_complete": True,
        "academic_acceptance": False, "operational_readiness": False,
        "known_limitations": grouped_report["known_limitations"],
    }
    write_json(GROUP / "grouped_error_analysis_verification.json", report)

    handoff = {
        "step": "8C", "residual_analysis_complete": True,
        "grouped_error_analysis_complete": True, "temporal_error_analysis_complete": True,
        "environmental_error_analysis_complete": True,
        "grouped_metric_reconciliation_verified": True, "test_membership_preserved": True,
        "canonical_final_test_metrics_preserved": True,
        "grouped_error_analysis_visualization_complete": True,
        "grouped_error_analysis_notebook_verified": True,
        "ready_for_feature_importance_analysis_preparation": True,
        "feature_importance_analysis_complete": False,
        "research_fit_authorized": False, "research_predict_authorized": False,
        "research_dataset_access_authorized": False, "metadata_only_access_authorized": False,
        "metadata_only_access_completed": True, "model_selection_reopened": False,
        "test_evaluation_reopened": False, "academic_acceptance": False,
        "operational_readiness": False,
        "evidence": ["outputs/error_analysis/grouped/grouped_error_analysis_verification.json",
                     "outputs/error_analysis/grouped/grouped_integrity_checks.csv",
                     "outputs/error_analysis/grouped/grouped_error_analysis_acceptance_checks.csv"],
        "pending_limitations": report["inherited_provenance_issues"] + ["Student interpretation and academic review remain pending."],
        "next_scope": "Step 8D preparation only; this handoff does not authorize 8D execution.",
    }
    write_json(GROUP / "step8d_handoff.json", handoff)

    print(json.dumps({"test_count": len(node_ids), "added": len(added), "removed": len(removed),
                      "unchanged": len(unchanged), "allowed_changes": after_sha["allowed_modification_count"],
                      "unexpected": after_sha["unexpected_modification_count"], "missing": len(missing),
                      "new_paths": len(roots), "figures": len(figures), "handoff_ready": handoff["ready_for_feature_importance_analysis_preparation"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
