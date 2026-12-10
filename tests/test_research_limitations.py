import json
from pathlib import Path

import pytest

from src import research_limitations as rl


def valid_handoff():
    return dict(rl.REQUIRED_8D_FLAGS, technical_acceptance="PASS")


def test_valid_step8d_handoff_passes_all_expected_flags():
    assert all(row["status"] == "PASS" for row in rl.validate_step8d_handoff(valid_handoff()))


def test_invalid_step8d_handoff_is_a_blocker():
    handoff = valid_handoff()
    handoff["research_dataset_access_authorized"] = True
    assert any(row["status"] == "FAIL" for row in rl.validate_step8d_handoff(handoff))


def test_missing_source_evidence_fails_claim_validation():
    assert rl.validate_research_claims([{"claim_text": "A bounded claim"}])


def test_unsupported_geographic_claim_is_rejected():
    row = {"claim_text": "Validated in HCMC", "source_artifact": "report.json", "verification_status": "VERIFIED"}
    assert rl.validate_research_claims([row])


def test_supported_claim_with_qualification_passes():
    row = {"claim_text": "Historical test result on observed rows", "source_artifact": "report.json", "verification_status": "VERIFIED"}
    assert rl.validate_research_claims([row]) == []


@pytest.mark.parametrize("value,expected", [(True, "ACHIEVED"), (False, "NOT_ACHIEVED"), (None, "NOT_EVALUATED")])
def test_objective_status_mapping(value, expected):
    assert rl.objective_status(value) == expected


def test_readiness_stays_false_when_a_mandatory_check_fails():
    report = {"inherited_provenance_limitations": ["kept"]}
    handoff = rl.readiness_handoff([{"check_id": "source", "status": "FAIL"}], report)
    assert handoff["ready_for_error_analysis_final_acceptance"] is False
    assert handoff["step8_technical_acceptance"] is False


def test_pending_mandatory_check_does_not_open_readiness():
    handoff = rl.readiness_handoff([{"check_id": "source", "status": "PENDING"}], {})
    assert handoff["limitations_and_practical_applications_complete"] is False


def test_readiness_never_claims_academic_or_operational_acceptance():
    handoff = rl.readiness_handoff([{"check_id": "source", "status": "PASS"}], {})
    assert handoff["academic_acceptance"] is False
    assert handoff["operational_readiness"] is False


def test_strict_json_rejects_nan(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        rl.strict_json_load(path)


def test_strict_json_writer_rejects_infinity(tmp_path):
    with pytest.raises(ValueError):
        rl.strict_json_dump(tmp_path / "bad.json", {"value": float("inf")})


def test_observation_student_fields_are_blank_in_builder_source():
    source = Path(rl.__file__).read_text(encoding="utf-8")
    assert '"student_interpretation":""' in source
    assert '"student_reviewer":""' in source
    assert '"academic_review_status":"PENDING"' in source


def test_module_has_no_training_or_inference_imports():
    source = Path(rl.__file__).read_text(encoding="utf-8").lower()
    assert "joblib.load" not in source
    assert "model.fit(" not in source
    assert "model.predict(" not in source
    assert "read_csv(\"data/" not in source


def test_future_experiment_status_contract_is_explicit():
    source = Path(rl.__file__).read_text(encoding="utf-8")
    assert '"execution_status":"NOT_STARTED"' in source
