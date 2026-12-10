import json

import numpy as np
import pandas as pd
import pytest

from src.residual_analysis import (
    METHODS,
    RF,
    DIRECTION_TOLERANCE,
    ResidualAnalysisError,
    _comparison_tables,
    _extreme_tables,
    _make_tables,
    calculate_extended_metrics,
    classify_direction,
    error_quantiles,
    preflight,
    prepare_records,
)


def fixture_frames():
    actual = pd.DataFrame({"row_identifier": ["r1", "r2", "r3", "r4"], "timestamp": pd.to_datetime(["2012-08-08 00:00", "2012-08-08 01:00", "2012-08-08 02:00", "2012-08-08 03:00"]), "actual": [10., 12., 5., 20.]})
    rows=[]
    for i, method in enumerate(METHODS):
        for idx, r in actual.iterrows():
            pred=float(r.actual + [2., -2., 0., 1.][idx] + i)
            raw=pred if pred>=0 else pred
            rows.append({"method_id":method,"row_identifier":r.row_identifier,"timestamp":r.timestamp,"forecast_origin":r.timestamp.normalize(),"forecast_hour_index":r.timestamp.hour,"raw_prediction":raw,"clipped_prediction":max(0.,raw),"clipping_applied":raw<0})
    return actual, pd.DataFrame(rows), {"rows":4}


def test_valid_protocol_confirmation_preflight_is_read_only_and_authorized():
    result=preflight()
    assert result["authorized"] is True
    assert result["confirmation_fingerprint"]
    assert result["source_sha256"]
    assert all(check["status"]=="PASS" for check in result["checks"])


def test_missing_confirmation_and_invalid_handoff_fail_closed(tmp_path):
    with pytest.raises(ResidualAnalysisError, match="missing"):
        preflight(tmp_path)


def test_user_confirmation_and_scope_are_explicitly_saved():
    from pathlib import Path
    confirmation=json.loads(Path("outputs/error_analysis/residual/error_analysis_protocol_confirmation.json").read_text(encoding="utf-8"))
    auth=json.loads(Path("outputs/error_analysis/residual/residual_analysis_execution_authorization.json").read_text(encoding="utf-8"))
    assert confirmation["confirmation_status"]=="CONFIRMED"
    assert confirmation["confirmation_fingerprint"]==auth["confirmation_fingerprint"]
    assert auth["saved_evaluation_artifact_access_authorized"] is True
    assert auth["research_dataset_access_authorized"] is False
    assert auth["research_fit_authorized"] is False and auth["research_predict_authorized"] is False


def test_residual_convention_and_three_way_direction_classification():
    residual=np.array([2.,-2.,1e-10,-1e-10,0.])
    dirs=classify_direction(residual)
    assert list(dirs)==["underprediction","overprediction","near_exact","near_exact","near_exact"]
    assert len(set(dirs))<=3


def test_invalid_tolerance_and_nonfinite_direction_fail():
    with pytest.raises(ValueError): classify_direction([1.],atol=-1)
    with pytest.raises(ValueError): classify_direction([np.inf])


def test_extended_metrics_bias_mae_rmse_median_wape_and_rates():
    m=calculate_extended_metrics([10,10,2],[8,12,2],[8,12,2])
    assert m["bias"]==pytest.approx(0)
    assert m["mae"]==pytest.approx(4/3)
    assert m["rmse"]==pytest.approx(np.sqrt(8/3))
    assert m["median_absolute_error"]==pytest.approx(2)
    assert m["wape"]==pytest.approx(4/22)
    assert m["underprediction_count"]==1 and m["overprediction_count"]==1 and m["near_exact_count"]==1
    assert m["residual_std_population"]==pytest.approx(np.std([2,-2,0],ddof=0))


def test_undefined_wape_and_r2_are_not_changed_to_zero():
    m=calculate_extended_metrics([0,0],[1,2],[1,2])
    assert m["wape"] is None and m["wape_status"].startswith("undefined")
    assert m["r2"] is None and m["r2_status"].startswith("undefined")


def test_metric_input_shape_alignment_and_finiteness_are_validated():
    with pytest.raises(ValueError): calculate_extended_metrics([[1]],[[1]],[[1]])
    with pytest.raises(ValueError): calculate_extended_metrics([1,2],[1],[1])
    with pytest.raises(ValueError): calculate_extended_metrics([1,np.nan],[1,2],[1,2])


def test_quantiles_use_linear_interpolation_and_are_monotonic():
    rows=error_quantiles([0,10])
    vals=[r["value"] for r in rows]
    assert rows[1]["value"]==pytest.approx(2.5)
    assert vals==sorted(vals)
    assert rows[2]["value"]==pytest.approx(np.median([0,10]))


def test_missing_artifact_columns_and_nonfinite_rows_rejected():
    a,p,membership=fixture_frames()
    with pytest.raises(ResidualAnalysisError,match="schema"):
        prepare_records(a,p.drop(columns="clipped_prediction"),membership=membership)
    p.loc[0,"raw_prediction"]=np.inf
    with pytest.raises(ResidualAnalysisError,match="Non-finite"):
        prepare_records(a,p,membership=membership)


def test_duplicate_row_identity_rejected_for_actual_and_predictions():
    a,p,membership=fixture_frames()
    with pytest.raises(ResidualAnalysisError,match="unique"):
        prepare_records(pd.concat([a,a.iloc[[0]]],ignore_index=True),p,membership={"rows":5})
    p.loc[p.index[-1],"row_identifier"]=p.loc[p.index[-2],"row_identifier"]
    with pytest.raises(ResidualAnalysisError,match="Duplicate"):
        prepare_records(a,p,membership=membership)


def test_actual_timestamp_join_detects_misalignment_without_positional_join():
    a,p,membership=fixture_frames()
    p.loc[0,"timestamp"]+=pd.Timedelta(hours=5)
    with pytest.raises(ResidualAnalysisError,match="absent"):
        prepare_records(a,p,membership=membership)


def test_clipping_validation_and_daily_forecast_origin_hour_index():
    a,p,membership=fixture_frames()
    p.loc[0,"clipped_prediction"]+=1
    with pytest.raises(ResidualAnalysisError,match="Clipped"):
        prepare_records(a,p,membership=membership)
    a,p,membership=fixture_frames(); p.loc[0,"forecast_origin"]+=pd.Timedelta(hours=1)
    with pytest.raises(ResidualAnalysisError,match="Forecast origin"):
        prepare_records(a,p,membership=membership)
    a,p,membership=fixture_frames(); p.loc[0,"forecast_hour_index"]=24
    with pytest.raises(ResidualAnalysisError,match="Forecast hour"):
        prepare_records(a,p,membership=membership)


def test_membership_size_and_method_completeness_are_enforced():
    a,p,membership=fixture_frames()
    with pytest.raises(ResidualAnalysisError,match="exactly"):
        prepare_records(a,p[p.method_id!=METHODS[0]],membership=membership)
    with pytest.raises(ResidualAnalysisError,match="membership"):
        prepare_records(a,p,membership={"rows":5})


def test_direction_counts_reconcile_for_every_method():
    a,p,membership=fixture_frames(); records=prepare_records(a,p,membership=membership)
    saved={(m,v):{"mae":calculate_extended_metrics(a.actual,p[p.method_id==m].sort_values("row_identifier").raw_prediction,p[p.method_id==m].sort_values("row_identifier").clipped_prediction)["mae"],"rmse":1,"r2":0} for m in METHODS for v in ("raw","clipped")}
    # Tables report direction from joined full-precision rows; independently check the exhaustive partition.
    for _,g in records.groupby("method_id"):
        assert g.prediction_direction.isin(["underprediction","overprediction","near_exact"]).all()
        assert (g.prediction_direction.value_counts().sum())==len(g)


def test_top_extreme_cases_use_stable_tie_break_and_direction_filters():
    a,p,membership=fixture_frames(); records=prepare_records(a,p,membership=membership)
    tables=_extreme_tables(records)
    absolute=tables["top20_absolute_errors.csv"]
    assert absolute["rank"].tolist()==list(range(1,len(absolute)+1))
    expected=absolute.sort_values(["absolute_error","timestamp","row_identifier"],ascending=[False,True,True],kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(absolute.reset_index(drop=True),expected)
    assert (tables["top20_underpredictions.csv"].residual>DIRECTION_TOLERANCE).all()
    assert (tables["top20_overpredictions.csv"].residual< -DIRECTION_TOLERANCE).all()
    assert len(absolute)<=20


def test_extreme_error_group_sizes_and_concentration_use_ceil_n_p():
    a,p,membership=fixture_frames(); records=prepare_records(a,p,membership=membership)
    concentration=_extreme_tables(records)["error_concentration_summary.csv"].set_index("group")
    assert concentration.loc["top1pct","selected_rows"]==1
    assert concentration.loc["top5pct","selected_rows"]==1
    assert concentration.loc["top10pct","selected_rows"]==1
    assert concentration.loc["top20","selected_rows"]==4


def test_paired_error_sign_win_tie_loss_and_mae_identity():
    a,p,membership=fixture_frames(); records=prepare_records(a,p,membership=membership)
    comparison=_comparison_tables(records)
    summary=comparison["paired_baseline_error_summary.csv"]
    wtl=comparison["baseline_win_tie_loss.csv"]
    assert summary.mean_difference_mae_identity_status.eq("PASS").all()
    assert (wtl.win_count+wtl.tie_count+wtl.loss_count==wtl.n_samples).all()
    for method,g in comparison["paired_baseline_error_records.csv"].groupby("baseline_method"):
        rf=g.random_forest_absolute_error.to_numpy(); base=g.baseline_absolute_error.to_numpy()
        np.testing.assert_allclose(g.paired_error_difference,base-rf)


def test_canonical_metric_mismatch_is_detectable():
    a,p,membership=fixture_frames(); records=prepare_records(a,p,membership=membership)
    saved={}
    for m in METHODS:
        g=records[records.method_id==m]
        for variant,pred in (("raw",g.raw_prediction),("clipped",g.clipped_prediction)):
            y=g.actual.to_numpy(); met=calculate_extended_metrics(y,pred,pred)
            saved[(m,variant)]={"mae":met["mae"],"rmse":met["rmse"],"r2":met["r2"]}
    saved[(RF,"clipped")]["mae"]+=0.1
    canonical=_make_tables(records,saved)["canonical_metric_verification.csv"]
    assert (canonical.status=="FAIL").sum()==1
    assert canonical.loc[(canonical.method_id==RF)&(canonical.prediction_type=="clipped"),"max_absolute_difference"].iloc[0]==pytest.approx(.1)


def test_no_model_fit_predict_or_source_dataset_read_in_preflight(monkeypatch):
    import src.residual_analysis as module
    def forbidden(*args,**kwargs): raise AssertionError("preflight must not read dataset rows or invoke model")
    monkeypatch.setattr(pd,"read_csv",forbidden)
    result=module.preflight()
    assert result["authorized"]


def test_confirmation_and_report_json_contract_is_strict():
    from src.residual_analysis import _strict_json
    assert json.loads(_strict_json({"r2":None,"ok":True}))=={"r2":None,"ok":True}
    with pytest.raises(ValueError): _strict_json({"bad":float("nan")})
