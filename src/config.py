"""Cấu hình đường dẫn dùng chung, không phụ thuộc máy người dùng."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
HOUR_DATA_PATH = RAW_DATA_DIR / "hour.csv"
DAY_DATA_PATH = RAW_DATA_DIR / "day.csv"
README_DATA_PATH = RAW_DATA_DIR / "Readme.txt"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "data_understanding"
COLUMN_SUMMARY_PATH = OUTPUT_DIR / "column_summary.csv"
DESCRIPTIVE_STATISTICS_PATH = OUTPUT_DIR / "descriptive_statistics.csv"
DATA_QUALITY_REPORT_PATH = OUTPUT_DIR / "data_quality_report.json"

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_HOUR_DATA_PATH = PROCESSED_DATA_DIR / "hour_cleaned.csv"

CLEANING_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "data_cleaning"
CLEANING_REPORT_PATH = CLEANING_OUTPUT_DIR / "cleaning_report.json"
BEFORE_AFTER_SUMMARY_PATH = CLEANING_OUTPUT_DIR / "before_after_summary.csv"
CLEANING_DECISIONS_PATH = CLEANING_OUTPUT_DIR / "cleaning_decisions.csv"
MISSING_TIMESTAMPS_PATH = CLEANING_OUTPUT_DIR / "missing_timestamps.csv"
OUTLIER_SUMMARY_PATH = CLEANING_OUTPUT_DIR / "outlier_summary.csv"
TARGET_OUTLIER_CANDIDATES_PATH = (
    CLEANING_OUTPUT_DIR / "target_outlier_candidates.csv"
)

EDA_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"
EDA_FIGURES_DIR = EDA_OUTPUT_DIR / "figures"
EDA_TABLES_DIR = EDA_OUTPUT_DIR / "tables"
EDA_SCOPE_PATH = EDA_OUTPUT_DIR / "eda_scope.json"
EDA_REPORT_PATH = EDA_OUTPUT_DIR / "eda_report.json"
EDA_OBSERVATIONS_PATH = EDA_OUTPUT_DIR / "eda_observations.csv"
FEATURE_EVIDENCE_PATH = EDA_OUTPUT_DIR / "feature_evidence.csv"

PREPROCESSING_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "preprocessing"
FEATURE_SCHEMA_PATH = PREPROCESSING_OUTPUT_DIR / "feature_schema.json"
SPLIT_SUMMARY_PATH = PREPROCESSING_OUTPUT_DIR / "split_summary.csv"
SPLIT_REPORT_PATH = PREPROCESSING_OUTPUT_DIR / "split_report.json"
FEATURE_ENGINEERING_SUMMARY_PATH = PREPROCESSING_OUTPUT_DIR / "feature_engineering_summary.csv"
ENGINEERED_FEATURE_SCHEMA_PATH = PREPROCESSING_OUTPUT_DIR / "engineered_feature_schema.json"
FEATURE_ENGINEERING_REPORT_PATH = PREPROCESSING_OUTPUT_DIR / "feature_engineering_report.json"
PEAK_WINDOW_EVIDENCE_PATH = PREPROCESSING_OUTPUT_DIR / "peak_window_evidence.csv"
PREPROCESSING_FIGURES_DIR = PREPROCESSING_OUTPUT_DIR / "figures"
ENCODING_SUMMARY_PATH = PREPROCESSING_OUTPUT_DIR / "encoding_summary.csv"
SCALING_SUMMARY_PATH = PREPROCESSING_OUTPUT_DIR / "scaling_summary.csv"
TRANSFORMED_FEATURE_NAMES_PATH = PREPROCESSING_OUTPUT_DIR / "transformed_feature_names.csv"
PREPROCESSING_REPORT_PATH = PREPROCESSING_OUTPUT_DIR / "preprocessing_report.json"
PREPROCESSING_PIPELINE_OUTPUT_SUMMARY_PATH = PREPROCESSING_OUTPUT_DIR / "pipeline_output_summary.csv"
PREPROCESSING_PIPELINE_FEATURE_NAMES_PATH = PREPROCESSING_OUTPUT_DIR / "pipeline_feature_names.csv"
PREPROCESSING_PIPELINE_MEMORY_SUMMARY_PATH = PREPROCESSING_OUTPUT_DIR / "pipeline_memory_summary.csv"
PREPROCESSING_PIPELINE_CONFIGURATION_PATH = PREPROCESSING_OUTPUT_DIR / "pipeline_configuration.json"
PREPROCESSING_PIPELINE_REPORT_PATH = PREPROCESSING_OUTPUT_DIR / "pipeline_report.json"
PREPROCESSING_PIPELINE_FIGURES_DIR = PREPROCESSING_FIGURES_DIR
PREPARATION_ARTIFACT_MANIFEST_PATH = PREPROCESSING_OUTPUT_DIR / "preparation_artifact_manifest.csv"
FEATURE_DECISION_REGISTER_PATH = PREPROCESSING_OUTPUT_DIR / "feature_decision_register.csv"
PREPARATION_VALIDATION_CHECKS_PATH = PREPROCESSING_OUTPUT_DIR / "preparation_validation_checks.csv"
PREDICTION_INPUT_CONTRACT_PATH = PREPROCESSING_OUTPUT_DIR / "prediction_input_contract.json"
MODELING_HANDOFF_PATH = PREPROCESSING_OUTPUT_DIR / "modeling_handoff.json"
PREPARATION_FINAL_REPORT_PATH = PREPROCESSING_OUTPUT_DIR / "preparation_final_report.json"

BASELINES_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "baselines"
BASELINES_FIGURES_DIR = BASELINES_OUTPUT_DIR / "figures"
BASELINE_METRICS_PATH = BASELINES_OUTPUT_DIR / "baseline_metrics.csv"
HOURLY_MEAN_PROFILE_PATH = BASELINES_OUTPUT_DIR / "hourly_mean_profile.csv"
HOUR_WORKINGDAY_MEAN_PROFILE_PATH = BASELINES_OUTPUT_DIR / "hour_workingday_mean_profile.csv"
BASELINE_IMPROVEMENT_PATH = BASELINES_OUTPUT_DIR / "baseline_improvement.csv"
BASELINE_VALIDATION_PREDICTIONS_PATH = BASELINES_OUTPUT_DIR / "baseline_validation_predictions.csv"
BASELINE_OBSERVATIONS_PATH = BASELINES_OUTPUT_DIR / "baseline_observations.csv"
BASELINE_REPORT_PATH = BASELINES_OUTPUT_DIR / "baseline_report.json"

EXPECTED_HOUR_COLUMNS = (
    "instant", "dteday", "season", "yr", "mnth", "hr", "holiday",
    "weekday", "workingday", "weathersit", "temp", "atemp", "hum",
    "windspeed", "casual", "registered", "cnt",
)

