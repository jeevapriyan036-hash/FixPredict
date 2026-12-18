"""ML pipeline, safety layer, and zero-leakage tests."""
from __future__ import annotations

import pytest

from ml.generate_dataset import generate_synthetic_dataset
from ml.prediction import ModelService, predict_complaint
from ml.preprocessing import FEATURE_COLUMNS, assert_no_leakage, clean_dataframe
from ml.safety_rules import evaluate_safety_rules
from ml.train_model import compute_file_hash, train_and_evaluate


def test_no_leakage_guard_blocks_forbidden_columns():
    """assert_no_leakage must reject post-hoc outcomes and resident identifiers."""
    assert_no_leakage(FEATURE_COLUMNS)
    for bad_col in [
        "actual_resolution_hours",
        "was_escalated",
        "breached_sla_over_100pct",
        "was_reopened",
        "caused_secondary_damage",
        "escalation_risk",
        "flat_number",
        "user_id",
    ]:
        with pytest.raises(ValueError, match="Data leakage"):
            assert_no_leakage(FEATURE_COLUMNS + [bad_col])


def test_cleaning_logs_missing_and_inconsistent_values():
    """clean_dataframe fixes invalid categories/hours and logs what was fixed."""
    df = generate_synthetic_dataset(n_rows=300, seed=7)
    cleaned, logs = clean_dataframe(df)
    assert len(logs) >= 1
    assert cleaned["pending_hours"].isna().sum() == 0
    assert (cleaned["pending_hours"] < 0).sum() == 0
    assert cleaned["severity"].isin(["Low", "Medium", "High", "Severe"]).all()


def test_model_training_smoke_and_inference(tmp_path):
    """Smoke test: train on synthetic subset, save joblib bundle, run real predict_complaint."""
    df = generate_synthetic_dataset(n_rows=600, seed=11)
    csv_path = tmp_path / "mini_synth.csv"
    df.to_csv(csv_path, index=False)

    models_dir = tmp_path / "models"
    metrics_path = tmp_path / "metrics.json"
    metrics = train_and_evaluate(
        df_raw=df,
        dataset_source="mini_synth.csv",
        dataset_hash=compute_file_hash(csv_path),
        models_dir=models_dir,
        metrics_path=metrics_path,
        seed=11,
    )
    assert 0.0 < metrics["stratified_test_metrics"]["roc_auc"] <= 1.0
    assert (models_dir / "latest_model.pkl").exists()

    svc = ModelService(models_dir / "latest_model.pkl")
    low_risk = predict_complaint(
        {
            "pending_hours": 1.0,
            "previous_similar_count": 0,
            "residents_affected": 1,
            "avg_past_resolution_hours": 10.0,
            "sla_elapsed_ratio": 0.04,
            "open_complaints_in_block": 1,
            "maintenance_available": 1,
            "is_recurrence": 0,
            "category": "Waste Management",
            "severity": "Low",
            "description": "Minor bin hinge squeaking.",
        },
        service=svc,
    )
    high_risk = predict_complaint(
        {
            "pending_hours": 48.0,
            "previous_similar_count": 6,
            "residents_affected": 30,
            "avg_past_resolution_hours": 36.0,
            "sla_elapsed_ratio": 4.0,
            "open_complaints_in_block": 15,
            "maintenance_available": 0,
            "is_recurrence": 1,
            "category": "Water Leakage",
            "severity": "High",
            "description": "Heavy ceiling leakage worsening across multiple flats.",
        },
        service=svc,
    )
    assert 0.0 <= low_risk["probability"] <= 1.0
    assert 0.0 <= high_risk["probability"] <= 1.0
    assert high_risk["probability"] > low_risk["probability"]
    assert len(high_risk["explanation"]["top_positive"]) >= 1
    assert high_risk["model_version"].startswith("v1.")


def test_safety_rules_trigger_on_severe_and_keywords():
    """Safety layer flags Severe severity and emergency keywords independently of ML."""
    sev_res = evaluate_safety_rules("Slow drain in kitchen", reported_severity="Severe")
    assert sev_res["is_emergency"] is True
    assert "EMERGENCY" in sev_res["safety_label"]

    for phrase in [
        "Strong gas leak smell near kitchen meter",
        "Sparking and short circuit in main electrical panel",
        "Lift stuck on 4th floor with residents trapped inside",
        "Ceiling collapse risk due to deep crack in beam",
        "Sewage overflow in basement parking",
    ]:
        res = evaluate_safety_rules(phrase, reported_severity="Low")
        assert res["is_emergency"] is True, f"Expected emergency for: {phrase}"

    normal = evaluate_safety_rules("Bathroom tap dripping slowly", reported_severity="Low")
    assert normal["is_emergency"] is False
