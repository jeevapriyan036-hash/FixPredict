"""Preprocessing pipeline and feature schema for FixPredict AI.

Strictly enforces prediction-time feature availability (no post-hoc target leakage).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from config import Config

LOG_HOUR_FEATURES = ["pending_hours", "avg_past_resolution_hours"]
NUMERIC_STD_FEATURES = [
    "previous_similar_count",
    "residents_affected",
    "sla_elapsed_ratio",
    "open_complaints_in_block",
]
BINARY_FEATURES = ["maintenance_available", "is_recurrence"]
CATEGORICAL_FEATURES = ["category"]
ORDINAL_SEVERITY_FEATURES = ["severity"]
TEXT_FEATURE = "description"

FEATURE_COLUMNS: List[str] = (
    LOG_HOUR_FEATURES
    + NUMERIC_STD_FEATURES
    + BINARY_FEATURES
    + CATEGORICAL_FEATURES
    + ORDINAL_SEVERITY_FEATURES
    + [TEXT_FEATURE]
)

# Columns that must NEVER enter model training or inference (leakage or fairness).
FORBIDDEN_COLUMNS = {
    "escalation_risk",
    "target",
    "actual_resolution_hours",
    "resolution_time",
    "resolved_date",
    "was_escalated",
    "breached_sla_over_100pct",
    "was_reopened",
    "caused_secondary_damage",
    "complaint_id",
    "user_id",
    "resident_name",
    "email",
    "flat_number",
    "block",
}

TARGET_COLUMN = "escalation_risk"


def log1p_clip(x: np.ndarray) -> np.ndarray:
    """Apply np.log1p safely to non-negative hours values (picklable top-level function)."""
    arr = np.asarray(x, dtype=float)
    return np.log1p(np.clip(arr, 0.0, None))


def build_preprocessor(max_tfidf_features: int = 300) -> ColumnTransformer:
    """Build the unified sklearn ColumnTransformer for all 11 model features.

    Severity is ordinal-encoded (Low=0 < Medium=1 < High=2 < Severe=3) and scaled
    rather than one-hot encoded because severity has a strict monotonic ordering
    in escalation risk and ordinal encoding yields a single interpretable risk weight.
    """
    log_numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(log1p_clip, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )

    std_numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    category_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Other")),
            (
                "onehot",
                OneHotEncoder(
                    categories=[Config.CATEGORIES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    severity_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Medium")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[Config.SEVERITIES],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    text_pipe = TfidfVectorizer(
        max_features=max_tfidf_features,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )

    return ColumnTransformer(
        transformers=[
            ("log_num", log_numeric_pipe, LOG_HOUR_FEATURES),
            ("std_num", std_numeric_pipe, NUMERIC_STD_FEATURES),
            ("bin", binary_pipe, BINARY_FEATURES),
            ("cat", category_pipe, CATEGORICAL_FEATURES),
            ("sev", severity_pipe, ORDINAL_SEVERITY_FEATURES),
            ("txt", text_pipe, TEXT_FEATURE),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Clean missing and inconsistent values in complaint records and log every fix."""
    cleaned = df.copy()
    logs: List[str] = []

    # 1. Normalize category strings and map unknowns to 'Other'
    if "category" in cleaned.columns:
        missing_cat = int(cleaned["category"].isna().sum())
        cleaned["category"] = cleaned["category"].fillna("Other").astype(str).str.strip()
        cat_lookup = {c.lower(): c for c in Config.CATEGORIES}
        normalized = cleaned["category"].str.lower().map(cat_lookup)
        invalid_cat = int(normalized.isna().sum())
        cleaned["category"] = normalized.fillna("Other")
        if missing_cat or invalid_cat:
            logs.append(
                f"category: imputed {missing_cat} missing and mapped {invalid_cat} non-standard values to 'Other'."
            )

    # 2. Normalize severity strings
    if "severity" in cleaned.columns:
        missing_sev = int(cleaned["severity"].isna().sum())
        cleaned["severity"] = cleaned["severity"].fillna("Medium").astype(str).str.strip().str.title()
        valid_sevs = set(Config.SEVERITIES)
        invalid_sev_mask = ~cleaned["severity"].isin(valid_sevs)
        invalid_sev = int(invalid_sev_mask.sum())
        cleaned.loc[invalid_sev_mask, "severity"] = "Medium"
        if missing_sev or invalid_sev:
            logs.append(
                f"severity: imputed {missing_sev} missing and normalized {invalid_sev} invalid values to 'Medium'."
            )

    # 3. Numeric cleaning (clamp negative values, fill NaNs with median)
    numeric_cols = LOG_HOUR_FEATURES + [
        "previous_similar_count",
        "residents_affected",
        "open_complaints_in_block",
    ]
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            neg_mask = cleaned[col] < 0
            neg_count = int(neg_mask.sum())
            if neg_count:
                cleaned.loc[neg_mask, col] = np.nan
            na_count = int(cleaned[col].isna().sum())
            if na_count:
                default_val = 1.0 if col == "residents_affected" else 0.0
                median_val = cleaned[col].median()
                fill_val = default_val if pd.isna(median_val) else float(median_val)
                cleaned[col] = cleaned[col].fillna(fill_val)
                logs.append(
                    f"{col}: fixed {neg_count} negative values and imputed {na_count} missing entries (median={fill_val:.2f})."
                )

    # 4. Recompute or fix sla_elapsed_ratio
    if "sla_elapsed_ratio" in cleaned.columns:
        cleaned["sla_elapsed_ratio"] = pd.to_numeric(cleaned["sla_elapsed_ratio"], errors="coerce")
        bad_sla = cleaned["sla_elapsed_ratio"].isna() | (cleaned["sla_elapsed_ratio"] < 0)
        bad_sla_count = int(bad_sla.sum())
        if bad_sla_count:
            sla_hours = cleaned["category"].map(Config.CATEGORY_SLA_HOURS).fillna(24.0)
            cleaned.loc[bad_sla, "sla_elapsed_ratio"] = (
                cleaned.loc[bad_sla, "pending_hours"] / sla_hours.loc[bad_sla]
            )
            logs.append(
                f"sla_elapsed_ratio: recomputed {bad_sla_count} missing/negative ratios from pending_hours / category_SLA_hours."
            )

    # 5. Binary columns
    for col in BINARY_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            na_bin = int(cleaned[col].isna().sum())
            cleaned[col] = cleaned[col].fillna(0).clip(0, 1).astype(int)
            if na_bin:
                logs.append(f"{col}: coerced and imputed {na_bin} missing binary flags to 0.")

    # 6. Text description
    if TEXT_FEATURE in cleaned.columns:
        na_txt = int(cleaned[TEXT_FEATURE].isna().sum())
        cleaned[TEXT_FEATURE] = cleaned[TEXT_FEATURE].fillna("").astype(str).str.strip()
        if na_txt:
            logs.append(f"description: filled {na_txt} missing text entries with empty string.")

    return cleaned, logs


def assert_no_leakage(columns: List[str]) -> None:
    """Verify that no forbidden post-hoc outcome or identifier columns appear in feature matrix."""
    overlap = set(columns).intersection(FORBIDDEN_COLUMNS)
    if overlap:
        raise ValueError(f"Data leakage / policy violation: forbidden columns in X: {sorted(overlap)}")


def build_feature_frame(records: List[Dict[str, object]]) -> pd.DataFrame:
    """Convert raw feature dictionaries into a clean DataFrame matching FEATURE_COLUMNS."""
    df = pd.DataFrame(records)
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[FEATURE_COLUMNS]
    cleaned, _ = clean_dataframe(df)
    assert_no_leakage(list(cleaned.columns))
    return cleaned[FEATURE_COLUMNS]
