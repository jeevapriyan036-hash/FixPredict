"""Explainability utilities for FixPredict AI's LogisticRegression pipeline."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def format_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into human-readable labels."""
    if raw_name.startswith("log_num__"):
        col = raw_name.removeprefix("log_num__")
        mapping = {
            "pending_hours": "Pending duration (log1p hours)",
            "avg_past_resolution_hours": "Category historical resolution time (log1p)",
        }
        return mapping.get(col, col)
    if raw_name.startswith("std_num__"):
        col = raw_name.removeprefix("std_num__")
        mapping = {
            "previous_similar_count": "Previous similar complaints in block (90d)",
            "residents_affected": "Estimated residents affected",
            "sla_elapsed_ratio": "SLA elapsed ratio",
            "open_complaints_in_block": "Open complaints in block (workload)",
        }
        return mapping.get(col, col)
    if raw_name.startswith("bin__"):
        col = raw_name.removeprefix("bin__")
        mapping = {
            "maintenance_available": "Matching technician available",
            "is_recurrence": "Recurring complaint in same flat (60d)",
        }
        return mapping.get(col, col)
    if raw_name.startswith("cat__category_"):
        cat = raw_name.removeprefix("cat__category_")
        return f"Category: {cat}"
    if raw_name.startswith("sev__"):
        return "Severity level (Low -> Severe)"
    if raw_name.startswith("txt__"):
        term = raw_name.removeprefix("txt__")
        return f'Text signal: "{term}"'
    return raw_name


def explain_single_prediction(pipeline, X_row: pd.DataFrame, top_k: int = 5) -> Dict[str, object]:
    """Compute exact log-odds contributions (coef * transformed_value) for one complaint."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = list(preprocessor.get_feature_names_out())
    x_trans = preprocessor.transform(X_row)
    if hasattr(x_trans, "toarray"):
        x_vec = x_trans.toarray()[0]
    else:
        x_vec = np.asarray(x_trans)[0]

    coefs = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])
    contributions = coefs * x_vec

    items: List[Dict[str, object]] = []
    for raw_name, val, coef, contrib in zip(feature_names, x_vec, coefs, contributions):
        # Skip absent one-hot or zero-tf-idf text tokens to keep explanations meaningful
        if (raw_name.startswith("txt__") or raw_name.startswith("cat__")) and abs(float(val)) < 1e-12:
            continue
        if abs(float(contrib)) < 1e-6:
            continue
        items.append(
            {
                "raw_feature": raw_name,
                "feature": format_feature_name(raw_name),
                "transformed_value": round(float(val), 4),
                "coefficient": round(float(coef), 4),
                "contribution": round(float(contrib), 4),
            }
        )

    positive = sorted([i for i in items if i["contribution"] > 0], key=lambda d: d["contribution"], reverse=True)
    negative = sorted([i for i in items if i["contribution"] < 0], key=lambda d: d["contribution"])

    return {
        "intercept": round(intercept, 4),
        "total_logit": round(intercept + float(np.sum(contributions)), 4),
        "top_positive": positive[:top_k],
        "top_negative": negative[:top_k],
        "all_nonzero": sorted(items, key=lambda d: abs(d["contribution"]), reverse=True)[:15],
    }


def get_global_coefficients(pipeline, top_n: int = 30) -> Dict[str, object]:
    """Extract global model coefficients for the Model Monitor transparency table."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = list(preprocessor.get_feature_names_out())
    coefs = classifier.coef_[0]

    rows = [
        {
            "raw_feature": raw_name,
            "feature": format_feature_name(raw_name),
            "coefficient": round(float(coef), 4),
            "odds_ratio": round(float(np.exp(np.clip(coef, -10.0, 10.0))), 4),
            "direction": "Increases Risk" if coef > 0 else "Decreases Risk",
        }
        for raw_name, coef in zip(feature_names, coefs)
        if abs(float(coef)) > 1e-6
    ]

    structured = [r for r in rows if not r["raw_feature"].startswith("txt__")]
    text_rows = [r for r in rows if r["raw_feature"].startswith("txt__")]

    structured_sorted = sorted(structured, key=lambda r: abs(r["coefficient"]), reverse=True)
    top_text_pos = sorted([r for r in text_rows if r["coefficient"] > 0], key=lambda r: r["coefficient"], reverse=True)[:15]
    top_text_neg = sorted([r for r in text_rows if r["coefficient"] < 0], key=lambda r: r["coefficient"])[:15]

    return {
        "intercept": round(float(classifier.intercept_[0]), 4),
        "structured": structured_sorted,
        "top_text_positive": top_text_pos,
        "top_text_negative": top_text_neg,
        "total_features": len(feature_names),
        "nonzero_features": len(rows),
    }
