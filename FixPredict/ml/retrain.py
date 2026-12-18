"""Retraining pipeline using real admin-reviewed outcomes from SQLite.

Supports both CLI execution (`python ml/retrain.py`) and on-demand invocation
from the Admin Model Monitor portal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Dict

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config
from ml.prediction import get_model_service
from ml.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN
from ml.train_model import train_and_evaluate


def extract_reviewed_training_frame(db_path: str) -> pd.DataFrame:
    """Pull admin-reviewed complaints and their prediction-time feature snapshots."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT
                pr.actual_outcome,
                p.feature_snapshot_json,
                c.reported_date
            FROM prediction_reviews pr
            JOIN predictions p ON p.prediction_id = pr.prediction_id
            JOIN complaints c ON c.complaint_id = pr.complaint_id
            WHERE pr.actual_outcome IN (0, 1)
              AND p.feature_snapshot_json IS NOT NULL
            ORDER BY c.reported_date ASC
            """
        ).fetchall()
    finally:
        conn.close()

    records = []
    for row in rows:
        try:
            snap = json.loads(row["feature_snapshot_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        rec = {col: snap.get(col) for col in FEATURE_COLUMNS}
        rec["reported_date"] = row["reported_date"]
        rec[TARGET_COLUMN] = int(row["actual_outcome"])
        records.append(rec)

    return pd.DataFrame(records)


def retrain_from_reviewed_outcomes(
    db_path: str = Config.DATABASE_PATH,
    min_real_rows: int = 50,
    blend_synthetic_if_small: bool = True,
) -> Dict[str, object]:
    """Retrain the LogisticRegression pipeline using admin-reviewed outcomes."""
    real_df = extract_reviewed_training_frame(db_path)
    real_count = len(real_df)

    if real_count < min_real_rows:
        if not blend_synthetic_if_small:
            raise ValueError(
                f"Only {real_count} admin-reviewed outcomes available (minimum {min_real_rows} required)."
            )
        # Blend real reviewed outcomes (upweighted) with baseline synthetic data
        synth_path = Path(Config.DATASET_PATH)
        if not synth_path.exists():
            raise ValueError("Baseline synthetic dataset missing; cannot blend small reviewed sample.")
        synth_df = pd.read_csv(synth_path)
        cols = FEATURE_COLUMNS + ["reported_date", TARGET_COLUMN]
        synth_sub = synth_df[[c for c in cols if c in synth_df.columns]].copy()
        if real_count > 0:
            # Give verified real outcomes extra representation while preserving stability
            combined = pd.concat([synth_sub, real_df, real_df], ignore_index=True)
            source_label = f"blended_real({real_count})+synthetic({len(synth_sub)})"
            is_synthetic = True
        else:
            combined = synth_sub
            source_label = f"synthetic({len(synth_sub)})"
            is_synthetic = True
    else:
        combined = real_df
        source_label = f"real_reviewed_outcomes({real_count})"
        is_synthetic = False

    if len(combined[TARGET_COLUMN].unique()) < 2:
        raise ValueError("Training data must include both Class 0 and Class 1 outcomes.")

    data_hash = hashlib.sha256(combined.to_csv(index=False).encode("utf-8")).hexdigest()
    metrics = train_and_evaluate(
        df_raw=combined,
        dataset_source=source_label,
        dataset_hash=data_hash,
        is_synthetic=is_synthetic,
    )
    metrics["real_reviewed_rows"] = real_count

    # Hot-reload singleton model in memory if already loaded
    svc = get_model_service()
    if svc.is_loaded:
        svc.reload()

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain FixPredict AI from admin-reviewed DB outcomes.")
    parser.add_argument("--db", type=str, default=Config.DATABASE_PATH)
    parser.add_argument("--min-real", type=int, default=50)
    parser.add_argument("--strict-real-only", action="store_true")
    args = parser.parse_args()

    metrics = retrain_from_reviewed_outcomes(
        db_path=args.db,
        min_real_rows=args.min_real,
        blend_synthetic_if_small=not args.strict_real_only,
    )
    print(
        f"Retrained {metrics['model_version']} from {metrics['dataset_source']} "
        f"(ROC-AUC={metrics['stratified_test_metrics']['roc_auc']}, "
        f"PR-AUC={metrics['stratified_test_metrics']['pr_auc']})"
    )


if __name__ == "__main__":
    main()
