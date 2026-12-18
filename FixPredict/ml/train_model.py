"""Model training, calibration, threshold selection, and evaluation for FixPredict AI."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config
from ml.explain import get_global_coefficients
from ml.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    assert_no_leakage,
    build_preprocessor,
    clean_dataframe,
)


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def select_threshold_for_recall(
    y_true: np.ndarray, y_prob: np.ndarray, target_recall: float = Config.TARGET_RECALL
) -> float:
    """Choose the highest probability threshold on the PR curve achieving recall >= target_recall."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thresholds) == len(recalls) - 1
    valid_indices = np.where(recalls[:-1] >= target_recall)[0]
    if len(valid_indices) == 0:
        return float(Config.DEFAULT_RISK_THRESHOLD)
    # Among thresholds meeting target recall, maximize precision (tie-break: higher threshold)
    best_idx = valid_indices[np.argmax(precisions[valid_indices])]
    chosen = float(thresholds[best_idx])
    return round(min(max(chosen, 0.15), 0.85), 4)


def _downsample_curve(x_vals: np.ndarray, y_vals: np.ndarray, extra_vals: np.ndarray | None = None, max_pts: int = 80):
    """Downsample curve arrays evenly for lightweight JSON storage and charting."""
    n = len(x_vals)
    if n <= max_pts:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_pts, dtype=int))
    out = [np.round(x_vals[idx], 4).tolist(), np.round(y_vals[idx], 4).tolist()]
    if extra_vals is not None:
        out.append(np.round(extra_vals[idx], 4).tolist())
    return out


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, object]:
    """Compute comprehensive classification, ranking, calibration, and curve metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
    pr_prec, pr_rec, pr_thresh = precision_recall_curve(y_true, y_prob)
    # Align pr_thresh length with pr_prec[:-1]
    pr_thresh_padded = np.append(pr_thresh, 1.0)

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")

    fpr_ds, tpr_ds, roc_t_ds = _downsample_curve(fpr, tpr, np.clip(roc_thresh, 0.0, 1.0))
    pr_rec_ds, pr_prec_ds, pr_t_ds = _downsample_curve(pr_rec, pr_prec, pr_thresh_padded)

    return {
        "threshold": round(float(threshold), 4),
        "support_total": int(len(y_true)),
        "support_positive": int(np.sum(y_true)),
        "positive_rate": round(float(np.mean(y_true)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "roc_curve": {"fpr": fpr_ds, "tpr": tpr_ds, "thresholds": roc_t_ds},
        "pr_curve": {"recall": pr_rec_ds, "precision": pr_prec_ds, "thresholds": pr_t_ds},
        "calibration_curve": {
            "prob_pred": np.round(prob_pred, 4).tolist(),
            "prob_true": np.round(prob_true, 4).tolist(),
        },
    }


def _fit_and_tune(X_train: pd.DataFrame, y_train: np.ndarray, seed: int = 42) -> Tuple[Pipeline, Dict[str, object]]:
    """Run stratified GridSearchCV over ColumnTransformer + LogisticRegression."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(max_tfidf_features=300)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    solver="saga",
                    max_iter=4000,
                    tol=1e-3,
                    random_state=seed,
                ),
            ),
        ]
    )

    param_grid = {
        "classifier__C": [0.05, 0.2, 0.5, 1.0, 3.0],
        "classifier__l1_ratio": [0.0, 1.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_params = {
        "C": search.best_params_["classifier__C"],
        "penalty": "l1" if search.best_params_["classifier__l1_ratio"] == 1.0 else "l2",
        "l1_ratio": search.best_params_["classifier__l1_ratio"],
        "cv_best_pr_auc": round(float(search.best_score_), 4),
    }
    return search.best_estimator_, best_params


def train_and_evaluate(
    df_raw: pd.DataFrame,
    dataset_source: str,
    dataset_hash: str,
    models_dir: Path = Config.MODELS_DIR,
    metrics_path: Path = Path(Config.METRICS_PATH),
    split_mode: str = "stratified",
    seed: int = 42,
    is_synthetic: bool = True,
) -> Dict[str, object]:
    """Train LogisticRegression pipeline, calibrate, evaluate both stratified & time splits, and save artifacts."""
    cleaned_df, cleaning_logs = clean_dataframe(df_raw)
    assert_no_leakage(FEATURE_COLUMNS)

    X_all = cleaned_df[FEATURE_COLUMNS].copy()
    y_all = cleaned_df[TARGET_COLUMN].astype(int).to_numpy()

    # 1. Stratified 60 / 20 / 20 split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=seed
    )

    # 2. Time-based split evaluation (oldest 60% train, next 20% val, newest 20% test) if reported_date exists
    time_split_metrics = None
    if "reported_date" in cleaned_df.columns:
        ordered = cleaned_df.sort_values("reported_date").reset_index(drop=True)
        n = len(ordered)
        t1 = int(n * 0.60)
        t2 = int(n * 0.80)
        X_t_train = ordered.iloc[:t1][FEATURE_COLUMNS]
        y_t_train = ordered.iloc[:t1][TARGET_COLUMN].astype(int).to_numpy()
        X_t_val = ordered.iloc[t1:t2][FEATURE_COLUMNS]
        y_t_val = ordered.iloc[t1:t2][TARGET_COLUMN].astype(int).to_numpy()
        X_t_test = ordered.iloc[t2:][FEATURE_COLUMNS]
        y_t_test = ordered.iloc[t2:][TARGET_COLUMN].astype(int).to_numpy()

        if len(np.unique(y_t_train)) > 1 and len(np.unique(y_t_test)) > 1:
            t_pipe, _ = _fit_and_tune(X_t_train, y_t_train, seed=seed)
            t_cal = CalibratedClassifierCV(FrozenEstimator(t_pipe), method="sigmoid")
            t_cal.fit(X_t_val, y_t_val)
            t_val_prob = t_cal.predict_proba(X_t_val)[:, 1]
            t_thresh = select_threshold_for_recall(y_t_val, t_val_prob, Config.TARGET_RECALL)
            t_test_prob = t_cal.predict_proba(X_t_test)[:, 1]
            time_split_metrics = evaluate_predictions(y_t_test, t_test_prob, t_thresh)

    # Choose which split produces the deployed model artifact
    if split_mode == "time" and "reported_date" in cleaned_df.columns:
        ordered = cleaned_df.sort_values("reported_date").reset_index(drop=True)
        n = len(ordered)
        t1, t2 = int(n * 0.60), int(n * 0.80)
        X_train = ordered.iloc[:t1][FEATURE_COLUMNS]
        y_train = ordered.iloc[:t1][TARGET_COLUMN].astype(int).to_numpy()
        X_val = ordered.iloc[t1:t2][FEATURE_COLUMNS]
        y_val = ordered.iloc[t1:t2][TARGET_COLUMN].astype(int).to_numpy()
        X_test = ordered.iloc[t2:][FEATURE_COLUMNS]
        y_test = ordered.iloc[t2:][TARGET_COLUMN].astype(int).to_numpy()

    best_pipeline, best_params = _fit_and_tune(X_train, y_train, seed=seed)

    # Calibrate on validation split using FrozenEstimator (no data leakage into test)
    calibrator = CalibratedClassifierCV(FrozenEstimator(best_pipeline), method="sigmoid")
    calibrator.fit(X_val, y_val)

    val_prob_cal = calibrator.predict_proba(X_val)[:, 1]
    recommended_threshold = select_threshold_for_recall(y_val, val_prob_cal, Config.TARGET_RECALL)

    test_prob_uncal = best_pipeline.predict_proba(X_test)[:, 1]
    test_prob_cal = calibrator.predict_proba(X_test)[:, 1]

    test_metrics = evaluate_predictions(y_test, test_prob_cal, recommended_threshold)
    uncalibrated_brier = round(float(brier_score_loss(y_test, test_prob_uncal)), 4)

    now = datetime.now(timezone.utc)
    version_tag = f"v1.{now.strftime('%Y%m%d%H%M%S')}"
    trained_at = now.isoformat()

    models_dir.mkdir(parents=True, exist_ok=True)
    versioned_path = models_dir / f"fixpredict_{version_tag}.pkl"
    latest_path = models_dir / "latest_model.pkl"

    bundle = {
        "pipeline": best_pipeline,
        "calibrator": calibrator,
        "model_version": version_tag,
        "trained_at": trained_at,
        "dataset_hash": dataset_hash,
        "dataset_source": dataset_source,
        "row_count": int(len(cleaned_df)),
        "recommended_threshold": recommended_threshold,
        "feature_columns": FEATURE_COLUMNS,
        "is_synthetic": is_synthetic,
    }
    joblib.dump(bundle, versioned_path)
    joblib.dump(bundle, latest_path)

    global_coefs = get_global_coefficients(best_pipeline)

    metrics_payload = {
        "model_version": version_tag,
        "trained_at": trained_at,
        "split_mode": split_mode,
        "dataset_source": dataset_source,
        "dataset_hash": dataset_hash,
        "row_count": int(len(cleaned_df)),
        "is_synthetic": is_synthetic,
        "synthetic_warning": "Metrics on synthetic data do not establish real-world accuracy.",
        "cleaning_log": cleaning_logs,
        "best_params": best_params,
        "target_recall": Config.TARGET_RECALL,
        "recommended_threshold": recommended_threshold,
        "uncalibrated_brier_score": uncalibrated_brier,
        "stratified_test_metrics": test_metrics,
        "time_split_test_metrics": time_split_metrics,
        "global_coefficients": global_coefs,
        "artifact_path": str(versioned_path.name),
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FixPredict AI LogisticRegression pipeline.")
    parser.add_argument("--dataset", type=str, default=Config.DATASET_PATH)
    parser.add_argument("--split", choices=["stratified", "time"], default="stratified")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Run ml/generate_dataset.py first.")

    df_raw = pd.read_csv(dataset_path)
    dataset_hash = compute_file_hash(dataset_path)
    metrics = train_and_evaluate(
        df_raw=df_raw,
        dataset_source=str(dataset_path.name),
        dataset_hash=dataset_hash,
        split_mode=args.split,
        seed=args.seed,
        is_synthetic=True,
    )
    tm = metrics["stratified_test_metrics"]
    print(f"Trained {metrics['model_version']} ({len(df_raw)} rows)")
    print(
        f"Test Metrics -> ROC-AUC: {tm['roc_auc']} | PR-AUC: {tm['pr_auc']} | "
        f"Recall: {tm['recall']} | Precision: {tm['precision']} | F1: {tm['f1']} | F2: {tm['f2']} | "
        f"Brier: {tm['brier_score']} (uncal={metrics['uncalibrated_brier_score']}) | Thresh: {metrics['recommended_threshold']}"
    )


if __name__ == "__main__":
    main()
