"""Model loading and real-time inference service for FixPredict AI."""
from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Dict, List, Optional

import joblib

from config import Config
from ml.explain import explain_single_prediction
from ml.preprocessing import build_feature_frame
from ml.safety_rules import evaluate_safety_rules


class ModelService:
    """Thread-safe singleton wrapper around the serialized LogisticRegression bundle."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path or (Config.MODELS_DIR / "latest_model.pkl"))
        self._lock = threading.RLock()
        self._bundle: Optional[Dict[str, object]] = None

    def load(self, force: bool = False) -> Dict[str, object]:
        with self._lock:
            if self._bundle is None or force:
                if not self.model_path.exists():
                    raise FileNotFoundError(
                        f"Trained model artifact missing at {self.model_path}. Run python ml/train_model.py."
                    )
                self._bundle = joblib.load(self.model_path)
            return self._bundle

    def reload(self) -> Dict[str, object]:
        return self.load(force=True)

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None or self.model_path.exists()

    def get_metadata(self) -> Dict[str, object]:
        bundle = self.load()
        return {
            "model_version": bundle["model_version"],
            "trained_at": bundle["trained_at"],
            "dataset_hash": bundle["dataset_hash"],
            "dataset_source": bundle.get("dataset_source", "maintenance_complaints.csv"),
            "row_count": bundle["row_count"],
            "recommended_threshold": bundle["recommended_threshold"],
            "is_synthetic": bundle.get("is_synthetic", True),
        }

    def get_pipeline(self):
        return self.load()["pipeline"]

    def get_calibrator(self):
        return self.load()["calibrator"]


_DEFAULT_SERVICE = ModelService()


def get_model_service() -> ModelService:
    return _DEFAULT_SERVICE


def probability_to_band(probability: float, threshold: float) -> str:
    """Convert risk probability to resident-friendly severity wording."""
    if probability >= max(0.75, threshold + 0.25):
        return "Urgent"
    if probability >= threshold:
        return "High"
    if probability >= max(0.20, threshold * 0.55):
        return "Moderate"
    return "Low"


def predict_complaint(
    features: Dict[str, object],
    threshold: Optional[float] = None,
    reported_severity: Optional[str] = None,
    verified_severity: Optional[str] = None,
    service: Optional[ModelService] = None,
) -> Dict[str, object]:
    """Run real calibrated LogisticRegression inference + safety rules + linear explanation."""
    svc = service or get_model_service()
    bundle = svc.load()
    pipeline = bundle["pipeline"]
    calibrator = bundle["calibrator"]

    eff_threshold = float(
        threshold if threshold is not None else bundle.get("recommended_threshold", Config.DEFAULT_RISK_THRESHOLD)
    )

    X_row = build_feature_frame([features])
    prob = float(calibrator.predict_proba(X_row)[0, 1])
    pred_class = int(prob >= eff_threshold)
    explanation = explain_single_prediction(pipeline, X_row, top_k=5)

    safety = evaluate_safety_rules(
        description=str(features.get("description", "")),
        reported_severity=reported_severity or str(features.get("severity", "")),
        verified_severity=verified_severity,
    )

    return {
        "probability": round(prob, 4),
        "risk_percent": round(prob * 100.0, 1),
        "predicted_class": pred_class,
        "risk_band": probability_to_band(prob, eff_threshold),
        "threshold_used": round(eff_threshold, 4),
        "model_version": str(bundle["model_version"]),
        "explanation": explanation,
        "safety": safety,
    }


def predict_batch_probabilities(
    feature_list: List[Dict[str, object]],
    service: Optional[ModelService] = None,
) -> List[float]:
    """Vectorized probability scoring for forecast curves and batch re-scoring."""
    if not feature_list:
        return []
    svc = service or get_model_service()
    bundle = svc.load()
    calibrator = bundle["calibrator"]
    X_batch = build_feature_frame(feature_list)
    probs = calibrator.predict_proba(X_batch)[:, 1]
    return [round(float(p), 4) for p in probs]


def load_model_metrics(metrics_path: Optional[Path] = None) -> Dict[str, object]:
    """Load saved evaluation metrics JSON for the Model Monitor page."""
    path = Path(metrics_path or Config.METRICS_PATH)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
