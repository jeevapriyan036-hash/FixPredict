"""Complaint scoring, persistence, escalation curve, and re-scoring logic."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
from typing import Dict, List, Optional

from database.database import (
    create_notification,
    db_session,
    get_risk_threshold,
    log_audit,
    utc_now_iso,
)
from ml.prediction import predict_batch_probabilities, predict_complaint
from services.features import compute_complaint_features, get_category_sla_hours
from services.priority import compute_priority, load_priority_weights


def score_and_persist_complaint(
    conn: sqlite3.Connection,
    complaint_id: int,
    actor_user_id: Optional[int] = None,
    notify_on_cross: bool = True,
    prediction_date: Optional[str] = None,
) -> Dict[str, object]:
    """Compute features, run ML model + safety layer, and persist prediction to DB."""
    complaint = conn.execute(
        "SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)
    ).fetchone()
    if complaint is None:
        raise ValueError(f"Complaint {complaint_id} not found.")

    prev_pred = conn.execute(
        """
        SELECT predicted_class, predicted_probability
        FROM predictions
        WHERE complaint_id = ?
        ORDER BY prediction_date DESC, prediction_id DESC
        LIMIT 1
        """,
        (complaint_id,),
    ).fetchone()

    threshold = get_risk_threshold(conn)
    weights = load_priority_weights(conn)
    features = compute_complaint_features(conn, complaint)

    result = predict_complaint(
        features=features,
        threshold=threshold,
        reported_severity=complaint["reported_severity"],
        verified_severity=complaint["verified_severity"],
    )

    is_emergency = bool(result["safety"]["is_emergency"])
    priority_level, priority_score = compute_priority(
        risk_probability=result["probability"],
        severity=str(features["severity"]),
        sla_elapsed_ratio=float(features["sla_elapsed_ratio"]),
        is_emergency=is_emergency,
        weights=weights,
    )

    pred_ts = prediction_date or utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO predictions (
            complaint_id, predicted_probability, predicted_class, threshold_used,
            model_version, feature_snapshot_json, explanation_json, prediction_date
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            complaint_id,
            result["probability"],
            result["predicted_class"],
            result["threshold_used"],
            result["model_version"],
            json.dumps(features),
            json.dumps(
                {
                    "explanation": result["explanation"],
                    "safety": result["safety"],
                    "priority_score": priority_score,
                }
            ),
            pred_ts,
        ),
    )
    prediction_id = int(cur.lastrowid)

    # Update complaint safety flag and priority (unless manually overridden by admin)
    if int(complaint["priority_overridden"]) == 1:
        conn.execute(
            "UPDATE complaints SET is_emergency_flag = ? WHERE complaint_id = ?",
            (1 if is_emergency else 0, complaint_id),
        )
    else:
        conn.execute(
            "UPDATE complaints SET is_emergency_flag = ?, priority_level = ? WHERE complaint_id = ?",
            (1 if is_emergency else 0, priority_level, complaint_id),
        )

    newly_crossed = False
    if prev_pred is not None and int(prev_pred["predicted_class"]) == 0 and int(result["predicted_class"]) == 1:
        newly_crossed = True
        if notify_on_cross:
            admins = conn.execute("SELECT user_id FROM users WHERE role = 'admin'").fetchall()
            msg = (
                f"Risk Alert: Complaint #{complaint_id} ({complaint['block']} / {complaint['category']}) "
                f"crossed the escalation threshold ({result['risk_percent']}%)."
            )
            for adm in admins:
                create_notification(conn, int(adm["user_id"]), msg)
            log_audit(
                conn,
                actor_user_id,
                "THRESHOLD_CROSSING",
                "complaint",
                complaint_id,
                f"Probability grew from {prev_pred['predicted_probability']:.3f} to {result['probability']:.3f}",
            )

    result["prediction_id"] = prediction_id
    result["priority_level"] = priority_level if int(complaint["priority_overridden"]) == 0 else complaint["priority_level"]
    result["priority_score"] = priority_score
    result["features"] = features
    result["newly_crossed"] = newly_crossed
    return result


def rescore_all_open_complaints(db_path: str, actor_user_id: Optional[int] = None) -> Dict[str, object]:
    """Re-score every open/in-progress/reopened complaint and record risk history."""
    newly_crossed_ids: List[int] = []
    scored_count = 0

    with db_session(db_path) as conn:
        open_rows = conn.execute(
            """
            SELECT complaint_id
            FROM complaints
            WHERE complaint_status IN ('Open', 'Assigned', 'In Progress', 'Reopened')
            ORDER BY complaint_id ASC
            """
        ).fetchall()

        for row in open_rows:
            res = score_and_persist_complaint(
                conn,
                int(row["complaint_id"]),
                actor_user_id=actor_user_id,
                notify_on_cross=True,
            )
            scored_count += 1
            if res["newly_crossed"]:
                newly_crossed_ids.append(int(row["complaint_id"]))

        log_audit(
            conn,
            actor_user_id,
            "AUTO_RESCORE",
            "system",
            None,
            f"Re-scored {scored_count} open complaints; {len(newly_crossed_ids)} newly crossed threshold.",
        )

    return {
        "scored_count": scored_count,
        "newly_crossed_ids": newly_crossed_ids,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def compute_escalation_forecast(
    conn: sqlite3.Connection,
    complaint: sqlite3.Row,
    horizon_hours: int = 72,
) -> Dict[str, object]:
    """Compute real-model probability trajectory as pending_hours grows from 0 to horizon_hours."""
    threshold = get_risk_threshold(conn)
    base_features = compute_complaint_features(conn, complaint)
    sla_hours = get_category_sla_hours(conn, str(complaint["category"]))

    grid = sorted({0, 4, 8, 12, 18, 24, 36, 48, 60, horizon_hours})
    batch = []
    for h in grid:
        item = dict(base_features)
        item["pending_hours"] = float(h)
        item["sla_elapsed_ratio"] = round(float(h) / max(sla_hours, 1.0), 3)
        batch.append(item)

    probs = predict_batch_probabilities(batch)
    points = [
        {"hours": h, "probability": p, "risk_percent": round(p * 100.0, 1)}
        for h, p in zip(grid, probs)
    ]

    crossing_hour: Optional[float] = None
    for idx, pt in enumerate(points):
        if pt["probability"] >= threshold:
            if idx == 0:
                crossing_hour = float(pt["hours"])
            else:
                prev = points[idx - 1]
                dp = pt["probability"] - prev["probability"]
                if dp > 1e-6:
                    frac = (threshold - prev["probability"]) / dp
                    crossing_hour = round(prev["hours"] + frac * (pt["hours"] - prev["hours"]), 1)
                else:
                    crossing_hour = float(pt["hours"])
            break

    return {
        "threshold": threshold,
        "current_pending_hours": base_features["pending_hours"],
        "points": points,
        "projected_crossing_hour": crossing_hour,
    }
