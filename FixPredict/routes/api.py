"""JSON API endpoints for charts, live What-If simulator, forecast curve, and notifications."""
from __future__ import annotations

from collections import defaultdict

from flask import Blueprint, abort, jsonify, request
from flask_login import current_user, login_required

from config import Config
from database.database import get_db, get_risk_threshold
from ml.prediction import load_model_metrics, predict_complaint
from routes.decorators import role_required
from services.features import compute_complaint_features
from services.scoring import compute_escalation_forecast

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.route("/what_if/<int:complaint_id>", methods=["POST"])
@role_required("admin")
def what_if(complaint_id: int):
    """Recalculate probability live via the real LogisticRegression model with modified inputs."""
    db = get_db()
    comp = db.execute("SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if comp is None:
        abort(404)

    payload = request.get_json(silent=True) or {}
    overrides = {}
    if "pending_hours" in payload:
        try:
            overrides["pending_hours"] = max(0.1, min(500.0, float(payload["pending_hours"])))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid pending_hours"}), 400
    if "maintenance_available" in payload:
        overrides["maintenance_available"] = 1 if int(payload["maintenance_available"]) else 0
    if "severity" in payload and payload["severity"] in Config.SEVERITIES:
        overrides["severity"] = payload["severity"]

    features = compute_complaint_features(db, comp, overrides=overrides)
    threshold = get_risk_threshold(db)
    result = predict_complaint(
        features=features,
        threshold=threshold,
        reported_severity=comp["reported_severity"],
        verified_severity=overrides.get("severity") or comp["verified_severity"],
    )
    return jsonify(result)


@api_bp.route("/forecast/<int:complaint_id>", methods=["GET"])
@role_required("admin")
def forecast_curve(complaint_id: int):
    """Return 0-72h escalation probability forecast curve from the real model."""
    db = get_db()
    comp = db.execute("SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if comp is None:
        abort(404)
    return jsonify(compute_escalation_forecast(db, comp, horizon_hours=72))


@api_bp.route("/complaints/<int:complaint_id>/risk_history", methods=["GET"])
@login_required
def risk_history(complaint_id: int):
    """Return chronological prediction probability history for a complaint."""
    db = get_db()
    comp = db.execute("SELECT user_id FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if comp is None:
        abort(404)
    if not current_user.is_admin and int(comp["user_id"]) != current_user.user_id:
        abort(403)

    rows = db.execute(
        """
        SELECT prediction_date, predicted_probability, predicted_class, threshold_used, model_version
        FROM predictions
        WHERE complaint_id = ?
        ORDER BY prediction_date ASC, prediction_id ASC
        """,
        (complaint_id,),
    ).fetchall()

    return jsonify(
        {
            "complaint_id": complaint_id,
            "history": [
                {
                    "date": r["prediction_date"],
                    "probability": round(float(r["predicted_probability"]), 4),
                    "risk_percent": round(float(r["predicted_probability"]) * 100.0, 1),
                    "predicted_class": int(r["predicted_class"]),
                    "threshold": float(r["threshold_used"]),
                    "model_version": r["model_version"],
                }
                for r in rows
            ],
        }
    )


@api_bp.route("/analytics/summary", methods=["GET"])
@role_required("admin")
def analytics_summary():
    """Return live aggregated datasets from SQLite for Chart.js analytics."""
    db = get_db()

    rows = db.execute(
        """
        SELECT
            c.complaint_id,
            c.block,
            c.category,
            c.reported_date,
            c.resolved_date,
            c.complaint_status,
            c.is_emergency_flag,
            (
                SELECT p.predicted_probability FROM predictions p
                WHERE p.complaint_id = c.complaint_id
                ORDER BY p.prediction_date DESC, p.prediction_id DESC LIMIT 1
            ) AS prob,
            (
                SELECT p.predicted_class FROM predictions p
                WHERE p.complaint_id = c.complaint_id
                ORDER BY p.prediction_date DESC, p.prediction_id DESC LIMIT 1
            ) AS pred_class
        FROM complaints c
        """
    ).fetchall()

    normal_cnt = 0
    critical_cnt = 0
    cat_counts = defaultdict(int)
    block_counts = defaultdict(int)
    monthly = defaultdict(lambda: {"total": 0, "critical": 0})
    hist_bins = [0] * 10  # 0-10%, 10-20%, ..., 90-100%

    for r in rows:
        is_crit = int(r["pred_class"] or 0) == 1 or int(r["is_emergency_flag"] or 0) == 1
        if is_crit:
            critical_cnt += 1
        else:
            normal_cnt += 1

        cat_counts[r["category"]] += 1
        block_counts[r["block"]] += 1

        ym = str(r["reported_date"])[:7]
        monthly[ym]["total"] += 1
        if is_crit:
            monthly[ym]["critical"] += 1

        prob = float(r["prob"] or 0.0)
        bin_idx = min(9, max(0, int(prob * 10)))
        hist_bins[bin_idx] += 1

    # Resolution time by category
    res_rows = db.execute(
        """
        SELECT
            category,
            ROUND(AVG((julianday(resolved_date) - julianday(reported_date)) * 24.0), 2) AS avg_hours
        FROM complaints
        WHERE resolved_date IS NOT NULL AND julianday(resolved_date) >= julianday(reported_date)
        GROUP BY category
        """
    ).fetchall()
    res_map = {r["category"]: float(r["avg_hours"]) for r in res_rows}

    months_sorted = sorted(monthly.keys())[-12:]
    return jsonify(
        {
            "normal_vs_critical": {"normal": normal_cnt, "critical": critical_cnt},
            "by_category": {
                "labels": Config.CATEGORIES,
                "counts": [cat_counts[c] for c in Config.CATEGORIES],
            },
            "by_block": {
                "labels": Config.BLOCKS,
                "counts": [block_counts[b] for b in Config.BLOCKS],
            },
            "monthly_trends": {
                "labels": months_sorted,
                "total": [monthly[m]["total"] for m in months_sorted],
                "critical": [monthly[m]["critical"] for m in months_sorted],
            },
            "risk_histogram": {
                "labels": [f"{i*10}-{(i+1)*10}%" for i in range(10)],
                "counts": hist_bins,
            },
            "resolution_by_category": {
                "labels": Config.CATEGORIES,
                "avg_hours": [res_map.get(c, 0.0) for c in Config.CATEGORIES],
            },
        }
    )


@api_bp.route("/analytics/heatmap", methods=["GET"])
@role_required("admin")
def analytics_heatmap():
    """Return block x category matrix of complaint counts and average risk %."""
    db = get_db()
    rows = db.execute(
        """
        SELECT
            c.block,
            c.category,
            COUNT(*) AS cnt,
            AVG(
                COALESCE(
                    (
                        SELECT p.predicted_probability FROM predictions p
                        WHERE p.complaint_id = c.complaint_id
                        ORDER BY p.prediction_date DESC, p.prediction_id DESC LIMIT 1
                    ),
                    0.0
                )
            ) AS avg_prob
        FROM complaints c
        GROUP BY c.block, c.category
        """
    ).fetchall()

    lookup = {(r["block"], r["category"]): {"count": int(r["cnt"]), "avg_risk": round(float(r["avg_prob"]) * 100.0, 1)} for r in rows}
    matrix = []
    for blk in Config.BLOCKS:
        row_cells = []
        for cat in Config.CATEGORIES:
            cell = lookup.get((blk, cat), {"count": 0, "avg_risk": 0.0})
            row_cells.append({"block": blk, "category": cat, **cell})
        matrix.append({"block": blk, "cells": row_cells})
    return jsonify({"categories": Config.CATEGORIES, "blocks": Config.BLOCKS, "matrix": matrix})


@api_bp.route("/model/metrics", methods=["GET"])
@role_required("admin")
def model_metrics():
    """Return stored evaluation metrics JSON."""
    return jsonify(load_model_metrics())


@api_bp.route("/notifications/mark_read", methods=["POST"])
@login_required
def mark_notifications_read():
    """Mark current user's notifications as read."""
    db = get_db()
    db.execute("UPDATE notifications SET is_read = 1 WHERE user_id = ?", (current_user.user_id,))
    db.commit()
    return jsonify({"status": "ok"})
