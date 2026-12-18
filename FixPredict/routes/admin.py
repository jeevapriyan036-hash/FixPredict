"""Admin portal routes: smart priority queue, management, analytics, model monitor, audit log."""
from __future__ import annotations

import csv
import io
import json

from flask import Blueprint, Response, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user

from config import Config
from database.database import (
    create_notification,
    get_db,
    get_risk_threshold,
    log_audit,
    set_setting,
    utc_now_iso,
)
from ml.prediction import get_model_service, load_model_metrics, probability_to_band
from ml.retrain import retrain_from_reviewed_outcomes
from ml.safety_rules import evaluate_safety_rules
from routes.decorators import role_required
from services.features import (
    compute_complaint_features,
    compute_pending_hours,
    detect_recurrence_info,
    get_category_sla_hours,
)
from services.priority import (
    compute_priority,
    get_technician_workloads,
    load_priority_weights,
    suggest_best_technician,
)
from services.scoring import rescore_all_open_complaints, score_and_persist_complaint

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


def _safe_csv_cell(value: object) -> str:
    """Prevent CSV formula injection in Excel/Google Sheets exports."""
    s = "" if value is None else str(value)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _build_queue_items(db, filters: dict | None = None, only_active: bool = False) -> list[dict]:
    """Load complaints with latest predictions, SLA countdowns, recurrence chips, and smart sort."""
    filters = filters or {}
    where_clauses = []
    params: list = []

    if only_active:
        where_clauses.append("c.complaint_status IN ('Open', 'Assigned', 'In Progress', 'Reopened')")

    if filters.get("status"):
        where_clauses.append("c.complaint_status = ?")
        params.append(filters["status"])
    if filters.get("block"):
        where_clauses.append("c.block = ?")
        params.append(filters["block"])
    if filters.get("category"):
        where_clauses.append("c.category = ?")
        params.append(filters["category"])
    if filters.get("priority"):
        where_clauses.append("c.priority_level = ?")
        params.append(filters["priority"])
    if filters.get("q"):
        like = f"%{filters['q']}%"
        where_clauses.append("(c.description LIKE ? OR u.name LIKE ? OR c.flat_number LIKE ?)")
        params.extend([like, like, like])

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    rows = db.execute(
        f"""
        SELECT
            c.*,
            u.name AS resident_name,
            u.email AS resident_email,
            (
                SELECT p.predicted_probability FROM predictions p
                WHERE p.complaint_id = c.complaint_id
                ORDER BY p.prediction_date DESC, p.prediction_id DESC LIMIT 1
            ) AS predicted_probability,
            (
                SELECT p.predicted_class FROM predictions p
                WHERE p.complaint_id = c.complaint_id
                ORDER BY p.prediction_date DESC, p.prediction_id DESC LIMIT 1
            ) AS predicted_class,
            (
                SELECT p.threshold_used FROM predictions p
                WHERE p.complaint_id = c.complaint_id
                ORDER BY p.prediction_date DESC, p.prediction_id DESC LIMIT 1
            ) AS threshold_used,
            (
                SELECT t.technician_name FROM assignments a
                JOIN technicians t ON t.technician_id = a.technician_id
                WHERE a.complaint_id = c.complaint_id
                ORDER BY a.assignment_id DESC LIMIT 1
            ) AS technician_name
        FROM complaints c
        JOIN users u ON u.user_id = c.user_id
        {where_sql}
        ORDER BY c.reported_date DESC
        """,
        tuple(params),
    ).fetchall()

    weights = load_priority_weights(db)
    threshold = get_risk_threshold(db)

    items = []
    for r in rows:
        pending_h = compute_pending_hours(r["reported_date"])
        sla_h = get_category_sla_hours(db, r["category"])
        sla_ratio = pending_h / max(sla_h, 1.0)
        sla_remaining = round(sla_h - pending_h, 1)
        prob = float(r["predicted_probability"]) if r["predicted_probability"] is not None else 0.0
        eff_sev = r["verified_severity"] or r["reported_severity"]
        safety = evaluate_safety_rules(r["description"], r["reported_severity"], r["verified_severity"])
        _, priority_score = compute_priority(
            risk_probability=prob,
            severity=eff_sev,
            sla_elapsed_ratio=sla_ratio,
            is_emergency=bool(safety["is_emergency"]),
            weights=weights,
        )
        recurrence = detect_recurrence_info(db, r)

        items.append(
            {
                **dict(r),
                "effective_severity": eff_sev,
                "pending_hours": pending_h,
                "sla_hours": sla_h,
                "sla_remaining": sla_remaining,
                "sla_elapsed_ratio": round(sla_ratio, 2),
                "probability": prob,
                "risk_percent": round(prob * 100.0, 1),
                "risk_band": probability_to_band(prob, threshold),
                "predicted_class": int(r["predicted_class"]) if r["predicted_class"] is not None else 0,
                "safety": safety,
                "priority_score": priority_score,
                "recurrence": recurrence,
            }
        )

    # Smart Priority Queue sort: emergency first, then admin override, then composite priority_score
    priority_rank = {"P1 Urgent": 4, "P2 High": 3, "P3 Medium": 2, "P4 Low": 1}
    items.sort(
        key=lambda x: (
            1 if (x["is_emergency_flag"] or x["safety"]["is_emergency"]) else 0,
            1 if x["priority_overridden"] else 0,
            priority_rank.get(x["priority_level"], 0) if x["priority_overridden"] else x["priority_score"],
            x["priority_score"],
        ),
        reverse=True,
    )
    return items


def _compute_kpis(db) -> dict:
    """Compute top-level dashboard KPI cards from live SQLite records."""
    all_rows = db.execute("SELECT * FROM complaints").fetchall()
    total = len(all_rows)
    active_statuses = {"Open", "Assigned", "In Progress", "Reopened"}
    pending = sum(1 for r in all_rows if r["complaint_status"] in active_statuses)
    resolved = sum(1 for r in all_rows if r["complaint_status"] in ("Resolved", "Closed"))

    # Latest prediction class per complaint
    latest_preds = db.execute(
        """
        SELECT p.complaint_id, p.predicted_class
        FROM predictions p
        INNER JOIN (
            SELECT complaint_id, MAX(prediction_id) AS max_id
            FROM predictions
            GROUP BY complaint_id
        ) m ON m.max_id = p.prediction_id
        """
    ).fetchall()
    pred_map = {int(r["complaint_id"]): int(r["predicted_class"]) for r in latest_preds}

    critical_open = sum(
        1
        for r in all_rows
        if r["complaint_status"] in active_statuses
        and (pred_map.get(int(r["complaint_id"]), 0) == 1 or int(r["is_emergency_flag"]) == 1)
    )
    critical_all = sum(
        1 for r in all_rows if pred_map.get(int(r["complaint_id"]), 0) == 1 or int(r["is_emergency_flag"]) == 1
    )
    critical_pct = round((critical_all / total * 100.0), 1) if total else 0.0

    avg_res_row = db.execute(
        """
        SELECT AVG((julianday(resolved_date) - julianday(reported_date)) * 24.0) AS avg_h
        FROM complaints
        WHERE resolved_date IS NOT NULL AND julianday(resolved_date) >= julianday(reported_date)
        """
    ).fetchone()
    avg_res_hours = round(float(avg_res_row["avg_h"]), 1) if avg_res_row and avg_res_row["avg_h"] else 0.0

    sla_map = {r["category"]: float(r["sla_hours"]) for r in db.execute("SELECT * FROM category_sla").fetchall()}
    sla_breaches = 0
    for r in all_rows:
        sla_h = sla_map.get(r["category"], 24.0)
        if r["resolved_date"]:
            # Computed via SQLite julianday or python
            pass
        else:
            if compute_pending_hours(r["reported_date"]) > sla_h:
                sla_breaches += 1

    breach_closed = db.execute(
        """
        SELECT COUNT(*) FROM complaints c
        JOIN category_sla s ON s.category = c.category
        WHERE c.resolved_date IS NOT NULL
          AND (julianday(c.resolved_date) - julianday(c.reported_date)) * 24.0 > s.sla_hours
        """
    ).fetchone()[0]
    sla_breaches += int(breach_closed)

    return {
        "total": total,
        "pending": pending,
        "resolved": resolved,
        "critical_risk": critical_open,
        "avg_resolution_hours": avg_res_hours,
        "critical_risk_pct": critical_pct,
        "sla_breaches": sla_breaches,
    }


@admin_bp.route("/dashboard")
@role_required("admin")
def dashboard():
    """Admin Executive Dashboard with 7 KPIs, threshold alerts, and Smart Priority Queue."""
    db = get_db()
    kpis = _compute_kpis(db)
    queue = _build_queue_items(db, only_active=True)

    alerts = db.execute(
        """
        SELECT * FROM notifications
        WHERE user_id = ? AND is_read = 0
        ORDER BY created_at DESC, id DESC
        LIMIT 5
        """,
        (current_user.user_id,),
    ).fetchall()

    threshold = get_risk_threshold(db)
    return render_template(
        "admin_dashboard.html",
        kpis=kpis,
        queue=queue[:25],
        alerts=[dict(a) for a in alerts],
        threshold=threshold,
    )


@admin_bp.route("/complaints")
@role_required("admin")
def complaints():
    """Full filterable complaint management console."""
    db = get_db()
    filters = {
        "status": (request.args.get("status") or "").strip(),
        "block": (request.args.get("block") or "").strip(),
        "category": (request.args.get("category") or "").strip(),
        "priority": (request.args.get("priority") or "").strip(),
        "q": (request.args.get("q") or "").strip(),
    }
    items = _build_queue_items(db, filters=filters, only_active=False)
    return render_template(
        "complaint_management.html",
        complaints=items,
        filters=filters,
        statuses=Config.COMPLAINT_STATUSES,
        blocks=Config.BLOCKS,
        categories=Config.CATEGORIES,
        priorities=["P1 Urgent", "P2 High", "P3 Medium", "P4 Low"],
    )


@admin_bp.route("/complaints/<int:complaint_id>")
@role_required("admin")
def complaint_detail(complaint_id: int):
    """Deep-dive prediction analysis, What-If simulator, forecast curve, and admin controls."""
    db = get_db()
    row = db.execute(
        """
        SELECT c.*, u.name AS resident_name, u.email AS resident_email
        FROM complaints c
        JOIN users u ON u.user_id = c.user_id
        WHERE c.complaint_id = ?
        """,
        (complaint_id,),
    ).fetchone()
    if row is None:
        abort(404)

    latest = db.execute(
        """
        SELECT * FROM predictions
        WHERE complaint_id = ?
        ORDER BY prediction_date DESC, prediction_id DESC
        LIMIT 1
        """,
        (complaint_id,),
    ).fetchone()

    pending_h = compute_pending_hours(row["reported_date"])
    sla_h = get_category_sla_hours(db, row["category"])
    prob = float(latest["predicted_probability"]) if latest else 0.0
    threshold = get_risk_threshold(db)
    safety = evaluate_safety_rules(row["description"], row["reported_severity"], row["verified_severity"])
    features = compute_complaint_features(db, row)
    recurrence = detect_recurrence_info(db, row)

    explanation = {}
    if latest:
        try:
            explanation = json.loads(latest["explanation_json"]).get("explanation", {})
        except (TypeError, json.JSONDecodeError):
            explanation = {}

    timeline = db.execute(
        """
        SELECT h.*, u.name AS actor_name, u.role AS actor_role
        FROM complaint_status_history h
        JOIN users u ON u.user_id = h.changed_by
        WHERE h.complaint_id = ?
        ORDER BY h.changed_at ASC, h.id ASC
        """,
        (complaint_id,),
    ).fetchall()

    comments = db.execute(
        """
        SELECT cm.*, u.name AS author_name, u.role AS author_role
        FROM complaint_comments cm
        JOIN users u ON u.user_id = cm.user_id
        WHERE cm.complaint_id = ?
        ORDER BY cm.created_at ASC, cm.id ASC
        """,
        (complaint_id,),
    ).fetchall()

    current_assignment = db.execute(
        """
        SELECT a.*, t.technician_name, t.specialization, t.phone
        FROM assignments a
        JOIN technicians t ON t.technician_id = a.technician_id
        WHERE a.complaint_id = ?
        ORDER BY a.assignment_id DESC LIMIT 1
        """,
        (complaint_id,),
    ).fetchone()

    review = db.execute(
        """
        SELECT pr.*, u.name AS reviewer_name
        FROM prediction_reviews pr
        JOIN users u ON u.user_id = pr.reviewer_id
        WHERE pr.complaint_id = ?
        ORDER BY pr.review_id DESC LIMIT 1
        """,
        (complaint_id,),
    ).fetchone()

    overrides = db.execute(
        """
        SELECT po.*, u.name AS admin_name
        FROM priority_overrides po
        JOIN users u ON u.user_id = po.admin_id
        WHERE po.complaint_id = ?
        ORDER BY po.created_at DESC
        """,
        (complaint_id,),
    ).fetchall()

    workloads = get_technician_workloads(db, category=row["category"])
    suggested_tech = suggest_best_technician(db, row["category"])

    return render_template(
        "prediction_details.html",
        complaint=dict(row),
        pending_hours=pending_h,
        sla_hours=sla_h,
        sla_remaining=round(sla_h - pending_h, 1),
        probability=prob,
        risk_percent=round(prob * 100.0, 1),
        risk_band=probability_to_band(prob, threshold),
        predicted_class=int(latest["predicted_class"]) if latest else 0,
        threshold=threshold,
        model_version=latest["model_version"] if latest else "N/A",
        safety=safety,
        features=features,
        explanation=explanation,
        recurrence=recurrence,
        timeline=[dict(t) for t in timeline],
        comments=[dict(c) for c in comments],
        current_assignment=dict(current_assignment) if current_assignment else None,
        review=dict(review) if review else None,
        overrides=[dict(o) for o in overrides],
        technicians=workloads,
        suggested_tech=suggested_tech,
        statuses=Config.COMPLAINT_STATUSES,
        severities=Config.SEVERITIES,
        priorities=["P1 Urgent", "P2 High", "P3 Medium", "P4 Low"],
    )


@admin_bp.route("/complaints/<int:complaint_id>/verify-severity", methods=["POST"])
@role_required("admin")
def verify_severity(complaint_id: int):
    """Set admin-verified severity and re-run model scoring."""
    sev = (request.form.get("verified_severity") or "").strip()
    if sev not in Config.SEVERITIES:
        flash("Invalid severity selection.", "danger")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))

    db = get_db()
    row = db.execute("SELECT complaint_id FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if row is None:
        abort(404)

    db.execute("UPDATE complaints SET verified_severity = ? WHERE complaint_id = ?", (sev, complaint_id))
    score_and_persist_complaint(db, complaint_id, actor_user_id=current_user.user_id, notify_on_cross=True)
    log_audit(db, current_user.user_id, "VERIFY_SEVERITY", "complaint", complaint_id, f"Verified severity: {sev}")
    db.commit()
    flash(f"Verified severity updated to {sev} and risk recalculated.", "success")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))


@admin_bp.route("/complaints/<int:complaint_id>/assign", methods=["POST"])
@role_required("admin")
def assign_technician(complaint_id: int):
    """Assign a technician to a complaint and notify the resident."""
    tech_id_raw = request.form.get("technician_id") or ""
    try:
        tech_id = int(tech_id_raw)
    except ValueError:
        flash("Please choose a valid technician.", "danger")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))

    db = get_db()
    comp = db.execute("SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    tech = db.execute("SELECT * FROM technicians WHERE technician_id = ?", (tech_id,)).fetchone()
    if comp is None or tech is None:
        abort(404)

    now_str = utc_now_iso()
    db.execute(
        """
        INSERT INTO assignments (complaint_id, technician_id, assigned_date, assigned_by)
        VALUES (?, ?, ?, ?)
        """,
        (complaint_id, tech_id, now_str, current_user.user_id),
    )

    if comp["complaint_status"] in ("Open", "Reopened"):
        db.execute("UPDATE complaints SET complaint_status = 'Assigned' WHERE complaint_id = ?", (complaint_id,))
        db.execute(
            """
            INSERT INTO complaint_status_history (complaint_id, status, changed_by, changed_at, note)
            VALUES (?, 'Assigned', ?, ?, ?)
            """,
            (complaint_id, current_user.user_id, now_str, f"Assigned to {tech['technician_name']} ({tech['specialization']})."),
        )

    create_notification(
        db,
        int(comp["user_id"]),
        f"Technician {tech['technician_name']} assigned to your complaint #{complaint_id}.",
    )
    log_audit(
        db,
        current_user.user_id,
        "ASSIGN_TECHNICIAN",
        "complaint",
        complaint_id,
        f"Technician #{tech_id} ({tech['technician_name']})",
    )
    db.commit()
    flash(f"Assigned {tech['technician_name']} to complaint #{complaint_id}.", "success")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))


@admin_bp.route("/complaints/<int:complaint_id>/status", methods=["POST"])
@role_required("admin")
def update_status(complaint_id: int):
    """Update complaint lifecycle status and optionally log actual outcome on close."""
    new_status = (request.form.get("complaint_status") or "").strip()
    note = (request.form.get("status_note") or "").strip()[:300]
    actual_outcome_raw = request.form.get("actual_outcome")

    if new_status not in Config.COMPLAINT_STATUSES:
        flash("Invalid complaint status.", "danger")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))

    db = get_db()
    comp = db.execute("SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if comp is None:
        abort(404)

    now_str = utc_now_iso()
    resolved_date = now_str if new_status in ("Resolved", "Closed") else None

    db.execute(
        "UPDATE complaints SET complaint_status = ?, resolved_date = ? WHERE complaint_id = ?",
        (new_status, resolved_date, complaint_id),
    )
    if resolved_date:
        db.execute(
            "UPDATE assignments SET resolution_date = ? WHERE complaint_id = ? AND resolution_date IS NULL",
            (resolved_date, complaint_id),
        )

    db.execute(
        """
        INSERT INTO complaint_status_history (complaint_id, status, changed_by, changed_at, note)
        VALUES (?, ?, ?, ?, ?)
        """,
        (complaint_id, new_status, current_user.user_id, now_str, note or f"Status updated to {new_status}."),
    )

    # Record prediction vs actual outcome if provided when resolving/closing
    if new_status in ("Resolved", "Closed") and actual_outcome_raw in ("0", "1"):
        latest_pred = db.execute(
            """
            SELECT prediction_id FROM predictions
            WHERE complaint_id = ?
            ORDER BY prediction_date DESC, prediction_id DESC LIMIT 1
            """,
            (complaint_id,),
        ).fetchone()
        if latest_pred:
            db.execute(
                """
                INSERT INTO prediction_reviews (
                    complaint_id, prediction_id, reviewer_id, actual_outcome, override_reason, review_date
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    complaint_id,
                    int(latest_pred["prediction_id"]),
                    current_user.user_id,
                    int(actual_outcome_raw),
                    note or "Recorded at resolution.",
                    now_str,
                ),
            )

    create_notification(
        db,
        int(comp["user_id"]),
        f"Status update on Complaint #{complaint_id}: {new_status}.",
    )
    log_audit(db, current_user.user_id, "UPDATE_STATUS", "complaint", complaint_id, f"{comp['complaint_status']} -> {new_status}")
    db.commit()

    flash(f"Complaint #{complaint_id} status updated to {new_status}.", "success")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))


@admin_bp.route("/complaints/<int:complaint_id>/override-priority", methods=["POST"])
@role_required("admin")
def override_priority(complaint_id: int):
    """Manually override complaint priority with mandatory reason and audit trail."""
    new_priority = (request.form.get("priority_level") or "").strip()
    reason = (request.form.get("override_reason") or "").strip()

    if new_priority not in ("P1 Urgent", "P2 High", "P3 Medium", "P4 Low"):
        flash("Invalid priority level.", "danger")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))
    if len(reason) < 3 or len(reason) > 400:
        flash("A reason (minimum 3 characters) is required to override priority.", "danger")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))

    db = get_db()
    comp = db.execute("SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if comp is None:
        abort(404)

    old_priority = comp["priority_level"]
    now_str = utc_now_iso()
    db.execute(
        "UPDATE complaints SET priority_level = ?, priority_overridden = 1 WHERE complaint_id = ?",
        (new_priority, complaint_id),
    )
    db.execute(
        """
        INSERT INTO priority_overrides (complaint_id, admin_id, old_priority, new_priority, reason, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (complaint_id, current_user.user_id, old_priority, new_priority, reason, now_str),
    )
    log_audit(
        db,
        current_user.user_id,
        "OVERRIDE_PRIORITY",
        "complaint",
        complaint_id,
        f"{old_priority} -> {new_priority} | Reason: {reason}",
    )
    db.commit()
    flash(f"Priority overridden to {new_priority}.", "success")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))


@admin_bp.route("/complaints/<int:complaint_id>/review", methods=["POST"])
@role_required("admin")
def record_review(complaint_id: int):
    """Record or update post-hoc actual outcome for Prediction vs Outcome tracking."""
    outcome_raw = request.form.get("actual_outcome")
    note = (request.form.get("review_note") or "").strip()[:300]
    if outcome_raw not in ("0", "1"):
        flash("Please select an actual outcome (Normal or Critical Escalation).", "danger")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))

    db = get_db()
    latest_pred = db.execute(
        """
        SELECT prediction_id FROM predictions
        WHERE complaint_id = ?
        ORDER BY prediction_date DESC, prediction_id DESC LIMIT 1
        """,
        (complaint_id,),
    ).fetchone()
    if latest_pred is None:
        abort(404)

    now_str = utc_now_iso()
    db.execute(
        """
        INSERT INTO prediction_reviews (
            complaint_id, prediction_id, reviewer_id, actual_outcome, override_reason, review_date
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (complaint_id, int(latest_pred["prediction_id"]), current_user.user_id, int(outcome_raw), note, now_str),
    )
    log_audit(
        db,
        current_user.user_id,
        "RECORD_OUTCOME_REVIEW",
        "complaint",
        complaint_id,
        f"Actual outcome={outcome_raw} | {note}",
    )
    db.commit()
    flash("Actual outcome recorded for live model evaluation.", "success")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))


@admin_bp.route("/rescore", methods=["POST"])
@role_required("admin")
def rescore_now():
    """Manually trigger re-scoring of all open complaints."""
    summary = rescore_all_open_complaints(
        db_path=current_app.config["DATABASE_PATH"],
        actor_user_id=current_user.user_id,
    )
    flash(
        f"Re-scored {summary['scored_count']} open complaints ({len(summary['newly_crossed_ids'])} newly crossed threshold).",
        "success",
    )
    return redirect(request.referrer or url_for("admin.dashboard"))


@admin_bp.route("/threshold", methods=["POST"])
@role_required("admin")
def update_threshold():
    """Update runtime risk classification threshold in settings table."""
    raw = request.form.get("risk_threshold") or ""
    try:
        val = round(float(raw), 4)
        if not (0.05 <= val <= 0.95):
            raise ValueError("Out of bounds")
    except ValueError:
        flash("Threshold must be a number between 0.05 and 0.95.", "danger")
        return redirect(url_for("admin.model_monitor"))

    db = get_db()
    set_setting(db, "risk_threshold", val)
    log_audit(db, current_user.user_id, "UPDATE_THRESHOLD", "settings", None, f"risk_threshold={val}")
    db.commit()

    # Re-score open complaints under new threshold
    rescore_all_open_complaints(db_path=current_app.config["DATABASE_PATH"], actor_user_id=current_user.user_id)
    flash(f"Runtime threshold updated to {val:.2f} and open complaints re-scored.", "success")
    return redirect(url_for("admin.model_monitor"))


@admin_bp.route("/retrain", methods=["POST"])
@role_required("admin")
def retrain_model():
    """Retrain LogisticRegression model using real admin-reviewed outcomes from SQLite."""
    db_path = current_app.config["DATABASE_PATH"]
    try:
        metrics = retrain_from_reviewed_outcomes(db_path=db_path, min_real_rows=50, blend_synthetic_if_small=True)
    except Exception as exc:
        flash(f"Retraining failed: {exc}", "danger")
        return redirect(url_for("admin.model_monitor"))

    db = get_db()
    log_audit(
        db,
        current_user.user_id,
        "RETRAIN_MODEL",
        "model",
        None,
        f"New version {metrics['model_version']} from {metrics['dataset_source']}",
    )
    db.commit()
    flash(f"Model retrained successfully: {metrics['model_version']} ({metrics['dataset_source']}).", "success")
    return redirect(url_for("admin.model_monitor"))


@admin_bp.route("/analytics")
@role_required("admin")
def analytics():
    """Interactive analytics, hotspot heatmap, and technician workload balancer."""
    db = get_db()
    workloads = get_technician_workloads(db)
    return render_template(
        "analytics.html",
        blocks=Config.BLOCKS,
        categories=Config.CATEGORIES,
        technicians=workloads,
    )


@admin_bp.route("/model-monitor")
@role_required("admin")
def model_monitor():
    """Model performance monitor: offline metrics, curves, live production reviews, coefficients."""
    db = get_db()
    metrics = load_model_metrics()
    threshold = get_risk_threshold(db)

    svc = get_model_service()
    model_meta = svc.get_metadata() if svc.is_loaded else {}

    # Compute live "in-production" precision & recall from admin-reviewed closed complaints
    reviews = db.execute(
        """
        SELECT pr.actual_outcome, p.predicted_class, p.predicted_probability
        FROM prediction_reviews pr
        JOIN predictions p ON p.prediction_id = pr.prediction_id
        """
    ).fetchall()

    tp = fp = fn = tn = 0
    for r in reviews:
        actual = int(r["actual_outcome"])
        pred = 1 if float(r["predicted_probability"]) >= threshold else 0
        if actual == 1 and pred == 1:
            tp += 1
        elif actual == 0 and pred == 1:
            fp += 1
        elif actual == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    total_rev = len(reviews)
    live_metrics = {
        "total_reviewed": total_rev,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": round((tp + tn) / total_rev, 4) if total_rev else None,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
    }

    return render_template(
        "model_monitor.html",
        metrics=metrics,
        model_meta=model_meta,
        threshold=threshold,
        live_metrics=live_metrics,
    )


@admin_bp.route("/audit-log")
@role_required("admin")
def audit_log():
    """System audit log viewer."""
    db = get_db()
    action_filter = (request.args.get("action") or "").strip()
    if action_filter:
        rows = db.execute(
            """
            SELECT a.*, u.name AS actor_name, u.email AS actor_email
            FROM audit_log a
            LEFT JOIN users u ON u.user_id = a.user_id
            WHERE a.action = ?
            ORDER BY a.timestamp DESC, a.id DESC
            LIMIT 250
            """,
            (action_filter,),
        ).fetchall()
    else:
        rows = db.execute(
            """
            SELECT a.*, u.name AS actor_name, u.email AS actor_email
            FROM audit_log a
            LEFT JOIN users u ON u.user_id = a.user_id
            ORDER BY a.timestamp DESC, a.id DESC
            LIMIT 250
            """
        ).fetchall()

    actions = [
        r["action"]
        for r in db.execute("SELECT DISTINCT action FROM audit_log ORDER BY action ASC").fetchall()
    ]
    return render_template(
        "audit_log.html",
        logs=[dict(r) for r in rows],
        actions=actions,
        selected_action=action_filter,
    )


@admin_bp.route("/export.csv")
@role_required("admin")
def export_csv():
    """Export sanitized complaint + prediction priority queue to CSV."""
    db = get_db()
    items = _build_queue_items(db, only_active=False)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Complaint ID",
            "Resident",
            "Block",
            "Flat",
            "Category",
            "Reported Severity",
            "Verified Severity",
            "Status",
            "Reported Date",
            "Pending Hours",
            "SLA Hours",
            "Predicted Risk %",
            "Safety Flag",
            "Priority",
            "Overridden",
            "Technician",
            "Description",
        ]
    )
    for it in items:
        writer.writerow(
            [
                _safe_csv_cell(it["complaint_id"]),
                _safe_csv_cell(it["resident_name"]),
                _safe_csv_cell(it["block"]),
                _safe_csv_cell(it["flat_number"]),
                _safe_csv_cell(it["category"]),
                _safe_csv_cell(it["reported_severity"]),
                _safe_csv_cell(it["verified_severity"] or ""),
                _safe_csv_cell(it["complaint_status"]),
                _safe_csv_cell(it["reported_date"]),
                _safe_csv_cell(it["pending_hours"]),
                _safe_csv_cell(it["sla_hours"]),
                _safe_csv_cell(it["risk_percent"]),
                _safe_csv_cell(it["safety"]["safety_label"]),
                _safe_csv_cell(it["priority_level"]),
                _safe_csv_cell("Yes" if it["priority_overridden"] else "No"),
                _safe_csv_cell(it["technician_name"] or "Unassigned"),
                _safe_csv_cell(it["description"]),
            ]
        )

    log_audit(db, current_user.user_id, "EXPORT_CSV", "complaints", None, f"Exported {len(items)} rows")
    db.commit()

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=fixpredict_complaints.csv"},
    )
