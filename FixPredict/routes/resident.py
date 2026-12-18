"""Resident portal routes (submit complaint, track status, comment, reopen, history)."""
from __future__ import annotations

import json

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user

from config import Config
from database.database import create_notification, get_db, log_audit, utc_now_iso
from ml.prediction import probability_to_band
from ml.safety_rules import evaluate_safety_rules
from routes.decorators import role_required
from services.features import compute_pending_hours, get_category_sla_hours
from services.scoring import score_and_persist_complaint

resident_bp = Blueprint("resident", __name__, url_prefix="/resident")


def _enrich_resident_complaint(db, row) -> dict:
    """Attach dynamic pending hours, SLA state, latest prediction, and safety check."""
    latest = db.execute(
        """
        SELECT * FROM predictions
        WHERE complaint_id = ?
        ORDER BY prediction_date DESC, prediction_id DESC
        LIMIT 1
        """,
        (row["complaint_id"],),
    ).fetchone()

    pending_h = compute_pending_hours(row["reported_date"])
    sla_h = get_category_sla_hours(db, row["category"])
    prob = float(latest["predicted_probability"]) if latest else 0.0
    thresh = float(latest["threshold_used"]) if latest else Config.DEFAULT_RISK_THRESHOLD
    safety = evaluate_safety_rules(row["description"], row["reported_severity"], row["verified_severity"])

    tech = db.execute(
        """
        SELECT t.technician_name, t.phone
        FROM assignments a
        JOIN technicians t ON t.technician_id = a.technician_id
        WHERE a.complaint_id = ?
        ORDER BY a.assignment_id DESC LIMIT 1
        """,
        (row["complaint_id"],),
    ).fetchone()

    return {
        **dict(row),
        "pending_hours": pending_h,
        "sla_hours": sla_h,
        "sla_remaining": round(sla_h - pending_h, 1),
        "probability": prob,
        "risk_percent": round(prob * 100.0, 1),
        "risk_band": probability_to_band(prob, thresh),
        "predicted_class": int(latest["predicted_class"]) if latest else 0,
        "threshold_used": thresh,
        "safety": safety,
        "technician_name": tech["technician_name"] if tech else None,
        "latest_prediction": dict(latest) if latest else None,
    }


@resident_bp.route("/dashboard")
@role_required("resident")
def dashboard():
    """Resident home dashboard with own complaint KPIs and active requests."""
    db = get_db()
    rows = db.execute(
        """
        SELECT * FROM complaints
        WHERE user_id = ?
        ORDER BY reported_date DESC, complaint_id DESC
        """,
        (current_user.user_id,),
    ).fetchall()

    enriched = [_enrich_resident_complaint(db, r) for r in rows]
    active = [c for c in enriched if c["complaint_status"] in ("Open", "Assigned", "In Progress", "Reopened")]
    resolved = [c for c in enriched if c["complaint_status"] in ("Resolved", "Closed")]
    urgent_cnt = sum(1 for c in active if c["predicted_class"] == 1 or c["is_emergency_flag"] == 1)

    notifications = db.execute(
        """
        SELECT * FROM notifications
        WHERE user_id = ?
        ORDER BY created_at DESC, id DESC
        LIMIT 8
        """,
        (current_user.user_id,),
    ).fetchall()

    return render_template(
        "resident_dashboard.html",
        stats={
            "total": len(enriched),
            "pending": len(active),
            "resolved": len(resolved),
            "urgent": urgent_cnt,
        },
        active_complaints=active,
        notifications=[dict(n) for n in notifications],
    )


@resident_bp.route("/submit", methods=["GET", "POST"])
@role_required("resident")
def submit_complaint():
    """Submit a new maintenance complaint and immediately run ML + safety scoring."""
    if request.method == "POST":
        block = (request.form.get("block") or current_user.block or "").strip()
        flat_number = (request.form.get("flat_number") or current_user.flat_number or "").strip()
        category = (request.form.get("category") or "").strip()
        severity = (request.form.get("reported_severity") or "").strip()
        description = (request.form.get("description") or "").strip()
        residents_raw = request.form.get("residents_affected") or "1"

        errors = []
        if block not in Config.BLOCKS:
            errors.append("Please choose a valid block.")
        if not flat_number or len(flat_number) > 12:
            errors.append("Please enter a valid flat number.")
        if category not in Config.CATEGORIES:
            errors.append("Please select a valid complaint category.")
        if severity not in Config.SEVERITIES:
            errors.append("Please select a valid severity level.")
        if len(description) < 10 or len(description) > 2000:
            errors.append("Description must be between 10 and 2000 characters.")
        try:
            residents_affected = int(residents_raw)
            if residents_affected < 1 or residents_affected > 500:
                errors.append("Estimated residents affected must be between 1 and 500.")
        except ValueError:
            errors.append("Estimated residents affected must be a whole number.")
            residents_affected = 1

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template(
                "submit_complaint.html",
                blocks=Config.BLOCKS,
                categories=Config.CATEGORIES,
                severities=Config.SEVERITIES,
                form_data=request.form,
            ), 400

        db = get_db()
        now_str = utc_now_iso()
        cur = db.execute(
            """
            INSERT INTO complaints (
                user_id, block, flat_number, category, reported_severity,
                description, residents_affected, reported_date, complaint_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Open')
            """,
            (
                current_user.user_id,
                block,
                flat_number,
                category,
                severity,
                description,
                residents_affected,
                now_str,
            ),
        )
        cid = int(cur.lastrowid)

        db.execute(
            """
            INSERT INTO complaint_status_history (complaint_id, status, changed_by, changed_at, note)
            VALUES (?, 'Open', ?, ?, 'Complaint submitted by resident.')
            """,
            (cid, current_user.user_id, now_str),
        )

        # Real LogisticRegression prediction + safety layer evaluation
        pred_result = score_and_persist_complaint(db, cid, actor_user_id=current_user.user_id, notify_on_cross=False)

        if pred_result["safety"]["is_emergency"] or pred_result["predicted_class"] == 1:
            admins = db.execute("SELECT user_id FROM users WHERE role = 'admin'").fetchall()
            alert_type = "EMERGENCY" if pred_result["safety"]["is_emergency"] else "Critical Escalation Risk"
            for adm in admins:
                create_notification(
                    db,
                    int(adm["user_id"]),
                    f"{alert_type}: New complaint #{cid} ({block}/{flat_number} - {category}) flagged at {pred_result['risk_percent']}% risk.",
                )

        log_audit(
            db,
            current_user.user_id,
            "SUBMIT_COMPLAINT",
            "complaint",
            cid,
            f"{category} | {severity} | risk={pred_result['risk_percent']}% | emergency={pred_result['safety']['is_emergency']}",
        )
        db.commit()

        flash("Complaint submitted and analyzed successfully.", "success")
        return redirect(url_for("resident.complaint_detail", complaint_id=cid))

    return render_template(
        "submit_complaint.html",
        blocks=Config.BLOCKS,
        categories=Config.CATEGORIES,
        severities=Config.SEVERITIES,
        form_data={
            "block": current_user.block or Config.BLOCKS[0],
            "flat_number": current_user.flat_number or "",
            "residents_affected": 1,
        },
    )


@resident_bp.route("/complaints/<int:complaint_id>")
@role_required("resident")
def complaint_detail(complaint_id: int):
    """View own complaint timeline, prediction, explanation, and comments (IDOR-enforced)."""
    db = get_db()
    row = db.execute("SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if row is None:
        abort(404)
    if int(row["user_id"]) != current_user.user_id:
        abort(403)

    complaint = _enrich_resident_complaint(db, row)
    explanation = {}
    if complaint["latest_prediction"]:
        try:
            explanation = json.loads(complaint["latest_prediction"]["explanation_json"]).get("explanation", {})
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

    return render_template(
        "complaint_detail.html",
        complaint=complaint,
        explanation=explanation,
        timeline=[dict(t) for t in timeline],
        comments=[dict(c) for c in comments],
    )


@resident_bp.route("/complaints/<int:complaint_id>/comment", methods=["POST"])
@role_required("resident")
def add_comment(complaint_id: int):
    """Add a follow-up comment to resident's own complaint."""
    db = get_db()
    row = db.execute("SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if row is None:
        abort(404)
    if int(row["user_id"]) != current_user.user_id:
        abort(403)

    text = (request.form.get("comment_text") or "").strip()
    if len(text) < 2 or len(text) > 1000:
        flash("Comment must be between 2 and 1000 characters.", "danger")
        return redirect(url_for("resident.complaint_detail", complaint_id=complaint_id))

    db.execute(
        """
        INSERT INTO complaint_comments (complaint_id, user_id, comment_text, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (complaint_id, current_user.user_id, text, utc_now_iso()),
    )
    log_audit(db, current_user.user_id, "ADD_COMMENT", "complaint", complaint_id, text[:120])
    db.commit()
    flash("Follow-up comment added.", "success")
    return redirect(url_for("resident.complaint_detail", complaint_id=complaint_id))


@resident_bp.route("/complaints/<int:complaint_id>/reopen", methods=["POST"])
@role_required("resident")
def reopen_complaint(complaint_id: int):
    """Reopen a resolved or closed complaint owned by the resident and re-score it."""
    db = get_db()
    row = db.execute("SELECT * FROM complaints WHERE complaint_id = ?", (complaint_id,)).fetchone()
    if row is None:
        abort(404)
    if int(row["user_id"]) != current_user.user_id:
        abort(403)

    if row["complaint_status"] not in ("Resolved", "Closed"):
        flash("Only resolved or closed complaints can be reopened.", "warning")
        return redirect(url_for("resident.complaint_detail", complaint_id=complaint_id))

    reason = (request.form.get("reopen_reason") or "Issue recurred after resolution.").strip()[:300]
    now_str = utc_now_iso()
    db.execute(
        """
        UPDATE complaints
        SET complaint_status = 'Reopened',
            resolved_date = NULL,
            reopened_count = reopened_count + 1
        WHERE complaint_id = ?
        """,
        (complaint_id,),
    )
    db.execute(
        """
        INSERT INTO complaint_status_history (complaint_id, status, changed_by, changed_at, note)
        VALUES (?, 'Reopened', ?, ?, ?)
        """,
        (complaint_id, current_user.user_id, now_str, f"Reopened by resident: {reason}"),
    )

    score_and_persist_complaint(db, complaint_id, actor_user_id=current_user.user_id, notify_on_cross=True)
    admins = db.execute("SELECT user_id FROM users WHERE role = 'admin'").fetchall()
    for adm in admins:
        create_notification(
            db,
            int(adm["user_id"]),
            f"Complaint #{complaint_id} ({row['block']}/{row['flat_number']}) was reopened by resident.",
        )
    log_audit(db, current_user.user_id, "REOPEN_COMPLAINT", "complaint", complaint_id, reason)
    db.commit()

    flash("Complaint reopened and risk score updated.", "info")
    return redirect(url_for("resident.complaint_detail", complaint_id=complaint_id))


@resident_bp.route("/history")
@role_required("resident")
def history():
    """Resident complaint history with optional status filter."""
    db = get_db()
    status_filter = (request.args.get("status") or "").strip()
    if status_filter and status_filter in Config.COMPLAINT_STATUSES:
        rows = db.execute(
            """
            SELECT * FROM complaints
            WHERE user_id = ? AND complaint_status = ?
            ORDER BY reported_date DESC, complaint_id DESC
            """,
            (current_user.user_id, status_filter),
        ).fetchall()
    else:
        rows = db.execute(
            """
            SELECT * FROM complaints
            WHERE user_id = ?
            ORDER BY reported_date DESC, complaint_id DESC
            """,
            (current_user.user_id,),
        ).fetchall()

    enriched = [_enrich_resident_complaint(db, r) for r in rows]
    return render_template(
        "complaint_history.html",
        complaints=enriched,
        statuses=Config.COMPLAINT_STATUSES,
        selected_status=status_filter,
    )
