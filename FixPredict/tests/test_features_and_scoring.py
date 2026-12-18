"""Tests for prediction-time feature calculation and scoring without leakage."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from database.database import db_session
from services.features import compute_complaint_features
from services.scoring import score_and_persist_complaint


def test_feature_computation_no_self_leakage_and_verified_severity(temp_db):
    """Features exclude current complaint from past averages/counts and honor verified_severity."""
    now = datetime.now(timezone.utc)
    t_old_closed = (now - timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S")
    t_old_resolved = (now - timedelta(days=9, hours=12)).strftime("%Y-%m-%d %H:%M:%S")  # 12h resolution
    t_prev_same_flat = (now - timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S")
    t_target_rep = (now - timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S")

    with db_session(temp_db) as conn:
        res1_id = conn.execute("SELECT user_id FROM users WHERE email = 'res1@test.com'").fetchone()[0]
        # Past closed Plumbing complaint in Block A (12h resolution)
        conn.execute(
            """
            INSERT INTO complaints (
                user_id, block, flat_number, category, reported_severity, description,
                residents_affected, reported_date, resolved_date, complaint_status
            ) VALUES (?, 'Block A', '102', 'Plumbing', 'Medium', 'Past plumbing issue', 1, ?, ?, 'Closed')
            """,
            (res1_id, t_old_closed, t_old_resolved),
        )
        # Past Plumbing complaint in SAME flat 101 within 60 days (triggers recurrence)
        conn.execute(
            """
            INSERT INTO complaints (
                user_id, block, flat_number, category, reported_severity, description,
                residents_affected, reported_date, complaint_status
            ) VALUES (?, 'Block A', '101', 'Plumbing', 'Low', 'Earlier pipe leak in flat 101', 1, ?, 'Open')
            """,
            (res1_id, t_prev_same_flat),
        )
        # Target complaint (has verified_severity = High overriding reported Low)
        cur = conn.execute(
            """
            INSERT INTO complaints (
                user_id, block, flat_number, category, reported_severity, verified_severity, description,
                residents_affected, reported_date, resolved_date, complaint_status
            ) VALUES (?, 'Block A', '101', 'Plumbing', 'Low', 'High', 'Pipe leaking again under sink', 2, ?, ?, 'Open')
            """,
            (res1_id, t_target_rep, now.strftime("%Y-%m-%d %H:%M:%S")),
        )
        target_id = int(cur.lastrowid)

        target_row = conn.execute("SELECT * FROM complaints WHERE complaint_id = ?", (target_id,)).fetchone()
        feats = compute_complaint_features(conn, target_row, reference_dt=now)

        assert abs(feats["pending_hours"] - 6.0) < 0.2
        assert feats["previous_similar_count"] == 2  # excludes self
        assert feats["open_complaints_in_block"] == 1  # only the other open Block A complaint
        assert feats["is_recurrence"] == 1
        assert feats["maintenance_available"] == 1
        assert feats["severity"] == "High"  # verified_severity takes precedence
        # avg_past_resolution_hours should reflect the OTHER closed complaint (~12h), NOT target (6h)
        assert abs(feats["avg_past_resolution_hours"] - 12.0) < 0.5
        assert abs(feats["sla_elapsed_ratio"] - (6.0 / 24.0)) < 0.02


def test_scoring_persists_prediction_and_safety_flag(temp_db):
    """score_and_persist_complaint saves prediction row and sets emergency flag on keyword."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with db_session(temp_db) as conn:
        res1_id = conn.execute("SELECT user_id FROM users WHERE email = 'res1@test.com'").fetchone()[0]
        cur = conn.execute(
            """
            INSERT INTO complaints (
                user_id, block, flat_number, category, reported_severity, description,
                residents_affected, reported_date, complaint_status
            ) VALUES (?, 'Block A', '101', 'Electrical', 'Medium', 'Sparking and short circuit in hallway box', 10, ?, 'Open')
            """,
            (res1_id, now_str),
        )
        cid = int(cur.lastrowid)
        result = score_and_persist_complaint(conn, cid)
        assert result["safety"]["is_emergency"] is True
        assert result["priority_level"] == "P1 Urgent"

        row = conn.execute("SELECT * FROM complaints WHERE complaint_id = ?", (cid,)).fetchone()
        assert row["is_emergency_flag"] == 1
        pred = conn.execute("SELECT * FROM predictions WHERE complaint_id = ?", (cid,)).fetchone()
        assert pred is not None
        assert 0.0 <= float(pred["predicted_probability"]) <= 1.0
