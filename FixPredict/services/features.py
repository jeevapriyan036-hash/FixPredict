"""Prediction-time feature computation from SQLite without data leakage."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import sqlite3
from typing import Dict, Optional

from config import Config


def parse_utc(ts_str: str) -> datetime:
    """Parse stored UTC timestamp string into timezone-aware datetime."""
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(ts_str[:26], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))


def compute_pending_hours(reported_date: str, reference_dt: Optional[datetime] = None) -> float:
    """Compute elapsed hours since reported_date dynamically."""
    now = reference_dt or datetime.now(timezone.utc)
    rep = parse_utc(reported_date)
    hours = (now - rep).total_seconds() / 3600.0
    return round(max(hours, 0.05), 2)


def get_category_sla_hours(conn: sqlite3.Connection, category: str) -> float:
    """Fetch SLA hours from category_sla table with config fallback."""
    row = conn.execute("SELECT sla_hours FROM category_sla WHERE category = ?", (category,)).fetchone()
    if row is not None:
        return float(row["sla_hours"])
    return float(Config.CATEGORY_SLA_HOURS.get(category, 24.0))


def compute_complaint_features(
    conn: sqlite3.Connection,
    complaint: sqlite3.Row | Dict[str, object],
    reference_dt: Optional[datetime] = None,
    overrides: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Compute the exact 11 model features for a complaint using only prediction-time DB state."""
    ref = reference_dt or datetime.now(timezone.utc)
    ref_iso = ref.strftime("%Y-%m-%d %H:%M:%S")
    cutoff_90 = (ref - timedelta(days=90)).strftime("%Y-%m-%d %H:%M:%S")
    cutoff_180 = (ref - timedelta(days=180)).strftime("%Y-%m-%d %H:%M:%S")
    cutoff_60 = (ref - timedelta(days=60)).strftime("%Y-%m-%d %H:%M:%S")

    complaint_id = int(complaint["complaint_id"])
    block = str(complaint["block"])
    flat_number = str(complaint["flat_number"])
    category = str(complaint["category"])
    effective_severity = str(complaint["verified_severity"] or complaint["reported_severity"])
    description = str(complaint["description"])
    residents_affected = int(complaint["residents_affected"])
    reported_date = str(complaint["reported_date"])

    pending_hours = compute_pending_hours(reported_date, ref)
    sla_hours = get_category_sla_hours(conn, category)

    # 1. Previous similar count (same category + same block, last 90 days, excluding self)
    prev_row = conn.execute(
        """
        SELECT COUNT(*) AS cnt
        FROM complaints
        WHERE complaint_id != ?
          AND block = ?
          AND category = ?
          AND reported_date >= ?
          AND reported_date <= ?
        """,
        (complaint_id, block, category, cutoff_90, ref_iso),
    ).fetchone()
    previous_similar_count = int(prev_row["cnt"]) if prev_row else 0

    # 2. Average past resolution hours of OTHER resolved/closed complaints in same category (180d)
    avg_row = conn.execute(
        """
        SELECT AVG((julianday(resolved_date) - julianday(reported_date)) * 24.0) AS avg_hrs
        FROM complaints
        WHERE complaint_id != ?
          AND category = ?
          AND resolved_date IS NOT NULL
          AND resolved_date <= ?
          AND reported_date >= ?
          AND julianday(resolved_date) >= julianday(reported_date)
        """,
        (complaint_id, category, ref_iso, cutoff_180),
    ).fetchone()
    if avg_row and avg_row["avg_hrs"] is not None:
        avg_past_resolution_hours = round(max(float(avg_row["avg_hrs"]), 0.5), 2)
    else:
        avg_past_resolution_hours = round(sla_hours * 0.75, 2)

    # 3. Current workload pressure: open complaints in same block (excluding self)
    open_row = conn.execute(
        """
        SELECT COUNT(*) AS cnt
        FROM complaints
        WHERE complaint_id != ?
          AND block = ?
          AND complaint_status IN ('Open', 'Assigned', 'In Progress', 'Reopened')
          AND reported_date <= ?
        """,
        (complaint_id, block, ref_iso),
    ).fetchone()
    open_complaints_in_block = int(open_row["cnt"]) if open_row else 0

    # 4. Technician availability (matching specialization or General)
    tech_row = conn.execute(
        """
        SELECT COUNT(*) AS cnt
        FROM technicians
        WHERE availability = 1
          AND (specialization = ? OR specialization = 'General')
        """,
        (category,),
    ).fetchone()
    maintenance_available = 1 if (tech_row and int(tech_row["cnt"]) > 0) else 0

    # 5. Recurrence (same block + flat + category within 60 days, or previously reopened)
    rec_row = conn.execute(
        """
        SELECT COUNT(*) AS cnt
        FROM complaints
        WHERE complaint_id != ?
          AND block = ?
          AND flat_number = ?
          AND category = ?
          AND reported_date >= ?
          AND reported_date <= ?
        """,
        (complaint_id, block, flat_number, category, cutoff_60, ref_iso),
    ).fetchone()
    reopened_count = int(complaint["reopened_count"]) if "reopened_count" in complaint.keys() else 0
    is_recurrence = 1 if ((rec_row and int(rec_row["cnt"]) > 0) or reopened_count > 0) else 0

    # Apply optional what-if / forecast overrides
    if overrides:
        if "pending_hours" in overrides and overrides["pending_hours"] is not None:
            pending_hours = round(max(float(overrides["pending_hours"]), 0.05), 2)
        if "maintenance_available" in overrides and overrides["maintenance_available"] is not None:
            maintenance_available = 1 if int(overrides["maintenance_available"]) else 0
        if "severity" in overrides and overrides["severity"]:
            effective_severity = str(overrides["severity"])

    sla_elapsed_ratio = round(pending_hours / max(sla_hours, 1.0), 3)

    return {
        "pending_hours": pending_hours,
        "previous_similar_count": previous_similar_count,
        "residents_affected": residents_affected,
        "avg_past_resolution_hours": avg_past_resolution_hours,
        "sla_elapsed_ratio": sla_elapsed_ratio,
        "open_complaints_in_block": open_complaints_in_block,
        "maintenance_available": maintenance_available,
        "is_recurrence": is_recurrence,
        "category": category,
        "severity": effective_severity,
        "description": description,
    }


def detect_recurrence_info(conn: sqlite3.Connection, complaint: sqlite3.Row | Dict[str, object]) -> Dict[str, object]:
    """Return flat-level and block-level recurrence indicators for UI chips."""
    cid = int(complaint["complaint_id"])
    block = str(complaint["block"])
    flat = str(complaint["flat_number"])
    cat = str(complaint["category"])
    cutoff_60 = (datetime.now(timezone.utc) - timedelta(days=60)).strftime("%Y-%m-%d %H:%M:%S")
    cutoff_90 = (datetime.now(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d %H:%M:%S")

    flat_repeats = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM complaints
            WHERE complaint_id != ? AND block = ? AND flat_number = ? AND category = ? AND reported_date >= ?
            """,
            (cid, block, flat, cat, cutoff_60),
        ).fetchone()[0]
    )
    block_repeats = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM complaints
            WHERE complaint_id != ? AND block = ? AND category = ? AND reported_date >= ?
            """,
            (cid, block, cat, cutoff_90),
        ).fetchone()[0]
    )
    reopened = int(complaint["reopened_count"])
    return {
        "is_flat_recurrence": flat_repeats > 0 or reopened > 0,
        "flat_repeat_count_60d": flat_repeats,
        "is_block_hotspot": block_repeats >= 3,
        "block_repeat_count_90d": block_repeats,
    }
