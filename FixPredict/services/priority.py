"""Priority scoring and technician workload balancing services."""
from __future__ import annotations

import sqlite3
from typing import Dict, List, Optional, Tuple

from config import Config
from database.database import get_settings_map


def compute_priority(
    risk_probability: float,
    severity: str,
    sla_elapsed_ratio: float,
    is_emergency: bool,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[str, float]:
    """Compute composite priority score and map to P1 Urgent .. P4 Low."""
    w = weights or Config.PRIORITY_WEIGHTS
    sev_weight = Config.SEVERITY_WEIGHTS.get(severity, 0.5)
    # Clamp SLA ratio contribution to keep composite score bounded cleanly
    sla_component = min(max(float(sla_elapsed_ratio), 0.0), 2.0)

    score = (
        float(w.get("risk", 0.5)) * float(risk_probability)
        + float(w.get("severity", 0.3)) * sev_weight
        + float(w.get("sla", 0.2)) * sla_component
    )
    score = round(score, 4)

    if is_emergency or score >= 0.72:
        level = "P1 Urgent"
    elif score >= 0.52:
        level = "P2 High"
    elif score >= 0.32:
        level = "P3 Medium"
    else:
        level = "P4 Low"
    return level, score


def load_priority_weights(conn: sqlite3.Connection) -> Dict[str, float]:
    """Read priority weights from settings table with config defaults."""
    s = get_settings_map(conn)
    return {
        "risk": float(s.get("weight_risk", Config.PRIORITY_WEIGHTS["risk"])),
        "severity": float(s.get("weight_severity", Config.PRIORITY_WEIGHTS["severity"])),
        "sla": float(s.get("weight_sla", Config.PRIORITY_WEIGHTS["sla"])),
    }


def get_technician_workloads(conn: sqlite3.Connection, category: Optional[str] = None) -> List[Dict[str, object]]:
    """Return all technicians with active assignment counts and suitability score."""
    rows = conn.execute(
        """
        SELECT
            t.technician_id,
            t.technician_name,
            t.specialization,
            t.availability,
            t.phone,
            COUNT(a.assignment_id) AS open_tasks
        FROM technicians t
        LEFT JOIN assignments a
            ON a.technician_id = t.technician_id
           AND a.resolution_date IS NULL
        LEFT JOIN complaints c
            ON c.complaint_id = a.complaint_id
           AND c.complaint_status IN ('Assigned', 'In Progress', 'Reopened')
        GROUP BY t.technician_id
        ORDER BY t.availability DESC, open_tasks ASC, t.technician_name ASC
        """
    ).fetchall()

    results: List[Dict[str, object]] = []
    for r in rows:
        spec = r["specialization"]
        if category:
            spec_rank = 0 if spec == category else (1 if spec == "General" else 2)
        else:
            spec_rank = 0
        results.append(
            {
                "technician_id": int(r["technician_id"]),
                "technician_name": r["technician_name"],
                "specialization": spec,
                "availability": int(r["availability"]),
                "phone": r["phone"],
                "open_tasks": int(r["open_tasks"]),
                "spec_match": spec == category if category else False,
                "_rank": (0 if int(r["availability"]) == 1 else 1, spec_rank, int(r["open_tasks"])),
            }
        )
    if category:
        results.sort(key=lambda item: item["_rank"])
    return results


def suggest_best_technician(conn: sqlite3.Connection, category: str) -> Optional[Dict[str, object]]:
    """Suggest the best available technician by specialization and lowest open load."""
    ranked = get_technician_workloads(conn, category=category)
    for tech in ranked:
        if tech["availability"] == 1:
            return tech
    return ranked[0] if ranked else None
