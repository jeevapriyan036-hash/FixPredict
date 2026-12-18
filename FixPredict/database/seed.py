"""Database seeder for FixPredict AI.

Creates demo admins, 12 residents, 8 technicians, block/flat directory,
SLA settings, ~200 realistic historical & open complaints, real model
predictions (including multi-point risk history), assignments, and reviews.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import sys

from werkzeug.security import generate_password_hash

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config
from database.database import create_notification, db_session, init_db, log_audit, set_setting
from ml.generate_dataset import DESCRIPTION_TEMPLATES, URGENCY_MODIFIERS
from ml.prediction import load_model_metrics
from services.scoring import score_and_persist_complaint


def seed_database(db_path: str = Config.DATABASE_PATH, reset: bool = True) -> dict:
    """Populate SQLite with realistic demo data and real ML predictions."""
    rng = random.Random(2026)

    if reset:
        db_file = Path(db_path)
        if db_file.exists():
            db_file.unlink()

    init_db(db_path)
    metrics = load_model_metrics()
    recommended_threshold = float(metrics.get("recommended_threshold", Config.DEFAULT_RISK_THRESHOLD))

    with db_session(db_path) as conn:
        set_setting(conn, "risk_threshold", recommended_threshold)

        # 1. Seed blocks & flats directory
        for block in Config.BLOCKS:
            for floor in range(1, 6):
                for unit in range(1, 5):
                    flat = f"{floor}0{unit}"
                    conn.execute(
                        "INSERT OR IGNORE INTO blocks_flats (block, flat_number) VALUES (?, ?)",
                        (block, flat),
                    )

        # 2. Seed Admins (seeded only; no public admin registration)
        now_dt = datetime.now(timezone.utc)
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        admin_hash = generate_password_hash("Admin@123")
        resident_hash = generate_password_hash("Resident@123")

        admins = [
            ("Priya Nair (Facility Lead)", "admin@fixpredict.com", admin_hash, "admin", None, None),
            ("Vikram Rao (Ops Manager)", "ops@fixpredict.com", admin_hash, "admin", None, None),
        ]
        admin_ids = []
        for name, email, pw, role, blk, flt in admins:
            cur = conn.execute(
                """
                INSERT INTO users (name, email, password_hash, role, block, flat_number, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (name, email, pw, role, blk, flt, now_str),
            )
            admin_ids.append(int(cur.lastrowid))

        # 3. Seed 12 Residents
        resident_profiles = [
            ("Aarav Sharma", "resident1@fixpredict.com", "Block A", "101"),
            ("Meera Krishnan", "resident2@fixpredict.com", "Block A", "203"),
            ("Rohan Deshmukh", "resident3@fixpredict.com", "Block A", "402"),
            ("Ananya Iyer", "resident4@fixpredict.com", "Block B", "104"),
            ("Kabir Verma", "resident5@fixpredict.com", "Block B", "301"),
            ("Sneha Patel", "resident6@fixpredict.com", "Block B", "502"),
            ("Devansh Gupta", "resident7@fixpredict.com", "Block C", "201"),
            ("Nisha Menon", "resident8@fixpredict.com", "Block C", "304"),
            ("Arjun Reddy", "resident9@fixpredict.com", "Block D", "102"),
            ("Kavya Joshi", "resident10@fixpredict.com", "Block D", "401"),
            ("Siddharth Kulkarni", "resident11@fixpredict.com", "Block E", "202"),
            ("Divya Bansal", "resident12@fixpredict.com", "Block E", "504"),
        ]
        resident_rows = []
        for name, email, blk, flt in resident_profiles:
            cur = conn.execute(
                """
                INSERT INTO users (name, email, password_hash, role, block, flat_number, created_at)
                VALUES (?, ?, ?, 'resident', ?, ?, ?)
                """,
                (name, email, resident_hash, blk, flt, now_str),
            )
            resident_rows.append(
                {"user_id": int(cur.lastrowid), "name": name, "block": blk, "flat_number": flt}
            )

        # 4. Seed 8 Technicians
        tech_rows = [
            ("Ramesh Kumar", "Plumbing", 1, "+91-98100-11001"),
            ("Suresh Yadav", "Water Leakage", 1, "+91-98100-11002"),
            ("Manoj Tiwari", "Lift Malfunction", 1, "+91-98100-11003"),
            ("Deepak Singh", "Electrical", 1, "+91-98100-11004"),
            ("Harish Gowda", "Structural", 1, "+91-98100-11005"),
            ("Imran Khan", "Security", 1, "+91-98100-11006"),
            ("Prakash Shetty", "Waste Management", 1, "+91-98100-11007"),
            ("Karthik Subramanian", "General", 1, "+91-98100-11008"),
        ]
        tech_by_spec = {}
        tech_ids = []
        for tname, spec, avail, phone in tech_rows:
            cur = conn.execute(
                """
                INSERT INTO technicians (technician_name, specialization, availability, phone)
                VALUES (?, ?, ?, ?)
                """,
                (tname, spec, avail, phone),
            )
            tid = int(cur.lastrowid)
            tech_ids.append(tid)
            tech_by_spec[spec] = tid

        # 5. Seed ~205 complaints across the last 365 days
        #    - First ~165 are historical Closed / Resolved complaints (spanning 12 months)
        #    - Last ~40 are active Open / Assigned / In Progress / Reopened complaints
        total_complaints = 205
        open_complaint_ids = []

        for idx in range(total_complaints):
            is_active = idx >= 165
            res_profile = rng.choice(resident_rows)
            cat = rng.choice(Config.CATEGORIES)
            sev = rng.choices(Config.SEVERITIES, weights=[0.28, 0.40, 0.24, 0.08], k=1)[0]

            if is_active:
                hours_ago = rng.uniform(1.5, 46.0)
                rep_dt = now_dt - timedelta(hours=hours_ago)
                status = rng.choices(
                    ["Open", "Assigned", "In Progress", "Reopened"],
                    weights=[0.35, 0.25, 0.28, 0.12],
                    k=1,
                )[0]
                resolved_dt = None
                reopened_cnt = 1 if status == "Reopened" else 0
            else:
                days_ago = rng.uniform(4.0, 360.0)
                rep_dt = now_dt - timedelta(days=days_ago)
                sla_h = Config.CATEGORY_SLA_HOURS[cat]
                # Some historical complaints took > 2x SLA (true Class 1 breach)
                dur_mult = rng.uniform(0.3, 2.7) if sev in ("High", "Severe") else rng.uniform(0.25, 2.1)
                dur_hours = max(1.0, sla_h * dur_mult)
                resolved_dt = min(rep_dt + timedelta(hours=dur_hours), now_dt - timedelta(hours=2))
                status = rng.choice(["Resolved", "Closed"])
                reopened_cnt = 1 if rng.random() < 0.10 else 0

            # Pick realistic text
            use_risky = sev in ("High", "Severe") or rng.random() < 0.30
            pool = DESCRIPTION_TEMPLATES[cat]["risky" if use_risky else "normal"]
            desc = f"{rng.choice(pool)} {rng.choice(URGENCY_MODIFIERS)}".strip()

            # Guarantee a few clear emergency keyword cases in the active queue for demo
            if idx == 201:
                cat = "Electrical"
                sev = "High"
                desc = "Sparking inside Block B 3rd floor distribution panel with burning smell."
            elif idx == 202:
                cat = "Lift Malfunction"
                sev = "Severe"
                desc = "Lift stuck on 4th floor with two residents trapped inside."
            elif idx == 203:
                cat = "Water Leakage"
                sev = "High"
                desc = "Burst pipe flooding Block C corridor near main electrical shaft."

            shared = cat in ("Lift Malfunction", "Water Leakage", "Security", "Waste Management")
            affected = rng.randint(4, 35) if shared else rng.randint(1, 5)
            verified_sev = sev if (not is_active or rng.random() < 0.45) else None

            rep_str = rep_dt.strftime("%Y-%m-%d %H:%M:%S")
            res_str = resolved_dt.strftime("%Y-%m-%d %H:%M:%S") if resolved_dt else None

            cur = conn.execute(
                """
                INSERT INTO complaints (
                    user_id, block, flat_number, category, reported_severity, verified_severity,
                    description, residents_affected, reported_date, resolved_date,
                    complaint_status, priority_level, priority_overridden, is_emergency_flag, reopened_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'P3 Medium', 0, 0, ?)
                """,
                (
                    res_profile["user_id"],
                    res_profile["block"],
                    res_profile["flat_number"],
                    cat,
                    sev,
                    verified_sev,
                    desc,
                    affected,
                    rep_str,
                    res_str,
                    status,
                    reopened_cnt,
                ),
            )
            cid = int(cur.lastrowid)

            # Status history
            conn.execute(
                """
                INSERT INTO complaint_status_history (complaint_id, status, changed_by, changed_at, note)
                VALUES (?, 'Open', ?, ?, 'Complaint submitted by resident.')
                """,
                (cid, res_profile["user_id"], rep_str),
            )

            # Assignment for Assigned / In Progress / Resolved / Closed
            if status in ("Assigned", "In Progress", "Resolved", "Closed"):
                tid = tech_by_spec.get(cat, tech_by_spec["General"])
                assign_dt = (rep_dt + timedelta(hours=rng.uniform(0.5, 4.0))).strftime("%Y-%m-%d %H:%M:%S")
                conn.execute(
                    """
                    INSERT INTO assignments (complaint_id, technician_id, assigned_date, resolution_date, assigned_by)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cid, tid, assign_dt, res_str, admin_ids[0]),
                )
                conn.execute(
                    """
                    INSERT INTO complaint_status_history (complaint_id, status, changed_by, changed_at, note)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cid, status, admin_ids[0], res_str or assign_dt, f"Updated status to {status}."),
                )

            # Real ML scoring at complaint time (no hardcoded/random probability!)
            pred_res = score_and_persist_complaint(
                conn,
                cid,
                actor_user_id=admin_ids[0],
                notify_on_cross=False,
                prediction_date=rep_str,
            )

            if is_active:
                open_complaint_ids.append(cid)
                # Add an intermediate historical prediction snapshot for open complaints > 10h old
                mid_dt = rep_dt + timedelta(hours=min(8.0, (now_dt - rep_dt).total_seconds() / 7200.0))
                score_and_persist_complaint(
                    conn,
                    cid,
                    actor_user_id=admin_ids[0],
                    notify_on_cross=False,
                    prediction_date=mid_dt.strftime("%Y-%m-%d %H:%M:%S"),
                )
                # Current snapshot
                score_and_persist_complaint(
                    conn,
                    cid,
                    actor_user_id=admin_ids[0],
                    notify_on_cross=False,
                    prediction_date=now_str,
                )
            else:
                # Record realistic post-hoc outcome review for closed/resolved complaints
                sla_h = Config.CATEGORY_SLA_HOURS[cat]
                actual_dur = (resolved_dt - rep_dt).total_seconds() / 3600.0
                actual_outcome = 1 if (actual_dur > 2.0 * sla_h or reopened_cnt > 0 or sev == "Severe") else 0
                conn.execute(
                    """
                    INSERT INTO prediction_reviews (
                        complaint_id, prediction_id, reviewer_id, actual_outcome, override_reason, review_date
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        pred_res["prediction_id"],
                        admin_ids[0],
                        actual_outcome,
                        "Verified against closed SLA & resolution record.",
                        res_str,
                    ),
                )

        # Seed a few helpful notifications and audit entries
        create_notification(
            conn,
            admin_ids[0],
            "System seeded with 205 complaints and calibrated LogisticRegression model.",
        )
        create_notification(
            conn,
            resident_rows[0]["user_id"],
            "Welcome to FixPredict AI! Track your maintenance requests and SLA updates here.",
        )
        log_audit(conn, admin_ids[0], "SEED_DATABASE", "system", None, "Initialized demo community data.")

    return {
        "admins": len(admin_ids),
        "residents": len(resident_rows),
        "technicians": len(tech_rows),
        "complaints": total_complaints,
        "active_complaints": len(open_complaint_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed FixPredict AI SQLite database.")
    parser.add_argument("--db", type=str, default=Config.DATABASE_PATH)
    parser.add_argument("--no-reset", action="store_true")
    args = parser.parse_args()

    summary = seed_database(db_path=args.db, reset=not args.no_reset)
    print(f"Seeded database at {args.db}: {summary}")


if __name__ == "__main__":
    main()
