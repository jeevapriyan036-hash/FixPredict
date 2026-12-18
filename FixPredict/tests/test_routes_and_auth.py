"""End-to-end route, RBAC, IDOR, prediction endpoint, threshold, and admin workflow tests."""
from __future__ import annotations

from database.database import db_session, get_risk_threshold
from tests.conftest import extract_csrf, login_as


def test_auth_rbac_and_idor_protection(client, temp_db):
    """Role separation, public registration restriction, generic login error, and IDOR checks."""
    # Unauthenticated redirect
    resp = client.get("/admin/dashboard")
    assert resp.status_code == 302
    assert "/login" in resp.location

    # Invalid login returns generic error
    bad_login = login_as(client, "nonexistent@test.com", "wrongpass")
    assert bad_login.status_code == 401
    assert b"Invalid email or password." in bad_login.data

    # Register resident (never admin)
    reg_page = client.get("/register")
    csrf = extract_csrf(reg_page.data)
    reg_resp = client.post(
        "/register",
        data={
            "name": "New Resident",
            "email": "newres@test.com",
            "block": "Block C",
            "flat_number": "305",
            "password": "Password@123",
            "confirm_password": "Password@123",
            "csrf_token": csrf,
        },
        follow_redirects=True,
    )
    assert reg_resp.status_code == 200
    with db_session(temp_db) as conn:
        role = conn.execute("SELECT role FROM users WHERE email = 'newres@test.com'").fetchone()[0]
        assert role == "resident"

    # Log in as resident 1 and submit a complaint
    login_as(client, "res1@test.com", "Resident@123")
    assert client.get("/admin/dashboard").status_code == 403
    assert client.get("/admin/model-monitor").status_code == 403
    assert client.get("/api/analytics/summary").status_code == 403

    sub_page = client.get("/resident/submit")
    csrf_sub = extract_csrf(sub_page.data)
    sub_resp = client.post(
        "/resident/submit",
        data={
            "block": "Block A",
            "flat_number": "101",
            "category": "Plumbing",
            "reported_severity": "High",
            "residents_affected": "3",
            "description": "Bathroom supply line leaking heavily onto corridor floor.",
            "csrf_token": csrf_sub,
        },
        follow_redirects=True,
    )
    assert sub_resp.status_code == 200
    assert b"Escalation Risk Assessment" in sub_resp.data

    # Resident 2 cannot access Resident 1's complaint (IDOR check -> 403)
    logout_csrf = extract_csrf(sub_resp.data)
    client.post("/logout", data={"csrf_token": logout_csrf})
    login_as(client, "res2@test.com", "Resident@123")
    idor_resp = client.get("/resident/complaints/1")
    assert idor_resp.status_code == 403


def test_admin_workflow_what_if_forecast_threshold_and_override(client, temp_db):
    """Test complaint submission -> What-If -> forecast -> assign -> override -> threshold -> rescore."""
    # Submit complaint as resident 1
    login_as(client, "res1@test.com", "Resident@123")
    sub_page = client.get("/resident/submit")
    client.post(
        "/resident/submit",
        data={
            "block": "Block A",
            "flat_number": "101",
            "category": "Water Leakage",
            "reported_severity": "Medium",
            "residents_affected": "5",
            "description": "Water seeping through bedroom ceiling near light point.",
            "csrf_token": extract_csrf(sub_page.data),
        },
    )
    dash = client.get("/resident/dashboard")
    client.post("/logout", data={"csrf_token": extract_csrf(dash.data)})

    # Log in as Admin
    adm_home = login_as(client, "admin@test.com", "Admin@123")
    assert adm_home.status_code == 200
    assert b"Smart Priority Queue" in adm_home.data

    detail = client.get("/admin/complaints/1")
    assert detail.status_code == 200
    csrf = extract_csrf(detail.data)

    # What-If endpoint calls real model and responds to changes
    r_low = client.post(
        "/api/what_if/1",
        json={"pending_hours": 1.0, "maintenance_available": 1, "severity": "Low"},
        headers={"X-CSRFToken": csrf},
    )
    r_high = client.post(
        "/api/what_if/1",
        json={"pending_hours": 72.0, "maintenance_available": 0, "severity": "High"},
        headers={"X-CSRFToken": csrf},
    )
    assert r_low.status_code == 200 and r_high.status_code == 200
    assert r_high.get_json()["probability"] > r_low.get_json()["probability"]

    # Escalation forecast curve endpoint
    fc = client.get("/api/forecast/1")
    assert fc.status_code == 200
    assert len(fc.get_json()["points"]) >= 5

    # Override priority without reason -> should NOT override
    client.post(
        "/admin/complaints/1/override-priority",
        data={"priority_level": "P1 Urgent", "override_reason": "", "csrf_token": csrf},
    )
    with db_session(temp_db) as conn:
        ov_flag = conn.execute("SELECT priority_overridden FROM complaints WHERE complaint_id = 1").fetchone()[0]
        assert ov_flag == 0

    # Override priority WITH reason -> succeeds
    client.post(
        "/admin/complaints/1/override-priority",
        data={"priority_level": "P1 Urgent", "override_reason": "VIP elderly resident flat", "csrf_token": csrf},
    )
    with db_session(temp_db) as conn:
        row = conn.execute("SELECT priority_level, priority_overridden FROM complaints WHERE complaint_id = 1").fetchone()
        assert row["priority_level"] == "P1 Urgent"
        assert row["priority_overridden"] == 1

    # Assign technician + update status + record outcome
    client.post(
        "/admin/complaints/1/assign",
        data={"technician_id": "1", "csrf_token": csrf},
    )
    client.post(
        "/admin/complaints/1/status",
        data={"complaint_status": "Resolved", "status_note": "Sealed pipe", "actual_outcome": "0", "csrf_token": csrf},
    )

    # Change threshold at runtime and verify DB setting updated
    mon = client.get("/admin/model-monitor")
    assert mon.status_code == 200
    mon_csrf = extract_csrf(mon.data)
    client.post("/admin/threshold", data={"risk_threshold": "0.55", "csrf_token": mon_csrf})
    with db_session(temp_db) as conn:
        assert abs(get_risk_threshold(conn) - 0.55) < 1e-6

    # Re-score endpoint & Analytics / Audit / CSV export
    assert client.post("/admin/rescore", data={"csrf_token": mon_csrf}, follow_redirects=True).status_code == 200
    assert client.get("/admin/analytics").status_code == 200
    assert client.get("/api/analytics/summary").status_code == 200
    assert client.get("/api/analytics/heatmap").status_code == 200
    assert client.get("/admin/audit-log").status_code == 200
    csv_resp = client.get("/admin/export.csv")
    assert csv_resp.status_code == 200
    assert b"Complaint ID" in csv_resp.data

    # 404 page renders cleanly
    assert client.get("/admin/complaints/999999").status_code == 404


def test_resident_comment_and_reopen_flow(client, temp_db):
    """Resident can add follow-up comments and reopen resolved complaints with re-scoring."""
    login_as(client, "res1@test.com", "Resident@123")
    sub_page = client.get("/resident/submit")
    client.post(
        "/resident/submit",
        data={
            "block": "Block A",
            "flat_number": "101",
            "category": "Plumbing",
            "reported_severity": "Medium",
            "residents_affected": "2",
            "description": "Kitchen sink pipe leaking slightly.",
            "csrf_token": extract_csrf(sub_page.data),
        },
    )
    detail = client.get("/resident/complaints/1")
    csrf = extract_csrf(detail.data)
    c_resp = client.post(
        "/resident/complaints/1/comment",
        data={"comment_text": "Leak is getting faster today.", "csrf_token": csrf},
        follow_redirects=True,
    )
    assert c_resp.status_code == 200
    assert b"Leak is getting faster today." in c_resp.data

    # Mark resolved in DB, then reopen as resident
    with db_session(temp_db) as conn:
        conn.execute("UPDATE complaints SET complaint_status = 'Resolved' WHERE complaint_id = 1")
    reopen_resp = client.post(
        "/resident/complaints/1/reopen",
        data={"reopen_reason": "Still leaking after patch.", "csrf_token": csrf},
        follow_redirects=True,
    )
    assert reopen_resp.status_code == 200
    assert b"Reopened" in reopen_resp.data
    with db_session(temp_db) as conn:
        row = conn.execute("SELECT complaint_status, reopened_count FROM complaints WHERE complaint_id = 1").fetchone()
        assert row["complaint_status"] == "Reopened"
        assert row["reopened_count"] == 1
        pred_count = conn.execute("SELECT COUNT(*) FROM predictions WHERE complaint_id = 1").fetchone()[0]
        assert pred_count == 2

