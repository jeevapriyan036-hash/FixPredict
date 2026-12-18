"""Shared pytest fixtures for FixPredict AI."""
from __future__ import annotations

import os
import re
from pathlib import Path
import sys

import pytest

# Prevent importing app.py from creating the production default app/scheduler
os.environ["FIXPREDICT_SKIP_DEFAULT_APP"] = "1"

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from config import TestConfig
from database.database import db_session, init_db, utc_now_iso
from werkzeug.security import generate_password_hash


@pytest.fixture()
def temp_db(tmp_path):
    """Create an isolated SQLite database initialized with schema + seeded users/techs."""
    db_path = str(tmp_path / "test_fixpredict.db")
    init_db(db_path)
    now = utc_now_iso()
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO users (name, email, password_hash, role, block, flat_number, created_at)
            VALUES (?, ?, ?, 'admin', NULL, NULL, ?)
            """,
            ("Test Admin", "admin@test.com", generate_password_hash("Admin@123"), now),
        )
        conn.execute(
            """
            INSERT INTO users (name, email, password_hash, role, block, flat_number, created_at)
            VALUES (?, ?, ?, 'resident', 'Block A', '101', ?)
            """,
            ("Resident One", "res1@test.com", generate_password_hash("Resident@123"), now),
        )
        conn.execute(
            """
            INSERT INTO users (name, email, password_hash, role, block, flat_number, created_at)
            VALUES (?, ?, ?, 'resident', 'Block B', '202', ?)
            """,
            ("Resident Two", "res2@test.com", generate_password_hash("Resident@123"), now),
        )
        conn.execute(
            """
            INSERT INTO technicians (technician_name, specialization, availability, phone)
            VALUES ('Ramesh Kumar', 'Plumbing', 1, '9999900001'),
                   ('Deepak Singh', 'Electrical', 1, '9999900002'),
                   ('Karthik S', 'General', 1, '9999900003')
            """
        )
    return db_path


@pytest.fixture()
def app(temp_db):
    """Create isolated Flask app bound to temp_db."""

    class IsolatedConfig(TestConfig):
        DATABASE_PATH = temp_db

    flask_app = create_app(IsolatedConfig)
    yield flask_app


@pytest.fixture()
def client(app):
    """Flask test client with CSRF helper."""
    return app.test_client()


def extract_csrf(html_bytes: bytes) -> str:
    """Extract CSRF token from rendered HTML form or meta tag."""
    html = html_bytes.decode("utf-8", errors="ignore")
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    if m:
        return m.group(1)
    m2 = re.search(r'<meta name="csrf-token" content="([^"]+)"', html)
    if m2:
        return m2.group(1)
    raise AssertionError("CSRF token not found in HTML response")


def login_as(client, email: str, password: str):
    """Log in via /login using real CSRF token."""
    page = client.get("/login")
    token = extract_csrf(page.data)
    return client.post(
        "/login",
        data={"email": email, "password": password, "csrf_token": token},
        follow_redirects=True,
    )
