"""SQLite connection, schema initialization, and safe query helpers."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, Optional

from flask import current_app, g

from config import Config


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted consistently for SQLite text sorting."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign key enforcement."""
    target = db_path or Config.DATABASE_PATH
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, detect_types=sqlite3.PARSE_DECLTYPES, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_db() -> sqlite3.Connection:
    """Return request-scoped SQLite connection inside a Flask request context."""
    if "db" not in g:
        db_path = current_app.config.get("DATABASE_PATH", Config.DATABASE_PATH)
        g.db = get_connection(db_path)
    return g.db


def close_db(_e: Optional[BaseException] = None) -> None:
    """Close request-scoped SQLite connection at teardown."""
    db = g.pop("db", None)
    if db is not None:
        db.close()


@contextmanager
def db_session(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Context manager for standalone scripts/schedulers outside a request."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None, schema_path: Optional[str] = None) -> None:
    """Initialize SQLite tables, indexes, and default SLA/settings rows."""
    s_path = Path(schema_path or Config.SCHEMA_PATH)
    sql = s_path.read_text(encoding="utf-8")
    with db_session(db_path) as conn:
        conn.executescript(sql)
        for cat, sla in Config.CATEGORY_SLA_HOURS.items():
            conn.execute(
                "INSERT OR IGNORE INTO category_sla (category, sla_hours) VALUES (?, ?)",
                (cat, float(sla)),
            )
        defaults = {
            "risk_threshold": str(Config.DEFAULT_RISK_THRESHOLD),
            "weight_risk": str(Config.PRIORITY_WEIGHTS["risk"]),
            "weight_severity": str(Config.PRIORITY_WEIGHTS["severity"]),
            "weight_sla": str(Config.PRIORITY_WEIGHTS["sla"]),
        }
        for k, v in defaults.items():
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (k, v),
            )


def get_settings_map(conn: sqlite3.Connection) -> Dict[str, str]:
    """Fetch all key/value settings as a dict."""
    rows = conn.execute("SELECT key, value FROM settings").fetchall()
    return {row["key"]: row["value"] for row in rows}


def get_risk_threshold(conn: sqlite3.Connection) -> float:
    """Return current runtime risk threshold from settings table."""
    row = conn.execute("SELECT value FROM settings WHERE key = ?", ("risk_threshold",)).fetchone()
    if row is None:
        return float(Config.DEFAULT_RISK_THRESHOLD)
    try:
        return float(row["value"])
    except (TypeError, ValueError):
        return float(Config.DEFAULT_RISK_THRESHOLD)


def set_setting(conn: sqlite3.Connection, key: str, value: Any) -> None:
    """Upsert a setting value safely."""
    conn.execute(
        """
        INSERT INTO settings (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (key, str(value)),
    )


def log_audit(
    conn: sqlite3.Connection,
    user_id: Optional[int],
    action: str,
    entity: str,
    entity_id: Optional[int] = None,
    details: str = "",
) -> None:
    """Insert an immutable audit trail entry."""
    conn.execute(
        """
        INSERT INTO audit_log (user_id, action, entity, entity_id, details, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, action, entity, entity_id, details, utc_now_iso()),
    )


def create_notification(conn: sqlite3.Connection, user_id: int, message: str) -> None:
    """Create an in-app notification for a user."""
    conn.execute(
        """
        INSERT INTO notifications (user_id, message, is_read, created_at)
        VALUES (?, ?, 0, ?)
        """,
        (user_id, message, utc_now_iso()),
    )
