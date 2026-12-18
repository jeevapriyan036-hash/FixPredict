"""Application configuration for FixPredict AI."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base configuration loaded from environment variables with safe defaults."""

    BASE_DIR = BASE_DIR
    SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    FLASK_ENV = os.environ.get("FLASK_ENV", "development")

    # Session & CSRF cookie hardening
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "false").lower() == "true"
    WTF_CSRF_TIME_LIMIT = 3600

    # Rate limiting
    RATELIMIT_STORAGE_URI = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
    RATELIMIT_HEADERS_ENABLED = True

    # Storage paths
    DATABASE_PATH = str(
        (BASE_DIR / os.environ.get("DATABASE_PATH", "database/fixpredict.db")).resolve()
    )
    SCHEMA_PATH = str((BASE_DIR / "database" / "schema.sql").resolve())
    DATASET_PATH = str((BASE_DIR / "dataset" / "maintenance_complaints.csv").resolve())
    ML_DIR = BASE_DIR / "ml"
    MODELS_DIR = ML_DIR / "models"
    METRICS_PATH = str((ML_DIR / "model_metrics.json").resolve())

    # Scheduler settings
    ENABLE_SCHEDULER = os.environ.get("ENABLE_SCHEDULER", "true").lower() == "true"
    RESCORE_INTERVAL_MINUTES = int(os.environ.get("RESCORE_INTERVAL_MINUTES", "60"))

    # Domain constants
    CATEGORIES = [
        "Plumbing",
        "Water Leakage",
        "Lift Malfunction",
        "Electrical",
        "Structural",
        "Security",
        "Waste Management",
        "Other",
    ]

    CATEGORY_SLA_HOURS = {
        "Plumbing": 24,
        "Water Leakage": 12,
        "Lift Malfunction": 6,
        "Electrical": 12,
        "Structural": 48,
        "Security": 4,
        "Waste Management": 24,
        "Other": 36,
    }

    SEVERITIES = ["Low", "Medium", "High", "Severe"]

    SEVERITY_WEIGHTS = {
        "Low": 0.25,
        "Medium": 0.50,
        "High": 0.75,
        "Severe": 1.00,
    }

    BLOCKS = ["Block A", "Block B", "Block C", "Block D", "Block E"]

    COMPLAINT_STATUSES = [
        "Open",
        "Assigned",
        "In Progress",
        "Resolved",
        "Closed",
        "Reopened",
    ]

    # ML Threshold & Priority Scoring Defaults
    TARGET_RECALL = 0.85
    DEFAULT_RISK_THRESHOLD = 0.42
    PRIORITY_WEIGHTS = {
        "risk": 0.5,
        "severity": 0.3,
        "sla": 0.2,
    }


class TestConfig(Config):
    """Testing configuration using isolated in-memory/temp storage."""

    TESTING = True
    WTF_CSRF_ENABLED = True
    ENABLE_SCHEDULER = False
    RATELIMIT_ENABLED = False
