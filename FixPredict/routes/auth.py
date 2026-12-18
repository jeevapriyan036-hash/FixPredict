"""Authentication routes (login, resident registration, logout)."""
from __future__ import annotations

import re

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from config import Config
from database.database import get_db, log_audit, utc_now_iso
from extensions import limiter
from routes.decorators import AppUser

auth_bp = Blueprint("auth", __name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@auth_bp.route("/")
def index():
    """Redirect authenticated users to their role portal or show login."""
    if current_user.is_authenticated:
        if current_user.is_admin:
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("resident.dashboard"))
    return redirect(url_for("auth.login"))


@auth_bp.route("/login", methods=["GET", "POST"])
@limiter.limit("12 per minute", methods=["POST"])
def login():
    """Authenticate resident or admin with generic error messages and rate limiting."""
    if current_user.is_authenticated:
        return redirect(url_for("auth.index"))

    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        if not email or not password:
            flash("Invalid email or password.", "danger")
            return render_template("login.html"), 401

        db = get_db()
        row = db.execute("SELECT * FROM users WHERE lower(email) = ?", (email,)).fetchone()
        if row is None or not check_password_hash(row["password_hash"], password):
            log_audit(db, None, "LOGIN_FAILED", "user", None, f"Failed login attempt for {email[:64]}")
            db.commit()
            flash("Invalid email or password.", "danger")
            return render_template("login.html"), 401

        user = AppUser(row)
        login_user(user)
        log_audit(db, user.user_id, "LOGIN_SUCCESS", "user", user.user_id, f"Role: {user.role}")
        db.commit()

        flash(f"Welcome back, {user.name}.", "success")
        if user.is_admin:
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("resident.dashboard"))

    return render_template("login.html")


@auth_bp.route("/register", methods=["GET", "POST"])
@limiter.limit("10 per minute", methods=["POST"])
def register():
    """Public registration for resident accounts only (admins are seeded only)."""
    if current_user.is_authenticated:
        return redirect(url_for("auth.index"))

    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        block = (request.form.get("block") or "").strip()
        flat_number = (request.form.get("flat_number") or "").strip()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        errors = []
        if len(name) < 2 or len(name) > 80:
            errors.append("Full name must be between 2 and 80 characters.")
        if not EMAIL_RE.match(email) or len(email) > 120:
            errors.append("Please enter a valid email address.")
        if block not in Config.BLOCKS:
            errors.append("Please select a valid residential block.")
        if not flat_number or len(flat_number) > 12:
            errors.append("Please enter a valid flat number (max 12 characters).")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters long.")
        if password != confirm_password:
            errors.append("Passwords do not match.")

        db = get_db()
        if not errors:
            existing = db.execute("SELECT user_id FROM users WHERE lower(email) = ?", (email,)).fetchone()
            if existing is not None:
                errors.append("An account with this email already exists.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template(
                "register.html",
                blocks=Config.BLOCKS,
                form_data={"name": name, "email": email, "block": block, "flat_number": flat_number},
            ), 400

        pw_hash = generate_password_hash(password)
        now_str = utc_now_iso()
        cur = db.execute(
            """
            INSERT INTO users (name, email, password_hash, role, block, flat_number, created_at)
            VALUES (?, ?, ?, 'resident', ?, ?, ?)
            """,
            (name, email, pw_hash, block, flat_number, now_str),
        )
        new_uid = int(cur.lastrowid)
        db.execute(
            "INSERT OR IGNORE INTO blocks_flats (block, flat_number) VALUES (?, ?)",
            (block, flat_number),
        )
        log_audit(db, new_uid, "REGISTER_RESIDENT", "user", new_uid, f"{block} / {flat_number}")
        db.commit()

        flash("Registration successful! You can now sign in.", "success")
        return redirect(url_for("auth.login"))

    return render_template("register.html", blocks=Config.BLOCKS, form_data={})


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    """Sign out the current user via CSRF-protected POST."""
    db = get_db()
    log_audit(db, current_user.user_id, "LOGOUT", "user", current_user.user_id, "")
    db.commit()
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))
