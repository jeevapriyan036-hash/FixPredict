"""Authentication user model and server-side role authorization decorators."""
from __future__ import annotations

from functools import wraps

from flask import abort, redirect, url_for
from flask_login import UserMixin, current_user


class AppUser(UserMixin):
    """Flask-Login user representation backed by SQLite users table."""

    def __init__(self, row):
        self.id = int(row["user_id"])
        self.user_id = int(row["user_id"])
        self.name = str(row["name"])
        self.email = str(row["email"])
        self.role = str(row["role"])
        self.block = row["block"]
        self.flat_number = row["flat_number"]

    def get_id(self) -> str:
        return str(self.user_id)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def is_resident(self) -> bool:
        return self.role == "resident"


def role_required(*roles: str):
    """Enforce authentication and server-side role membership on a route."""

    def decorator(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            if not current_user.is_authenticated:
                return redirect(url_for("auth.login"))
            if current_user.role not in roles:
                abort(403)
            return view_func(*args, **kwargs)

        return wrapped

    return decorator
