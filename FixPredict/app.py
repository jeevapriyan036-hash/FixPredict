"""Flask application entrypoint for FixPredict AI."""
from __future__ import annotations

import logging
import os

from flask import Flask, render_template

from config import Config
from database.database import close_db, get_db
from extensions import csrf, limiter, login_manager
from ml.prediction import get_model_service
from routes.admin import admin_bp
from routes.api import api_bp
from routes.auth import auth_bp
from routes.decorators import AppUser
from routes.resident import resident_bp
from services.scheduler import start_rescore_scheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def create_app(config_object: object = Config) -> Flask:
    """Create and configure the FixPredict AI Flask application."""
    app = Flask(__name__)
    app.config.from_object(config_object)

    csrf.init_app(app)
    login_manager.init_app(app)
    limiter.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str):
        db = get_db()
        row = db.execute("SELECT * FROM users WHERE user_id = ?", (int(user_id),)).fetchone()
        return AppUser(row) if row else None

    app.teardown_appcontext(close_db)

    # Register blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(resident_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(api_bp)

    # Load ML model once at startup (if trained artifact is already present)
    svc = get_model_service()
    if svc.model_path.exists():
        svc.load()

    # Context processor for unread notification count and disclaimer footer
    @app.context_processor
    def inject_globals():
        from flask_login import current_user

        unread_count = 0
        if current_user.is_authenticated:
            try:
                db = get_db()
                unread_count = int(
                    db.execute(
                        "SELECT COUNT(*) FROM notifications WHERE user_id = ? AND is_read = 0",
                        (current_user.user_id,),
                    ).fetchone()[0]
                )
            except Exception:
                unread_count = 0
        return {
            "unread_notifications": unread_count,
            "synthetic_disclaimer": "Model trained on SYNTHETIC baseline data; a prediction is not a guarantee that an incident will or will not occur.",
        }

    # Custom error handlers
    @app.errorhandler(403)
    def forbidden(_e):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(_e):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def server_error(_e):
        return render_template("errors/500.html"), 500

    # Avoid double-starting APScheduler in Flask debug reloader child
    if not app.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        start_rescore_scheduler(app)

    return app


app = None if os.environ.get("FIXPREDICT_SKIP_DEFAULT_APP") == "1" else create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
