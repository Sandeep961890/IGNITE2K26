"""Flask application factory and application-level error handlers."""

import os

import click
from dotenv import load_dotenv
from flask import Flask, jsonify
from sqlalchemy import inspect, text
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import InternalServerError, NotFound

from .config import Config
from .extensions import csrf, db, login_manager
from . import models  # pyright: ignore[reportUnusedImport]
from .routes import (
    classifier_bp,
    conversations_bp,
    dashboard_bp,
    health_bp,
    gmail_bp,
    nlp_bp,
    priority_bp,
    auth_bp,
    routing_bp,
    intelligence_bp,
    assistant_bp,
)


def create_app(config_overrides: dict[str, object] | None = None) -> Flask:
    """Create and configure the Flask application."""
    load_dotenv()

    app = Flask(__name__, instance_relative_config=True)
    app.config.from_mapping(Config.load())
    if config_overrides is not None:
        app.config.from_mapping(config_overrides)
    Config.validate(app.config)

    try:
        os.makedirs(app.instance_path, exist_ok=True)
    except OSError as error:
        raise RuntimeError(
            f"Unable to create the application instance directory: {app.instance_path}"
        ) from error

    db.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    csrf.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str):
        try:
            parsed_user_id = int(user_id)
        except ValueError:
            return None
        return db.session.get(models.User, parsed_user_id)

    app.register_blueprint(health_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(classifier_bp)
    app.register_blueprint(priority_bp)
    app.register_blueprint(nlp_bp)
    app.register_blueprint(conversations_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(routing_bp)
    app.register_blueprint(gmail_bp)
    app.register_blueprint(intelligence_bp)
    app.register_blueprint(assistant_bp)

    app_env = app.config["APP_ENV"]
    should_start_scheduler = (
        app_env != "testing"
        and (not app.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true")
    )
    if should_start_scheduler:
        from apscheduler.schedulers.background import BackgroundScheduler

        from .models import GmailConnection
        from .services.gmail_pipeline import process_new_gmail_emails
        from .services.gmail_sync import (
            GmailSyncAlreadyRunning,
            synchronize_gmail_inbox,
        )

        def synchronize_connected_accounts() -> None:
            """Run safe, manual-style Gmail synchronization for all connected accounts."""
            with app.app_context():
                connections = GmailConnection.query.filter(
                    GmailConnection.encrypted_credentials.is_not(None)
                ).all()
                for connection in connections:
                    try:
                        synchronize_gmail_inbox(
                            connection,
                            client_id=app.config.get("GOOGLE_CLIENT_ID"),
                            client_secret=app.config.get("GOOGLE_CLIENT_SECRET"),
                            encryption_key=app.config.get(
                                "GOOGLE_TOKEN_ENCRYPTION_KEY"
                            ),
                            max_emails=app.config["GMAIL_MAX_EMAILS"],
                            process_new=True,
                            process_imported=process_new_gmail_emails,
                        )
                    except (GmailSyncAlreadyRunning, SQLAlchemyError, ValueError):
                        continue

        interval_minutes = app.config["GMAIL_SYNC_INTERVAL_MINUTES"]
        scheduler = BackgroundScheduler(
            timezone="UTC",
            daemon=True,
        )
        scheduler.add_job(
            synchronize_connected_accounts,
            "interval",
            minutes=interval_minutes,
            id="gmail-account-synchronization",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        scheduler.start()
        app.extensions["gmail_scheduler"] = scheduler

    @app.cli.command("init-db")
    def initialize_database() -> None:
        """Create all tables without removing existing records."""
        with app.app_context():
            db.create_all()
            columns = {
                column["name"]
                for column in inspect(db.engine).get_columns("extracted_entities")
            }
            additive_columns = {
                "start_position": "INTEGER",
                "end_position": "INTEGER",
                "source_text": "TEXT",
                "extraction_method": "VARCHAR(32)",
            }
            with db.engine.begin() as connection:
                for column_name, column_type in additive_columns.items():
                    if column_name not in columns:
                        connection.execute(
                            text(
                                f"ALTER TABLE extracted_entities "
                                f"ADD COLUMN {column_name} {column_type}"
                            )
                        )
                email_columns = {
                    column["name"]
                    for column in inspect(db.engine).get_columns("emails")
                }
                email_additions = {
                    "message_id": "VARCHAR(998)",
                    "in_reply_to": "VARCHAR(998)",
                    "references": "TEXT",
                    "gmail_thread_id": "VARCHAR(255)",
                    "gmail_connection_id": (
                        "INTEGER REFERENCES gmail_connections(id) "
                        "ON DELETE SET NULL"
                    ),
                    "cc_recipients": "TEXT",
                    "attachment_metadata": "TEXT",
                    "processing_status": (
                        "VARCHAR(32) NOT NULL DEFAULT 'Pending'"
                    ),
                    "processing_stages": "TEXT NOT NULL DEFAULT '{}'",
                    "processing_started_at": "DATETIME",
                    "processing_completed_at": "DATETIME",
                }
                for column_name, column_type in email_additions.items():
                    if column_name not in email_columns:
                        quoted_name = f'"{column_name}"'
                        connection.execute(
                            text(
                                f"ALTER TABLE emails "
                                f"ADD COLUMN {quoted_name} {column_type}"
                            )
                        )
                user_columns = {
                    column["name"]
                    for column in inspect(db.engine).get_columns("users")
                }
                if "full_name" not in user_columns:
                    connection.execute(
                        text("ALTER TABLE users ADD COLUMN full_name VARCHAR(120)")
                    )
                if "is_admin" not in user_columns:
                    connection.execute(
                        text(
                            "ALTER TABLE users ADD COLUMN "
                            "is_admin BOOLEAN NOT NULL DEFAULT 0"
                        )
                    )
                workflow_columns = {
                    column["name"]
                    for column in inspect(db.engine).get_columns("workflows")
                }
                workflow_additions = {
                    "recommended_department": "VARCHAR(100)",
                    "original_recommended_action": "TEXT",
                    "routing_reason": "TEXT",
                    "routing_confidence": "FLOAT",
                    "routing_evidence": "TEXT",
                    "is_manually_overridden": "BOOLEAN NOT NULL DEFAULT 0",
                    "manual_override_reason": "TEXT",
                }
                for column_name, column_type in workflow_additions.items():
                    if column_name not in workflow_columns:
                        connection.execute(
                            text(
                                f"ALTER TABLE workflows "
                                f"ADD COLUMN {column_name} {column_type}"
                            )
                        )
                analysis_columns = {
                    column["name"]
                    for column in inspect(db.engine).get_columns("email_analyses")
                }
                analysis_additions = {
                    "priority_confidence": "FLOAT",
                    "analysis_kind": "VARCHAR(32)",
                }
                for column_name, column_type in analysis_additions.items():
                    if column_name not in analysis_columns:
                        connection.execute(
                            text(
                                f"ALTER TABLE email_analyses "
                                f"ADD COLUMN {column_name} {column_type}"
                            )
                        )
                connection.execute(
                    text(
                        "UPDATE workflows SET recommended_department = assigned_department "
                        "WHERE recommended_department IS NULL"
                    )
                )
                connection.execute(
                    text(
                        "UPDATE workflows SET original_recommended_action = recommended_action "
                        "WHERE original_recommended_action IS NULL"
                    )
                )
                connection.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS "
                        "ix_extracted_entities_extraction_method "
                        "ON extracted_entities (extraction_method)"
                    )
                )
                connection.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS "
                        "ix_emails_gmail_connection_received_at "
                        "ON emails (gmail_connection_id, received_at)"
                    )
                )
                connection.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS "
                        "ix_emails_gmail_thread_id ON emails (gmail_thread_id)"
                    )
                )
                connection.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS "
                        "ix_emails_processing_status ON emails (processing_status)"
                    )
                )
                connection.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS "
                        "ix_email_analyses_analysis_kind "
                        "ON email_analyses (analysis_kind)"
                    )
                )
                duplicate_unified_analyses = connection.execute(
                    text(
                        "SELECT email_id, COUNT(*) AS duplicate_count "
                        "FROM email_analyses WHERE analysis_kind = 'unified' "
                        "GROUP BY email_id HAVING COUNT(*) > 1 LIMIT 1"
                    )
                ).first()
                if duplicate_unified_analyses is None:
                    connection.execute(
                        text(
                            "CREATE UNIQUE INDEX IF NOT EXISTS "
                            "uq_email_analyses_unified_email ON email_analyses (email_id) "
                            "WHERE analysis_kind = 'unified'"
                        )
                    )
                duplicate_message_ids = connection.execute(
                    text(
                        "SELECT message_id, COUNT(*) AS duplicate_count "
                        "FROM emails "
                        "WHERE message_id IS NOT NULL AND TRIM(message_id) != '' "
                        "GROUP BY message_id HAVING COUNT(*) > 1 LIMIT 1"
                    )
                ).first()
                if duplicate_message_ids is None:
                    connection.execute(
                        text(
                            "CREATE UNIQUE INDEX IF NOT EXISTS "
                            "uq_emails_message_id_not_empty ON emails (message_id) "
                            "WHERE message_id IS NOT NULL AND message_id != ''"
                        )
                    )
                duplicate_active_workflows = connection.execute(
                    text(
                        "SELECT email_id, COUNT(*) AS duplicate_count "
                        "FROM workflows WHERE workflow_status IN ('Pending', 'In Progress') "
                        "GROUP BY email_id HAVING COUNT(*) > 1 LIMIT 1"
                    )
                ).first()
                if duplicate_active_workflows is None:
                    connection.execute(
                        text(
                            "CREATE UNIQUE INDEX IF NOT EXISTS "
                            "uq_workflows_one_active_per_email ON workflows (email_id) "
                            "WHERE workflow_status IN ('Pending', 'In Progress')"
                        )
                    )
            if duplicate_message_ids is not None:
                click.echo(
                    "Warning: duplicate non-empty message_id values exist; "
                    "the unique header index was not created. Existing records "
                    "were preserved."
                )
            if duplicate_active_workflows is not None:
                click.echo(
                    "Warning: duplicate active workflows exist for an email; "
                    "the unique active-workflow index was not created. Existing "
                    "records were preserved."
                )
            if duplicate_unified_analyses is not None:
                click.echo(
                    "Warning: duplicate unified analysis records exist for an email; "
                    "the unique analysis index was not created. Existing records "
                    "were preserved."
                )
        click.echo(f"Database tables are ready for {len(models.__all__)} models.")

    @app.cli.command("create-user")
    @click.argument("username")
    @click.argument("email")
    @click.option(
        "--admin",
        "is_admin",
        is_flag=True,
        help="Grant administrator access to routing and workflow controls.",
    )
    def create_user(username: str, email: str, is_admin: bool) -> None:
        """Create an account; administrator access is opt-in."""
        from .models import User

        username = username.strip()
        email = email.strip().lower()
        if not username or not email or "@" not in email:
            raise click.ClickException("Provide a username and a valid email address.")
        if User.query.filter(
            (User.username == username) | (User.email == email)
        ).first():
            raise click.ClickException("A user with that username or email already exists.")
        password = click.prompt(
            "Password",
            hide_input=True,
            confirmation_prompt=True,
        )
        user = User(username=username, email=email, is_admin=is_admin)
        try:
            user.set_password(password)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        db.session.add(user)
        try:
            db.session.commit()
        except SQLAlchemyError as error:
            db.session.rollback()
            raise click.ClickException("The user account could not be saved.") from error
        click.echo(
            f"Created user {username!r}"
            + (" with administrator access." if is_admin else ".")
        )

    @app.cli.command("gmail-config-status")
    def gmail_config_status() -> None:
        """Print safe readiness checks without exposing credential values."""
        from .services.gmail_oauth import (
            GmailCredentialsUnavailable,
            validate_encryption_key,
        )

        def configured(value: object) -> bool:
            return isinstance(value, str) and bool(value.strip())

        encryption_key = app.config.get("GOOGLE_TOKEN_ENCRYPTION_KEY")
        try:
            validate_encryption_key(encryption_key)
        except GmailCredentialsUnavailable:
            encryption_key_valid = False
        else:
            encryption_key_valid = True

        oauth_values_ready = all(
            configured(app.config.get(name))
            for name in (
                "GOOGLE_CLIENT_ID",
                "GOOGLE_CLIENT_SECRET",
                "GOOGLE_REDIRECT_URI",
            )
        )
        max_emails = app.config.get("GMAIL_MAX_EMAILS")
        checks = {
            "GOOGLE_CLIENT_ID_CONFIGURED": configured(
                app.config.get("GOOGLE_CLIENT_ID")
            ),
            "GOOGLE_CLIENT_SECRET_CONFIGURED": configured(
                app.config.get("GOOGLE_CLIENT_SECRET")
            ),
            "GOOGLE_REDIRECT_URI_CONFIGURED": configured(
                app.config.get("GOOGLE_REDIRECT_URI")
            ),
            "GOOGLE_REDIRECT_URI_MATCHES_LOCAL_CALLBACK": (
                app.config.get("GOOGLE_REDIRECT_URI")
                == "http://127.0.0.1:5000/gmail/oauth/callback"
            ),
            "GOOGLE_TOKEN_ENCRYPTION_KEY_CONFIGURED": configured(encryption_key),
            "GOOGLE_TOKEN_ENCRYPTION_KEY_VALID": encryption_key_valid,
            "SECRET_KEY_CONFIGURED": configured(os.environ.get("SECRET_KEY")),
            "DATABASE_URL_CONFIGURED": configured(os.environ.get("DATABASE_URL")),
            "GMAIL_MAX_EMAILS_VALID": (
                isinstance(max_emails, int)
                and not isinstance(max_emails, bool)
                and 1 <= max_emails <= 5000
            ),
            "GMAIL_CONFIG_READY": oauth_values_ready and encryption_key_valid,
        }
        for name, value in checks.items():
            click.echo(f"{name}={value}")

    @app.errorhandler(NotFound)
    def handle_not_found(error: NotFound) -> tuple[dict[str, str], int]:
        return jsonify(
            error="not_found",
            message="The requested resource was not found.",
        ), error.code or 404

    @app.errorhandler(InternalServerError)
    def handle_internal_server_error(
        error: InternalServerError,
    ) -> tuple[dict[str, str], int]:
        return jsonify(
            error="internal_server_error",
            message="An internal server error occurred.",
        ), error.code or 500

    return app