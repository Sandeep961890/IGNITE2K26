"""Authenticated Gmail OAuth, read-only synchronization, and account-owned APIs."""

import json
import secrets
from datetime import datetime
from functools import wraps
from typing import Any, Callable

from flask import (
    Blueprint,
    abort,
    current_app,
    jsonify,
    redirect,
    request,
    session,
    url_for,
)
from flask_login import current_user, login_required
from googleapiclient.errors import HttpError
from sqlalchemy.exc import SQLAlchemyError

from ..extensions import db
from ..models import Email, GmailConnection, GmailSyncRun
from ..security import restrict_hr_emails
from ..services.gmail_oauth import (
    GMAIL_READONLY_SCOPE,
    GmailCredentialsUnavailable,
    GmailOAuthError,
    authorize_gmail,
    build_gmail_api,
    encrypt_credentials,
    exchange_gmail_code,
    validate_encryption_key,
)
from ..services.gmail_pipeline import process_new_gmail_emails
from ..services.gmail_sync import (
    GmailSyncAlreadyRunning,
    synchronize_gmail_inbox,
)

gmail_bp = Blueprint("gmail", __name__)
OAUTH_STATE_KEY = "gmail_oauth_state"
OAUTH_USER_KEY = "gmail_oauth_user_id"


def _gmail_authenticated_json(view: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any):
        if not current_user.is_authenticated or not current_user.is_active:
            return jsonify(
                error="authentication_required",
                message="Sign in to access Gmail integration.",
            ), 401
        return view(*args, **kwargs)

    return wrapped


def _schema_ready() -> bool:
    from sqlalchemy import inspect

    inspector = inspect(db.engine)
    return (
        inspector.has_table("gmail_connections")
        and inspector.has_table("gmail_sync_runs")
        and inspector.has_table("emails")
        and {
            "gmail_thread_id",
            "gmail_connection_id",
            "cc_recipients",
            "attachment_metadata",
        }.issubset(
            {column["name"] for column in inspector.get_columns("emails")}
        )
    )


def _connection_for_user() -> GmailConnection | None:
    if not _schema_ready():
        return None
    return GmailConnection.query.filter_by(user_id=current_user.id).one_or_none()


def _configuration_ready() -> bool:
    oauth_settings_present = all(
        isinstance(current_app.config.get(key), str)
        and current_app.config[key].strip()
        for key in (
            "GOOGLE_CLIENT_ID",
            "GOOGLE_CLIENT_SECRET",
            "GOOGLE_REDIRECT_URI",
        )
    )
    if not oauth_settings_present:
        return False
    if (
        current_app.config.get("GOOGLE_REDIRECT_URI")
        != "http://127.0.0.1:5000/gmail/oauth/callback"
    ):
        return False
    try:
        validate_encryption_key(
            current_app.config.get("GOOGLE_TOKEN_ENCRYPTION_KEY")
        )
    except GmailCredentialsUnavailable:
        return False
    return True


def _serialize_run(run: GmailSyncRun) -> dict[str, Any]:
    return {
        "sync_run_id": run.id,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "synchronization_status": run.synchronization_status.casefold(),
        "total_fetched": run.total_fetched,
        "newly_imported": run.newly_imported,
        "already_existing": run.already_existing,
        "failed": run.failed,
        "skipped": run.skipped,
        "error_summary": run.error_summary,
    }


def _connection_status(connection: GmailConnection | None) -> dict[str, Any]:
    if connection is None:
        return {
            "connected": False,
            "gmail_address": None,
            "last_sync_at": None,
            "imported_emails": 0,
            "last_sync": None,
            "configured": _configuration_ready(),
            "scope": GMAIL_READONLY_SCOPE,
        }
    imported_count = Email.query.filter_by(
        source="Gmail",
        gmail_connection_id=connection.id,
    ).count()
    last_run = (
        GmailSyncRun.query.filter_by(connection_id=connection.id)
        .order_by(GmailSyncRun.started_at.desc(), GmailSyncRun.id.desc())
        .first()
    )
    return {
        "connected": connection.is_connected,
        "gmail_address": connection.email_address,
        "last_sync_at": (
            connection.last_sync_at.isoformat() if connection.last_sync_at else None
        ),
        "imported_emails": imported_count,
        "last_sync": _serialize_run(last_run) if last_run else None,
        "configured": _configuration_ready(),
        "scope": GMAIL_READONLY_SCOPE,
    }


def _oauth_failure(reason: str):
    return redirect(url_for("dashboard.settings", gmail_error=reason))


@gmail_bp.get("/gmail/connect")
@login_required
def connect_gmail():
    if not _schema_ready():
        return _oauth_failure("database_not_initialized")
    if not _configuration_ready():
        return _oauth_failure("configuration")
    try:
        authorization_url, state = authorize_gmail(
            current_app.config.get("GOOGLE_CLIENT_ID"),
            current_app.config.get("GOOGLE_CLIENT_SECRET"),
            current_app.config.get("GOOGLE_REDIRECT_URI"),
        )
    except GmailOAuthError:
        current_app.logger.warning("Gmail connection was not started: configuration unavailable.")
        return _oauth_failure("configuration")
    session[OAUTH_STATE_KEY] = state
    session[OAUTH_USER_KEY] = current_user.id
    return redirect(authorization_url)


@gmail_bp.get("/gmail/oauth/callback")
@login_required
def gmail_oauth_callback():
    expected_state = session.pop(OAUTH_STATE_KEY, None)
    expected_user_id = session.pop(OAUTH_USER_KEY, None)
    returned_state = request.args.get("state", "")
    if (
        not isinstance(expected_state, str)
        or not expected_state
        or not isinstance(expected_user_id, int)
        or expected_user_id != current_user.id
        or not returned_state
        or not secrets.compare_digest(expected_state, returned_state)
    ):
        abort(400, description="Gmail OAuth state validation failed.")
    if request.args.get("error"):
        return _oauth_failure(
            "authorization_denied"
            if request.args.get("error") == "access_denied"
            else "authorization_failed"
        )
    if not _schema_ready():
        return _oauth_failure("database_not_initialized")
    if not _configuration_ready():
        return _oauth_failure("configuration")
    try:
        credentials = exchange_gmail_code(
            request.args.get("code", ""),
            expected_state,
            current_app.config.get("GOOGLE_CLIENT_ID"),
            current_app.config.get("GOOGLE_CLIENT_SECRET"),
            current_app.config.get("GOOGLE_REDIRECT_URI"),
        )
        gmail_api = build_gmail_api(credentials)
        profile = (
            gmail_api.users()
            .getProfile(userId="me")
            .execute(num_retries=3)
        )
        email_address = profile.get("emailAddress")
        if not isinstance(email_address, str) or "@" not in email_address:
            raise GmailOAuthError("Google did not return a valid Gmail account address.")
        encrypted_credentials = encrypt_credentials(
            credentials,
            current_app.config.get("GOOGLE_TOKEN_ENCRYPTION_KEY"),
        )
    except (GmailOAuthError, GmailCredentialsUnavailable):
        return _oauth_failure("authorization_failed")
    except HttpError:
        current_app.logger.warning("Gmail profile verification failed after OAuth.")
        return _oauth_failure("profile_unavailable")

    connection = GmailConnection.query.filter_by(user_id=current_user.id).one_or_none()
    if connection is None:
        connection = GmailConnection(user_id=current_user.id)
        db.session.add(connection)
    connection.email_address = email_address.strip().lower()
    connection.encrypted_credentials = encrypted_credentials
    connection.scopes = json.dumps([GMAIL_READONLY_SCOPE])
    try:
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception("Could not persist a Gmail connection.")
        return _oauth_failure("storage_failed")
    sync_status = "started"
    try:
        initial_sync = synchronize_gmail_inbox(
            connection,
            client_id=current_app.config.get("GOOGLE_CLIENT_ID"),
            client_secret=current_app.config.get("GOOGLE_CLIENT_SECRET"),
            encryption_key=current_app.config.get("GOOGLE_TOKEN_ENCRYPTION_KEY"),
            max_emails=current_app.config["GMAIL_MAX_EMAILS"],
            process_new=True,
            process_imported=process_new_gmail_emails,
        )
        sync_status = initial_sync["synchronization_status"]
    except GmailSyncAlreadyRunning:
        sync_status = "running"
    except (SQLAlchemyError, ValueError):
        db.session.rollback()
        sync_status = "failed"
    return redirect(
        url_for(
            "dashboard.settings",
            gmail_connected="1",
            gmail_initial_sync=sync_status,
        )
    )


@gmail_bp.get("/api/gmail/status")
@_gmail_authenticated_json
def gmail_status():
    if not _schema_ready():
        return jsonify(
            error="database_not_initialized",
            message="Run 'flask --app run.py init-db' to create Gmail integration tables.",
        ), 503
    return jsonify(_connection_status(_connection_for_user()))


@gmail_bp.post("/api/gmail/sync")
@_gmail_authenticated_json
def sync_gmail():
    if not request.is_json:
        return jsonify(error="unsupported_media_type", message="Send JSON."), 415
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="invalid_request", message="The request body must be a JSON object."), 400
    if set(payload) - {"max_emails", "after", "process_new"}:
        return jsonify(error="invalid_request", message="Unsupported synchronization option."), 400
    max_emails = payload.get("max_emails", current_app.config["GMAIL_MAX_EMAILS"])
    if (
        isinstance(max_emails, bool)
        or not isinstance(max_emails, int)
        or not 1 <= max_emails <= current_app.config["GMAIL_MAX_EMAILS"]
    ):
        return jsonify(
            error="invalid_request",
            message=(
                "max_emails must be a positive integer no greater than the "
                "configured GMAIL_MAX_EMAILS limit."
            ),
        ), 400
    process_new = payload.get("process_new", False)
    if not isinstance(process_new, bool):
        return jsonify(error="invalid_request", message="process_new must be a boolean."), 400
    after_value = payload.get("after")
    after = None
    if after_value is not None:
        if not isinstance(after_value, str):
            return jsonify(error="invalid_request", message="after must be an ISO-8601 string."), 400
        try:
            after = datetime.fromisoformat(after_value.replace("Z", "+00:00"))
        except ValueError:
            return jsonify(error="invalid_request", message="after must be a valid ISO-8601 date/time."), 400
        if after.tzinfo is None:
            return jsonify(error="invalid_request", message="after must include a timezone."), 400

    connection = _connection_for_user()
    if connection is None or not connection.is_connected:
        return jsonify(
            error="gmail_not_connected",
            message="Connect a Gmail account before synchronizing.",
        ), 409
    if not _configuration_ready():
        return jsonify(
            error="gmail_configuration_unavailable",
            message="Gmail OAuth and secure credential storage are not configured.",
        ), 503
    try:
        summary = synchronize_gmail_inbox(
            connection,
            client_id=current_app.config.get("GOOGLE_CLIENT_ID"),
            client_secret=current_app.config.get("GOOGLE_CLIENT_SECRET"),
            encryption_key=current_app.config.get("GOOGLE_TOKEN_ENCRYPTION_KEY"),
            max_emails=max_emails,
            after=after,
            process_new=process_new,
            process_imported=(
                process_new_gmail_emails if process_new else None
            ),
        )
    except GmailSyncAlreadyRunning as error:
        return jsonify(
            error="gmail_sync_already_running",
            message=str(error),
        ), 409
    except (SQLAlchemyError, ValueError):
        db.session.rollback()
        current_app.logger.exception("Gmail synchronization could not be completed.")
        return jsonify(
            error="gmail_sync_failed",
            message="The synchronization could not be recorded. Imported emails were preserved.",
        ), 500
    response_status = (
        502
        if summary["synchronization_status"] == "failed"
        else 207
        if summary["synchronization_status"] == "partial"
        else 200
    )
    return jsonify(summary), response_status


@gmail_bp.get("/api/gmail/history")
@_gmail_authenticated_json
def gmail_sync_history():
    if not _schema_ready():
        return jsonify(error="database_not_initialized"), 503
    connection = _connection_for_user()
    if connection is None:
        return jsonify(sync_runs=[], page=1, pages=0, total=0)
    try:
        page = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "10"))
    except ValueError:
        return jsonify(error="invalid_request", message="page and per_page must be integers."), 400
    if page < 1 or not 1 <= per_page <= 50:
        return jsonify(error="invalid_request", message="page must be positive and per_page must be 1–50."), 400
    pagination = (
        GmailSyncRun.query.filter_by(connection_id=connection.id)
        .order_by(GmailSyncRun.started_at.desc(), GmailSyncRun.id.desc())
        .paginate(page=page, per_page=per_page, error_out=False)
    )
    return jsonify(
        sync_runs=[_serialize_run(run) for run in pagination.items],
        page=pagination.page,
        pages=pagination.pages,
        total=pagination.total,
    )


@gmail_bp.post("/api/gmail/disconnect")
@_gmail_authenticated_json
def disconnect_gmail():
    if not _schema_ready():
        return jsonify(error="database_not_initialized"), 503
    connection = _connection_for_user()
    if connection is None:
        return jsonify(connected=False, removed_credentials=False)
    had_credentials = connection.is_connected
    connection.encrypted_credentials = None
    connection.scopes = "[]"
    try:
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception("Could not remove stored Gmail credentials.")
        return jsonify(error="gmail_disconnect_failed"), 500
    return jsonify(connected=False, removed_credentials=had_credentials)


@gmail_bp.get("/api/gmail/emails")
@_gmail_authenticated_json
def imported_gmail_emails():
    if not _schema_ready():
        return jsonify(error="database_not_initialized"), 503
    connection = _connection_for_user()
    if connection is None:
        return jsonify(emails=[], page=1, pages=0, total=0)
    try:
        page = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "25"))
    except ValueError:
        return jsonify(error="invalid_request", message="page and per_page must be integers."), 400
    if page < 1 or not 1 <= per_page <= 100:
        return jsonify(error="invalid_request", message="page must be positive and per_page must be 1–100."), 400
    query = restrict_hr_emails(
        Email.query.filter_by(
            source="Gmail",
            gmail_connection_id=connection.id,
        )
    )
    pagination = (
        query.order_by(Email.received_at.desc(), Email.id.desc())
        .paginate(page=page, per_page=per_page, error_out=False)
    )
    return jsonify(
        emails=[
            {
                "id": email.id,
                "sender": email.sender,
                "recipient": email.recipient,
                "subject": email.subject or "(No subject)",
                "received_at": email.received_at.isoformat(),
                "gmail_thread_id": email.gmail_thread_id,
            }
            for email in pagination.items
        ],
        page=pagination.page,
        pages=pagination.pages,
        total=pagination.total,
    )


__all__ = ["gmail_bp"]
