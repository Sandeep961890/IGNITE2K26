"""Shared authentication and HR-information access policy."""

from functools import wraps
from typing import Any, Callable

from flask import jsonify
from flask_login import current_user
from sqlalchemy import and_, func, inspect, or_, select

from .extensions import db
from .models import Conversation, Email, EmailAnalysis, GmailConnection

HR_CATEGORY = "Human Resources"


def current_user_is_admin() -> bool:
    """Return true only for an active authenticated administrator."""
    return bool(
        current_user.is_authenticated
        and current_user.is_active
        and current_user.is_admin
    )


def email_is_hr_restricted(email: Email) -> bool:
    """Treat HR-labeled or latest HR-predicted email as confidential."""
    if (email.category or "").strip().casefold() == HR_CATEGORY.casefold():
        return True
    if not inspect(db.engine).has_table("email_analyses"):
        return False
    return (
        db.session.query(EmailAnalysis.id)
        .filter_by(email_id=email.id)
        .filter(
            func.lower(func.trim(EmailAnalysis.predicted_category))
            == HR_CATEGORY.casefold()
        )
        .first()
        is not None
    )


def email_is_accessible(email: Email) -> bool:
    """Allow Gmail records only to the authenticated owner of their connection."""
    if email.source != "Gmail":
        return True
    if not current_user.is_authenticated or not current_user.is_active:
        return False
    inspector = inspect(db.engine)
    if (
        not inspector.has_table("gmail_connections")
        or "gmail_connection_id"
        not in {column["name"] for column in inspector.get_columns("emails")}
    ):
        return False
    return bool(
        email.gmail_connection_id is not None
        and db.session.query(GmailConnection.id)
        .filter_by(id=email.gmail_connection_id, user_id=current_user.id)
        .first()
    )


def restrict_email_ownership(query: Any) -> Any:
    """Exclude Gmail records unless their connection belongs to this user."""
    inspector = inspect(db.engine)
    if not inspector.has_table("emails"):
        return query
    if (
        not inspector.has_table("gmail_connections")
        or "gmail_connection_id"
        not in {column["name"] for column in inspector.get_columns("emails")}
    ):
        return query.filter(Email.source != "Gmail")
    if not current_user.is_authenticated or not current_user.is_active:
        return query.filter(Email.source != "Gmail")
    owner_connections = select(GmailConnection.id).where(
        GmailConnection.user_id == current_user.id
    )
    return query.filter(
        or_(
            Email.source != "Gmail",
            Email.gmail_connection_id.in_(owner_connections),
        )
    )


def restrict_hr_emails(query: Any) -> Any:
    """Exclude HR email records from an ORM query for non-admin users."""
    query = restrict_email_ownership(query)
    if current_user_is_admin():
        return query
    query = query.filter(
        or_(
            Email.category.is_(None),
            func.lower(func.trim(Email.category)) != HR_CATEGORY.casefold(),
        )
    )
    if inspect(db.engine).has_table("email_analyses"):
        hr_email_ids = select(EmailAnalysis.email_id).where(
            func.lower(func.trim(EmailAnalysis.predicted_category))
            == HR_CATEGORY.casefold()
        )
        query = query.filter(~Email.id.in_(hr_email_ids))
    return query


def restrict_hr_conversations(query: Any) -> Any:
    """Exclude HR or other users' Gmail messages from conversation views."""
    inspector = inspect(db.engine)
    if (
        inspector.has_table("gmail_connections")
        and "gmail_connection_id"
        in {column["name"] for column in inspector.get_columns("emails")}
        and current_user.is_authenticated
        and current_user.is_active
    ):
        owner_connections = select(GmailConnection.id).where(
            GmailConnection.user_id == current_user.id
        )
        inaccessible_gmail = and_(
            Email.source == "Gmail",
            or_(
                Email.gmail_connection_id.is_(None),
                ~Email.gmail_connection_id.in_(owner_connections),
            ),
        )
    else:
        inaccessible_gmail = Email.source == "Gmail"
    query = query.filter(~Conversation.emails.any(inaccessible_gmail))
    if current_user_is_admin():
        return query
    query = query.filter(
        ~Conversation.emails.any(
            func.lower(func.trim(Email.category)) == HR_CATEGORY.casefold()
        )
    )
    if inspect(db.engine).has_table("email_analyses"):
        hr_email_ids = select(EmailAnalysis.email_id).where(
            func.lower(func.trim(EmailAnalysis.predicted_category))
            == HR_CATEGORY.casefold()
        )
        query = query.filter(
            ~Conversation.emails.any(Email.id.in_(hr_email_ids))
        )
    return query


def admin_required_json(view: Callable[..., Any]) -> Callable[..., Any]:
    """Return JSON 401/403 responses for write APIs instead of HTML redirects."""
    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any):
        if not current_user.is_authenticated or not current_user.is_active:
            return jsonify(
                error="authentication_required",
                message="Sign in with an active account to manage workflows.",
            ), 401
        if not current_user.is_admin:
            return jsonify(
                error="administrator_required",
                message="Only administrators can change workflow assignments.",
            ), 403
        return view(*args, **kwargs)

    return wrapped


def authenticated_json(view: Callable[..., Any]) -> Callable[..., Any]:
    """Require a signed-in active user for workflow read APIs."""
    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any):
        if not current_user.is_authenticated or not current_user.is_active:
            return jsonify(
                error="authentication_required",
                message="Sign in with an active account to view workflow details.",
            ), 401
        return view(*args, **kwargs)

    return wrapped
