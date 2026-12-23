"""Conversation pages and APIs for explicit related-email detection."""

import json
from datetime import datetime
from typing import Any

from flask import Blueprint, abort, current_app, jsonify, render_template, request
from sqlalchemy import inspect
from sqlalchemy.exc import SQLAlchemyError

from ..extensions import db
from ..models import Conversation, Email, EmailAnalysis
from ..security import (
    admin_required_json,
    current_user_is_admin,
    email_is_accessible,
    email_is_hr_restricted,
    restrict_hr_conversations,
    restrict_hr_emails,
)
from ..services.conversation_service import (
    group_conversations,
    identify_related_emails,
    persist_conversations,
)
from ..services.nlp_intelligence import parse_action_items

conversations_bp = Blueprint("conversations", __name__)


def _tables_ready() -> bool:
    inspector = inspect(db.engine)
    if not inspector.has_table("emails"):
        return False
    email_columns = {column["name"] for column in inspector.get_columns("emails")}
    return (
        {"message_id", "in_reply_to", "references"}.issubset(email_columns)
        and inspector.has_table("conversations")
        and inspector.has_table("conversation_emails")
    )


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _email_summary(email: Email, *, include_body: bool = False) -> dict[str, Any]:
    analysis = None
    if inspect(db.engine).has_table("email_analyses"):
        analysis = (
            EmailAnalysis.query.filter_by(email_id=email.id)
            .order_by(EmailAnalysis.analyzed_at.desc(), EmailAnalysis.id.desc())
            .first()
        )
    action_result = parse_action_items(analysis.extracted_action) if analysis else None
    result: dict[str, Any] = {
        "id": email.id,
        "sender": email.sender,
        "recipient": email.recipient,
        "subject": email.subject or "(No subject)",
        "received_at": _iso(email.received_at),
        "priority": analysis.predicted_priority if analysis and analysis.predicted_priority else email.priority,
        "category": analysis.predicted_category if analysis and analysis.predicted_category else email.category,
        "action_items": action_result.get("action_items", []) if action_result else [],
    }
    if include_body:
        result["body_preview"] = (email.body or "").strip()[:320]
    return result


def _conversation_payload(
    conversation: Conversation,
    *,
    include_emails: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "conversation_id": conversation.id,
        "normalized_subject": conversation.normalized_subject,
        "email_ids": [email.id for email in conversation.emails],
        "participant_addresses": conversation.participant_addresses,
        "email_count": len(conversation.emails),
        "first_received_at": _iso(conversation.first_received_at),
        "last_received_at": _iso(conversation.last_received_at),
        "conversation_status": conversation.conversation_status,
        "detection_method": conversation.detection_method,
    }
    if include_emails:
        try:
            payload["matching_evidence"] = json.loads(
                conversation.matching_evidence or "[]"
            )
        except json.JSONDecodeError:
            payload["matching_evidence"] = []
        payload["emails"] = [
            _email_summary(email, include_body=True)
            for email in conversation.emails
        ]
    return payload


def _thresholds() -> dict[str, object]:
    value = current_app.config.get("CONVERSATION_THRESHOLDS", {})
    return value if isinstance(value, dict) else {}


def _page_context(template: str, title: str, **context: object):
    from .dashboard import _dashboard_stats

    return render_template(
        template,
        page_title=title,
        active_nav="conversations",
        current_date=datetime.now().astimezone().strftime("%A, %b %d"),
        search_value=request.args.get("q", ""),
        stats=_dashboard_stats(),
        **context,
    )


@conversations_bp.get("/conversations")
def conversation_list_page():
    try:
        page_number = int(request.args.get("page", "1"))
    except ValueError:
        abort(400, description="Page must be a positive integer.")
    if page_number < 1:
        abort(400, description="Page must be a positive integer.")
    pagination = None
    conversations = []
    if _tables_ready():
        pagination = (
            restrict_hr_conversations(Conversation.query).order_by(
                Conversation.last_received_at.desc(), Conversation.id.desc()
            )
            .paginate(page=page_number, per_page=25, error_out=False)
        )
        conversations = pagination.items
    return _page_context(
        "conversations.html",
        "Conversations",
        pagination=pagination,
        conversations=[
            _conversation_payload(conversation) for conversation in conversations
        ],
    )


@conversations_bp.get("/conversations/<int:conversation_id>")
def conversation_detail_page(conversation_id: int):
    if not _tables_ready():
        abort(404)
    conversation = restrict_hr_conversations(
        Conversation.query
    ).filter_by(id=conversation_id).first()
    if conversation is None:
        abort(404)
    return _page_context(
        "conversation_detail.html",
        "Conversation Details",
        conversation=_conversation_payload(conversation, include_emails=True),
    )


@conversations_bp.get("/api/conversations")
def list_conversations_api():
    try:
        page = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "20"))
    except ValueError:
        return jsonify(error="invalid_request", message="page and per_page must be integers."), 400
    if page < 1 or not 1 <= per_page <= 100:
        return jsonify(error="invalid_request", message="page must be positive and per_page must be 1–100."), 400
    if not _tables_ready():
        return jsonify(conversations=[], page=page, pages=0, per_page=per_page, total=0)
    pagination = (
        restrict_hr_conversations(Conversation.query).order_by(
            Conversation.last_received_at.desc(), Conversation.id.desc()
        )
        .paginate(page=page, per_page=per_page, error_out=False)
    )
    return jsonify(
        conversations=[
            _conversation_payload(conversation) for conversation in pagination.items
        ],
        page=pagination.page,
        pages=pagination.pages,
        per_page=pagination.per_page,
        total=pagination.total,
    )


@conversations_bp.get("/api/conversations/<int:conversation_id>")
def conversation_details_api(conversation_id: int):
    if not _tables_ready():
        return jsonify(error="conversation_not_found"), 404
    conversation = restrict_hr_conversations(
        Conversation.query
    ).filter_by(id=conversation_id).first()
    if conversation is None:
        return jsonify(error="conversation_not_found"), 404
    return jsonify(_conversation_payload(conversation, include_emails=True))


@conversations_bp.get("/api/emails/<int:email_id>/related")
def related_emails_api(email_id: int):
    if not _tables_ready():
        return jsonify(
            error="database_not_initialized",
            message="Run 'flask init-db' to apply the additive conversation schema.",
        ), 503
    email = db.session.get(Email, email_id)
    if email is None:
        return jsonify(error="email_not_found"), 404
    if not email_is_accessible(email):
        return jsonify(error="email_not_found"), 404
    if email_is_hr_restricted(email) and not current_user_is_admin():
        return jsonify(error="email_not_found"), 404
    candidates = restrict_hr_emails(
        Email.query.filter(Email.id != email.id)
    ).all()
    related = identify_related_emails(email, candidates, _thresholds())
    assigned_conversation = (
        restrict_hr_conversations(
            Conversation.query.join(Conversation.emails)
        )
        .filter(Email.id == email.id)
        .first()
    )
    email_by_id = {candidate.id: candidate for candidate in candidates}
    related_payload = []
    for match in related:
        candidate = email_by_id.get(match["email_id"])
        if candidate is None:
            continue
        candidate_conversation = (
            restrict_hr_conversations(
                Conversation.query.join(Conversation.emails)
            )
            .filter(Email.id == candidate.id)
            .first()
        )
        related_payload.append(
            {
                **match,
                "conversation_id": (
                    candidate_conversation.id
                    if candidate_conversation is not None
                    else None
                ),
                "email": _email_summary(candidate),
            }
        )
    return jsonify(
        email_id=email.id,
        conversation_id=(
            assigned_conversation.id if assigned_conversation is not None else None
        ),
        related_email_ids=[
            match["email_id"]
            for match in related
            if match["grouping_decision"] == "matched"
        ],
        related_emails=related_payload,
    )


@conversations_bp.post("/api/conversations/detect")
@admin_required_json
def detect_conversations_api():
    if not _tables_ready():
        return jsonify(
            error="database_not_initialized",
            message="Run 'flask init-db' to apply the additive conversation schema.",
        ), 503
    emails = restrict_hr_emails(Email.query).order_by(Email.id.asc()).all()
    grouping = group_conversations(emails, _thresholds())
    try:
        persisted = persist_conversations(grouping, [email.id for email in emails])
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception("Could not persist detected email conversations.")
        return jsonify(
            error="conversation_persistence_failed",
            message="Conversation detection ran but its results could not be saved.",
        ), 500
    conversation_keys = [
        group["conversation_key"] for group in grouping["groups"]
    ]
    conversations = (
        restrict_hr_conversations(
            Conversation.query.filter(
                Conversation.conversation_key.in_(conversation_keys)
            )
        )
        .order_by(Conversation.last_received_at.desc(), Conversation.id.desc())
        .all()
        if conversation_keys
        else []
    )
    return jsonify(
        **persisted,
        manual_review_candidates=grouping["manual_review_candidates"],
        conversations=[
            _conversation_payload(conversation) for conversation in conversations
        ],
    )


__all__ = ["conversations_bp"]
