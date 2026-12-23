"""Routing recommendation APIs and workflow administration endpoints."""

import json
from typing import Any

from flask import Blueprint, current_app, jsonify, request
from flask_login import current_user
from sqlalchemy import func, inspect, literal
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from ..extensions import db
from ..models import Conversation, Email, EmailAnalysis, ExtractedEntity, User, Workflow
from ..security import (
    admin_required_json,
    authenticated_json,
    current_user_is_admin,
    email_is_accessible,
    email_is_hr_restricted,
    restrict_hr_conversations,
    restrict_hr_emails,
)
from ..services.nlp_intelligence import parse_action_items
from ..services.routing_service import (
    RoutingConfigurationError,
    load_routing_rules,
    recommend_routing,
)
from ..services.workflow_service import (
    ACTIVE_STATUSES,
    WorkflowConflictError,
    WorkflowValidationError,
    apply_workflow_changes,
    find_active_workflow,
    save_routing_recommendation,
)

routing_bp = Blueprint("routing_api", __name__)


def _rules() -> dict[str, Any]:
    configured = current_app.config.get("DEPARTMENT_ROUTING_RULES")
    return load_routing_rules(
        current_app.config.get("ROUTING_RULES_PATH"),
        configured if isinstance(configured, dict) else None,
    )


def _email_intelligence(email: Email) -> dict[str, Any]:
    analyses = (
        EmailAnalysis.query.filter_by(email_id=email.id)
        .order_by(EmailAnalysis.analyzed_at.desc(), EmailAnalysis.id.desc())
        .all()
        if inspect(db.engine).has_table("email_analyses")
        else []
    )
    category_analysis = next(
        (analysis for analysis in analyses if analysis.predicted_category),
        None,
    )
    priority_analysis = next(
        (analysis for analysis in analyses if analysis.predicted_priority),
        None,
    )
    urgency_analysis = next(
        (
            analysis
            for analysis in analyses
            if analysis.urgency_score is not None
        ),
        None,
    )
    action_analysis = next(
        (analysis for analysis in analyses if analysis.extracted_action),
        None,
    )
    entities = (
        [
            {
                "entity_type": entity.entity_type,
                "entity_value": entity.entity_value,
                "extraction_method": entity.extraction_method,
            }
            for entity in ExtractedEntity.query.filter_by(email_id=email.id)
            .order_by(ExtractedEntity.id)
            .all()
        ]
        if inspect(db.engine).has_table("extracted_entities")
        else []
    )
    conversation = None
    if inspect(db.engine).has_table("conversation_emails"):
        matched_conversation = (
            restrict_hr_conversations(
                Conversation.query.join(Conversation.emails)
            )
            .filter(Email.id == email.id)
            .first()
        )
        if matched_conversation is not None:
            conversation = {
                "conversation_id": matched_conversation.id,
                "email_count": len(matched_conversation.emails),
                "conversation_status": matched_conversation.conversation_status,
            }

    action_data = (
        parse_action_items(action_analysis.extracted_action)
        if action_analysis
        else None
    )
    category = (
        category_analysis.predicted_category
        if category_analysis
        else email.category
    )
    return {
        "category": category,
        "category_confidence": (
            category_analysis.category_confidence
            if category_analysis
            else email.classification_confidence
        ),
        "priority": (
            priority_analysis.predicted_priority
            if priority_analysis
            else email.priority
        ),
        "urgency_score": (
            urgency_analysis.urgency_score
            if urgency_analysis
            else email.urgency_score
        ),
        "entities": entities,
        "action_items": (
            action_data.get("action_items", []) if action_data else []
        ),
        "conversation": conversation,
    }


def _recommendation(email: Email) -> tuple[dict[str, Any], dict[str, Any]]:
    intelligence = _email_intelligence(email)
    result = recommend_routing(
        intelligence["category"],
        intelligence["priority"],
        intelligence["urgency_score"],
        intelligence["entities"],
        intelligence["action_items"],
        intelligence["conversation"],
        category_confidence=intelligence["category_confidence"],
        subject=email.subject or "",
        body=email.body or "",
        rules=_rules(),
    )
    return result, intelligence


def _json_evidence(value: str | None) -> list[dict[str, Any]]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _serialize_workflow(workflow: Workflow, include_history: bool = False) -> dict[str, Any]:
    email = workflow.email
    analysis = (
        EmailAnalysis.query.filter_by(email_id=email.id)
        .order_by(EmailAnalysis.analyzed_at.desc(), EmailAnalysis.id.desc())
        .all()
        if inspect(db.engine).has_table("email_analyses")
        else []
    )
    category = next(
        (item.predicted_category for item in analysis if item.predicted_category),
        email.category,
    )
    priority = next(
        (item.predicted_priority for item in analysis if item.predicted_priority),
        email.priority,
    )
    payload: dict[str, Any] = {
        "workflow_id": workflow.id,
        "email_id": email.id,
        "subject": email.subject or "(No subject)",
        "sender": email.sender,
        "category": category,
        "priority": priority,
        "assigned_department": workflow.assigned_department,
        "recommended_department": workflow.recommended_department,
        "recommended_action": workflow.recommended_action,
        "original_recommended_action": workflow.original_recommended_action,
        "routing_reason": workflow.routing_reason,
        "routing_confidence": workflow.routing_confidence,
        "routing_evidence": _json_evidence(workflow.routing_evidence),
        "is_manually_overridden": bool(workflow.is_manually_overridden),
        "manual_override_reason": workflow.manual_override_reason,
        "workflow_status": workflow.workflow_status,
        "assigned_to": workflow.assigned_to,
        "assigned_username": (
            workflow.assignee.username if workflow.assignee else None
        ),
        "created_at": workflow.created_at.isoformat() if workflow.created_at else None,
        "updated_at": workflow.updated_at.isoformat() if workflow.updated_at else None,
        "completed_at": (
            workflow.completed_at.isoformat() if workflow.completed_at else None
        ),
    }
    if include_history:
        payload["history"] = [
            {
                "field_name": change.field_name,
                "previous_value": change.previous_value,
                "new_value": change.new_value,
                "reason": change.reason,
                "changed_by": (
                    change.changed_by_user.username
                    if change.changed_by_user
                    else None
                ),
                "created_at": (
                    change.created_at.isoformat() if change.created_at else None
                ),
            }
            for change in workflow.changes
        ]
    return payload


def department_analytics(rules: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build actual email/workflow counts and valid completion durations."""
    policy = rules or _rules()
    departments = list(dict.fromkeys(policy["category_to_department"].values()))
    metrics = {
        department: {
            "department": department,
            "email_count": 0,
            "pending_workflows": 0,
            "completed_workflows": 0,
            "critical_high_emails": 0,
            "average_processing_hours": None,
        }
        for department in departments
    }
    metrics["Unassigned"] = {
        "department": "Unassigned",
        "email_count": 0,
        "pending_workflows": 0,
        "completed_workflows": 0,
        "critical_high_emails": 0,
        "average_processing_hours": None,
    }

    if inspect(db.engine).has_table("emails"):
        if inspect(db.engine).has_table("email_analyses"):
            latest = (
                db.session.query(
                    EmailAnalysis.email_id.label("email_id"),
                    func.max(EmailAnalysis.id).label("analysis_id"),
                )
                .group_by(EmailAnalysis.email_id)
                .subquery()
            )
            rows = (
                db.session.query(
                    Email.category,
                    Email.priority,
                    EmailAnalysis.predicted_category,
                    EmailAnalysis.predicted_priority,
                )
                .outerjoin(latest, latest.c.email_id == Email.id)
                .outerjoin(EmailAnalysis, EmailAnalysis.id == latest.c.analysis_id)
            )
        else:
            rows = db.session.query(
                Email.category,
                Email.priority,
                literal(None),
                literal(None),
            )
        for stored_category, stored_priority, predicted_category, predicted_priority in restrict_hr_emails(rows).all():
            category = predicted_category or stored_category
            priority = predicted_priority or stored_priority
            department = policy["category_to_department"].get(category, "Unassigned")
            metrics[department]["email_count"] += 1
            if priority in {"Critical", "High"}:
                metrics[department]["critical_high_emails"] += 1

    if inspect(db.engine).has_table("workflows"):
        workflow_rows = (
            Workflow.query.join(Workflow.email)
            .with_entities(
                Workflow.assigned_department,
                Workflow.workflow_status,
                Workflow.created_at,
                Workflow.completed_at,
            )
        )
        for department, status, created_at, completed_at in restrict_hr_emails(workflow_rows).all():
            target = department if department in metrics else "Unassigned"
            if status in ACTIVE_STATUSES:
                metrics[target]["pending_workflows"] += 1
            elif status == Workflow.STATUS_COMPLETED:
                metrics[target]["completed_workflows"] += 1
                if created_at and completed_at and completed_at >= created_at:
                    durations = metrics[target].setdefault("_durations", [])
                    durations.append((completed_at - created_at).total_seconds() / 3600)

    for item in metrics.values():
        durations = item.pop("_durations", [])
        if durations:
            item["average_processing_hours"] = round(sum(durations) / len(durations), 2)
    return list(metrics.values())


def _workflow_query(department: str | None = None):
    query = (
        Workflow.query.join(Workflow.email)
        .filter(Workflow.workflow_status.in_(ACTIVE_STATUSES))
        .order_by(Workflow.updated_at.desc(), Workflow.id.desc())
    )
    if department:
        query = query.filter(Workflow.assigned_department == department)
    return restrict_hr_emails(query)


def _require_email(email_id: int) -> Email | tuple[Any, int]:
    email = db.session.get(Email, email_id)
    if email is None:
        return jsonify(error="email_not_found"), 404
    if not email_is_accessible(email):
        return jsonify(error="email_not_found"), 404
    if email_is_hr_restricted(email) and not current_user_is_admin():
        return jsonify(error="not_found"), 404
    return email


def _workflow_is_accessible(workflow: Workflow) -> bool:
    return email_is_accessible(workflow.email) and (
        current_user_is_admin() or not email_is_hr_restricted(workflow.email)
    )


def _apply_changes_response(
    workflow: Workflow,
    payload: dict[str, Any],
    *,
    status_only: bool = False,
):
    if not isinstance(payload, dict):
        return jsonify(error="invalid_request", message="The request body must be a JSON object."), 400
    if status_only and set(payload) - {"workflow_status", "reason"}:
        return jsonify(error="invalid_request", message="Only workflow_status and reason are accepted here."), 400
    try:
        allowed_departments = set(_rules()["category_to_department"].values())
        changes = apply_workflow_changes(
            workflow,
            payload,
            actor=current_user,
            reason=payload.get("reason"),
            allowed_departments=allowed_departments,
        )
        db.session.commit()
    except WorkflowValidationError as error:
        db.session.rollback()
        return jsonify(error="invalid_workflow_change", message=str(error)), 400
    except RoutingConfigurationError as error:
        db.session.rollback()
        return jsonify(error="routing_rules_unavailable", message=str(error)), 503
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception("Could not persist a manual workflow update.")
        return jsonify(
            error="workflow_update_failed",
            message="The workflow change could not be saved.",
        ), 500
    return jsonify(
        workflow=_serialize_workflow(workflow, include_history=True),
        changed_fields=[change.field_name for change in changes],
    )


@routing_bp.get("/api/emails/<int:email_id>/routing")
@authenticated_json
def routing_details(email_id: int):
    email = _require_email(email_id)
    if not isinstance(email, Email):
        return email
    try:
        recommendation, _ = _recommendation(email)
    except RoutingConfigurationError as error:
        current_app.logger.exception("Department routing rules are unavailable.")
        return jsonify(error="routing_rules_unavailable", message=str(error)), 503
    workflow = find_active_workflow(email.id)
    if workflow is None:
        workflow = (
            Workflow.query.filter_by(email_id=email.id)
            .order_by(Workflow.created_at.desc(), Workflow.id.desc())
            .first()
        )
    return jsonify(
        email_id=email.id,
        recommendation=recommendation,
        workflow=(
            _serialize_workflow(workflow, include_history=True)
            if workflow is not None
            else None
        ),
    )


@routing_bp.post("/api/emails/<int:email_id>/routing/recommendation")
@routing_bp.post("/api/emails/<int:email_id>/workflow")
@admin_required_json
def generate_routing_recommendation(email_id: int):
    email = _require_email(email_id)
    if not isinstance(email, Email):
        return email
    try:
        recommendation, _ = _recommendation(email)
        workflow, created = save_routing_recommendation(email.id, recommendation)
        db.session.commit()
    except RoutingConfigurationError as error:
        db.session.rollback()
        current_app.logger.exception("Department routing rules are unavailable.")
        return jsonify(error="routing_rules_unavailable", message=str(error)), 503
    except WorkflowConflictError as error:
        db.session.rollback()
        return jsonify(error="workflow_conflict", message=str(error)), 409
    except IntegrityError:
        db.session.rollback()
        current_app.logger.exception(
            "A concurrent request created an active workflow for email %s.",
            email.id,
        )
        return jsonify(
            error="active_workflow_conflict",
            message="An active workflow already exists for this email.",
        ), 409
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception(
            "Could not save a routing recommendation for email %s.", email.id
        )
        return jsonify(
            error="routing_persistence_failed",
            message="The routing recommendation could not be saved.",
        ), 500
    return jsonify(
        recommendation=recommendation,
        workflow=_serialize_workflow(workflow),
        created=created,
    ), 201 if created else 200


@routing_bp.get("/api/workflows/pending")
@authenticated_json
def pending_workflows():
    department = request.args.get("department", "").strip()
    try:
        page = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "25"))
    except ValueError:
        return jsonify(error="invalid_request", message="page and per_page must be integers."), 400
    try:
        departments = set(_rules()["category_to_department"].values())
    except RoutingConfigurationError as error:
        return jsonify(error="routing_rules_unavailable", message=str(error)), 503
    if department and department not in departments:
        return jsonify(error="invalid_request", message="department is not configured."), 400
    if page < 1 or not 1 <= per_page <= 100:
        return jsonify(error="invalid_request", message="page must be positive and per_page must be 1–100."), 400
    pagination = _workflow_query(department or None).paginate(
        page=page,
        per_page=per_page,
        error_out=False,
    )
    return jsonify(
        workflows=[_serialize_workflow(item) for item in pagination.items],
        page=pagination.page,
        pages=pagination.pages,
        per_page=pagination.per_page,
        total=pagination.total,
    )


@routing_bp.get("/api/workflows/<int:workflow_id>")
@authenticated_json
def workflow_details(workflow_id: int):
    workflow = db.session.get(Workflow, workflow_id)
    if workflow is None or not _workflow_is_accessible(workflow):
        return jsonify(error="workflow_not_found"), 404
    if not email_is_accessible(workflow.email):
        return jsonify(error="workflow_not_found"), 404
    if email_is_hr_restricted(workflow.email) and not current_user_is_admin():
        return jsonify(error="workflow_not_found"), 404
    return jsonify(workflow=_serialize_workflow(workflow, include_history=True))


@routing_bp.patch("/api/workflows/<int:workflow_id>")
@admin_required_json
def update_workflow(workflow_id: int):
    workflow = db.session.get(Workflow, workflow_id)
    if workflow is None or not _workflow_is_accessible(workflow):
        return jsonify(error="workflow_not_found"), 404
    payload = request.get_json(silent=True) if request.is_json else None
    if payload is None:
        return jsonify(error="invalid_request", message="Send a JSON object."), 415 if not request.is_json else 400
    return _apply_changes_response(workflow, payload)


@routing_bp.patch("/api/workflows/<int:workflow_id>/status")
@admin_required_json
def update_workflow_status(workflow_id: int):
    workflow = db.session.get(Workflow, workflow_id)
    if workflow is None or not _workflow_is_accessible(workflow):
        return jsonify(error="workflow_not_found"), 404
    payload = request.get_json(silent=True) if request.is_json else None
    if payload is None:
        return jsonify(error="invalid_request", message="Send a JSON object."), 415 if not request.is_json else 400
    return _apply_changes_response(workflow, payload, status_only=True)


@routing_bp.patch("/api/workflows/<int:workflow_id>/department")
@admin_required_json
def reassign_workflow_department(workflow_id: int):
    workflow = db.session.get(Workflow, workflow_id)
    if workflow is None:
        return jsonify(error="workflow_not_found"), 404
    payload = request.get_json(silent=True) if request.is_json else None
    if payload is None:
        return jsonify(error="invalid_request", message="Send a JSON object."), 415 if not request.is_json else 400
    allowed_fields = {
        "assigned_department",
        "assigned_to",
        "recommended_action",
        "reason",
    }
    if not isinstance(payload, dict) or set(payload) - allowed_fields:
        return jsonify(
            error="invalid_request",
            message="Department reassignment accepts department, assignee, action, and reason only.",
        ), 400
    if "assigned_department" not in payload:
        return jsonify(
            error="invalid_request",
            message="assigned_department is required.",
        ), 400
    return _apply_changes_response(workflow, payload)


@routing_bp.get("/api/routing/analytics")
@authenticated_json
def routing_analytics():
    try:
        result = department_analytics(_rules())
    except RoutingConfigurationError as error:
        return jsonify(error="routing_rules_unavailable", message=str(error)), 503
    return jsonify(departments=result)


__all__ = ["department_analytics", "routing_bp"]
