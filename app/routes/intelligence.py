"""Authenticated APIs for the unified email-intelligence pipeline."""

import json
from typing import Any

from flask import Blueprint, current_app, jsonify, request
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError

from ..extensions import db
from ..models import Email, Workflow
from ..security import (
    authenticated_json,
    current_user_is_admin,
    email_is_hr_restricted,
    restrict_hr_emails,
)
from ..services.email_intelligence_pipeline import (
    PROCESSING_STATUSES,
    get_email_intelligence,
    process_email,
    process_email_batch,
    process_pending_emails,
)

intelligence_bp = Blueprint("intelligence", __name__)


def _json_object() -> dict[str, Any] | tuple[Any, int]:
    if not request.is_json:
        return jsonify(
            error="unsupported_media_type",
            message="Send the request as application/json.",
        ), 415
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(
            error="invalid_request",
            message="The request body must be a JSON object.",
        ), 400
    return payload


def _boolean_option(payload: dict[str, Any], name: str) -> bool | tuple[Any, int]:
    value = payload.get(name, False)
    if not isinstance(value, bool):
        return jsonify(
            error="invalid_request",
            message=f"{name} must be a boolean.",
        ), 400
    return value


def _visible_email(email_id: int) -> Email | None:
    return (
        restrict_hr_emails(Email.query.filter_by(id=email_id))
        .first()
    )


def _serialize_status(email: Email) -> dict[str, Any]:
    stages = json.loads(email.processing_stages or "{}")
    return {
        "email_id": email.id,
        "processing_status": email.processing_status,
        "processing_stages": stages,
        "processing_started_at": (
            email.processing_started_at.isoformat()
            if email.processing_started_at
            else None
        ),
        "processing_completed_at": (
            email.processing_completed_at.isoformat()
            if email.processing_completed_at
            else None
        ),
    }


def _serialize_result(email: Email) -> dict[str, Any]:
    result = get_email_intelligence(email)
    if result is None:
        raise ValueError("The email disappeared while serializing its result.")
    return result


@intelligence_bp.post("/api/intelligence/process/<int:email_id>")
@authenticated_json
def process_one(email_id: int):
    payload = _json_object()
    if not isinstance(payload, dict):
        return payload
    reprocess = _boolean_option(payload, "reprocess")
    if not isinstance(reprocess, bool):
        return reprocess
    unknown = set(payload) - {"reprocess"}
    if unknown:
        return jsonify(
            error="invalid_request",
            message="Only the reprocess option is supported.",
        ), 400
    email = _visible_email(email_id)
    if email is None:
        return jsonify(error="not_found", message="The email was not found."), 404
    try:
        result = process_email(email, reprocess=reprocess)
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception(
            "Could not process email %s through the intelligence pipeline.",
            email_id,
        )
        return jsonify(
            error="processing_failed",
            message="The email could not be processed.",
        ), 500
    if email_is_hr_restricted(email) and not current_user_is_admin():
        return jsonify(error="not_found", message="The email was not found."), 404
    return jsonify(result), 200


@intelligence_bp.post("/api/intelligence/process-batch")
@authenticated_json
def process_batch():
    payload = _json_object()
    if not isinstance(payload, dict):
        return payload
    email_ids = payload.get("email_ids")
    reprocess = _boolean_option(payload, "reprocess")
    if not isinstance(reprocess, bool):
        return reprocess
    if set(payload) - {"email_ids", "reprocess"}:
        return jsonify(
            error="invalid_request",
            message="Only email_ids and reprocess are supported.",
        ), 400
    if (
        not isinstance(email_ids, list)
        or not email_ids
        or any(
            isinstance(email_id, bool)
            or not isinstance(email_id, int)
            or email_id < 1
            for email_id in email_ids
        )
    ):
        return jsonify(
            error="invalid_request",
            message="email_ids must be a non-empty list of positive integers.",
        ), 400

    unique_ids = list(dict.fromkeys(email_ids))
    visible = {
        email.id: email
        for email in restrict_hr_emails(
            Email.query.filter(Email.id.in_(unique_ids))
        ).all()
    }
    batch_results = process_email_batch(
        [visible[email_id] for email_id in unique_ids if email_id in visible],
        reprocess=reprocess,
    )
    if not current_user_is_admin():
        for result in batch_results["results"]:
            email = db.session.get(Email, result["email_id"])
            if email is not None and email_is_hr_restricted(email):
                result.update(
                    processing_status="Not processed",
                    skipped=True,
                    error="The email was not found.",
                    analysis=None,
                )
    inaccessible = [
        {
            "email_id": email_id,
            "processing_status": "Not processed",
            "skipped": True,
            "error": "The email was not found.",
            "analysis": None,
        }
        for email_id in unique_ids
        if email_id not in visible
    ]
    batch_results["results"].extend(inaccessible)
    batch_results["total_emails"] = len(unique_ids)
    all_results = batch_results["results"]
    batch_results["completed"] = sum(
        item["processing_status"] == "Completed" for item in all_results
    )
    batch_results["partially_completed"] = sum(
        item["processing_status"] == "Partially Completed"
        for item in all_results
    )
    batch_results["failed"] = sum(
        item["processing_status"] == "Failed" for item in all_results
    )
    batch_results["skipped"] = sum(
        item["skipped"] for item in all_results
    )
    return jsonify(batch_results), 200


@intelligence_bp.post("/api/intelligence/process-pending")
@authenticated_json
def process_pending():
    payload = _json_object()
    if not isinstance(payload, dict):
        return payload
    if payload:
        return jsonify(
            error="invalid_request",
            message="The process-pending request does not accept options.",
        ), 400
    try:
        return jsonify(process_pending_emails()), 200
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception(
            "Could not process pending emails through the intelligence pipeline."
        )
        return jsonify(
            error="processing_failed",
            message="Pending emails could not be processed.",
        ), 500


@intelligence_bp.get("/api/intelligence/status/<int:email_id>")
@authenticated_json
def processing_status(email_id: int):
    email = _visible_email(email_id)
    if email is None:
        return jsonify(error="not_found", message="The email was not found."), 404
    return jsonify(_serialize_status(email)), 200


@intelligence_bp.get("/api/intelligence/result/<int:email_id>")
@authenticated_json
def processing_result(email_id: int):
    email = _visible_email(email_id)
    if email is None:
        return jsonify(error="not_found", message="The email was not found."), 404
    try:
        return jsonify(_serialize_result(email)), 200
    except (TypeError, ValueError):
        current_app.logger.exception(
            "Could not serialize intelligence results for email %s.",
            email_id,
        )
        return jsonify(
            error="result_unavailable",
            message="The email analysis result could not be read.",
        ), 500


@intelligence_bp.get("/api/intelligence/summary")
@authenticated_json
def processing_summary():
    visible_emails = restrict_hr_emails(Email.query)
    status_counts = {
        status: count
        for status, count in (
            visible_emails.with_entities(
                Email.processing_status,
                func.count(Email.id),
            )
            .group_by(Email.processing_status)
            .all()
        )
    }
    categories = (
        visible_emails.with_entities(
            func.coalesce(Email.category, "Unclassified"),
            func.count(Email.id),
        )
        .group_by(func.coalesce(Email.category, "Unclassified"))
        .all()
    )
    priorities = (
        visible_emails.with_entities(
            func.coalesce(Email.priority, "Unassigned"),
            func.count(Email.id),
        )
        .group_by(func.coalesce(Email.priority, "Unassigned"))
        .all()
    )
    latest_workflows = (
        db.session.query(func.max(Workflow.id).label("workflow_id"))
        .group_by(Workflow.email_id)
        .subquery()
    )
    departments = (
        restrict_hr_emails(
            Workflow.query.join(Email, Workflow.email_id == Email.id).join(
                latest_workflows,
                Workflow.id == latest_workflows.c.workflow_id,
            )
        )
        .with_entities(
            func.coalesce(Workflow.assigned_department, "Unassigned"),
            func.count(Workflow.id),
        )
        .group_by(func.coalesce(Workflow.assigned_department, "Unassigned"))
        .all()
    )
    department_distribution = [
        {"department": label or "Unassigned", "count": count}
        for label, count in departments
    ]
    allocated_email_count = sum(
        item["count"] for item in department_distribution
    )
    unassigned_count = max(
        0,
        sum(status_counts.values()) - allocated_email_count,
    )
    if unassigned_count:
        unassigned = next(
            (
                item
                for item in department_distribution
                if item["department"] == "Unassigned"
            ),
            None,
        )
        if unassigned:
            unassigned["count"] += unassigned_count
        else:
            department_distribution.append(
                {"department": "Unassigned", "count": unassigned_count}
            )
    return jsonify(
        total_emails=sum(status_counts.values()),
        processing_statuses={
            status: status_counts.get(status, 0)
            for status in sorted(PROCESSING_STATUSES)
        },
        completed_analyses=status_counts.get("Completed", 0),
        partially_completed_analyses=status_counts.get(
            "Partially Completed", 0
        ),
        failed_analyses=status_counts.get("Failed", 0),
        pending_emails=status_counts.get("Pending", 0),
        processing_emails=status_counts.get("Processing", 0),
        emails_by_category=[
            {"category": label, "count": count} for label, count in categories
        ],
        emails_by_priority=[
            {"priority": label, "count": count} for label, count in priorities
        ],
        department_distribution=department_distribution,
    ), 200


__all__ = ["intelligence_bp"]
