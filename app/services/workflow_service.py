"""Workflow lifecycle, deduplication, status transitions, and audit history."""

import json
from datetime import datetime, timezone
from typing import Any, Mapping

from sqlalchemy.exc import MultipleResultsFound

from ..extensions import db
from ..models import User, Workflow, WorkflowChange

ACTIVE_STATUSES = (Workflow.STATUS_PENDING, Workflow.STATUS_IN_PROGRESS)
VALID_TRANSITIONS = {
    Workflow.STATUS_PENDING: {
        Workflow.STATUS_PENDING,
        Workflow.STATUS_IN_PROGRESS,
        Workflow.STATUS_COMPLETED,
    },
    Workflow.STATUS_IN_PROGRESS: {
        Workflow.STATUS_PENDING,
        Workflow.STATUS_IN_PROGRESS,
        Workflow.STATUS_COMPLETED,
    },
    Workflow.STATUS_COMPLETED: {Workflow.STATUS_COMPLETED},
}


class WorkflowValidationError(ValueError):
    """Raised when an assignment or status change violates workflow policy."""


class WorkflowConflictError(RuntimeError):
    """Raised when legacy records contain more than one active workflow."""


def find_active_workflow(email_id: int) -> Workflow | None:
    """Find the sole active workflow; surface legacy duplicate rows explicitly."""
    try:
        return (
            Workflow.query.filter(
                Workflow.email_id == email_id,
                Workflow.workflow_status.in_(ACTIVE_STATUSES),
            )
            .order_by(Workflow.updated_at.desc(), Workflow.id.desc())
            .one_or_none()
        )
    except MultipleResultsFound as error:
        raise WorkflowConflictError(
            f"Email {email_id} has multiple active workflow records. "
            "Resolve the duplicate records before changing assignments."
        ) from error


def save_routing_recommendation(
    email_id: int,
    recommendation: Mapping[str, Any],
) -> tuple[Workflow, bool]:
    """Create or refresh an active workflow without overwriting manual fields."""
    workflow = find_active_workflow(email_id)
    created = workflow is None
    if created:
        workflow = Workflow(
            email_id=email_id,
            workflow_status=Workflow.STATUS_PENDING,
        )
        db.session.add(workflow)

    department = recommendation.get("recommended_department")
    action = recommendation.get("recommended_action")
    workflow.recommended_department = department
    workflow.original_recommended_action = action
    workflow.routing_reason = recommendation.get("routing_reason")
    workflow.routing_confidence = recommendation.get("routing_confidence")
    workflow.routing_evidence = json.dumps(
        recommendation.get("routing_evidence", []),
        ensure_ascii=True,
    )
    if not workflow.is_manually_overridden:
        workflow.assigned_department = department
        workflow.recommended_action = action
    return workflow, created


def apply_workflow_changes(
    workflow: Workflow,
    changes: Mapping[str, Any],
    *,
    actor: User,
    reason: str | None,
    allowed_departments: set[str],
) -> list[WorkflowChange]:
    """Validate and apply admin edits, recording each changed field."""
    permitted_fields = {
        "assigned_department",
        "assigned_to",
        "recommended_action",
        "workflow_status",
    }
    unknown_fields = set(changes) - permitted_fields - {"reason"}
    if unknown_fields:
        raise WorkflowValidationError(
            f"Unsupported workflow field(s): {', '.join(sorted(unknown_fields))}."
        )

    requested: dict[str, Any] = {}
    if "assigned_department" in changes:
        department = changes["assigned_department"]
        if not isinstance(department, str) or department not in allowed_departments:
            raise WorkflowValidationError("assigned_department is not a configured department.")
        requested["assigned_department"] = department

    if "assigned_to" in changes:
        assigned_to = changes["assigned_to"]
        if assigned_to is not None and (
            isinstance(assigned_to, bool)
            or not isinstance(assigned_to, int)
            or assigned_to < 1
        ):
            raise WorkflowValidationError("assigned_to must be a positive user ID or null.")
        if assigned_to is not None:
            assignee = db.session.get(User, assigned_to)
            if assignee is None or not assignee.is_active:
                raise WorkflowValidationError("assigned_to must identify an active user.")
        requested["assigned_to"] = assigned_to

    if "recommended_action" in changes:
        action = changes["recommended_action"]
        if not isinstance(action, str) or not action.strip() or len(action) > 2000:
            raise WorkflowValidationError(
                "recommended_action must contain 1–2000 characters."
            )
        requested["recommended_action"] = action.strip()

    if "workflow_status" in changes:
        status = changes["workflow_status"]
        if not isinstance(status, str) or status not in VALID_TRANSITIONS:
            raise WorkflowValidationError("workflow_status is not a supported status.")
        if status not in VALID_TRANSITIONS[workflow.workflow_status]:
            raise WorkflowValidationError(
                f"Workflow status cannot transition from "
                f"{workflow.workflow_status} to {status}."
            )
        requested["workflow_status"] = status

    actual_changes = {
        field: value
        for field, value in requested.items()
        if getattr(workflow, field) != value
    }
    if not actual_changes:
        return []
    if not isinstance(reason, str) or not 3 <= len(reason.strip()) <= 1000:
        raise WorkflowValidationError(
            "A reason of 3–1000 characters is required for manual changes."
        )
    if workflow.workflow_status == Workflow.STATUS_COMPLETED and any(
        field != "workflow_status" for field in actual_changes
    ):
        raise WorkflowValidationError(
            "Completed workflows are read-only; create a new workflow for follow-up."
        )

    now = datetime.now(timezone.utc)
    audit_entries: list[WorkflowChange] = []
    for field, value in actual_changes.items():
        previous = getattr(workflow, field)
        setattr(workflow, field, value)
        audit_entries.append(
            WorkflowChange(
                workflow=workflow,
                changed_by_user=actor,
                field_name=field,
                previous_value=None if previous is None else str(previous),
                new_value=None if value is None else str(value),
                reason=reason.strip(),
            )
        )
    if "workflow_status" in actual_changes:
        workflow.completed_at = (
            now
            if workflow.workflow_status == Workflow.STATUS_COMPLETED
            else None
        )
    if {"assigned_department", "assigned_to", "recommended_action"} & set(actual_changes):
        workflow.is_manually_overridden = True
        workflow.manual_override_reason = reason.strip()

    db.session.add_all(audit_entries)
    return audit_entries


__all__ = [
    "ACTIVE_STATUSES",
    "VALID_TRANSITIONS",
    "WorkflowConflictError",
    "WorkflowValidationError",
    "apply_workflow_changes",
    "find_active_workflow",
    "save_routing_recommendation",
]
