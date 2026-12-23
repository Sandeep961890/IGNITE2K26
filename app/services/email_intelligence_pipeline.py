"""Coordinate the existing email-intelligence services and persist one run."""

import json
import logging
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from flask import current_app, has_request_context
from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import SQLAlchemyError

from ..extensions import db
from ..models import (
    Conversation,
    Email,
    EmailAnalysis,
    EmailCorrection,
    ExtractedEntity,
    Workflow,
)
from ..security import HR_CATEGORY, restrict_hr_emails
from .classification_service import EmailClassificationService
from .conversation_service import group_conversations, persist_conversations
from .nlp_intelligence import (
    extract_email_intelligence,
    parse_action_items,
    prepare_email_text,
    serialize_action_items,
)
from .routing_service import load_routing_rules, recommend_routing
from .urgency_service import (
    UrgencyPredictionService,
    parse_urgency_reason,
    serialize_urgency_reason,
)
from .workflow_service import save_routing_recommendation

logger = logging.getLogger(__name__)

PROCESSING_STATUSES = {
    "Pending",
    "Processing",
    "Completed",
    "Partially Completed",
    "Failed",
}
_BATCH_CONVERSATION_CACHE: ContextVar[
    dict[tuple[tuple[Any, ...], ...], dict[str, Any]] | None
] = ContextVar("email_intelligence_batch_conversation_cache", default=None)
STAGE_NAMES = (
    "validation",
    "preprocessing",
    "classification",
    "priority_urgency",
    "nlp_extraction",
    "conversation_detection",
    "department_routing",
    "persistence",
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _classification_service() -> EmailClassificationService:
    service = current_app.extensions.get("email_classification_service")
    if service is None:
        model_path = current_app.config.get("CLASSIFICATION_MODEL_PATH")
        service = EmailClassificationService(
            Path(model_path) if model_path else Path(__file__).parents[2]
            / "trained_models"
            / "email_classifier.joblib"
        )
        current_app.extensions["email_classification_service"] = service
    return service


def _urgency_service() -> UrgencyPredictionService:
    service = current_app.extensions.get("urgency_prediction_service")
    if service is None:
        model_path = current_app.config.get("PRIORITY_MODEL_PATH")
        service = UrgencyPredictionService(
            Path(model_path) if model_path else Path(__file__).parents[2]
            / "trained_models"
            / "email_priority_classifier.joblib"
        )
        current_app.extensions["urgency_prediction_service"] = service
    return service


def _routing_rules() -> dict[str, Any]:
    overrides = current_app.config.get("DEPARTMENT_ROUTING_RULES")
    if isinstance(overrides, dict):
        return load_routing_rules(overrides=overrides)
    return load_routing_rules(current_app.config.get("ROUTING_RULES_PATH"))


def _stage_record(
    stages: dict[str, dict[str, Any]],
    name: str,
    status: str,
    error: str | None = None,
) -> None:
    stages[name] = {
        "status": status,
        "error": error,
        "updated_at": _utcnow().isoformat(),
    }


def _save_progress(
    email_id: int,
    stages: dict[str, dict[str, Any]],
    *,
    status: str | None = None,
    completed_at: datetime | None = None,
) -> None:
    values: dict[str, Any] = {
        "processing_stages": json.dumps(stages, ensure_ascii=True),
        "updated_at": _utcnow(),
    }
    if status is not None:
        values["processing_status"] = status
    if completed_at is not None:
        values["processing_completed_at"] = completed_at
    db.session.execute(update(Email).where(Email.id == email_id).values(**values))
    db.session.commit()
    if stages:
        stage_name = next(reversed(stages))
        logger.info(
            "Email intelligence stage updated",
            extra={
                "email_id": email_id,
                "stage": stage_name,
                "stage_status": stages[stage_name]["status"],
            },
        )


def _log_stage_failure(email_id: int, stage: str, error: Exception) -> None:
    logger.error(
        "Email intelligence stage failed",
        extra={
            "email_id": email_id,
            "stage": stage,
            "error_type": type(error).__name__,
        },
        exc_info=True,
    )


def _validate_email(email: Email) -> str | None:
    if not isinstance(email.sender, str) or not email.sender.strip():
        return "A sender address is required."
    if not isinstance(email.recipient, str) or not email.recipient.strip():
        return "A recipient address is required."
    if not isinstance(email.received_at, datetime):
        return "The received date is invalid."
    if email.source not in {"CSV", "Gmail"}:
        return "The email source is invalid."
    if not isinstance(email.subject, str) or not isinstance(email.body, str):
        return "Subject and body must be text."
    if not email.subject.strip() and not email.body.strip():
        return "A non-empty subject or body is required."
    if email.source == "Gmail" and email.gmail_connection_id is None:
        return "The Gmail email has no owning connection."
    return None


def _claim_email(email_id: int, *, reprocess: bool) -> bool:
    conditions = [Email.id == email_id, Email.processing_status != "Processing"]
    if not reprocess:
        conditions.append(Email.processing_status == "Pending")
    claimed = db.session.execute(
        update(Email)
        .where(*conditions)
        .values(
            processing_status="Processing",
            processing_stages="{}",
            processing_started_at=_utcnow(),
            processing_completed_at=None,
            updated_at=_utcnow(),
        )
    )
    db.session.commit()
    return claimed.rowcount == 1


def _conversation_scope(email: Email) -> list[Email]:
    query = Email.query.filter_by(source=email.source)
    if email.source == "Gmail":
        query = query.filter_by(gmail_connection_id=email.gmail_connection_id)
    return _restrict_visible_emails(query).order_by(
        Email.received_at,
        Email.id,
    ).all()


def _conversation_cache_key(emails: list[Email]) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (
            email.id,
            email.subject,
            email.body,
            email.sender,
            email.recipient,
            email.received_at,
            email.message_id,
            email.in_reply_to,
            email.references,
            email.status,
        )
        for email in emails
    )


def _restrict_visible_emails(query: Any) -> Any:
    if has_request_context():
        return restrict_hr_emails(query)
    query = query.filter(Email.source != "Gmail").filter(
        or_(
            Email.category.is_(None),
            func.lower(func.trim(Email.category)) != HR_CATEGORY.casefold(),
        )
    )
    hr_email_ids = select(EmailAnalysis.email_id).where(
        func.lower(func.trim(EmailAnalysis.predicted_category))
        == HR_CATEGORY.casefold()
    )
    return query.filter(~Email.id.in_(hr_email_ids))


def _conversation_for_email(
    grouping: dict[str, Any] | None,
    email_id: int,
) -> dict[str, Any] | None:
    if not grouping:
        return None
    for group in grouping["groups"]:
        if email_id not in group["email_ids"]:
            continue
        existing = Conversation.query.filter_by(
            conversation_key=group["conversation_key"]
        ).first()
        return {
            "conversation_id": existing.id if existing else None,
            "email_count": len(group["email_ids"]),
            "conversation_status": group["conversation_status"],
            "conversation_key": group["conversation_key"],
        }
    return None


def _has_manual_correction(email_id: int, field: str) -> bool:
    return (
        db.session.query(EmailCorrection.id)
        .filter(
            EmailCorrection.email_id == email_id,
            getattr(EmailCorrection, f"corrected_{field}").is_not(None),
        )
        .first()
        is not None
    )


def _serialize_entities(entities: Iterable[ExtractedEntity]) -> list[dict[str, Any]]:
    return [
        {
            "entity_type": entity.entity_type,
            "entity_value": entity.entity_value,
            "confidence": entity.confidence,
            "extraction_method": entity.extraction_method,
        }
        for entity in entities
    ]


def _build_analysis(email: Email, analysis: EmailAnalysis | None) -> dict[str, Any]:
    entities = _serialize_entities(email.extracted_entities)
    entity_values: dict[str, list[str]] = {
        "people": [],
        "organizations": [],
        "locations": [],
        "dates_and_deadlines": [],
        "financial_values": [],
        "contact_details": [],
        "identifiers": [],
    }
    group_types = {
        "person": "people",
        "organization": "organizations",
        "location": "locations",
        "date": "dates_and_deadlines",
        "deadline": "dates_and_deadlines",
        "money": "financial_values",
        "email": "contact_details",
        "phone": "contact_details",
        "url": "contact_details",
        "ticket id": "identifiers",
        "invoice id": "identifiers",
        "order id": "identifiers",
        "reference number": "identifiers",
    }
    for entity in entities:
        target = group_types.get(entity["entity_type"].casefold())
        if target:
            entity_values[target].append(entity["entity_value"])

    action_data = parse_action_items(analysis.extracted_action) if analysis else None
    urgency_data = (
        parse_urgency_reason(analysis.urgency_reason) if analysis else None
    )
    workflow = (
        Workflow.query.filter_by(email_id=email.id)
        .order_by(Workflow.updated_at.desc(), Workflow.id.desc())
        .first()
    )
    conversation = email.conversations[0] if email.conversations else None
    return {
        "email_id": email.id,
        "predicted_category": analysis.predicted_category if analysis else None,
        "category_confidence": analysis.category_confidence if analysis else None,
        "predicted_priority": analysis.predicted_priority if analysis else None,
        "priority_confidence": analysis.priority_confidence if analysis else None,
        "urgency_score": analysis.urgency_score if analysis else None,
        "urgency_explanation": (
            urgency_data.get("explanation") if urgency_data else None
        ),
        "entities": entities,
        **entity_values,
        "action_items": action_data.get("action_items", []) if action_data else [],
        "deadlines": action_data.get("deadlines", []) if action_data else [],
        "email_summary": analysis.email_summary if analysis else None,
        "conversation_id": conversation.id if conversation else None,
        "conversation_status": (
            conversation.conversation_status if conversation else None
        ),
        "assigned_department": (
            workflow.assigned_department if workflow else None
        ),
        "recommended_department": (
            workflow.recommended_department if workflow else None
        ),
        "recommended_next_action": (
            workflow.recommended_action if workflow else None
        ),
        "processing_status": email.processing_status,
        "processing_stages": json.loads(email.processing_stages or "{}"),
        "processing_started_at": (
            email.processing_started_at.isoformat()
            if email.processing_started_at
            else None
        ),
        "processing_timestamp": (
            email.processing_completed_at.isoformat()
            if email.processing_completed_at
            else None
        ),
        "analyzed_at": analysis.analyzed_at.isoformat() if analysis else None,
    }


def get_email_intelligence(email_or_id: Email | int) -> dict[str, Any] | None:
    """Return the unified result and processing state for an email."""
    email = (
        email_or_id
        if isinstance(email_or_id, Email)
        else db.session.get(Email, email_or_id)
    )
    if email is None:
        return None
    analysis = EmailAnalysis.query.filter_by(
        email_id=email.id,
        analysis_kind="unified",
    ).one_or_none()
    return _build_analysis(email, analysis)


def _finish_failure(
    email_id: int,
    stages: dict[str, dict[str, Any]],
    *,
    error: str,
) -> dict[str, Any]:
    completed_at = _utcnow()
    _stage_record(stages, "validation", "failed", error)
    _save_progress(
        email_id,
        stages,
        status="Failed",
        completed_at=completed_at,
    )
    logger.error(
        "Email intelligence processing failed",
        extra={"email_id": email_id, "stage": "validation"},
    )
    return {
        "email_id": email_id,
        "processing_status": "Failed",
        "skipped": False,
        "error": error,
        "analysis": get_email_intelligence(email_id),
    }


def process_email(
    email_or_id: Email | int,
    *,
    reprocess: bool = False,
) -> dict[str, Any]:
    """Process one email; stage errors are isolated and persisted for inspection."""
    started = time.perf_counter()
    if isinstance(email_or_id, bool) or not isinstance(email_or_id, (Email, int)):
        return {
            "email_id": None,
            "processing_status": "Failed",
            "skipped": False,
            "error": "The email identifier is invalid.",
            "analysis": None,
        }
    email_id = email_or_id.id if isinstance(email_or_id, Email) else email_or_id
    if email_id is None or email_id < 1:
        return {
            "email_id": email_id,
            "processing_status": "Failed",
            "skipped": False,
            "error": "The email identifier is invalid.",
            "analysis": None,
        }

    email = db.session.get(Email, email_id)
    if email is None:
        return {
            "email_id": email_id,
            "processing_status": "Failed",
            "skipped": False,
            "error": "The email does not exist.",
            "analysis": None,
        }

    if not _claim_email(email_id, reprocess=reprocess):
        email = db.session.get(Email, email_id)
        return {
            "email_id": email_id,
            "processing_status": email.processing_status if email else "Failed",
            "skipped": True,
            "error": None,
            "analysis": get_email_intelligence(email_id),
        }

    logger.info(
        "Email intelligence processing started",
        extra={"email_id": email_id, "source": email.source},
    )
    stages: dict[str, dict[str, Any]] = {}
    results: dict[str, Any] = {}

    validation_error = _validate_email(email)
    if validation_error:
        return _finish_failure(email_id, stages, error=validation_error)
    _stage_record(stages, "validation", "completed")
    _save_progress(email_id, stages)

    try:
        normalized_text = prepare_email_text(email.subject or "", email.body or "")
        if not normalized_text:
            raise ValueError("The email has no usable text after normalization.")
        results["normalized_text"] = normalized_text
        _stage_record(stages, "preprocessing", "completed")
    except Exception as error:
        _log_stage_failure(email_id, "preprocessing", error)
        _stage_record(
            stages,
            "preprocessing",
            "failed",
            "Email text could not be normalized.",
        )
        _save_progress(
            email_id,
            stages,
            status="Failed",
            completed_at=_utcnow(),
        )
        return {
            "email_id": email_id,
            "processing_status": "Failed",
            "skipped": False,
            "error": "Email text could not be normalized.",
            "analysis": get_email_intelligence(email_id),
        }
    _save_progress(email_id, stages)

    for stage, operation, failure_message in (
        (
            "classification",
            lambda: _classification_service().predict(
                email.subject or "", email.body or ""
            ),
            "Email classification could not be completed.",
        ),
        (
            "priority_urgency",
            lambda: _urgency_service().predict(
                email.subject or "", email.body or ""
            ),
            "Priority and urgency analysis could not be completed.",
        ),
        (
            "nlp_extraction",
            lambda: extract_email_intelligence(
                email.subject or "", email.body or "", email.received_at
            ),
            "Entity and action extraction could not be completed.",
        ),
    ):
        try:
            results[stage] = operation()
            stage_status = (
                "partial"
                if stage == "nlp_extraction"
                and results[stage].get("processing_status") == "partial"
                else "completed"
            )
            warnings = results[stage].get("warnings", [])
            _stage_record(
                stages,
                stage,
                stage_status,
                "; ".join(warnings) if warnings else None,
            )
            _save_progress(email_id, stages)
        except Exception as error:
            _log_stage_failure(email_id, stage, error)
            _stage_record(stages, stage, "failed", failure_message)
            _save_progress(email_id, stages)

    try:
        scoped_emails = _conversation_scope(email)
        if any(record.id == email_id for record in scoped_emails):
            cache = _BATCH_CONVERSATION_CACHE.get()
            cache_key = _conversation_cache_key(scoped_emails)
            if cache is not None and cache_key in cache:
                grouping = cache[cache_key]
            else:
                grouping = group_conversations(
                    scoped_emails,
                    current_app.config.get("CONVERSATION_THRESHOLDS", {}),
                )
                if cache is not None:
                    cache[cache_key] = grouping
            results["conversation_grouping"] = grouping
            results["conversation_scope_ids"] = [
                record.id for record in scoped_emails
            ]
        else:
            results["conversation_grouping"] = {
                "groups": [],
                "unmatched_email_count": 0,
            }
            results["conversation_scope_ids"] = []
        _stage_record(stages, "conversation_detection", "completed")
    except Exception as error:
        _log_stage_failure(email_id, "conversation_detection", error)
        _stage_record(
            stages,
            "conversation_detection",
            "failed",
            "Conversation detection could not be completed.",
        )
    _save_progress(email_id, stages)

    try:
        classification = results.get("classification")
        urgency = results.get("priority_urgency")
        nlp_result = results.get("nlp_extraction")
        recommendation = recommend_routing(
            (
                classification["predicted_category"]
                if classification
                else email.category
            ),
            (
                urgency["predicted_priority"]
                if urgency
                else email.priority
            ),
            urgency["urgency_score"] if urgency else email.urgency_score,
            nlp_result["entities"] if nlp_result else [
                {
                    "entity_type": entity.entity_type,
                    "entity_value": entity.entity_value,
                }
                for entity in email.extracted_entities
            ],
            nlp_result["action_items"] if nlp_result else [],
            _conversation_for_email(
                results.get("conversation_grouping"),
                email_id,
            ),
            category_confidence=(
                classification["confidence"] if classification else
                email.classification_confidence
            ),
            subject=email.subject or "",
            body=email.body or "",
            rules=_routing_rules(),
        )
        results["routing"] = recommendation
        _stage_record(stages, "department_routing", "completed")
    except Exception as error:
        _log_stage_failure(email_id, "department_routing", error)
        _stage_record(
            stages,
            "department_routing",
            "failed",
            "Department routing could not be completed.",
        )
    _save_progress(email_id, stages)

    core_successes = sum(
        stage in results
        for stage in ("classification", "priority_urgency", "nlp_extraction")
    )
    any_stage_failure = any(
        stage["status"] in {"failed", "partial"} for stage in stages.values()
    )
    if core_successes == 0:
        final_status = "Failed"
    elif any_stage_failure:
        final_status = "Partially Completed"
    else:
        final_status = "Completed"

    try:
        _stage_record(stages, "persistence", "completed")
        analysis = EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).one_or_none()
        if analysis is None:
            analysis = EmailAnalysis(email_id=email_id, analysis_kind="unified")
            db.session.add(analysis)
        version_values: list[str] = []

        classification = results.get("classification")
        if classification:
            analysis.predicted_category = classification["predicted_category"]
            analysis.category_confidence = classification["confidence"]
            if classification.get("model_version"):
                version_values.append(classification["model_version"])
            if not _has_manual_correction(email_id, "category"):
                email.category = classification["predicted_category"]
                email.classification_confidence = classification["confidence"]

        urgency = results.get("priority_urgency")
        if urgency:
            analysis.predicted_priority = urgency["predicted_priority"]
            analysis.priority_confidence = urgency["confidence"]
            analysis.urgency_score = urgency["urgency_score"]
            analysis.urgency_reason = serialize_urgency_reason(urgency)
            if urgency.get("model_version"):
                version_values.append(urgency["model_version"])
            if not _has_manual_correction(email_id, "priority"):
                email.priority = urgency["predicted_priority"]
                email.urgency_score = urgency["urgency_score"]

        nlp_result = results.get("nlp_extraction")
        if nlp_result:
            analysis.extracted_action = serialize_action_items(nlp_result)
            if nlp_result.get("model_version"):
                version_values.append(nlp_result["model_version"])
            ExtractedEntity.query.filter_by(email_id=email_id).delete(
                synchronize_session=False
            )
            db.session.add_all(
                ExtractedEntity(
                    email_id=email_id,
                    entity_type=entity["entity_type"],
                    entity_value=entity["entity_value"],
                    start_position=entity.get("start_position"),
                    end_position=entity.get("end_position"),
                    source_text=entity.get("source_text"),
                    extraction_method=entity.get("extraction_method"),
                    confidence=entity.get("confidence"),
                )
                for entity in nlp_result["entities"]
            )

        if version_values:
            analysis.model_version = "; ".join(dict.fromkeys(version_values))
        analysis.analyzed_at = _utcnow()

        grouping = results.get("conversation_grouping")
        scope_ids = results.get("conversation_scope_ids", [])
        if grouping is not None:
            persist_conversations(grouping, scope_ids)
        if "routing" in results:
            save_routing_recommendation(email_id, results["routing"])

        _save_progress(
            email_id,
            stages,
            status=final_status,
            completed_at=_utcnow(),
        )
    except SQLAlchemyError as error:
        db.session.rollback()
        _log_stage_failure(email_id, "persistence", error)
        _stage_record(
            stages,
            "persistence",
            "failed",
            "Analysis results could not be saved.",
        )
        try:
            _save_progress(
                email_id,
                stages,
                status="Failed",
                completed_at=_utcnow(),
            )
        except SQLAlchemyError:
            db.session.rollback()
            logger.exception(
                "Could not save failure state for email intelligence processing",
                extra={"email_id": email_id},
            )
        final_status = "Failed"
    except Exception as error:
        db.session.rollback()
        _log_stage_failure(email_id, "persistence", error)
        _stage_record(
            stages,
            "persistence",
            "failed",
            "Analysis results could not be saved.",
        )
        try:
            _save_progress(
                email_id,
                stages,
                status="Failed",
                completed_at=_utcnow(),
            )
        except SQLAlchemyError:
            db.session.rollback()
            logger.exception(
                "Could not save failure state for email intelligence processing",
                extra={"email_id": email_id},
            )
        final_status = "Failed"

    email = db.session.get(Email, email_id)
    result = {
        "email_id": email_id,
        "processing_status": final_status,
        "skipped": False,
        "error": None,
        "duration_seconds": round(time.perf_counter() - started, 4),
        "analysis": get_email_intelligence(email_id),
    }
    event = (
        "Email intelligence processing completed"
        if final_status == "Completed"
        else "Email intelligence processing partially completed"
        if final_status == "Partially Completed"
        else "Email intelligence processing failed"
    )
    logger.info(
        event,
        extra={
            "email_id": email_id,
            "processing_status": final_status,
            "duration_seconds": result["duration_seconds"],
        },
    )
    return result


def process_email_batch(
    email_ids: Iterable[Email | int],
    *,
    reprocess: bool = False,
) -> dict[str, Any]:
    """Process each item independently and continue after an individual failure."""
    started = time.perf_counter()
    results = []
    cache_token = _BATCH_CONVERSATION_CACHE.set({})
    try:
        for item in email_ids:
            try:
                results.append(process_email(item, reprocess=reprocess))
            except Exception as error:
                db.session.rollback()
                email_id = item.id if isinstance(item, Email) else item
                if isinstance(email_id, int) and not isinstance(email_id, bool):
                    _log_stage_failure(email_id, "processing", error)
                    try:
                        _save_progress(
                            email_id,
                            {
                                "processing": {
                                    "status": "failed",
                                    "error": "Email processing could not be completed.",
                                    "updated_at": _utcnow().isoformat(),
                                }
                            },
                            status="Failed",
                            completed_at=_utcnow(),
                        )
                    except SQLAlchemyError:
                        db.session.rollback()
                        logger.exception(
                            "Could not save batch failure state",
                            extra={"email_id": email_id},
                        )
                results.append(
                    {
                        "email_id": email_id if isinstance(email_id, int) else None,
                        "processing_status": "Failed",
                        "skipped": False,
                        "error": "Email processing could not be completed.",
                        "analysis": None,
                    }
                )
    finally:
        _BATCH_CONVERSATION_CACHE.reset(cache_token)
    summary = {
        "total_emails": len(results),
        "completed": sum(
            item["processing_status"] == "Completed" for item in results
        ),
        "partially_completed": sum(
            item["processing_status"] == "Partially Completed" for item in results
        ),
        "failed": sum(item["processing_status"] == "Failed" for item in results),
        "skipped": sum(item["skipped"] for item in results),
        "duration_seconds": round(time.perf_counter() - started, 4),
        "results": results,
    }
    logger.info(
        "Email intelligence batch finished",
        extra={
            key: value
            for key, value in summary.items()
            if key not in {"results"}
        },
    )
    return summary


def process_pending_emails() -> dict[str, Any]:
    """Process pending emails visible to the current authenticated user."""
    pending = _restrict_visible_emails(
        Email.query.filter_by(processing_status="Pending")
    ).order_by(Email.received_at, Email.id).all()
    return process_email_batch(pending)


__all__ = [
    "PROCESSING_STATUSES",
    "STAGE_NAMES",
    "get_email_intelligence",
    "process_email",
    "process_email_batch",
    "process_pending_emails",
]
