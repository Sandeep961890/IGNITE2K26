"""Dashboard pages and read-only JSON APIs backed by the existing models."""

import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from flask import Blueprint, abort, current_app, jsonify, render_template, request
from flask_login import current_user, login_required
from sqlalchemy import case, func, inspect, literal, or_, true

from ..extensions import db
from ..models import (
    Conversation,
    Email,
    EmailAnalysis,
    ExtractedEntity,
    GmailConnection,
    GmailSyncRun,
    User,
    Workflow,
)
from ..services.nlp_intelligence import parse_action_items
from ..services.routing_service import load_routing_rules, recommend_routing
from ..services.urgency_service import parse_urgency_reason
from ..security import (
    authenticated_json,
    current_user_is_admin,
    email_is_accessible,
    email_is_hr_restricted,
    restrict_hr_conversations,
    restrict_hr_emails,
)
from .routing import department_analytics

dashboard_bp = Blueprint("dashboard", __name__)

CATEGORY_DEPARTMENTS = load_routing_rules()["category_to_department"]
CATEGORIES = tuple(CATEGORY_DEPARTMENTS)
PRIORITIES = ("Critical", "High", "Medium", "Low")
DEPARTMENTS = tuple(dict.fromkeys(CATEGORY_DEPARTMENTS.values()))
PROCESSING_STATUSES = (
    "Pending",
    "Processing",
    "Completed",
    "Partially Completed",
    "Failed",
)

def _table_exists(table_name: str) -> bool:
    return inspect(db.engine).has_table(table_name)


def _empty_dashboard_stats() -> dict[str, int]:
    return {
        "total": 0,
        "processed": 0,
        "completed": 0,
        "partially_completed": 0,
        "failed": 0,
        "processing": 0,
        "high_priority": 0,
        "pending": 0,
        "customer_complaints": 0,
        "emails_requiring_action": 0,
    }


def _latest_workflow_subquery():
    return (
        db.session.query(
            Workflow.email_id.label("email_id"),
            func.max(Workflow.id).label("workflow_id"),
        )
        .group_by(Workflow.email_id)
        .subquery()
    )


def _dashboard_filters(args) -> tuple[dict[str, object] | None, str | None]:
    search = args.get("q", "").strip()[:200]
    category = args.get("category", "").strip()
    priority = args.get("priority", "").strip()
    source = args.get("source", "").strip()
    department = args.get("department", "").strip()
    status = args.get("processing_status", "").strip()
    date_range = args.get("date_range", "all").strip()

    if category and category not in CATEGORIES + ("Unclassified",):
        return None, "Unknown email category filter."
    if priority and priority not in PRIORITIES + ("Unassigned",):
        return None, "Unknown email priority filter."
    if source and source not in {"CSV", "Gmail"}:
        return None, "Unknown email source filter."
    if department and department not in DEPARTMENTS + ("Unassigned",):
        return None, "Unknown department filter."
    if status and status not in PROCESSING_STATUSES:
        return None, "Unknown processing status filter."
    if date_range not in {"all", "7d", "30d", "90d", "custom"}:
        return None, "date_range must be all, 7d, 30d, 90d, or custom."

    start_date = None
    end_date = None
    if date_range == "custom":
        try:
            start_date = date.fromisoformat(args.get("date_from", ""))
            end_date = date.fromisoformat(args.get("date_to", ""))
        except ValueError:
            return None, "Choose valid start and end dates for the custom range."
        if start_date > end_date:
            return None, "The custom start date must not be after the end date."
    elif date_range != "all":
        day_count = int(date_range[:-1])
        end_date = datetime.now(timezone.utc).date()
        start_date = end_date - timedelta(days=day_count - 1)

    return {
        "q": search,
        "category": category,
        "priority": priority,
        "source": source,
        "department": department,
        "processing_status": status,
        "date_range": date_range,
        "date_from": start_date,
        "date_to": end_date,
    }, None


def _dashboard_email_rows_query(
    filters: dict[str, object],
    *,
    apply_date_filter: bool = True,
):
    if _table_exists("workflows"):
        latest_workflows = _latest_workflow_subquery()
        query = (
            db.session.query(
                Email,
                Workflow.assigned_department,
                Workflow.workflow_status,
            )
            .outerjoin(latest_workflows, latest_workflows.c.email_id == Email.id)
            .outerjoin(Workflow, Workflow.id == latest_workflows.c.workflow_id)
        )
    else:
        query = db.session.query(Email, literal(None), literal(None))

    query = restrict_hr_emails(query)
    search = str(filters["q"])
    category = str(filters["category"])
    priority = str(filters["priority"])
    source = str(filters["source"])
    department = str(filters["department"])
    status = str(filters["processing_status"])

    if search:
        term = f"%{search}%"
        query = query.filter(
            or_(
                Email.sender.ilike(term),
                Email.recipient.ilike(term),
                Email.subject.ilike(term),
                Email.body.ilike(term),
            )
        )
    if category == "Unclassified":
        query = query.filter(or_(Email.category.is_(None), Email.category == ""))
    elif category:
        query = query.filter(Email.category == category)
    if priority == "Unassigned":
        query = query.filter(or_(Email.priority.is_(None), Email.priority == ""))
    elif priority:
        query = query.filter(Email.priority == priority)
    if source:
        query = query.filter(Email.source == source)
    if status:
        query = query.filter(Email.processing_status == status)
    if department:
        if department == "Unassigned":
            query = query.filter(
                or_(
                    Workflow.assigned_department.is_(None)
                    if _table_exists("workflows")
                    else literal(True),
                    Workflow.assigned_department == ""
                    if _table_exists("workflows")
                    else literal(True),
                )
            )
        elif _table_exists("workflows"):
            query = query.filter(Workflow.assigned_department == department)
        else:
            query = query.filter(literal(False))

    if apply_date_filter:
        date_from = filters["date_from"]
        date_to = filters["date_to"]
        if isinstance(date_from, date):
            query = query.filter(
                Email.received_at >= datetime.combine(
                    date_from, time.min, tzinfo=timezone.utc
                )
            )
        if isinstance(date_to, date):
            query = query.filter(
                Email.received_at
                < datetime.combine(date_to + timedelta(days=1), time.min, tzinfo=timezone.utc)
            )
    return query


def _latest_action_analysis_subquery():
    return (
        db.session.query(
            EmailAnalysis.email_id.label("email_id"),
            func.max(EmailAnalysis.id).label("analysis_id"),
        )
        .filter(EmailAnalysis.extracted_action.is_not(None))
        .group_by(EmailAnalysis.email_id)
        .subquery()
    )


def _safe_action_json():
    return case(
        (
            func.json_valid(EmailAnalysis.extracted_action) == 1,
            EmailAnalysis.extracted_action,
        ),
        else_='{"action_items":[]}',
    )


def _action_email_query(filters: dict[str, object]):
    query = _dashboard_email_rows_query(filters)
    if not _table_exists("email_analyses"):
        return query.filter(literal(False))
    latest_analysis = _latest_action_analysis_subquery()
    return (
        query.join(latest_analysis, latest_analysis.c.email_id == Email.id)
        .join(EmailAnalysis, EmailAnalysis.id == latest_analysis.c.analysis_id)
        .filter(
            func.json_array_length(
                func.json_extract(_safe_action_json(), "$.action_items")
            )
            > 0
        )
    )


def _dashboard_stats(filters: dict[str, object] | None = None) -> dict[str, int]:
    filters = filters or {
        "q": "",
        "category": "",
        "priority": "",
        "source": "",
        "department": "",
        "processing_status": "",
        "date_range": "all",
        "date_from": None,
        "date_to": None,
    }
    if not _table_exists("emails"):
        return _empty_dashboard_stats()

    query = _dashboard_email_rows_query(filters)
    total, high_priority, complaints = (
        query.with_entities(
            func.count(Email.id),
            func.sum(
                case((Email.priority.in_(("Critical", "High")), 1), else_=0)
            ),
            func.sum(
                case((Email.category == "Customer Complaints", 1), else_=0)
            ),
        ).first()
        or (0, 0, 0)
    )
    status_counts = {
        status: int(count)
        for status, count in query.with_entities(
            Email.processing_status, func.count(Email.id)
        )
        .group_by(Email.processing_status)
        .all()
    }
    completed = status_counts.get("Completed", 0)
    partially_completed = status_counts.get("Partially Completed", 0)
    result = {
        "total": int(total),
        "processed": completed + partially_completed,
        "completed": completed,
        "partially_completed": partially_completed,
        "failed": status_counts.get("Failed", 0),
        "processing": status_counts.get("Processing", 0),
        "high_priority": int(high_priority or 0),
        "pending": status_counts.get("Pending", 0),
        "customer_complaints": int(complaints or 0),
        "emails_requiring_action": (
            _action_email_query(filters).with_entities(func.count(Email.id)).scalar()
            or 0
        ),
    }
    return result


def _gmail_dashboard_status() -> dict[str, object]:
    if (
        not current_user.is_authenticated
        or not _table_exists("gmail_connections")
    ):
        return {
            "authenticated": bool(current_user.is_authenticated),
            "connected": None if not current_user.is_authenticated else False,
            "gmail_address": None,
            "last_sync_at": None,
            "imported_emails": 0,
            "duplicates_skipped": 0,
            "synchronization_status": None,
        }
    connection = GmailConnection.query.filter_by(user_id=current_user.id).one_or_none()
    if connection is None:
        return {
            "authenticated": True,
            "connected": False,
            "gmail_address": None,
            "last_sync_at": None,
            "imported_emails": 0,
            "duplicates_skipped": 0,
            "synchronization_status": None,
        }
    last_run = None
    if _table_exists("gmail_sync_runs"):
        last_run = (
            GmailSyncRun.query.filter_by(connection_id=connection.id)
            .order_by(GmailSyncRun.started_at.desc(), GmailSyncRun.id.desc())
            .first()
        )
    imported_count = Email.query.filter_by(
        source="Gmail",
        gmail_connection_id=connection.id,
    ).count() if _table_exists("emails") else 0
    return {
        "authenticated": True,
        "connected": connection.is_connected,
        "gmail_address": connection.email_address if connection.is_connected else None,
        "last_sync_at": (
            connection.last_sync_at.isoformat() if connection.last_sync_at else None
        ),
        "imported_emails": int(imported_count),
        "duplicates_skipped": last_run.already_existing if last_run else 0,
        "synchronization_status": (
            last_run.synchronization_status if last_run else None
        ),
    }


def _page(template: str, page_title: str, active_nav: str, **context: object):
    return render_template(
        template,
        page_title=page_title,
        active_nav=active_nav,
        current_date=datetime.now().astimezone().strftime("%A, %b %d"),
        search_value=request.args.get("q", ""),
        stats=_dashboard_stats(),
        **context,
    )


def _email_query(search: str, category: str, priority: str, source: str = ""):
    query = restrict_hr_emails(Email.query)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Email.sender.ilike(term),
                Email.recipient.ilike(term),
                Email.subject.ilike(term),
                Email.body.ilike(term),
            )
        )
    if category:
        query = query.filter(Email.category == category)
    if priority:
        query = query.filter(Email.priority == priority)
    if source:
        query = query.filter(Email.source == source)
    return query


def _serialize_email(
    email: Email,
    department: str | None = None,
    workflow_status: str | None = None,
) -> dict[str, object]:
    received_at = email.received_at
    if received_at is not None and received_at.tzinfo is None:
        received_at = received_at.replace(tzinfo=timezone.utc)
    return {
        "id": email.id,
        "sender": email.sender,
        "recipient": email.recipient,
        "subject": email.subject or "(No subject)",
        "category": email.category or "Unclassified",
        "priority": email.priority or "Unassigned",
        "received_at": received_at.isoformat() if received_at else None,
        "status": email.processing_status,
        "processing_status": email.processing_status,
        "source": email.source,
        "urgency_score": email.urgency_score,
        "department": department or "Unassigned",
        "workflow_status": workflow_status or "Not tracked",
    }


def _email_detail_data(email: Email) -> dict[str, object]:
    analysis = None
    pipeline_analysis = None
    urgency_analysis = None
    nlp_analysis = None
    if _table_exists("email_analyses"):
        saved_analyses = (
            EmailAnalysis.query.filter_by(email_id=email.id)
            .order_by(EmailAnalysis.analyzed_at.desc(), EmailAnalysis.id.desc())
            .all()
        )
        analysis = next(
            (saved for saved in saved_analyses if saved.predicted_category),
            None,
        )
        pipeline_analysis = next(
            (saved for saved in saved_analyses if saved.analysis_kind == "unified"),
            None,
        )
        nlp_analysis = next(
            (
                saved
                for saved in saved_analyses
                if saved.extracted_action
                and parse_action_items(saved.extracted_action) is not None
            ),
            None,
        )
        urgency_analysis = next(
            (
                saved
                for saved in saved_analyses
                if saved.predicted_priority is not None
                or saved.urgency_score is not None
            ),
            None,
        )

    workflow = None
    if _table_exists("workflows"):
        workflow = (
            Workflow.query.filter_by(email_id=email.id)
            .filter(Workflow.workflow_status.in_(("Pending", "In Progress")))
            .order_by(Workflow.updated_at.desc(), Workflow.id.desc())
            .first()
        )
        if workflow is None:
            workflow = (
                Workflow.query.filter_by(email_id=email.id)
                .order_by(Workflow.created_at.desc(), Workflow.id.desc())
                .first()
            )

    entities = []
    if _table_exists("extracted_entities"):
        entities = (
            ExtractedEntity.query.filter_by(email_id=email.id)
            .order_by(ExtractedEntity.id.asc())
            .all()
        )

    related_emails = []
    conversation_id = None
    conversation_context = None
    if _table_exists("conversations") and _table_exists("conversation_emails"):
        conversation = (
            restrict_hr_conversations(Conversation.query.join(Conversation.emails))
            .filter(Email.id == email.id)
            .first()
        )
        if conversation is not None:
            conversation_id = conversation.id
            conversation_context = {
                "conversation_id": conversation.id,
                "email_count": len(conversation.emails),
                "conversation_status": conversation.conversation_status,
            }
            related_emails = sorted(
                (member for member in conversation.emails if member.id != email.id),
                key=lambda member: (member.received_at, member.id),
            )

    category = analysis.predicted_category if analysis else email.category
    category_confidence = (
        analysis.category_confidence if analysis else email.classification_confidence
    )
    prediction_priority = (
        urgency_analysis.predicted_priority
        if urgency_analysis and urgency_analysis.predicted_priority
        else email.priority
    )
    prediction_urgency = (
        urgency_analysis.urgency_score
        if urgency_analysis and urgency_analysis.urgency_score is not None
        else email.urgency_score
    )
    extraction_result = (
        parse_action_items(nlp_analysis.extracted_action)
        if nlp_analysis
        else None
    )
    try:
        processing_stages = json.loads(email.processing_stages or "{}")
    except (TypeError, json.JSONDecodeError):
        current_app.logger.warning(
            "Email %s contains malformed processing-stage JSON.",
            email.id,
        )
        processing_stages = {}
    rules_override = current_app.config.get("DEPARTMENT_ROUTING_RULES")
    routing_rules = (
        load_routing_rules(overrides=rules_override)
        if isinstance(rules_override, dict)
        else load_routing_rules(current_app.config.get("ROUTING_RULES_PATH"))
    )
    routing_recommendation = recommend_routing(
        category,
        prediction_priority,
        prediction_urgency,
        [
            {
                "entity_type": entity.entity_type,
                "entity_value": entity.entity_value,
            }
            for entity in entities
        ],
        extraction_result.get("action_items", []) if extraction_result else [],
        conversation_context,
        category_confidence=category_confidence,
        subject=email.subject or "",
        body=email.body or "",
        rules=routing_rules,
    )
    recommended_department = (
        workflow.recommended_department
        if workflow and workflow.recommended_department
        else routing_recommendation["recommended_department"]
    )
    assigned_department = (
        workflow.assigned_department if workflow else recommended_department
    )
    recommended_action = (
        workflow.recommended_action
        if workflow and workflow.recommended_action
        else routing_recommendation["recommended_action"]
    )
    routing_reason = (
        workflow.routing_reason
        if workflow and workflow.routing_reason
        else routing_recommendation["routing_reason"]
    )
    routing_evidence = routing_recommendation["routing_evidence"]
    if workflow and workflow.routing_evidence:
        try:
            persisted_evidence = json.loads(workflow.routing_evidence)
            if isinstance(persisted_evidence, list):
                routing_evidence = persisted_evidence
        except json.JSONDecodeError:
            current_app.logger.warning(
                "Workflow %s contains malformed routing evidence JSON.",
                workflow.id,
            )
    department_basis = (
        "Manual workflow assignment"
        if workflow and workflow.is_manually_overridden
        else "Category-led routing recommendation"
    )
    return {
        "email": email,
        "analysis": analysis,
        "pipeline_analysis": pipeline_analysis,
        "processing_stages": processing_stages,
        "nlp_analysis": nlp_analysis,
        "nlp_result": extraction_result,
        "urgency_analysis": urgency_analysis,
        "urgency_result": (
            parse_urgency_reason(urgency_analysis.urgency_reason)
            if urgency_analysis
            else None
        ),
        "workflow": workflow,
        "entities": entities,
        "related_emails": related_emails,
        "conversation_id": conversation_id,
        "recommended_department": recommended_department,
        "assigned_department": assigned_department,
        "recommended_action": recommended_action,
        "routing_reason": routing_reason,
        "routing_evidence": routing_evidence,
        "routing_recommendation": routing_recommendation,
        "routing_departments": tuple(
            dict.fromkeys(routing_rules["category_to_department"].values())
        ),
        "department_basis": department_basis,
        "can_manage_workflows": current_user_is_admin(),
        "workflow_users": (
            User.query.filter_by(is_active=True).order_by(User.username).all()
            if current_user_is_admin() and _table_exists("users")
            else []
        ),
        "analysis_pending": email.processing_status in {"Pending", "Processing"},
    }


def _analytics_data(filters: dict[str, object]) -> dict[str, object]:
    categories = {label: 0 for label in CATEGORIES}
    priorities = {label: 0 for label in PRIORITIES}
    departments = {label: 0 for label in DEPARTMENTS}

    if not _table_exists("emails"):
        return {
            "categories": [{"label": label, "count": 0} for label in categories],
            "priorities": [{"label": label, "count": 0} for label in priorities],
            "departments": [{"label": label, "count": 0} for label in departments],
            "processing_statuses": [
                {"label": label, "count": 0} for label in PROCESSING_STATUSES
            ],
            "trend": [],
        }

    query = _dashboard_email_rows_query(filters)
    for category, count in query.with_entities(
        Email.category, func.count(Email.id)
    ).group_by(Email.category).all():
        if category in categories:
            categories[category] = int(count)
    for priority, count in query.with_entities(
        Email.priority, func.count(Email.id)
    ).group_by(Email.priority).all():
        if priority in priorities:
            priorities[priority] = int(count)

    if _table_exists("workflows"):
        for department, count in query.with_entities(
            Workflow.assigned_department, func.count(Email.id)
        ).group_by(Workflow.assigned_department).all():
            if department in departments:
                departments[department] = int(count)

    today = datetime.now(timezone.utc).date()
    trend_start = filters["date_from"]
    trend_end = filters["date_to"]
    if not isinstance(trend_start, date):
        trend_start = today - timedelta(days=29)
    if not isinstance(trend_end, date):
        trend_end = today

    trend_filters = dict(filters)
    trend_filters["date_from"] = trend_start
    trend_filters["date_to"] = trend_end
    received_counts: dict[str, int] = {}
    received_query = _dashboard_email_rows_query(trend_filters)
    for day, count in received_query.with_entities(
        func.date(Email.received_at), func.count(Email.id)
    ).group_by(func.date(Email.received_at)).all():
        if day:
            received_counts[str(day)] = int(count)

    processed_query = _dashboard_email_rows_query(
        filters, apply_date_filter=False
    ).filter(
        Email.processing_status.in_(("Completed", "Partially Completed")),
        Email.processing_completed_at
        >= datetime.combine(trend_start, time.min, tzinfo=timezone.utc),
        Email.processing_completed_at
        < datetime.combine(
            trend_end + timedelta(days=1), time.min, tzinfo=timezone.utc
        ),
    )
    processed_counts: dict[str, int] = {}
    for day, count in processed_query.with_entities(
        func.date(Email.processing_completed_at), func.count(Email.id)
    ).group_by(func.date(Email.processing_completed_at)).all():
        if day:
            processed_counts[str(day)] = int(count)

    day_count = (trend_end - trend_start).days + 1
    if day_count <= 366:
        days = [
            trend_start + timedelta(days=offset)
            for offset in range(day_count)
        ]
    else:
        days = sorted(
            {
                date.fromisoformat(value)
                for value in (*received_counts, *processed_counts)
            }
        )

    processing_counts = {
        status: int(count)
        for status, count in query.with_entities(
            Email.processing_status, func.count(Email.id)
        ).group_by(Email.processing_status).all()
    }
    return {
        "categories": [
            {"label": label, "count": count}
            for label, count in categories.items()
        ],
        "priorities": [
            {"label": label, "count": count}
            for label, count in priorities.items()
        ],
        "departments": [
            {"label": label, "count": count}
            for label, count in departments.items()
        ],
        "processing_statuses": [
            {"label": label, "count": processing_counts.get(label, 0)}
            for label in PROCESSING_STATUSES
        ],
        "trend": [
            {
                "date": day.isoformat(),
                "received": received_counts.get(day.isoformat(), 0),
                "processed": processed_counts.get(day.isoformat(), 0),
            }
            for day in days
        ],
    }


@dashboard_bp.get("/")
def overview():
    filters = {
        "q": "",
        "category": "",
        "priority": "",
        "source": "",
        "department": "",
        "processing_status": "",
        "date_range": "all",
        "date_from": None,
        "date_to": None,
    }
    recent_emails = (
        [
            _serialize_email(email, department, workflow_status)
            for email, department, workflow_status in _dashboard_email_rows_query(
                filters
            )
            .order_by(Email.received_at.desc(), Email.id.desc())
            .limit(8)
            .all()
        ]
        if _table_exists("emails")
        else []
    )
    return _page(
        "dashboard.html",
        "Overview",
        "overview",
        recent_emails=recent_emails,
        categories=CATEGORIES,
        priorities=PRIORITIES,
        departments=DEPARTMENTS,
        charts_enabled=True,
    )


@dashboard_bp.get("/inbox")
def inbox():
    search = request.args.get("q", "").strip()[:200]
    category = request.args.get("category", "").strip()
    priority = request.args.get("priority", "").strip()
    source = request.args.get("source", "").strip()
    if category and category not in CATEGORIES:
        abort(400, description="Unknown email category filter.")
    if priority and priority not in PRIORITIES:
        abort(400, description="Unknown email priority filter.")
    if source and source not in {"CSV", "Gmail"}:
        abort(400, description="Unknown email source filter.")
    try:
        page_number = max(1, int(request.args.get("page", "1")))
    except ValueError:
        abort(400, description="Page must be a positive integer.")

    pagination = None
    emails: list[Email] = []
    selected_email = None
    if _table_exists("emails"):
        pagination = (
            _email_query(search, category, priority, source)
            .order_by(Email.received_at.desc(), Email.id.desc())
            .paginate(page=page_number, per_page=25, error_out=False)
        )
        emails = pagination.items
        requested_id = request.args.get("email", type=int)
        selected_email = next(
            (item for item in emails if item.id == requested_id),
            emails[0] if emails else None,
        )

    selected_detail = (
        _email_detail_data(selected_email) if selected_email is not None else None
    )
    return _page(
        "inbox.html",
        "Email Inbox",
        "inbox",
        emails=emails,
        selected_detail=selected_detail,
        pagination=pagination,
        categories=CATEGORIES,
        priorities=PRIORITIES,
        active_category=category,
        active_priority=priority,
        active_search=search,
        active_source=source,
    )


@dashboard_bp.get("/emails/<int:email_id>")
def email_detail(email_id: int):
    if not _table_exists("emails"):
        abort(404)
    email = db.session.get(Email, email_id)
    if email is None:
        abort(404)
    if not email_is_accessible(email):
        abort(404)
    if email_is_hr_restricted(email) and not current_user_is_admin():
        abort(404)
    priority_model_path = current_app.config.get("PRIORITY_MODEL_PATH")
    if priority_model_path is None:
        priority_model_path = (
            Path(current_app.root_path).parent
            / "trained_models"
            / "email_priority_classifier.joblib"
        )
    return _page(
        "email_detail.html",
        "Email Details",
        "inbox",
        priority_model_ready=Path(priority_model_path).is_file(),
        **_email_detail_data(email),
    )


@dashboard_bp.get("/classification")
def classification():
    analysis_count = (
        restrict_hr_emails(
            EmailAnalysis.query.join(Email, Email.id == EmailAnalysis.email_id)
        ).count()
        if _table_exists("email_analyses")
        else 0
    )
    model_path = current_app.config.get("CLASSIFICATION_MODEL_PATH")
    if model_path is None:
        model_path = (
            Path(current_app.root_path).parent
            / "trained_models"
            / "email_classifier.joblib"
        )
    return _page(
        "classification.html",
        "AI Classification",
        "classification",
        analysis_count=analysis_count,
        model_ready=Path(model_path).is_file(),
    )


@dashboard_bp.get("/priority")
def priority_management():
    emails = (
        restrict_hr_emails(
            Email.query.filter(Email.priority.in_(("Critical", "High")))
        )
        .order_by(Email.received_at.desc(), Email.id.desc())
        .limit(50)
        .all()
        if _table_exists("emails")
        else []
    )
    return _page(
        "priority.html",
        "Priority Management",
        "priority",
        emails=emails,
    )


@dashboard_bp.get("/routing")
def department_routing():
    rules_override = current_app.config.get("DEPARTMENT_ROUTING_RULES")
    rules = (
        load_routing_rules(overrides=rules_override)
        if isinstance(rules_override, dict)
        else load_routing_rules(current_app.config.get("ROUTING_RULES_PATH"))
    )
    departments = department_analytics(rules)
    requested_department = request.args.get("department", "").strip()
    configured_departments = set(rules["category_to_department"].values())
    if requested_department and requested_department not in (
        configured_departments | {"Unassigned"}
    ):
        abort(400, description="Unknown department filter.")

    try:
        page_number = max(1, int(request.args.get("page", "1")))
    except ValueError:
        abort(400, description="Page must be a positive integer.")
    workflow_pagination = None
    workflows = []
    if _table_exists("workflows"):
        workflow_query = restrict_hr_emails(
            Workflow.query.join(Workflow.email).filter(
                Workflow.workflow_status.in_(("Pending", "In Progress"))
            )
        )
        if requested_department:
            workflow_query = (
                workflow_query.filter(Workflow.assigned_department.is_(None))
                if requested_department == "Unassigned"
                else workflow_query.filter(
                    Workflow.assigned_department == requested_department
                )
            )
        workflow_pagination = (
            workflow_query.order_by(
                Workflow.updated_at.desc(), Workflow.id.desc()
            )
            .paginate(page=page_number, per_page=25, error_out=False)
        )
        workflows = workflow_pagination.items
    return _page(
        "routing.html",
        "Department Routing",
        "routing",
        departments=departments,
        workflows=workflows,
        workflow_pagination=workflow_pagination,
        department_filter=requested_department,
        workflow_users=(
            User.query.filter_by(is_active=True).order_by(User.username).all()
            if current_user_is_admin() and _table_exists("users")
            else []
        ),
        can_manage_workflows=current_user_is_admin(),
    )


@dashboard_bp.get("/analytics")
def analytics():
    return _page(
        "analytics.html",
        "Analytics",
        "analytics",
        categories=CATEGORIES,
        priorities=PRIORITIES,
        departments=DEPARTMENTS,
        charts_enabled=True,
    )


@dashboard_bp.get("/actions")
@login_required
def action_items_page():
    return _page(
        "action_items.html",
        "Action Items",
        "actions",
        categories=CATEGORIES,
        priorities=PRIORITIES,
        departments=DEPARTMENTS,
    )


@dashboard_bp.get("/settings")
def settings():
    database_uri = current_app.config["SQLALCHEMY_DATABASE_URI"]
    database_email_count = Email.query.count() if _table_exists("emails") else 0
    database_analysis_count = (
        EmailAnalysis.query.count() if _table_exists("email_analyses") else 0
    )
    return _page(
        "settings.html",
        "Settings",
        "gmail" if request.args.get("section") == "gmail" else "settings",
        database_type="SQLite" if database_uri.startswith("sqlite:") else "Database",
        database_email_count=database_email_count,
        database_analysis_count=database_analysis_count,
        gmail_status=_gmail_dashboard_status(),
    )


def _action_items_query(filters: dict[str, object]):
    if not _table_exists("email_analyses"):
        return None

    latest_analysis = _latest_action_analysis_subquery()
    action_rows = func.json_each(
        _safe_action_json(), "$.action_items"
    ).table_valued("key", "value").alias("action_item")
    query = (
        _dashboard_email_rows_query(filters)
        .join(latest_analysis, latest_analysis.c.email_id == Email.id)
        .join(EmailAnalysis, EmailAnalysis.id == latest_analysis.c.analysis_id)
        .join(action_rows, true())
    )
    department_column = (
        Workflow.assigned_department
        if _table_exists("workflows")
        else literal(None)
    )
    workflow_status_column = (
        Workflow.workflow_status
        if _table_exists("workflows")
        else literal(None)
    )
    return query.with_entities(
        Email,
        department_column,
        workflow_status_column,
        EmailAnalysis.analyzed_at,
        action_rows.c.value,
    )


@dashboard_bp.get("/api/dashboard/stats")
@authenticated_json
def dashboard_stats_api():
    filters, error = _dashboard_filters(request.args)
    if error:
        return jsonify(error=error), 400
    return jsonify(
        **_dashboard_stats(filters),
        gmail_connection=_gmail_dashboard_status(),
    )


@dashboard_bp.get("/api/analytics")
@authenticated_json
def analytics_api():
    mode = request.args.get("mode", "database")
    if mode != "database":
        return jsonify(error="Only database-backed analytics are available."), 400
    filters, error = _dashboard_filters(request.args)
    if error:
        return jsonify(error=error), 400
    data = _analytics_data(filters)
    return jsonify(
        mode="database",
        is_sample=False,
        notice=(
            "Charts show stored database records for the selected filters. "
            "Unassigned workflows are not included in department totals."
        ),
        **data,
    )


@dashboard_bp.get("/api/emails")
@authenticated_json
def emails_api():
    filters, error = _dashboard_filters(request.args)
    if error:
        return jsonify(error=error), 400
    try:
        page_number = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "8"))
    except ValueError:
        return jsonify(error="page and per_page must be integers."), 400
    if page_number < 1 or not 1 <= per_page <= 50:
        return jsonify(error="page must be positive and per_page must be 1–50."), 400
    sort = request.args.get("sort", "received_at").strip()
    direction = request.args.get("order", "desc").strip().lower()
    if sort not in {"received_at", "sender", "subject", "category", "priority"}:
        return jsonify(error="Unknown email sort field."), 400
    if direction not in {"asc", "desc"}:
        return jsonify(error="order must be asc or desc."), 400

    if not _table_exists("emails"):
        return jsonify(emails=[], page=page_number, pages=0, per_page=per_page, total=0)

    sort_columns = {
        "received_at": Email.received_at,
        "sender": Email.sender,
        "subject": Email.subject,
        "category": Email.category,
        "priority": case(
            (Email.priority == "Critical", 4),
            (Email.priority == "High", 3),
            (Email.priority == "Medium", 2),
            (Email.priority == "Low", 1),
            else_=0,
        ),
    }
    sort_column = sort_columns[sort]
    sort_column = sort_column.asc() if direction == "asc" else sort_column.desc()
    pagination = _dashboard_email_rows_query(filters).order_by(
        sort_column, Email.id.desc()
    ).paginate(page=page_number, per_page=per_page, error_out=False)
    return jsonify(
        emails=[
            _serialize_email(email, department, workflow_status)
            for email, department, workflow_status in pagination.items
        ],
        page=pagination.page,
        pages=pagination.pages,
        per_page=pagination.per_page,
        total=pagination.total,
    )


@dashboard_bp.get("/api/dashboard/urgent-emails")
@authenticated_json
def urgent_emails_api():
    filters, error = _dashboard_filters(request.args)
    if error:
        return jsonify(error=error), 400
    if not _table_exists("emails"):
        return jsonify(emails=[])
    urgency_order = case(
        (Email.priority == "Critical", 2),
        (Email.priority == "High", 1),
        else_=0,
    )
    rows = (
        _dashboard_email_rows_query(filters)
        .filter(Email.priority.in_(("Critical", "High")))
        .order_by(
            urgency_order.desc(),
            Email.urgency_score.is_(None),
            Email.urgency_score.desc(),
            Email.received_at.desc(),
            Email.id.desc(),
        )
        .limit(8)
        .all()
    )
    return jsonify(
        emails=[
            _serialize_email(email, department, workflow_status)
            for email, department, workflow_status in rows
        ]
    )


@dashboard_bp.get("/api/dashboard/action-items")
@authenticated_json
def action_items_api():
    filters, error = _dashboard_filters(request.args)
    if error:
        return jsonify(error=error), 400
    try:
        page_number = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "10"))
    except ValueError:
        return jsonify(error="page and per_page must be integers."), 400
    if page_number < 1 or not 1 <= per_page <= 50:
        return jsonify(error="page must be positive and per_page must be 1–50."), 400

    query = _action_items_query(filters) if _table_exists("emails") else None
    if query is None:
        return jsonify(action_items=[], page=page_number, pages=0, total=0)
    pagination = query.order_by(
        Email.received_at.desc(),
        Email.id.desc(),
        EmailAnalysis.analyzed_at.desc(),
    ).paginate(page=page_number, per_page=per_page, error_out=False)

    action_items = []
    for email, department, workflow_status, analyzed_at, action_json in pagination.items:
        if isinstance(action_json, dict):
            action = action_json
        else:
            try:
                action = json.loads(action_json)
            except (TypeError, json.JSONDecodeError):
                current_app.logger.warning(
                    "Skipping malformed action item for email %s.",
                    email.id,
                )
                continue
        if not isinstance(action, dict):
            continue
        deadline = action.get("deadline")
        action_items.append(
            {
                "email_id": email.id,
                "subject": email.subject or "(No subject)",
                "sender": email.sender,
                "received_at": email.received_at.isoformat() if email.received_at else None,
                "action_text": action.get("action_text"),
                "action_type": action.get("action_type"),
                "responsible_person": action.get("responsible_person"),
                "deadline": deadline if isinstance(deadline, dict) else None,
                "department": department or "Unassigned",
                "workflow_status": workflow_status or "Not tracked",
                "analyzed_at": analyzed_at.isoformat() if analyzed_at else None,
            }
        )
    return jsonify(
        action_items=action_items,
        page=pagination.page,
        pages=pagination.pages,
        per_page=pagination.per_page,
        total=pagination.total,
    )
