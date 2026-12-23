"""Tests for the unified email-intelligence pipeline and its APIs."""

from collections.abc import Iterator
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from flask import Flask
from sqlalchemy.exc import IntegrityError

from app import create_app
from app.extensions import db
from app.models import (
    Email,
    EmailAnalysis,
    EmailCorrection,
    ExtractedEntity,
    GmailConnection,
    User,
    Workflow,
)
from app.services import email_intelligence_pipeline as pipeline


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "pipeline-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "WTF_CSRF_ENABLED": False,
        }
    )
    with application.app_context():
        db.create_all()
        yield application
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app: Flask):
    return app.test_client()


def _email(
    subject: str = "Invoice INV-1042 needs approval",
    body: str = "Please review the invoice and pay $125.00 by tomorrow.",
    **overrides: object,
) -> Email:
    values: dict[str, object] = {
        "sender": "alex@example.com",
        "recipient": "finance@example.com",
        "subject": subject,
        "body": body,
        "received_at": datetime(2026, 1, 15, tzinfo=timezone.utc),
        "source": "CSV",
    }
    values.update(overrides)
    return Email(**values)


def _save_emails(*emails: Email) -> list[int]:
    db.session.add_all(emails)
    db.session.commit()
    return [email.id for email in emails]


def _successful_nlp_result() -> dict[str, object]:
    return {
        "entities": [
            {
                "entity_type": "Person",
                "entity_value": "Alex",
                "start_position": 0,
                "end_position": 4,
                "source_text": "Alex",
                "extraction_method": "regex",
                "confidence": None,
            },
            {
                "entity_type": "Money",
                "entity_value": "$125.00",
                "start_position": 5,
                "end_position": 12,
                "source_text": "$125.00",
                "extraction_method": "regex",
                "confidence": None,
            },
            {
                "entity_type": "Ticket ID",
                "entity_value": "TKT-38",
                "start_position": 13,
                "end_position": 19,
                "source_text": "TKT-38",
                "extraction_method": "regex",
                "confidence": None,
            },
        ],
        "action_items": [
            {
                "action_type": "Approval",
                "action_text": "Please approve the invoice",
                "responsible_person": None,
                "deadline": None,
            }
        ],
        "deadlines": [],
        "processing_status": "success",
        "warnings": [],
        "model_version": "test-nlp-1",
    }


def _enable_successful_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    classification = {
        "predicted_category": "Billing and Payments",
        "confidence": 0.93,
        "model_version": "test-classifier-1",
    }
    urgency = {
        "predicted_priority": "High",
        "confidence": 0.82,
        "urgency_score": 74.0,
        "explanation": "A deadline and payment request were detected.",
        "urgency_indicators": [],
        "needs_human_review": False,
        "ml_predicted_priority": "High",
        "scoring_method": "test",
        "model_version": "test-urgency-1",
    }
    monkeypatch.setattr(
        pipeline,
        "_classification_service",
        lambda: SimpleNamespace(predict=lambda *_: classification),
    )
    monkeypatch.setattr(
        pipeline,
        "_urgency_service",
        lambda: SimpleNamespace(predict=lambda *_: urgency),
    )
    monkeypatch.setattr(
        pipeline,
        "extract_email_intelligence",
        lambda *_: _successful_nlp_result(),
    )


def _login(client, username: str, password: str) -> None:
    response = client.post(
        "/login",
        data={"username": username, "password": password},
    )
    assert response.status_code == 302


def test_pipeline_persists_one_complete_unified_result(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    with app.app_context():
        email_id = _save_emails(_email())[0]

        result = pipeline.process_email(email_id)

        email = db.session.get(Email, email_id)
        analyses = EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).all()
        assert result["processing_status"] == "Completed"
        assert email.processing_status == "Completed"
        assert len(analyses) == 1
        assert analyses[0].predicted_category == "Billing and Payments"
        assert analyses[0].priority_confidence == 0.82
        assert len(email.extracted_entities) == 3
        assert Workflow.query.filter_by(email_id=email_id).count() == 1
        assert result["analysis"]["people"] == ["Alex"]
        assert result["analysis"]["financial_values"] == ["$125.00"]
        assert result["analysis"]["identifiers"] == ["TKT-38"]
        assert result["analysis"]["action_items"][0]["action_type"] == "Approval"
        assert result["analysis"]["recommended_department"] == "Finance"


@pytest.mark.parametrize(
    ("failed_stage", "expected_field"),
    [
        ("classification", "predicted_category"),
        ("priority_urgency", "predicted_priority"),
        ("nlp_extraction", "entities"),
    ],
)
def test_pipeline_isolates_core_stage_failures(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
    failed_stage: str,
    expected_field: str,
) -> None:
    _enable_successful_modules(monkeypatch)
    if failed_stage == "classification":
        monkeypatch.setattr(
            pipeline,
            "_classification_service",
            lambda: SimpleNamespace(
                predict=lambda *_: (_ for _ in ()).throw(RuntimeError("failed"))
            ),
        )
    elif failed_stage == "priority_urgency":
        monkeypatch.setattr(
            pipeline,
            "_urgency_service",
            lambda: SimpleNamespace(
                predict=lambda *_: (_ for _ in ()).throw(RuntimeError("failed"))
            ),
        )
    else:
        monkeypatch.setattr(
            pipeline,
            "extract_email_intelligence",
            lambda *_: (_ for _ in ()).throw(RuntimeError("failed")),
        )

    with app.app_context():
        email_id = _save_emails(_email())[0]
        result = pipeline.process_email(email_id)

        analysis = EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).one()
        assert result["processing_status"] == "Partially Completed"
        if expected_field == "predicted_category":
            assert analysis.predicted_category is None
        if expected_field == "predicted_priority":
            assert analysis.predicted_priority is None
        if expected_field == "entities":
            assert not ExtractedEntity.query.filter_by(email_id=email_id).count()
        assert result["analysis"]["processing_stages"][failed_stage]["status"] == "failed"


@pytest.mark.parametrize(
    ("failed_stage", "target"),
    [
        ("conversation_detection", "group_conversations"),
        ("department_routing", "recommend_routing"),
    ],
)
def test_pipeline_continues_after_optional_stage_failure(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
    failed_stage: str,
    target: str,
) -> None:
    _enable_successful_modules(monkeypatch)
    monkeypatch.setattr(
        pipeline,
        target,
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("failed")),
    )

    with app.app_context():
        email_id = _save_emails(_email())[0]
        result = pipeline.process_email(email_id)

        assert result["processing_status"] == "Partially Completed"
        assert result["analysis"]["processing_stages"][failed_stage]["status"] == "failed"
        assert EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).one().predicted_category == "Billing and Payments"


@pytest.mark.parametrize(
    ("email", "message"),
    [
        (_email(sender=""), "A sender address is required."),
        (_email(subject="", body=""), "A non-empty subject or body is required."),
    ],
)
def test_invalid_email_is_marked_failed_without_running_models(
    app: Flask,
    email: Email,
    message: str,
) -> None:
    with app.app_context():
        email_id = _save_emails(email)[0]

        result = pipeline.process_email(email_id)

        assert result["processing_status"] == "Failed"
        assert result["error"] == message
        assert EmailAnalysis.query.filter_by(email_id=email_id).count() == 0


def test_malformed_received_date_is_rejected_before_processing(app: Flask) -> None:
    with app.app_context():
        email = _email()
        email.received_at = "not-a-date"

        assert pipeline._validate_email(email) == "The received date is invalid."


def test_inflight_email_cannot_be_claimed_twice(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    with app.app_context():
        email = _email(processing_status="Processing")
        email_id = _save_emails(email)[0]

        result = pipeline.process_email(email_id, reprocess=True)

        assert result["skipped"] is True
        assert result["processing_status"] == "Processing"
        assert EmailAnalysis.query.filter_by(email_id=email_id).count() == 0


def test_repeated_processing_is_idempotent_and_explicitly_reprocessable(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    with app.app_context():
        email_id = _save_emails(_email())[0]
        first = pipeline.process_email(email_id)
        analysis_id = EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).one().id
        second = pipeline.process_email(email_id)
        third = pipeline.process_email(email_id, reprocess=True)

        assert first["processing_status"] == "Completed"
        assert second["skipped"] is True
        assert third["processing_status"] == "Completed"
        assert EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).count() == 1
        assert EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).one().id == analysis_id
        assert ExtractedEntity.query.filter_by(email_id=email_id).count() == 3


def test_batch_processing_continues_after_individual_failures(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    with app.app_context():
        valid_id, invalid_id = _save_emails(
            _email(),
            _email(sender=""),
        )

        summary = pipeline.process_email_batch([valid_id, invalid_id, 99999])

        assert summary["total_emails"] == 3
        assert summary["completed"] == 1
        assert summary["failed"] == 2
        assert summary["skipped"] == 0
        assert EmailAnalysis.query.filter_by(
            email_id=valid_id,
            analysis_kind="unified",
        ).count() == 1


def test_batch_reuses_conversation_groups_for_unchanged_scope(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    original_group_conversations = pipeline.group_conversations
    conversation_scopes: list[tuple[int, ...]] = []

    def track_conversation_scope(emails, thresholds):
        conversation_scopes.append(tuple(email.id for email in emails))
        return original_group_conversations(emails, thresholds)

    monkeypatch.setattr(
        pipeline,
        "group_conversations",
        track_conversation_scope,
    )
    with app.app_context():
        first_id, second_id = _save_emails(
            _email(subject="First sample email"),
            _email(subject="Second sample email"),
        )

        summary = pipeline.process_email_batch([first_id, second_id])

        assert summary["completed"] == 2
        assert conversation_scopes == [(first_id, second_id)]


def test_batch_conversation_cache_respects_hr_visibility(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "_classification_service",
        lambda: SimpleNamespace(
            predict=lambda subject, *_: {
                "predicted_category": (
                    "Human Resources"
                    if subject.startswith("HR sample")
                    else "Billing and Payments"
                ),
                "confidence": 0.91,
                "model_version": "test-classifier",
            }
        ),
    )
    original_group_conversations = pipeline.group_conversations
    conversation_scopes: list[tuple[int, ...]] = []

    def track_conversation_scope(emails, thresholds):
        conversation_scopes.append(tuple(email.id for email in emails))
        return original_group_conversations(emails, thresholds)

    monkeypatch.setattr(
        pipeline,
        "group_conversations",
        track_conversation_scope,
    )
    with app.app_context():
        first_id, second_id = _save_emails(
            _email(subject="HR sample email"),
            _email(subject="Ordinary sample email"),
        )

        summary = pipeline.process_email_batch([first_id, second_id])

        assert summary["completed"] == 2
        assert conversation_scopes == [(first_id, second_id), (second_id,)]


def test_failed_persistence_rolls_back_analysis_entities_and_workflow(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)

    def fail_persistence(*_args, **_kwargs):
        raise IntegrityError("forced rollback", {}, RuntimeError("constraint"))

    monkeypatch.setattr(pipeline, "persist_conversations", fail_persistence)
    with app.app_context():
        email = _email()
        email_id = _save_emails(email)[0]

        result = pipeline.process_email(email_id)

        db.session.refresh(email)
        assert result["processing_status"] == "Failed"
        assert email.processing_status == "Failed"
        assert EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).count() == 0
        assert ExtractedEntity.query.filter_by(email_id=email_id).count() == 0
        assert Workflow.query.filter_by(email_id=email_id).count() == 0
        assert email.category is None


def test_manual_category_and_priority_corrections_are_preserved(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    with app.app_context():
        email = _email(category="Manual Billing", priority="Low")
        db.session.add(email)
        db.session.flush()
        db.session.add(
            EmailCorrection(
                email_id=email.id,
                original_category="General Inquiry",
                corrected_category="Manual Billing",
                original_priority="Medium",
                corrected_priority="Low",
                correction_reason="Reviewed by an operator.",
            )
        )
        db.session.commit()
        email_id = email.id

        result = pipeline.process_email(email_id)

        stored = db.session.get(Email, email_id)
        analysis = EmailAnalysis.query.filter_by(
            email_id=email_id,
            analysis_kind="unified",
        ).one()
        assert stored.category == "Manual Billing"
        assert stored.priority == "Low"
        assert analysis.predicted_category == "Billing and Payments"
        assert analysis.predicted_priority == "High"
        assert result["processing_status"] == "Completed"


def test_api_requires_authentication_and_returns_real_pipeline_results(
    app: Flask,
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    with app.app_context():
        user = User(username="pipeline-user", email="pipeline@example.com")
        user.set_password("valid test password")
        email_id = _save_emails(_email())[0]
        db.session.add(user)
        db.session.commit()
        username = user.username

    assert client.get(f"/api/intelligence/status/{email_id}").status_code == 401
    _login(client, username, "valid test password")

    processed = client.post(
        f"/api/intelligence/process/{email_id}",
        json={},
    )
    assert processed.status_code == 200
    assert processed.get_json()["processing_status"] == "Completed"
    assert client.get(f"/api/intelligence/status/{email_id}").get_json()[
        "processing_status"
    ] == "Completed"
    result = client.get(f"/api/intelligence/result/{email_id}")
    assert result.status_code == 200
    assert result.get_json()["predicted_category"] == "Billing and Payments"
    assert client.post("/api/intelligence/process-batch", json={"email_ids": []}).status_code == 400
    assert client.get("/api/intelligence/summary").get_json()["completed_analyses"] == 1


def test_api_hides_another_users_gmail_record(
    app: Flask,
    client,
) -> None:
    with app.app_context():
        owner = User(username="gmail-owner", email="owner@example.com")
        owner.set_password("owner password")
        other = User(username="gmail-other", email="other@example.com")
        other.set_password("other password")
        db.session.add_all([owner, other])
        db.session.flush()
        connection = GmailConnection(user_id=owner.id, email_address="owner@gmail.com")
        db.session.add(connection)
        db.session.flush()
        email = _email(
            source="Gmail",
            gmail_connection_id=connection.id,
            external_email_id="gmail-message-1",
        )
        db.session.add(email)
        db.session.commit()
        email_id = email.id
        other_username = other.username

    _login(client, other_username, "other password")

    assert client.get(f"/api/intelligence/status/{email_id}").status_code == 404
    assert client.get(f"/api/intelligence/result/{email_id}").status_code == 404
    assert client.post(
        f"/api/intelligence/process/{email_id}",
        json={},
    ).status_code == 404


def test_api_does_not_return_newly_classified_hr_results_to_non_admins(
    app: Flask,
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_successful_modules(monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "_classification_service",
        lambda: SimpleNamespace(
            predict=lambda *_: {
                "predicted_category": "Human Resources",
                "confidence": 0.91,
                "model_version": "test-classifier-hr",
            }
        ),
    )
    with app.app_context():
        user = User(username="non-admin", email="non-admin@example.com")
        user.set_password("non-admin password")
        email_id = _save_emails(_email())[0]
        db.session.add(user)
        db.session.commit()
        username = user.username
    _login(client, username, "non-admin password")

    response = client.post(
        f"/api/intelligence/process/{email_id}",
        json={},
    )

    assert response.status_code == 404
    assert "predicted_category" not in response.get_json()


def test_dashboard_analytics_use_stored_processing_and_workflow_data(
    app: Flask,
    client,
) -> None:
    with app.app_context():
        emails = [
            _email(processing_status="Completed", category="Billing and Payments", priority="High"),
            _email(processing_status="Partially Completed", category="Technical Support", priority="Medium"),
            _email(processing_status="Failed", category=None, priority=None),
            _email(processing_status="Pending", category="Sales and Marketing", priority="Low"),
        ]
        db.session.add_all(emails)
        db.session.flush()
        db.session.add(
            Workflow(
                email_id=emails[0].id,
                assigned_department="Finance",
                recommended_department="Finance",
                recommended_action="Review the invoice.",
            )
        )
        user = User(username="analytics-user", email="analytics@example.com")
        user.set_password("analytics password")
        db.session.add(user)
        db.session.commit()
        user_name = user.username

    _login(client, user_name, "analytics password")
    stats = client.get("/api/dashboard/stats").get_json()
    assert stats["total"] == 4
    assert stats["processed"] == 2
    assert stats["completed"] == 1
    assert stats["partially_completed"] == 1
    assert stats["failed"] == 1
    assert stats["pending"] == 1

    analytics = client.get("/api/analytics").get_json()
    assert sum(item["count"] for item in analytics["categories"]) == 3
    assert sum(item["count"] for item in analytics["priorities"]) == 3
    assert next(
        item["count"]
        for item in analytics["departments"]
        if item["label"] == "Finance"
    ) == 1
    assert len(analytics["departments"]) == 7

    summary = client.get("/api/intelligence/summary").get_json()
    assert summary["completed_analyses"] == 1
    assert summary["partially_completed_analyses"] == 1
    assert summary["failed_analyses"] == 1
    assert summary["pending_emails"] == 1


def test_actual_saved_models_process_sample_and_batch(
    app: Flask,
) -> None:
    with app.app_context():
        ids = _save_emails(
            _email(),
            _email(
                subject="Urgent support ticket TKT-884",
                body="Please resolve the issue by tomorrow.",
            ),
            _email(
                subject="Quarterly report review",
                body="Please review the attached quarterly report by Friday.",
            ),
        )

        first = pipeline.process_email(ids[0])
        batch = pipeline.process_email_batch(ids[1:])

        assert first["processing_status"] in {"Completed", "Partially Completed"}
        assert first["analysis"]["predicted_category"]
        assert first["analysis"]["predicted_priority"]
        assert batch["total_emails"] == 2
        assert batch["completed"] + batch["partially_completed"] == 2
        for email_id in ids:
            email = db.session.get(Email, email_id)
            assert email.processing_status in {"Completed", "Partially Completed"}
            assert EmailAnalysis.query.filter_by(
                email_id=email_id,
                analysis_kind="unified",
            ).count() == 1
            assert Workflow.query.filter_by(email_id=email_id).count() == 1


def test_init_db_migration_is_repeatable_and_preserves_email_records(
    app: Flask,
) -> None:
    with app.app_context():
        email_id = _save_emails(_email())[0]
    runner = app.test_cli_runner()

    assert runner.invoke(args=["init-db"]).exit_code == 0
    assert runner.invoke(args=["init-db"]).exit_code == 0
    with app.app_context():
        assert db.session.get(Email, email_id) is not None
