"""Tests for importing synthetic sample emails into the database."""

import csv
from collections.abc import Iterator
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from flask import Flask
from sqlalchemy import event

from app import create_app
from app.extensions import db
from app.models import Email, EmailAnalysis, User
from app.services import email_intelligence_pipeline as pipeline
from scripts.import_sample_emails import REQUIRED_COLUMNS, import_sample_emails


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "sample-import-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "WTF_CSRF_ENABLED": False,
        }
    )
    with application.app_context():
        db.create_all()
        yield application
        db.session.remove()
        db.drop_all()


def _write_csv(path, records, fieldnames=REQUIRED_COLUMNS) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _record(**overrides: str) -> dict[str, str]:
    row = {
        "external_email_id": "sample-1",
        "sender": "sender@fictional.example",
        "recipient": "support@example.com",
        "subject": "Please review the invoice",
        "body": "Approve invoice INV-1001 by Friday.",
        "received_at": "2026-12-22T12:30:00+05:30",
    }
    row.update(overrides)
    return row


def test_imports_valid_email_with_pending_fields_and_utc_timestamp(
    app: Flask,
    tmp_path,
) -> None:
    csv_path = tmp_path / "sample.csv"
    row = _record(
        category="Human Resources",
        priority="Critical",
        department="Human Resources",
    )
    _write_csv(
        csv_path,
        [row],
        fieldnames=(*REQUIRED_COLUMNS, "category", "priority", "department"),
    )

    with app.app_context():
        summary = import_sample_emails(csv_path)
        email = Email.query.one()

        assert summary == {
            "total_csv_records": 1,
            "successfully_imported": 1,
            "duplicate_records_skipped": 0,
            "invalid_records": 0,
            "invalid_record_details": [],
            "total_csv_emails_in_database": 1,
            "pending_email_count": 1,
        }
        assert email.external_email_id == "sample-1"
        assert email.source == "CSV"
        assert email.processing_status == "Pending"
        assert email.status == "New"
        assert email.processing_stages == "{}"
        assert email.category is None
        assert email.priority is None
        assert email.received_at.replace(tzinfo=timezone.utc) == datetime(
            2026,
            12,
            22,
            7,
            0,
            tzinfo=timezone.utc,
        )


def test_import_is_idempotent_and_counts_duplicate_rows(app: Flask, tmp_path) -> None:
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, [_record(), _record()])

    with app.app_context():
        first = import_sample_emails(csv_path)
        second = import_sample_emails(csv_path)

        assert first["successfully_imported"] == 1
        assert first["duplicate_records_skipped"] == 1
        assert second["successfully_imported"] == 0
        assert second["duplicate_records_skipped"] == 2
        assert Email.query.count() == 1


def test_import_skips_invalid_rows_and_rejects_missing_columns(
    app: Flask,
    tmp_path,
) -> None:
    csv_path = tmp_path / "sample.csv"
    _write_csv(
        csv_path,
        [
            _record(external_email_id="bad-date", received_at="not-a-date"),
            _record(
                external_email_id="empty-content",
                subject="",
                body="",
            ),
            _record(external_email_id="valid"),
        ],
    )

    with app.app_context():
        summary = import_sample_emails(csv_path)
        assert summary["total_csv_records"] == 3
        assert summary["successfully_imported"] == 1
        assert summary["invalid_records"] == 2
        assert Email.query.one().external_email_id == "valid"

        missing_column_csv = tmp_path / "missing.csv"
        _write_csv(
            missing_column_csv,
            [{"sender": "sender@fictional.example"}],
            fieldnames=("sender",),
        )
        with pytest.raises(ValueError, match="missing required columns"):
            import_sample_emails(missing_column_csv)


def test_inbox_empty_state_points_to_database_import_command(app: Flask) -> None:
    response = app.test_client().get("/inbox")

    assert response.status_code == 200
    assert b"Import the sample CSV into the database" in response.data
    assert b"python -m scripts.import_sample_emails" in response.data


def test_import_rolls_back_all_inserts_when_commit_fails(
    app: Flask,
    tmp_path,
) -> None:
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, [_record(), _record(external_email_id="sample-2")])
    def fail_before_insert(_mapper, _connection, _email) -> None:
        raise RuntimeError("simulated insert failure")

    event.listen(Email, "before_insert", fail_before_insert)
    try:
        with pytest.raises(RuntimeError, match="simulated"):
            import_sample_emails(csv_path)
    finally:
        event.remove(Email, "before_insert", fail_before_insert)
        db.session.rollback()

    assert Email.query.count() == 0


def test_pending_import_uses_existing_pipeline_and_inbox_filters(
    app: Flask,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, [_record()])
    monkeypatch.setattr(
        pipeline,
        "_classification_service",
        lambda: SimpleNamespace(
            predict=lambda *_: {
                "predicted_category": "Billing and Payments",
                "confidence": 0.91,
                "model_version": "test-classifier",
            }
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "_urgency_service",
        lambda: SimpleNamespace(
            predict=lambda *_: {
                "predicted_priority": "High",
                "confidence": 0.82,
                "urgency_score": 74.0,
                "explanation": "A deadline was detected.",
                "urgency_indicators": [],
                "needs_human_review": False,
                "ml_predicted_priority": "High",
                "scoring_method": "test",
                "model_version": "test-priority",
            }
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "extract_email_intelligence",
        lambda *_: {
            "entities": [],
            "action_items": [],
            "deadlines": [],
            "processing_status": "success",
            "warnings": [],
            "model_version": "test-nlp",
        },
    )

    with app.app_context():
        import_sample_emails(csv_path)
        summary = pipeline.process_pending_emails()
        email = Email.query.one()
        analysis = EmailAnalysis.query.filter_by(
            email_id=email.id,
            analysis_kind="unified",
        ).one()
        email_id = email.id

        assert summary["total_emails"] == 1
        assert summary["completed"] == 1
        assert email.processing_status == "Completed"
        assert email.category == "Billing and Payments"
        assert email.priority == "High"
        assert analysis.predicted_category == "Billing and Payments"
        assert analysis.predicted_priority == "High"

    client = app.test_client()
    response = client.get(
        "/inbox?category=Billing+and+Payments&priority=High"
    )
    assert response.status_code == 200
    assert b"Please review the invoice" in response.data
    assert f"/emails/{email_id}".encode() in response.data

    detail = client.get(f"/emails/{email_id}")
    assert detail.status_code == 200
    assert b"Unified analysis results" in detail.data
    assert b"Billing and Payments" in detail.data
    assert b"High" in detail.data


def test_inbox_keeps_human_resources_records_hidden_from_non_admin(
    app: Flask,
    tmp_path,
) -> None:
    csv_path = tmp_path / "sample.csv"
    _write_csv(csv_path, [_record()])

    with app.app_context():
        import_sample_emails(csv_path)
        email = Email.query.one()
        email.category = "Human Resources"
        regular_user = User(username="regular", email="regular@example.com")
        regular_user.set_password("regular test password")
        db.session.add(regular_user)
        db.session.commit()

    regular_client = app.test_client()
    regular_login = regular_client.post(
        "/login",
        data={"username": "regular", "password": "regular test password"},
    )
    assert regular_login.status_code == 302

    assert b"sender@fictional.example" not in regular_client.get("/inbox").data
