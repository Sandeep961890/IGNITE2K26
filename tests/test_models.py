"""Tests for database models, relationships, and initialization."""

from collections.abc import Iterator
from datetime import datetime, timezone

import pytest
from flask import Flask
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from app import create_app
from app.extensions import db
from app.models import (
    Conversation,
    Email,
    EmailAnalysis,
    EmailCorrection,
    ExtractedEntity,
    User,
    Workflow,
)


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
        }
    )
    with application.app_context():
        db.create_all()
        yield application
        db.session.remove()
        db.drop_all()


def _email(**overrides: object) -> Email:
    values: dict[str, object] = {
        "sender": "sender@example.com",
        "recipient": "recipient@example.com",
        "subject": "A test message",
        "body": "Message body",
        "received_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "source": "CSV",
    }
    values.update(overrides)
    return Email(**values)


def test_all_model_tables_are_created(app: Flask) -> None:
    with app.app_context():
        table_names = set(inspect(db.engine).get_table_names())
        entity_columns = {
            column["name"]
            for column in inspect(db.engine).get_columns("extracted_entities")
        }

    assert {
        "users",
        "emails",
        "conversations",
        "conversation_emails",
        "extracted_entities",
        "email_analyses",
        "workflows",
        "email_corrections",
    }.issubset(table_names)
    assert {
        "start_position",
        "end_position",
        "source_text",
        "extraction_method",
    }.issubset(entity_columns)
    email_columns = {
        column["name"] for column in inspect(db.engine).get_columns("emails")
    }
    assert {"message_id", "in_reply_to", "references"}.issubset(email_columns)


def test_user_password_is_hashed_and_user_can_be_inserted(app: Flask) -> None:
    with app.app_context():
        user = User(username="analyst", email="analyst@example.com")
        user.set_password("not-plaintext")
        db.session.add(user)
        db.session.commit()

        assert user.id is not None
        assert user.password_hash != "not-plaintext"
        assert user.check_password("not-plaintext")
        assert not user.check_password("incorrect")


def test_email_relationships_and_workflow_can_be_persisted(app: Flask) -> None:
    with app.app_context():
        user = User(username="reviewer", email="reviewer@example.com")
        user.set_password("safe-password")
        email = _email(
            external_email_id="gmail-message-1",
            source="Gmail",
            extracted_entities=[
                ExtractedEntity(
                    entity_type="PERSON",
                    entity_value="Alex Example",
                    confidence=0.98,
                )
            ],
            analyses=[
                EmailAnalysis(
                    predicted_category="Support",
                    category_confidence=0.91,
                    predicted_priority="High",
                    model_version="test-model",
                )
            ],
            workflows=[
                Workflow(
                    assigned_department="Support",
                    recommended_action="Review the request",
                    assignee=user,
                )
            ],
            corrections=[
                EmailCorrection(
                    original_category="Other",
                    corrected_category="Support",
                    original_priority="Low",
                    corrected_priority="High",
                    correction_reason="Customer impact",
                    corrector=user,
                )
            ],
        )
        db.session.add_all([user, email])
        db.session.commit()

        assert email.id is not None
        assert email.extracted_entities[0].email is email
        assert email.analyses[0].predicted_category == "Support"
        assert email.workflows[0].workflow_status == Workflow.STATUS_PENDING
        assert email.workflows[0].assignee is user
        assert email.corrections[0].corrector is user
        assert user.corrections[0] is email.corrections[0]
        assert email.extracted_entities[0].confidence == pytest.approx(0.98)


def test_duplicate_external_email_id_is_rejected(app: Flask) -> None:
    with app.app_context():
        db.session.add(_email(external_email_id="duplicate-id"))
        db.session.commit()
        db.session.add(_email(external_email_id="duplicate-id", source="Gmail"))

        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()


def test_deleting_email_cascades_to_related_records(app: Flask) -> None:
    with app.app_context():
        email = _email(
            extracted_entities=[
                ExtractedEntity(entity_type="ORG", entity_value="Example Inc.")
            ],
            analyses=[EmailAnalysis(predicted_category="Business")],
            workflows=[Workflow()],
            corrections=[EmailCorrection(corrected_category="Business")],
        )
        db.session.add(email)
        db.session.commit()

        db.session.delete(email)
        db.session.commit()

        assert db.session.query(ExtractedEntity).count() == 0
        assert db.session.query(EmailAnalysis).count() == 0
        assert db.session.query(Workflow).count() == 0
        assert db.session.query(EmailCorrection).count() == 0


def test_email_conversation_relationship_cascades_association_only(app: Flask) -> None:
    with app.app_context():
        first = _email()
        second = _email(subject="Reply")
        conversation = Conversation(
            conversation_key="a" * 64,
            normalized_subject="test message",
            detection_method="header",
            emails=[first, second],
        )
        db.session.add(conversation)
        db.session.commit()

        db.session.delete(first)
        db.session.commit()

        assert Conversation.query.count() == 1
        assert [email.id for email in Conversation.query.one().emails] == [second.id]


def test_sqlite_enforces_email_foreign_keys(app: Flask) -> None:
    with app.app_context():
        db.session.add(
            ExtractedEntity(
                email_id=999,
                entity_type="PERSON",
                entity_value="No such email",
            )
        )

        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()


def test_init_db_command_is_repeatable_and_preserves_records(app: Flask) -> None:
    with app.app_context():
        user = User(username="existing", email="existing@example.com")
        user.set_password("safe-password")
        db.session.add(user)
        db.session.commit()

    runner = app.test_cli_runner()
    first_run = runner.invoke(args=["init-db"])
    second_run = runner.invoke(args=["init-db"])

    assert first_run.exit_code == 0
    assert second_run.exit_code == 0
    with app.app_context():
        assert db.session.query(User).filter_by(username="existing").one()
