"""Conversation matching, persistence, migration, and API coverage."""

from collections.abc import Iterator
from datetime import datetime, timezone
import re

import pytest
from flask import Flask
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from app import create_app
from app.extensions import db
from app.models import Conversation, Email, User
from app.services.conversation_service import (
    _body_similarity_map,
    calculate_body_similarity,
    calculate_subject_similarity,
    detect_header_relationship,
    group_conversations,
    identify_related_emails,
    normalize_subject,
    persist_conversations,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "conversation-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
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
    subject: str,
    body: str,
    *,
    sender: str = "sender@fictional.example.com",
    recipient: str = "team@fictional.example.com",
    received_at: datetime | None = None,
    **values: object,
) -> Email:
    return Email(
        sender=sender,
        recipient=recipient,
        subject=subject,
        body=body,
        received_at=received_at or datetime(2026, 12, 20, tzinfo=timezone.utc),
        source="CSV",
        **values,
    )


def test_subject_normalization_removes_repeated_reply_prefixes() -> None:
    assert normalize_subject("RE: Re: Fwd: Payment Issue") == "payment issue"
    assert normalize_subject("  FW:   Invoice INV-2026-105!  ") == "invoice inv-2026-105"
    assert normalize_subject(None) == ""
    assert normalize_subject("   ") == ""


def test_similarity_uses_normalized_subject_and_tfidf_body() -> None:
    assert calculate_subject_similarity(
        "Re: Invoice INV-2026-105 payment issue",
        "Fwd: Invoice payment issue INV-2026-105",
    ) > 0.70
    assert calculate_subject_similarity("", "Invoice") == 0
    assert calculate_body_similarity(
        "The fictional invoice payment was rejected and needs review.",
        "The invoice payment was rejected and still needs review.",
    ) > 0.30
    assert calculate_body_similarity("", "") == 0


def test_candidate_body_scores_match_cosine_similarity(app: Flask) -> None:
    with app.app_context():
        emails = [
            _email("First", "The invoice payment needs review."),
            _email("Reply", "The invoice payment still needs review."),
            _email("Other", "A completely unrelated office schedule."),
        ]
        pairs = {(0, 1), (0, 2)}
        actual = _body_similarity_map(emails, pairs)
        vectors = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
        ).fit_transform([email.body for email in emails])

        assert actual[(0, 1)] == pytest.approx(
            cosine_similarity(vectors[0], vectors[1])[0, 0]
        )
        assert actual[(0, 2)] == pytest.approx(
            cosine_similarity(vectors[0], vectors[2])[0, 0]
        )


def test_message_headers_are_strongest_relationship_evidence(app: Flask) -> None:
    with app.app_context():
        original = _email("Status request", "Please review the request.", message_id="<msg-1@example.test>")
        reply = _email(
            "Re: Status request",
            "The unrelated body can still be linked by headers.",
            sender="team@fictional.example.com",
            recipient="sender@fictional.example.com",
            in_reply_to="<msg-1@example.test>",
        )
        relationship = detect_header_relationship(original, reply)
        assert relationship["matched"] is True
        assert relationship["relationship_type"] == "exact_header"
        assert relationship["similarity_score"] == 1.0

        db.session.add_all([original, reply])
        db.session.flush()
        groups = group_conversations([original, reply])
        assert len(groups["groups"]) == 1
        assert groups["groups"][0]["detection_method"] == "header"


def test_similarity_match_needs_multiple_evidence_signals(app: Flask) -> None:
    with app.app_context():
        first = _email(
            "Invoice INV-2026-105 payment issue",
            "The invoice payment was rejected and needs correction. Please review the payment record.",
        )
        reply = _email(
            "Re: Invoice payment issue for INV-2026-105",
            "The payment was rejected and still needs correction. Please review invoice INV-2026-105.",
            sender="team@fictional.example.com",
            recipient="sender@fictional.example.com",
            received_at=datetime(2026, 12, 21, tzinfo=timezone.utc),
        )
        unrelated = _email(
            "Invoice payment schedule question",
            "A completely different note about the office holiday schedule.",
        )
        db.session.add_all([first, reply, unrelated])
        db.session.flush()

        matches = identify_related_emails(first, [reply, unrelated])
        assert len(matches) == 1
        assert matches[0]["email_id"] == reply.id
        assert matches[0]["grouping_decision"] == "matched"
        assert matches[0]["relationship_type"] == "similarity"
        assert matches[0]["matching_evidence"]

        unrelated_pair = identify_related_emails(unrelated, [first])
        assert all(match["email_id"] != first.id for match in unrelated_pair)


def test_subject_and_participants_alone_do_not_auto_group(app: Flask) -> None:
    with app.app_context():
        first = _email("Project meeting follow-up", "Please see the attached notes.")
        second = _email(
            "Re: Project meeting follow-up",
            "Office access cards will be distributed next month.",
            sender="team@fictional.example.com",
            recipient="sender@fictional.example.com",
        )
        db.session.add_all([first, second])
        db.session.flush()
        groups = group_conversations([first, second])
        assert groups["groups"] == []


def test_borderline_shared_reference_is_flagged_instead_of_merged(
    app: Flask,
) -> None:
    with app.app_context():
        first = _email(
            "Invoice INV-2026-105 payment issue",
            "The fictional payment was declined and needs finance review.",
        )
        borderline = _email(
            "Re: Invoice payment inquiry INV-2026-105",
            "A separate fictional note asks when the office will reopen.",
            sender="team@fictional.example.com",
            recipient="other@fictional.example.com",
        )
        db.session.add_all([first, borderline])
        db.session.flush()

        grouping = group_conversations([first, borderline])

        assert grouping["groups"] == []
        assert len(grouping["manual_review_candidates"]) == 1
        assert grouping["manual_review_candidates"][0]["needs_manual_review"] is True


def test_group_persistence_is_idempotent_and_chronological(app: Flask) -> None:
    with app.app_context():
        first = _email(
            "Re: Security incident INC-2026-51",
            "We have restored the fictional service.",
            received_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
            message_id="<reply@example.test>",
            in_reply_to="<root@example.test>",
        )
        second = _email(
            "Security incident INC-2026-51",
            "A fictional service incident has been reported.",
            received_at=datetime(2026, 12, 20, tzinfo=timezone.utc),
            message_id="<root@example.test>",
        )
        db.session.add_all([first, second])
        db.session.commit()

        emails = Email.query.order_by(Email.id).all()
        grouping = group_conversations(emails)
        initial = persist_conversations(grouping, [email.id for email in emails])
        db.session.commit()
        conversation_id = Conversation.query.one().id
        repeated = persist_conversations(grouping, [email.id for email in emails])
        db.session.commit()

        conversation = Conversation.query.one()
        assert initial["created"] == 1
        assert repeated["created"] == 0
        assert Conversation.query.count() == 1
        assert conversation.id == conversation_id
        assert [email.id for email in conversation.emails] == [
            second.id,
            first.id,
        ]
        assert conversation.first_received_at == second.received_at
        assert conversation.last_received_at == first.received_at
        assert conversation.conversation_status == Conversation.STATUS_OPEN


def test_conversation_status_uses_only_explicit_latest_email_status(
    app: Flask,
) -> None:
    with app.app_context():
        earlier = _email(
            "Case CASE-88 status",
            "A fictional customer case needs review.",
            status="Resolved",
            received_at=datetime(2026, 12, 20, tzinfo=timezone.utc),
            message_id="<status-root@example.test>",
        )
        latest = _email(
            "Re: Case CASE-88 status",
            "The fictional case has another update.",
            status="New",
            received_at=datetime(2026, 12, 21, tzinfo=timezone.utc),
            message_id="<status-reply@example.test>",
            in_reply_to="<status-root@example.test>",
        )
        db.session.add_all([earlier, latest])
        db.session.flush()
        groups = group_conversations([earlier, latest])
        assert groups["groups"][0]["conversation_status"] == Conversation.STATUS_OPEN

        latest.status = "Resolved"
        groups = group_conversations([earlier, latest])
        assert groups["groups"][0]["conversation_status"] == Conversation.STATUS_RESOLVED


def test_duplicate_message_ids_are_rejected(app: Flask) -> None:
    with app.app_context():
        db.session.add_all(
            [
                _email("First message", "First body.", message_id="<unique@example.test>"),
                _email("Second message", "Second body.", message_id="<unique@example.test>"),
            ]
        )
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()


def test_conversation_apis_and_pages(app: Flask, client) -> None:
    with app.app_context():
        original = _email(
            "Request TKT-2026-77",
            "Please review the fictional ticket.",
            message_id="<ticket-root@example.test>",
        )
        reply = _email(
            "Re: Request TKT-2026-77",
            "The fictional ticket is being reviewed.",
            sender="team@fictional.example.com",
            recipient="sender@fictional.example.com",
            in_reply_to="<ticket-root@example.test>",
        )
        db.session.add_all([original, reply])
        admin = User(
            username="conversation-admin",
            email="conversation-admin@fictional.example.com",
            is_admin=True,
        )
        admin.set_password("fictional-admin-password")
        db.session.add(admin)
        db.session.commit()
        original_id = original.id

    login_page = client.get("/login")
    csrf_match = re.search(
        rb'<meta name="csrf-token" content="([^"]+)"', login_page.data
    )
    assert csrf_match is not None
    login = client.post(
        "/login",
        data={
            "username": "conversation-admin",
            "password": "fictional-admin-password",
            "next": "/",
        },
        headers={"X-CSRFToken": csrf_match.group(1).decode()},
    )
    assert login.status_code == 302

    detection = client.post(
        "/api/conversations/detect",
        headers={"X-CSRFToken": csrf_match.group(1).decode()},
    )
    assert detection.status_code == 200
    assert detection.get_json()["conversation_count"] == 1

    listing = client.get("/api/conversations")
    assert listing.status_code == 200
    assert listing.get_json()["total"] == 1
    conversation_id = listing.get_json()["conversations"][0]["conversation_id"]

    details = client.get(f"/api/conversations/{conversation_id}")
    assert details.status_code == 200
    assert [email["id"] for email in details.get_json()["emails"]] == [original_id, original_id + 1]
    related = client.get(f"/api/emails/{original_id}/related")
    assert related.status_code == 200
    related_payload = related.get_json()
    assert related_payload["conversation_id"] == conversation_id
    assert related_payload["related_email_ids"] == [original_id + 1]
    assert related_payload["related_emails"][0]["grouping_decision"] == "matched"
    assert related_payload["related_emails"][0]["relationship_type"] == "exact_header"
    assert client.get("/api/conversations?page=0").status_code == 400
    assert client.get("/conversations").status_code == 200
    assert client.get(f"/conversations/{conversation_id}").status_code == 200
    assert b"Related emails" in client.get(f"/emails/{original_id}").data


def test_init_db_adds_header_columns_without_removing_legacy_records() -> None:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "legacy-migration-test",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
        }
    )
    with application.app_context():
        with db.engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE TABLE emails ("
                    "id INTEGER PRIMARY KEY, sender VARCHAR(320) NOT NULL, "
                    "recipient VARCHAR(320) NOT NULL, received_at DATETIME NOT NULL, "
                    "source VARCHAR(16) NOT NULL)"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO emails (id, sender, recipient, received_at, source) "
                    "VALUES (7, 'legacy@fictional.example.com', "
                    "'team@fictional.example.com', '2026-12-20', 'CSV')"
                )
            )

    result = application.test_cli_runner().invoke(args=["init-db"])
    assert result.exit_code == 0, result.output
    with application.app_context():
        columns = {column["name"] for column in inspect(db.engine).get_columns("emails")}
        with db.engine.connect() as connection:
            saved_id = connection.execute(
                text("SELECT id FROM emails WHERE id = 7")
            ).scalar_one()
        assert {"message_id", "in_reply_to", "references"}.issubset(columns)
        assert saved_id == 7
