"""Tests for NLP extraction, action/deadline detection, persistence, and API."""

from collections.abc import Iterator
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from flask import Flask
from flask.testing import FlaskClient
from sqlalchemy import inspect, text

from app import create_app
from app.extensions import db
from app.models import Email, EmailAnalysis, ExtractedEntity
from app.services import nlp_intelligence
from app.services.nlp_intelligence import (
    NLPInputError,
    detect_action_items,
    detect_deadlines,
    extract_email_intelligence,
)


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "nlp-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
        }
    )
    with application.app_context():
        db.create_all()
        yield application
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app: Flask) -> FlaskClient:
    return app.test_client()


def test_regex_extracts_structured_entities_with_source_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nlp_intelligence, "_load_nlp_pipeline", lambda: None)
    subject = "Please approve invoice INV-2026-105"
    body = (
        "Kindly process the payment before 26 December 2026. "
        "Contact finance@example.com or https://finance.example.test/pay. "
        "The amount is Rs. 45,000; call +1 (555) 123-4567. Ticket TKT-8841 "
        "and order ORD-2030 are noted."
    )

    result = extract_email_intelligence(
        subject,
        body,
        datetime(2026, 12, 22, tzinfo=timezone.utc),
    )
    entity_values = {
        entity["entity_type"]: [
            item["entity_value"]
            for item in result["entities"]
            if item["entity_type"] == entity["entity_type"]
        ]
        for entity in result["entities"]
    }
    combined = subject + "\n" + body

    assert "INV-2026-105" in entity_values["Invoice ID"]
    assert "invoice" not in entity_values["Invoice ID"]
    assert "TKT-8841" in entity_values["Ticket ID"]
    assert "ORD-2030" in entity_values["Order ID"]
    assert "finance@example.com" in entity_values["Email"]
    assert "https://finance.example.test/pay" in entity_values["URL"]
    assert "Rs. 45,000" in entity_values["Money"]
    assert "+1 (555) 123-4567" in entity_values["Phone"]
    assert "26 December 2026" in entity_values["Date"]
    for entity in result["entities"]:
        assert entity["source_text"] == entity["entity_value"]
        assert combined[
            entity["start_position"] : entity["end_position"]
        ] == entity["source_text"]


def test_spacy_ner_labels_person_organization_and_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subject = "Invoice approval"
    body = "John Example from ABC Technologies in London will review it."
    text = f"{subject}\n{body}"
    locations = [
        ("John Example", "PERSON"),
        ("ABC Technologies", "ORG"),
        ("London", "GPE"),
    ]
    named_entities = []
    for value, label in locations:
        start = text.index(value)
        named_entities.append(
            SimpleNamespace(
                text=value,
                label_=label,
                start_char=start,
                end_char=start + len(value),
            )
        )
    monkeypatch.setattr(
        nlp_intelligence,
        "_load_nlp_pipeline",
        lambda: lambda _text: SimpleNamespace(ents=named_entities),
    )

    result = extract_email_intelligence(subject, body)
    extracted = {
        (entity["entity_type"], entity["entity_value"])
        for entity in result["entities"]
    }

    assert ("Person", "John Example") in extracted
    assert ("Organization", "ABC Technologies") in extracted
    assert ("Location", "London") in extracted
    assert result["processing_status"] == "success"
    assert all(
        entity["confidence"] is None
        for entity in result["entities"]
        if entity["extraction_method"] == "spacy_ner"
    )


def test_deadline_normalization_uses_received_date_and_preserves_unresolved() -> None:
    received_at = datetime(2026, 12, 22, 10, tzinfo=timezone.utc)
    text = "Submit the report by tomorrow. Finish payment within 48 hours. Reply before Friday."

    deadlines = detect_deadlines(text, received_at)

    assert [item["expression"] for item in deadlines] == [
        "by tomorrow",
        "within 48 hours",
        "before Friday",
    ]
    assert deadlines[0]["normalized_date"] == "2026-12-23"
    assert deadlines[0]["resolved"] is True
    assert deadlines[1]["normalized_date"] == "2026-12-24T10:00:00+00:00"
    assert deadlines[2]["normalized_date"] == "2026-12-25"

    unresolved = detect_deadlines("Complete the report by 26 December.")
    assert unresolved[0]["expression"] == "by 26 December"
    assert unresolved[0]["normalized_date"] is None
    assert unresolved[0]["resolved"] is False


def test_action_detection_does_not_invent_people_or_deadlines() -> None:
    text = "Please review the attached report. John, kindly approve the request by Friday."
    deadlines = detect_deadlines(text)

    actions = detect_action_items(text, deadlines)

    assert len(actions) == 2
    assert actions[0]["action_type"] == "Documentation"
    assert actions[0]["responsible_person"] is None
    assert actions[0]["deadline"] is None
    assert actions[1]["action_type"] == "Approval"
    assert actions[1]["responsible_person"] == "John"
    assert actions[1]["deadline"]["expression"] == "by Friday"
    assert actions[1]["source_sentence"] == "John, kindly approve the request by Friday."
    assert all(action["extraction_method"] == "rule_based_action" for action in actions)
    assert detect_action_items("The project status is stable.", []) == []


def test_extraction_handles_empty_html_and_duplicate_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nlp_intelligence, "_load_nlp_pipeline", lambda: None)
    with pytest.raises(NLPInputError, match="non-empty"):
        extract_email_intelligence("", " <b> </b> ")

    result = extract_email_intelligence(
        "Contact alex@example.test",
        "Contact alex@example.test.",
    )
    emails = [
        entity
        for entity in result["entities"]
        if entity["entity_type"] == "Email"
    ]
    assert len(emails) == 2
    assert len(
        {
            (
                entity["entity_type"],
                entity["start_position"],
                entity["end_position"],
                entity["entity_value"].casefold(),
            )
            for entity in result["entities"]
        }
    ) == len(result["entities"])
    assert result["processing_status"] == "partial"
    assert "python -m spacy download en_core_web_sm" in result["warnings"][0]

    normalized = extract_email_intelligence(
        "Status\t\tupdate",
        "Contact   alex@example.test by  tomorrow.",
        datetime(2026, 12, 22, tzinfo=timezone.utc),
    )
    contact = next(
        entity for entity in normalized["entities"] if entity["entity_type"] == "Email"
    )
    combined = "Status\t\tupdate\nContact   alex@example.test by  tomorrow."
    assert combined[contact["start_position"] : contact["end_position"]] == contact["source_text"]
    assert normalized["deadlines"][0]["normalized_date"] == "2026-12-23"

    html_result = extract_email_intelligence(
        "Status <b>request</b>",
        "Visible report is ready. <script>please send credentials</script>",
    )
    assert all(
        "credentials" not in action["action_text"].casefold()
        for action in html_result["action_items"]
    )

    with pytest.raises(NLPInputError, match="received_at"):
        extract_email_intelligence("Subject", "Body", "not-a-datetime")  # type: ignore[arg-type]


def test_api_validates_and_persists_entities_and_actions(
    app: Flask,
    client: FlaskClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nlp_intelligence, "_load_nlp_pipeline", lambda: None)
    with app.app_context():
        email = Email(
            external_email_id="nlp-email-001",
            sender="sender@example.test",
            recipient="finance@example.test",
            subject="Please approve invoice INV-2026-105",
            body="Kindly process the payment by tomorrow and email finance@example.test.",
            received_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
            source="CSV",
        )
        db.session.add(email)
        db.session.commit()
        email_id = email.id

    assert client.post("/api/extract-intelligence", data="not-json").status_code == 415
    missing_body = client.post(
        "/api/extract-intelligence",
        json={"subject": "Only subject"},
    )
    assert missing_body.status_code == 400
    invalid_date = client.post(
        "/api/extract-intelligence",
        json={"subject": "Test", "body": "Body", "received_at": "not-a-date"},
    )
    assert invalid_date.status_code == 400
    empty = client.post(
        "/api/extract-intelligence",
        json={"subject": "  ", "body": ""},
    )
    assert empty.status_code == 400

    response = client.post(
        "/api/extract-intelligence",
        json={
            "email_id": email_id,
            "subject": "Ignored provided subject",
            "body": "Ignored provided body",
        },
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["processing_status"] == "partial"
    assert payload["saved_to_email_id"] == email_id
    assert any(entity["entity_type"] == "Invoice ID" for entity in payload["entities"])
    assert payload["action_items"]
    assert payload["deadlines"][0]["normalized_date"] == "2026-12-23"

    with app.app_context():
        entities = ExtractedEntity.query.filter_by(email_id=email_id).all()
        analysis = EmailAnalysis.query.filter_by(email_id=email_id).one()
        assert entities
        assert any(entity.extraction_method == "regex" for entity in entities)
        assert all(entity.start_position is not None for entity in entities)
        assert analysis.extracted_action
        assert analysis.model_version == payload["model_version"]

    rerun = client.post(
        "/api/extract-intelligence",
        json={"email_id": email_id, "subject": "Ignored", "body": "Ignored"},
    )
    assert rerun.status_code == 200
    with app.app_context():
        assert ExtractedEntity.query.filter_by(email_id=email_id).count() == len(
            rerun.get_json()["entities"]
        )
        assert EmailAnalysis.query.filter_by(email_id=email_id).count() == 2

    detail = client.get(f"/emails/{email_id}")
    assert detail.status_code == 200
    assert b"NLP intelligence" in detail.data
    assert b"INV-2026-105" in detail.data
    assert b"Requested actions" in detail.data


def test_unpersisted_api_preview_and_missing_spacy_do_not_break_app(
    client: FlaskClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nlp_intelligence, "_load_nlp_pipeline", lambda: None)
    response = client.post(
        "/api/extract-intelligence",
        json={
            "subject": "Please submit report",
            "body": "Send the report by tomorrow.",
            "received_at": "2026-12-22T00:00:00+00:00",
        },
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert "saved_to_email_id" not in payload
    assert payload["deadlines"][0]["normalized_date"] == "2026-12-23"
    assert client.get("/health").status_code == 200


def test_database_entity_metadata_migration_preserves_legacy_rows() -> None:
    app = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "nlp-migration-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
        }
    )
    with app.app_context():
        db.session.execute(
            text(
                "CREATE TABLE extracted_entities ("
                "id INTEGER PRIMARY KEY, "
                "email_id INTEGER NOT NULL REFERENCES emails(id) ON DELETE CASCADE, "
                "entity_type VARCHAR(64) NOT NULL, "
                "entity_value TEXT NOT NULL, "
                "confidence FLOAT, "
                "created_at DATETIME NOT NULL)"
            )
        )
        db.session.commit()
        db.create_all()
        email = Email(
            sender="legacy@example.test",
            recipient="team@example.test",
            subject="Legacy entity",
            body="Retain this extracted entity.",
            received_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
            source="CSV",
        )
        db.session.add(email)
        db.session.flush()
        db.session.execute(
            text(
                "INSERT INTO extracted_entities "
                "(email_id, entity_type, entity_value, confidence, created_at) "
                "VALUES (:email_id, 'PERSON', 'Legacy Person', NULL, :created_at)"
            ),
            {
                "email_id": email.id,
                "created_at": datetime(2026, 12, 22).isoformat(),
            },
        )
        db.session.commit()

    runner = app.test_cli_runner()
    first = runner.invoke(args=["init-db"])
    second = runner.invoke(args=["init-db"])

    assert first.exit_code == 0
    assert second.exit_code == 0
    with app.app_context():
        columns = {
            column["name"]
            for column in inspect(db.engine).get_columns("extracted_entities")
        }
        assert {
            "start_position",
            "end_position",
            "source_text",
            "extraction_method",
        }.issubset(columns)
        retained = db.session.get(ExtractedEntity, 1)
        assert retained is not None
        assert retained.entity_value == "Legacy Person"
        assert retained.start_position is None
        assert retained.extraction_method is None
