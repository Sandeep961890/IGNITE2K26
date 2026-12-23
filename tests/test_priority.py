"""Tests for urgency rules, priority model training, and Flask integration."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from flask import Flask
from flask.testing import FlaskClient

from app import create_app
from app.extensions import db
from app.ml.priority_classifier import (
    PRIORITIES,
    PriorityDatasetError,
    inspect_priority_dataset,
    load_priority_dataset,
    train_priority_classifier,
)
from app.models import Email, EmailAnalysis
from app.services.urgency_service import (
    PriorityModelLoadError,
    UrgencyInputError,
    UrgencyPredictionService,
    detect_urgency_indicators,
    priority_from_urgency_score,
)


def _priority_dataset() -> pd.DataFrame:
    rows = []
    scenario_words = {
        "Critical": "critical outage security breach",
        "High": "payment deadline customer escalation",
        "Medium": "follow up pending confirmation",
        "Low": "general information when convenient",
    }
    for priority, words in scenario_words.items():
        for index in range(5):
            rows.append(
                {
                    "id": f"email-{priority}-{index}",
                    "external_email_id": f"external-{priority}-{index}",
                    "subject": f"{priority} case {index}",
                    "body": f"{words} example {priority} {index} unique details.",
                    "priority": priority,
                    "category": f"Category {index}",
                    "department": f"Department {index}",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained_priority_model(tmp_path_factory: pytest.TempPathFactory):
    output_directory = tmp_path_factory.mktemp("priority-model")
    return train_priority_classifier(
        _priority_dataset(),
        model_path=output_directory / "priority.joblib",
        metadata_path=output_directory / "metadata.json",
        evaluation_path=output_directory / "evaluation.json",
        confusion_matrix_path=output_directory / "confusion.csv",
        test_size=0.2,
    )


@pytest.fixture
def app(trained_priority_model, tmp_path) -> Flask:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "priority-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "PRIORITY_MODEL_PATH": str(trained_priority_model.model_path),
            "CLASSIFICATION_MODEL_PATH": str(
                tmp_path / "unavailable-classifier.joblib"
            ),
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


def test_priority_dataset_inspection_covers_labels_missing_duplicates() -> None:
    dataset = _priority_dataset()
    dataset.loc[0, "priority"] = ""
    dataset.loc[1, "id"] = dataset.loc[0, "id"]
    dataset.loc[2, "priority"] = "Immediate"

    inspection = inspect_priority_dataset(dataset)

    assert not inspection.is_valid
    assert inspection.missing_values["priority"] == 1
    assert inspection.duplicate_email_id_count == 1
    assert inspection.invalid_priority_labels == ["Immediate"]
    assert inspection.category_distribution


def test_priority_dataset_loader_reports_missing_file(tmp_path) -> None:
    with pytest.raises(PriorityDatasetError, match="does not exist"):
        load_priority_dataset(tmp_path / "missing.csv")


def test_score_boundaries_map_to_documented_priority_levels() -> None:
    assert priority_from_urgency_score(0) == "Low"
    assert priority_from_urgency_score(29.99) == "Low"
    assert priority_from_urgency_score(30) == "Medium"
    assert priority_from_urgency_score(59.99) == "Medium"
    assert priority_from_urgency_score(60) == "High"
    assert priority_from_urgency_score(79.99) == "High"
    assert priority_from_urgency_score(80) == "Critical"
    assert priority_from_urgency_score(100) == "Critical"
    assert priority_from_urgency_score(-20) == "Low"
    assert priority_from_urgency_score(140) == "Critical"


def test_rules_handle_negation_resolution_and_contextual_impact() -> None:
    indicators = detect_urgency_indicators(
        "Customer portal issue",
        "Customers cannot access the application while production service is unavailable.",
    )
    assert any(item["priority"] == "Critical" for item in indicators)
    assert any("customers cannot access" in item["phrase"] for item in indicators)
    assert not any(item["explanation"] == "critical service unavailable" for item in indicators)

    negated = detect_urgency_indicators(
        "Status update",
        "There is no security breach. The system outage was resolved and is back online. This is not urgent.",
    )
    assert all(item["priority"] not in {"Critical", "High"} for item in negated)
    assert any(item["explanation"] == "explicitly not urgent" for item in negated)

    unresolved = detect_urgency_indicators(
        "Service status",
        "The system outage has not been resolved, and customers still cannot access the portal.",
    )
    assert any(item["priority"] == "Critical" for item in unresolved)


def test_priority_model_persists_and_predicts_all_required_classes(
    trained_priority_model,
) -> None:
    assert set(_priority_dataset()["priority"]) == set(PRIORITIES)
    assert trained_priority_model.model_path.is_file()
    assert trained_priority_model.metadata_path.is_file()
    assert trained_priority_model.evaluation_path.is_file()
    assert trained_priority_model.confusion_matrix_path.is_file()
    assert trained_priority_model.metadata["features"] == ["subject", "body"]

    service = UrgencyPredictionService(trained_priority_model.model_path)
    result = service.predict(
        "Urgent payment deadline",
        "A payment is due today and needs confirmation.",
    )
    assert result["predicted_priority"] in PRIORITIES
    assert set(result["probabilities"]) == set(PRIORITIES)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert 0 <= result["urgency_score"] <= 100
    assert result["model_version"] == trained_priority_model.metadata["model_version"]
    assert result["urgency_indicators"]
    assert result["explanation"]
    assert isinstance(result["needs_human_review"], bool)


def test_priority_model_rejects_empty_and_unusable_input(trained_priority_model) -> None:
    service = UrgencyPredictionService(trained_priority_model.model_path)
    with pytest.raises(UrgencyInputError, match="non-empty"):
        service.predict("", " \n ")
    with pytest.raises(UrgencyInputError, match="usable text"):
        service.predict("!!!", "")


def test_model_and_rule_disagreement_is_flagged_for_human_review(
    trained_priority_model,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = UrgencyPredictionService(trained_priority_model.model_path)
    classifier = service.pipeline.named_steps["classifier"]
    forced_probabilities = np.array(
        [
            0.70 if label == "Low" else 0.10
            for label in classifier.classes_
        ]
    )
    monkeypatch.setattr(
        service.pipeline,
        "predict_proba",
        lambda _features: np.array([forced_probabilities]),
    )

    result = service.predict(
        "Major system outage",
        "Customers cannot access the application during the production outage.",
    )

    assert result["ml_predicted_priority"] == "Low"
    assert result["predicted_priority"] == "Critical"
    assert result["needs_human_review"] is True


def test_priority_api_validates_and_persists_without_changing_email(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        email = Email(
            external_email_id="priority-api-email",
            sender="customer@fictional.example.com",
            recipient="support@example.com",
            subject="Production service unavailable",
            body="Customers cannot access the application.",
            received_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
            source="CSV",
            category="Technical Support",
            priority="Medium",
        )
        db.session.add(email)
        db.session.commit()
        email_id = email.id

    assert client.post("/api/analyze-priority", data="not-json").status_code == 415
    missing_body = client.post(
        "/api/analyze-priority",
        json={"subject": "Subject only"},
    )
    assert missing_body.status_code == 400
    empty = client.post(
        "/api/analyze-priority",
        json={"subject": "", "body": " "},
    )
    assert empty.status_code == 400
    missing_email = client.post(
        "/api/analyze-priority",
        json={"email_id": 9999, "subject": "x", "body": "y"},
    )
    assert missing_email.status_code == 404

    preview = client.post(
        "/api/analyze-priority",
        json={
            "subject": "System outage",
            "body": "The system is unavailable.",
        },
    )
    assert preview.status_code == 200
    assert preview.get_json().get("saved_to_email_id") is None
    with app.app_context():
        assert EmailAnalysis.query.count() == 0

    response = client.post(
        "/api/analyze-priority",
        json={
            "email_id": email_id,
            "subject": "Caller-provided subject is ignored for persisted records",
            "body": "Caller-provided body is ignored.",
        },
    )
    assert response.status_code == 200
    result = response.get_json()
    assert result["saved_to_email_id"] == email_id
    assert result["predicted_priority"] in PRIORITIES
    assert 0 <= result["urgency_score"] <= 100
    assert "probabilities" in result

    with app.app_context():
        saved_email = db.session.get(Email, email_id)
        analysis = EmailAnalysis.query.filter_by(email_id=email_id).one()
        assert saved_email.priority == "Medium"
        assert analysis.predicted_priority == result["predicted_priority"]
        assert analysis.urgency_score == result["urgency_score"]
        assert analysis.urgency_reason
        assert analysis.model_version == result["model_version"]

    detail = client.get(f"/emails/{email_id}")
    assert detail.status_code == 200
    assert b"Urgency analysis" in detail.data
    assert b"Analyze urgency" in detail.data
    assert b"/static/js/urgency.js" in detail.data
    assert client.get("/health").status_code == 200
    assert client.get("/classification").status_code == 200


def test_priority_api_reports_missing_model() -> None:
    app = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "priority-missing-model-test",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "PRIORITY_MODEL_PATH": "missing-priority-model.joblib",
        }
    )
    response = app.test_client().post(
        "/api/analyze-priority",
        json={"subject": "Test", "body": "Body"},
    )
    assert response.status_code == 503
    assert response.get_json()["error"] == "priority_model_unavailable"
