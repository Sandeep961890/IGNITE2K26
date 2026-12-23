"""Tests for text preprocessing, model training, and the classification API."""

import numpy as np
import pandas as pd
import pytest
from flask.testing import FlaskClient

from app import create_app
from app.ml.email_classifier import (
    EMAIL_CATEGORIES,
    DatasetValidationError,
    inspect_training_dataset,
    load_validated_dataset,
    train_classifier,
)
from app.services.classification_service import (
    ClassificationInputError,
    EmailClassificationService,
)
from app.ml.preprocessing import preprocess_email_text


def _small_dataset() -> pd.DataFrame:
    rows = []
    for category_index, category in enumerate(EMAIL_CATEGORIES):
        label_word = f"topic{category_index}"
        for record_index in range(4):
            rows.append(
                {
                    "id": f"email-{category_index}-{record_index}",
                    "external_email_id": f"external-{category_index}-{record_index}",
                    "subject": f"{label_word} request {record_index}",
                    "body": (
                        f"Please review the {label_word} details for case "
                        f"{category_index}-{record_index}."
                    ),
                    "category": category,
                    "priority": "Low",
                    "department": "Test Department",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained_model(tmp_path_factory: pytest.TempPathFactory):
    output_directory = tmp_path_factory.mktemp("classifier")
    result = train_classifier(
        _small_dataset(),
        model_path=output_directory / "email_classifier.joblib",
        metadata_path=output_directory / "metadata.json",
        evaluation_path=output_directory / "evaluation.json",
        confusion_matrix_path=output_directory / "confusion_matrix.csv",
        test_size=0.25,
    )
    return result


def test_preprocessing_normalizes_html_urls_addresses_and_keeps_keywords() -> None:
    text = preprocess_email_text(
        "<p>Invoice payment failed!</p> Contact Alice@Example.com or visit "
        "https://example.com/help. Server password meeting refund project."
    )

    assert "invoice payment failed" in text
    assert "emailaddress" in text
    assert "url" in text
    for keyword in ("server", "password", "meeting", "refund", "project"):
        assert keyword in text
    assert "<p>" not in text


@pytest.mark.parametrize("value", ["", "  \n\t ", None, pd.NA, np.nan])
def test_preprocessing_handles_empty_values(value: object) -> None:
    assert preprocess_email_text(value) == ""


def test_training_dataset_inspection_reports_invalid_values_and_duplicates() -> None:
    dataset = _small_dataset()
    dataset.loc[0, "subject"] = ""
    dataset.loc[1, "id"] = dataset.loc[0, "id"]
    dataset.loc[2, "category"] = "Not a category"

    inspection = inspect_training_dataset(dataset)

    assert not inspection.is_valid
    assert inspection.missing_values["subject"] == 1
    assert inspection.duplicate_email_id_count == 1
    assert any("Unknown category" in error for error in inspection.errors)
    assert any("missing value" in error for error in inspection.errors)


def test_load_validated_dataset_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(DatasetValidationError, match="does not exist"):
        load_validated_dataset(tmp_path / "missing.csv")


def test_model_saves_loads_and_returns_complete_probabilities(trained_model) -> None:
    assert trained_model.model_path.is_file()
    assert trained_model.metadata_path.is_file()
    assert trained_model.evaluation_path.is_file()
    assert trained_model.confusion_matrix_path.is_file()

    service = EmailClassificationService(trained_model.model_path)
    result = service.predict(
        "topic3 request",
        "Please review the topic3 details for the case.",
    )

    assert result["predicted_category"] in EMAIL_CATEGORIES
    assert result["model_version"] == trained_model.metadata["model_version"]
    assert set(result["probabilities"]) == set(EMAIL_CATEGORIES)
    assert 0 <= result["confidence"] <= 1
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["confidence"] == result["probabilities"][result["predicted_category"]]
    assert isinstance(result["important_words"], list)


def test_service_rejects_both_empty_fields(trained_model) -> None:
    service = EmailClassificationService(trained_model.model_path)

    with pytest.raises(ClassificationInputError, match="non-empty"):
        service.predict("  ", "")


def test_api_validates_input_and_returns_non_persisting_prediction(
    trained_model,
) -> None:
    app = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "classification-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "CLASSIFICATION_MODEL_PATH": str(trained_model.model_path),
        }
    )
    client = app.test_client()

    assert client.post("/api/classify", data="not-json").status_code == 415
    missing_field = client.post(
        "/api/classify",
        json={"subject": "A subject"},
    )
    assert missing_field.status_code == 400

    empty = client.post("/api/classify", json={"subject": "", "body": " "})
    assert empty.status_code == 400

    response = client.post(
        "/api/classify",
        json={
            "subject": "topic3 request",
            "body": "Please review the topic3 details.",
        },
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["predicted_category"] in EMAIL_CATEGORIES
    assert set(payload["probabilities"]) == set(EMAIL_CATEGORIES)
    assert 0 <= payload["confidence"] <= 1
    assert payload["model_version"] == trained_model.metadata["model_version"]
    assert client.get("/health").status_code == 200
    assert client.get("/classification").status_code == 200


def test_api_reports_missing_model_without_breaking_app() -> None:
    app = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "missing-classifier-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "CLASSIFICATION_MODEL_PATH": "missing-email-classifier.joblib",
        }
    )
    client: FlaskClient = app.test_client()

    response = client.post(
        "/api/classify",
        json={"subject": "test", "body": "sample"},
    )
    assert response.status_code == 503
    assert response.get_json()["error"] == "classifier_unavailable"
    assert client.get("/health").status_code == 200


def test_dashboard_classification_form_renders_without_model() -> None:
    app = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "classification-page-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "CLASSIFICATION_MODEL_PATH": "missing-email-classifier.joblib",
        }
    )
    client: FlaskClient = app.test_client()

    response = client.get("/classification")

    assert response.status_code == 200
    assert b"Model not trained" in response.data
    assert b"python -m scripts.train_email_classifier" in response.data
    assert b"/static/js/classification.js" in response.data
