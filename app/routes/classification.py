"""On-demand classification API; predictions are not persisted."""

from pathlib import Path

from flask import Blueprint, current_app, jsonify, request

from ..extensions import csrf

classifier_bp = Blueprint("classifier", __name__)


@classifier_bp.post("/api/classify")
@csrf.exempt
def classify_email():
    if not request.is_json:
        return jsonify(
            error="unsupported_media_type",
            message="Send the request as application/json.",
        ), 415

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(
            error="invalid_request",
            message="The request body must be a JSON object.",
        ), 400
    if "subject" not in payload or "body" not in payload:
        return jsonify(
            error="invalid_request",
            message="Both subject and body fields are required.",
        ), 400
    if not isinstance(payload["subject"], str) or not isinstance(
        payload["body"], str
    ):
        return jsonify(
            error="invalid_request",
            message="Subject and body must both be strings.",
        ), 400

    from ..services.classification_service import (
        ClassificationInputError,
        EmailClassificationService,
        ModelLoadError,
    )

    service = current_app.extensions.get("email_classification_service")
    try:
        if service is None:
            model_path = current_app.config.get("CLASSIFICATION_MODEL_PATH")
            if model_path is None:
                model_path = (
                    Path(current_app.root_path).parent
                    / "trained_models"
                    / "email_classifier.joblib"
                )
            service = EmailClassificationService(Path(model_path))
            current_app.extensions["email_classification_service"] = service
        result = service.predict(payload["subject"], payload["body"])
    except ClassificationInputError as error:
        return jsonify(error="invalid_request", message=str(error)), 400
    except ModelLoadError:
        return jsonify(
            error="classifier_unavailable",
            message=(
                "The classifier model is unavailable. Train the model before "
                "requesting predictions."
            ),
        ), 503
    return jsonify(result), 200
