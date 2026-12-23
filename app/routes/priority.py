"""Priority/urgency prediction API and optional persisted analysis."""

from pathlib import Path

from flask import Blueprint, current_app, jsonify, request
from sqlalchemy.exc import SQLAlchemyError

from ..extensions import csrf, db
from ..models import Email, EmailAnalysis
from ..security import (
    current_user_is_admin,
    email_is_accessible,
    email_is_hr_restricted,
)
from ..services.urgency_service import serialize_urgency_reason

priority_bp = Blueprint("priority_api", __name__)


@priority_bp.post("/api/analyze-priority")
@csrf.exempt
def analyze_priority():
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

    email = None
    email_id = payload.get("email_id")
    if email_id is not None:
        if isinstance(email_id, bool) or not isinstance(email_id, int) or email_id < 1:
            return jsonify(
                error="invalid_request",
                message="email_id must be a positive integer when provided.",
            ), 400
        email = db.session.get(Email, email_id)
        if email is None:
            return jsonify(
                error="email_not_found",
                message="The requested email record was not found.",
            ), 404
        if not email_is_accessible(email):
            return jsonify(error="email_not_found"), 404
        if email_is_hr_restricted(email) and not current_user_is_admin():
            return jsonify(error="email_not_found"), 404

    from ..services.urgency_service import (
        PriorityModelLoadError,
        UrgencyInputError,
        UrgencyPredictionService,
    )

    service = current_app.extensions.get("urgency_prediction_service")
    try:
        if service is None:
            model_path = current_app.config.get("PRIORITY_MODEL_PATH")
            if model_path is None:
                model_path = (
                    Path(current_app.root_path).parent
                    / "trained_models"
                    / "email_priority_classifier.joblib"
                )
            service = UrgencyPredictionService(Path(model_path))
            current_app.extensions["urgency_prediction_service"] = service
        if email is not None:
            subject = email.subject or ""
            body = email.body or ""
        else:
            subject = payload["subject"]
            body = payload["body"]
        result = service.predict(subject, body)
    except UrgencyInputError as error:
        return jsonify(error="invalid_request", message=str(error)), 400
    except PriorityModelLoadError:
        return jsonify(
            error="priority_model_unavailable",
            message=(
                "The priority model is unavailable. Train it before requesting "
                "urgency predictions."
            ),
        ), 503

    if email is not None:
        analysis = EmailAnalysis(
            email_id=email.id,
            predicted_priority=result["predicted_priority"],
            urgency_score=result["urgency_score"],
            urgency_reason=serialize_urgency_reason(result),
            model_version=result["model_version"],
        )
        db.session.add(analysis)
        try:
            db.session.commit()
        except SQLAlchemyError:
            db.session.rollback()
            current_app.logger.exception(
                "Could not persist urgency analysis for email %s.", email.id
            )
            return jsonify(
                error="analysis_persistence_failed",
                message="The urgency result was computed but could not be saved.",
            ), 500
        result["analysis_id"] = analysis.id
        result["saved_to_email_id"] = email.id
    return jsonify(result), 200
