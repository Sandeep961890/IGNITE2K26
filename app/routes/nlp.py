"""On-demand NLP entity and action extraction API."""

from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, jsonify, request
from sqlalchemy.exc import SQLAlchemyError

from ..extensions import csrf, db
from ..models import Email, EmailAnalysis, ExtractedEntity
from ..security import (
    current_user_is_admin,
    email_is_accessible,
    email_is_hr_restricted,
)
from ..services.nlp_intelligence import (
    NLPInputError,
    extract_email_intelligence,
    serialize_action_items,
)

nlp_bp = Blueprint("nlp", __name__)
EXTRACTION_METHODS = ("spacy_ner", "regex", "regex_deadline")


def _parse_received_at(value: Any) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("received_at must be an ISO-8601 string.")
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("received_at must be a valid ISO-8601 date/time.") from error


@nlp_bp.post("/api/extract-intelligence")
@csrf.exempt
def extract_intelligence():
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
    try:
        received_at = _parse_received_at(payload.get("received_at"))
    except ValueError as error:
        return jsonify(error="invalid_request", message=str(error)), 400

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
        subject = email.subject or ""
        body = email.body or ""
        received_at = received_at or email.received_at
    else:
        subject = payload["subject"]
        body = payload["body"]

    try:
        result = extract_email_intelligence(subject, body, received_at)
    except NLPInputError as error:
        return jsonify(error="invalid_request", message=str(error)), 400

    if email is not None:
        try:
            (
                ExtractedEntity.query.filter_by(email_id=email.id)
                .filter(ExtractedEntity.extraction_method.in_(EXTRACTION_METHODS))
                .delete(synchronize_session=False)
            )
            db.session.add_all(
                [
                    ExtractedEntity(
                        email_id=email.id,
                        entity_type=entity["entity_type"],
                        entity_value=entity["entity_value"],
                        start_position=entity["start_position"],
                        end_position=entity["end_position"],
                        source_text=entity["source_text"],
                        extraction_method=entity["extraction_method"],
                        confidence=entity["confidence"],
                    )
                    for entity in result["entities"]
                ]
            )
            analysis = EmailAnalysis(
                email_id=email.id,
                extracted_action=serialize_action_items(result),
                model_version=result["model_version"],
            )
            db.session.add(analysis)
            db.session.commit()
        except SQLAlchemyError:
            db.session.rollback()
            current_app.logger.exception(
                "Could not persist NLP extraction for email %s.", email.id
            )
            return jsonify(
                error="extraction_persistence_failed",
                message=(
                    "Extraction completed but could not be saved. Run "
                    "'flask init-db' to apply the additive entity metadata migration."
                ),
            ), 500
        result["analysis_id"] = analysis.id
        result["saved_to_email_id"] = email.id

    return jsonify(result), 200
