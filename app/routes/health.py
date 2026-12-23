"""Health-check endpoint."""

from flask import Blueprint, Response, jsonify

health_bp = Blueprint("health", __name__)


@health_bp.get("/health")
def health_check() -> Response:
    """Report that the Flask application is running."""
    return jsonify(status="ok", message="Application is running")
