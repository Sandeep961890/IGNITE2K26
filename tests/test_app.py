"""Tests for the Flask application foundation."""

import pytest
from flask import Flask
from flask.testing import FlaskClient

from app import create_app


@pytest.fixture
def app() -> Flask:
    return create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "PROPAGATE_EXCEPTIONS": False,
        }
    )


@pytest.fixture
def client(app: Flask) -> FlaskClient:
    return app.test_client()


def test_health_check_returns_json(client: FlaskClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {
        "status": "ok",
        "message": "Application is running",
    }


def test_unknown_route_uses_custom_not_found_handler(
    client: FlaskClient,
) -> None:
    response = client.get("/missing")

    assert response.status_code == 404
    assert response.get_json() == {
        "error": "not_found",
        "message": "The requested resource was not found.",
    }


def test_internal_error_uses_generic_custom_handler(
    app: Flask,
    client: FlaskClient,
) -> None:
    @app.get("/test-error")
    def trigger_error() -> None:
        raise RuntimeError("private exception details")

    response = client.get("/test-error")

    assert response.status_code == 500
    assert response.get_json() == {
        "error": "internal_server_error",
        "message": "An internal server error occurred.",
    }
    assert b"private exception details" not in response.data


def test_production_requires_an_explicit_secret_key() -> None:
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        create_app(
            {
                "APP_ENV": "production",
                "SECRET_KEY": None,
                "SQLALCHEMY_DATABASE_URI": "sqlite://",
            }
        )
