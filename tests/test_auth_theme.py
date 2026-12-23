"""Tests for account authentication and shared theme support."""

import re
from collections.abc import Iterator

import pytest
from flask import Flask
from flask.testing import FlaskClient
from sqlalchemy import inspect, text
from werkzeug.test import TestResponse

from app import create_app
from app.extensions import db
from app.models import User


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "auth-theme-test-secret",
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


def _csrf_token(client: FlaskClient, path: str = "/login") -> str:
    response = client.get(path)
    match = re.search(rb'<meta name="csrf-token" content="([^"]+)"', response.data)
    assert match is not None
    return match.group(1).decode()


def _post(
    client: FlaskClient,
    path: str,
    data: dict[str, str],
) -> TestResponse:
    return client.post(
        path,
        data=data,
        headers={"X-CSRFToken": _csrf_token(client, path)},
    )


def _create_user(app: Flask, username: str, email: str) -> None:
    with app.app_context():
        user = User(username=username, email=email)
        user.set_password("valid password 123")
        db.session.add(user)
        db.session.commit()


def _signup_data(**overrides: str) -> dict[str, str]:
    data = {
        "full_name": "Taylor Example",
        "username": "taylor.example",
        "email": "taylor@example.test",
        "password": "StrongPassword123",
        "confirm_password": "StrongPassword123",
        "next": "/",
    }
    data.update(overrides)
    return data


def test_signup_creates_hashed_non_admin_account_and_signs_user_in(
    app: Flask,
    client: FlaskClient,
) -> None:
    response = _post(client, "/signup", _signup_data())

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/")
    dashboard = client.get("/")
    assert dashboard.status_code == 200
    assert b"Taylor Example" in dashboard.data
    with app.app_context():
        user = User.query.one()
        assert user.full_name == "Taylor Example"
        assert user.is_admin is False
        assert user.password_hash != "StrongPassword123"
        assert user.check_password("StrongPassword123")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("username", "EXISTING", "That username is already in use."),
        ("email", "EXISTING@example.test", "That email address is already in use."),
    ],
)
def test_signup_rejects_duplicate_username_and_email(
    app: Flask,
    client: FlaskClient,
    field: str,
    value: str,
    message: str,
) -> None:
    _create_user(app, "existing", "existing@example.test")

    response = _post(client, "/signup", _signup_data(**{field: value}))

    assert response.status_code == 200
    assert message.encode() in response.data
    with app.app_context():
        assert User.query.count() == 1


def test_signup_rejects_invalid_email_and_mismatched_passwords(
    client: FlaskClient,
) -> None:
    response = _post(
        client,
        "/signup",
        _signup_data(email="not-an-email", confirm_password="Different123"),
    )

    assert response.status_code == 200
    assert b"Enter a valid email address." in response.data
    assert b"Password and confirmation do not match." in response.data


def test_signup_requires_csrf_token(client: FlaskClient) -> None:
    response = client.post("/signup", data=_signup_data())

    assert response.status_code == 400


@pytest.mark.parametrize("identifier", ["account-user", "account@example.test"])
def test_login_accepts_username_or_email_and_remember_me(
    app: Flask,
    client: FlaskClient,
    identifier: str,
) -> None:
    _create_user(app, "account-user", "account@example.test")

    response = _post(
        client,
        "/login",
        {
            "identifier": identifier,
            "password": "valid password 123",
            "remember_me": "on",
            "next": "/",
        },
    )

    assert response.status_code == 302
    remember_cookie = response.headers.get("Set-Cookie", "")
    assert "remember_token=" in remember_cookie
    assert "HttpOnly" in remember_cookie
    assert "SameSite=Lax" in remember_cookie


def test_invalid_login_and_logout(client: FlaskClient) -> None:
    invalid_response = _post(
        client,
        "/login",
        {"identifier": "unknown@example.test", "password": "wrong", "next": "/"},
    )
    assert invalid_response.status_code == 200
    assert b"The email/username or password is incorrect." in invalid_response.data

    _create_user_from_client(client)
    login_response = _post(
        client,
        "/login",
        {
            "identifier": "logout-user",
            "password": "valid password 123",
            "next": "/",
        },
    )
    assert login_response.status_code == 302
    logout_response = client.post(
        "/logout",
        headers={"X-CSRFToken": _csrf_token(client, "/")},
    )
    assert logout_response.status_code == 302
    assert client.get("/actions").status_code == 302


def _create_user_from_client(client: FlaskClient) -> None:
    app = client.application
    _create_user(app, "logout-user", "logout@example.test")


def test_successful_login_rejects_external_next_url(
    app: Flask,
    client: FlaskClient,
) -> None:
    _create_user(app, "safe-user", "safe@example.test")

    response = _post(
        client,
        "/login",
        {
            "identifier": "safe@example.test",
            "password": "valid password 123",
            "next": "//attacker.example",
        },
    )

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/")


def test_theme_controls_and_stylesheet_are_available_on_auth_pages(
    client: FlaskClient,
) -> None:
    for path in ("/login", "/signup"):
        response = client.get(path)
        assert response.status_code == 200
        assert b'data-theme="dark"' in response.data
        assert b"data-theme-toggle" in response.data
        assert b"iei-theme" in response.data
        assert b"css/theme.css" in response.data
    assert b"data-password-toggle" in client.get("/login").data
    assert b"data-password-toggle" in client.get("/signup").data


def test_auth_pages_use_cyan_redesign(client: FlaskClient) -> None:
    login = client.get("/login")
    signup = client.get("/signup")

    assert login.status_code == 200
    assert b"auth-shell" in login.data
    assert b"Welcome back" in login.data
    assert b"Intelligent Email Intelligence" in login.data
    assert b'data-auth-submit' in login.data

    assert signup.status_code == 200
    assert b"auth-shell-register" in signup.data
    assert b"Create Account" in signup.data
    assert b'data-confirm-error' in signup.data


def test_init_db_adds_full_name_without_removing_legacy_user_data() -> None:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "auth-migration-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
        }
    )
    with application.app_context():
        with db.engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE TABLE users ("
                    "id INTEGER PRIMARY KEY, "
                    "username VARCHAR(80) NOT NULL UNIQUE, "
                    "email VARCHAR(255) NOT NULL UNIQUE, "
                    "password_hash VARCHAR(255) NOT NULL, "
                    "created_at DATETIME NOT NULL, "
                    "updated_at DATETIME NOT NULL, "
                    "is_active BOOLEAN NOT NULL, "
                    "is_admin BOOLEAN NOT NULL DEFAULT 0)"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO users "
                    "(username, email, password_hash, created_at, updated_at, "
                    "is_active, is_admin) VALUES "
                    "('legacy', 'legacy@example.test', 'hash', "
                    "'2025-01-01', '2025-01-01', 1, 0)"
                )
            )

    result = application.test_cli_runner().invoke(args=["init-db"])

    assert result.exit_code == 0, result.output
    with application.app_context():
        columns = {column["name"] for column in inspect(db.engine).get_columns("users")}
        assert "full_name" in columns
        legacy_user = db.session.execute(
            text("SELECT username, email FROM users WHERE username = 'legacy'")
        ).one()
        assert legacy_user == ("legacy", "legacy@example.test")
        db.session.remove()
        db.drop_all()
