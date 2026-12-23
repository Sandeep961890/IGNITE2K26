"""Tests for database-backed dashboard pages and API endpoints."""

import json
import re
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from html import unescape
from urllib.parse import parse_qs, urlsplit

import pytest
from flask import Flask
from flask.testing import FlaskClient

from app import create_app
from app.extensions import db
from app.models import (
    Email,
    EmailAnalysis,
    GmailConnection,
    GmailSyncRun,
    User,
    Workflow,
)


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "dashboard-test-secret",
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
    with app.app_context():
        user = User(username="dashboard-user", email="dashboard@example.com")
        user.set_password("dashboard test password")
        db.session.add(user)
        db.session.commit()
        user_id = user.id
    test_client = app.test_client()
    with test_client.session_transaction() as session:
        session["_user_id"] = str(user_id)
        session["_fresh"] = True
    return test_client


def _email(
    subject: str,
    category: str = "Technical Support",
    priority: str = "Critical",
) -> Email:
    return Email(
        sender="person@fictional.example.com",
        recipient="support@example.com",
        subject=subject,
        body="A fictional message for dashboard testing.",
        received_at=datetime(2026, 12, 20, tzinfo=timezone.utc),
        source="CSV",
        category=category,
        priority=priority,
    )


def test_dashboard_uses_database_zero_states(client: FlaskClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert b"Your database is ready for email records" in response.data
    assert b"No emails stored yet" in response.data
    assert b"Preview sample" not in response.data

    stats = client.get("/api/dashboard/stats")
    assert stats.status_code == 200
    assert stats.get_json() == {
        "total": 0,
        "processed": 0,
        "completed": 0,
        "partially_completed": 0,
        "failed": 0,
        "processing": 0,
        "high_priority": 0,
        "pending": 0,
        "customer_complaints": 0,
        "emails_requiring_action": 0,
        "gmail_connection": {
            "authenticated": True,
            "connected": False,
            "gmail_address": None,
            "last_sync_at": None,
            "imported_emails": 0,
            "duplicates_skipped": 0,
            "synchronization_status": None,
        },
    }


def test_dashboard_handles_an_uninitialized_database() -> None:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "uninitialized-db-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
        }
    )
    client = application.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/api/dashboard/stats").status_code == 401
    assert client.get("/api/emails").status_code == 401


def test_analytics_api_uses_only_database_values(
    client: FlaskClient,
) -> None:
    live_response = client.get("/api/analytics")
    sample_response = client.get("/api/analytics?mode=sample")
    invalid_response = client.get("/api/analytics?mode=predicted")

    assert live_response.status_code == 200
    assert live_response.get_json()["is_sample"] is False
    assert sum(row["count"] for row in live_response.get_json()["categories"]) == 0
    assert sample_response.status_code == 400
    assert invalid_response.status_code == 400


def test_stats_email_search_and_filters_use_database_records(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        analyzed_email = _email("Portal outage report")
        analyzed_email.processing_status = "Completed"
        pending_email = _email(
            "Routine invoice question",
            category="Billing and Payments",
            priority="Low",
        )
        db.session.add_all([analyzed_email, pending_email])
        db.session.flush()
        db.session.add(
            EmailAnalysis(
                email_id=analyzed_email.id,
                predicted_category="Technical Support",
                predicted_priority="Critical",
            )
        )
        db.session.commit()
        analyzed_id = analyzed_email.id

    stats = client.get("/api/dashboard/stats").get_json()
    assert stats == {
        "total": 2,
        "processed": 1,
        "completed": 1,
        "partially_completed": 0,
        "failed": 0,
        "processing": 0,
        "high_priority": 1,
        "pending": 1,
        "customer_complaints": 0,
        "emails_requiring_action": 0,
        "gmail_connection": {
            "authenticated": True,
            "connected": False,
            "gmail_address": None,
            "last_sync_at": None,
            "imported_emails": 0,
            "duplicates_skipped": 0,
            "synchronization_status": None,
        },
    }

    response = client.get(
        "/api/emails?q=outage&category=Technical+Support&priority=Critical"
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["total"] == 1
    assert payload["emails"][0]["id"] == analyzed_id
    assert payload["emails"][0]["status"] == "Completed"


def test_email_detail_marks_unanalyzed_values_as_pending(
    client: FlaskClient,
    app: Flask,
) -> None:
    with app.app_context():
        email = _email("Portal access question")
        db.session.add(email)
        db.session.commit()
        email_id = email.id

    response = client.get(f"/emails/{email_id}")

    assert response.status_code == 200
    assert b"Analysis pending" in response.data
    assert b"No AI prediction is generated" in response.data
    assert b"IT Support" in response.data
    assert client.get("/emails/99999").status_code == 404


def test_all_dashboard_navigation_pages_render(client: FlaskClient) -> None:
    for path in (
        "/inbox",
        "/conversations",
        "/classification",
        "/priority",
        "/routing",
        "/analytics",
        "/actions",
        "/settings",
        "/settings?section=gmail",
    ):
        response = client.get(path)
        assert response.status_code == 200, path


def test_settings_reports_unfiltered_database_counts_and_signed_in_user(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        public_email = _email("Public support request")
        hr_email = _email(
            "Restricted HR request",
            category="Human Resources",
            priority="Low",
        )
        hr_email.processing_status = "Partially Completed"
        db.session.add_all([public_email, hr_email])
        db.session.flush()
        db.session.add(
            EmailAnalysis(
                email_id=hr_email.id,
                predicted_category="Human Resources",
            )
        )
        db.session.commit()

    response = client.get("/settings")

    assert response.status_code == 200
    assert b"Email records</span><strong>2</strong>" in response.data
    assert b"Analysis records</span><strong>1</strong>" in response.data
    assert b"Authentication</span><strong" in response.data
    assert b"Signed in" in response.data
    assert b"dashboard-user" in response.data
    assert b"Dashboard metrics may be lower" in response.data
    visible_stats = client.get("/api/dashboard/stats").get_json()
    assert visible_stats["total"] == 1


def test_guest_settings_do_not_claim_anonymous_user_is_authenticated(
    app: Flask,
) -> None:
    response = app.test_client().get("/settings")

    assert response.status_code == 200
    assert b"Guest (read-only)" in response.data
    assert b"Not signed in" in response.data
    assert b"Sign in to view" in response.data
    assert b"Sign in to connect Gmail" in response.data
    sign_in_link = re.search(
        rb'data-gmail-signin href="([^"]+)"',
        response.data,
    )
    assert sign_in_link is not None
    sign_in_url = urlsplit(unescape(sign_in_link.group(1).decode()))
    assert sign_in_url.path == "/login"
    assert parse_qs(sign_in_url.query)["next"] == [
        "/settings?section=gmail#gmail-settings"
    ]
    assert b"Available on demand" in response.data
    assert b"does not require a Gmail connection" in response.data
    assert b"Demo workspace" not in response.data


def test_dashboard_static_assets_are_available(client: FlaskClient) -> None:
    for asset in (
        "/static/css/dashboard.css",
        "/static/js/dashboard.js",
        "/static/js/charts.js",
        "/static/js/email-intelligence.js",
        "/static/js/dashboard-overview.js",
        "/static/js/dashboard-filters.js",
        "/static/js/gmail-settings.js",
    ):
        response = client.get(asset)
        assert response.status_code == 200, asset
        assert response.data, asset


def test_dashboard_apis_require_authentication(app: Flask) -> None:
    guest = app.test_client()

    for path in (
        "/api/dashboard/stats",
        "/api/analytics",
        "/api/emails",
        "/api/dashboard/urgent-emails",
        "/api/dashboard/action-items",
    ):
        response = guest.get(path)
        assert response.status_code == 401, path
        assert response.get_json()["error"] == "authentication_required"


def test_dashboard_filters_apply_across_metrics_and_lists(
    app: Flask,
    client: FlaskClient,
) -> None:
    now = datetime.now(timezone.utc)
    with app.app_context():
        email = _email(
            "Customer complaint needs a refund",
            category="Customer Complaints",
            priority="Critical",
        )
        email.received_at = now
        email.processing_status = "Completed"
        email.processing_completed_at = now
        email.urgency_score = 92
        db.session.add(email)
        db.session.flush()
        db.session.add_all(
            [
                Workflow(
                    email_id=email.id,
                    assigned_department="Customer Relations",
                    recommended_action="Review the stored complaint.",
                    workflow_status="In Progress",
                ),
                EmailAnalysis(
                    email_id=email.id,
                    extracted_action=json.dumps(
                        {
                            "action_items": [
                                {
                                    "action_text": "Please issue a refund.",
                                    "action_type": "Payment",
                                    "responsible_person": "Morgan Lee",
                                    "deadline": {
                                        "expression": "tomorrow",
                                        "normalized_date": None,
                                        "resolved": False,
                                    },
                                }
                            ],
                            "deadlines": [],
                        }
                    ),
                ),
            ]
        )
        other = _email(
            "Older technical question",
            category="Technical Support",
            priority="Low",
        )
        other.received_at = now - timedelta(days=40)
        db.session.add(other)
        db.session.commit()
        email_id = email.id

    filters = (
        "?date_range=7d&category=Customer+Complaints&priority=Critical"
        "&department=Customer+Relations&source=CSV&processing_status=Completed"
    )
    stats_response = client.get(f"/api/dashboard/stats{filters}")
    assert stats_response.status_code == 200
    stats = stats_response.get_json()
    assert stats["total"] == 1
    assert stats["customer_complaints"] == 1
    assert stats["high_priority"] == 1
    assert stats["emails_requiring_action"] == 1

    email_response = client.get(f"/api/emails{filters}&sort=priority&order=desc")
    assert email_response.status_code == 200
    assert email_response.get_json()["emails"] == [
        {
            "id": email_id,
            "sender": "person@fictional.example.com",
            "recipient": "support@example.com",
            "subject": "Customer complaint needs a refund",
            "category": "Customer Complaints",
            "priority": "Critical",
            "received_at": now.isoformat(),
            "status": "Completed",
            "processing_status": "Completed",
            "source": "CSV",
            "urgency_score": 92.0,
            "department": "Customer Relations",
            "workflow_status": "In Progress",
        }
    ]

    action_response = client.get(f"/api/dashboard/action-items{filters}")
    assert action_response.status_code == 200
    action = action_response.get_json()["action_items"][0]
    assert action["email_id"] == email_id
    assert action["action_text"] == "Please issue a refund."
    assert action["responsible_person"] == "Morgan Lee"
    assert action["deadline"]["expression"] == "tomorrow"
    assert action["workflow_status"] == "In Progress"

    urgent_response = client.get(f"/api/dashboard/urgent-emails{filters}")
    assert urgent_response.status_code == 200
    assert urgent_response.get_json()["emails"][0]["id"] == email_id

    analytics_response = client.get(f"/api/analytics{filters}")
    assert analytics_response.status_code == 200
    analytics = analytics_response.get_json()
    category_rows = {row["label"]: row["count"] for row in analytics["categories"]}
    department_rows = {row["label"]: row["count"] for row in analytics["departments"]}
    assert category_rows["Customer Complaints"] == 1
    assert len(category_rows) == 8
    assert department_rows["Customer Relations"] == 1


def test_dashboard_rejects_invalid_custom_ranges_and_filters(
    client: FlaskClient,
) -> None:
    assert client.get("/api/dashboard/stats?date_range=custom").status_code == 400
    assert client.get("/api/emails?department=Unknown").status_code == 400
    assert client.get("/api/emails?sort=body").status_code == 400


def test_dashboard_never_includes_another_users_gmail(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        owner = User(username="gmail-owner", email="gmail-owner@example.com")
        owner.set_password("owner test password")
        db.session.add(owner)
        db.session.flush()
        connection = GmailConnection(
            user_id=owner.id,
            email_address="owner@gmail.example.com",
            encrypted_credentials="encrypted-test-value",
        )
        db.session.add(connection)
        db.session.flush()
        email = _email("Private Gmail message")
        email.source = "Gmail"
        email.gmail_connection_id = connection.id
        db.session.add(email)
        db.session.commit()

    response = client.get("/api/emails?source=Gmail&date_range=all")
    assert response.status_code == 200
    assert response.get_json()["total"] == 0
    assert client.get("/api/dashboard/stats?source=Gmail&date_range=all").get_json()["total"] == 0


def test_dashboard_gmail_summary_is_private_and_credential_free(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        user = User.query.filter_by(username="dashboard-user").one()
        connection = GmailConnection(
            user_id=user.id,
            email_address="analyst@gmail.example.com",
            encrypted_credentials="never-return-this-ciphertext",
        )
        db.session.add(connection)
        db.session.flush()
        email = _email("Imported Gmail message")
        email.source = "Gmail"
        email.gmail_connection_id = connection.id
        db.session.add(email)
        db.session.add(
            GmailSyncRun(
                connection_id=connection.id,
                synchronization_status="Partial",
                already_existing=3,
            )
        )
        db.session.commit()

    response = client.get("/api/dashboard/stats?source=Gmail&date_range=all")
    assert response.status_code == 200
    summary = response.get_json()["gmail_connection"]
    assert summary == {
        "authenticated": True,
        "connected": True,
        "gmail_address": "analyst@gmail.example.com",
        "last_sync_at": None,
        "imported_emails": 1,
        "duplicates_skipped": 3,
        "synchronization_status": "Partial",
    }
    assert "encrypted_credentials" not in response.get_data(as_text=True)
    assert "never-return-this-ciphertext" not in response.get_data(as_text=True)

    settings_response = client.get("/settings")
    assert settings_response.status_code == 200
    assert b"Existing duplicates" in settings_response.data
    assert b'data-gmail-skipped-count>3</strong>' in settings_response.data
