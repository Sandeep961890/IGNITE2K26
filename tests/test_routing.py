"""Tests for category-led routing, workflow administration, and HR privacy."""

from collections.abc import Iterator
from datetime import datetime, timezone
import re

import pytest
from flask import Flask
from flask.testing import FlaskClient

from app import create_app
from app.extensions import db
from app.models import Email, User, Workflow, WorkflowChange
from app.services.routing_service import load_routing_rules, recommend_routing
from app.services.workflow_service import (
    WorkflowValidationError,
    apply_workflow_changes,
    save_routing_recommendation,
)


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "routing-test-secret",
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


def _email(**overrides: object) -> Email:
    values: dict[str, object] = {
        "sender": "user@fictional.example.com",
        "recipient": "team@fictional.example.com",
        "subject": "Fictional service request",
        "body": "Please review the fictional request.",
        "received_at": datetime(2026, 12, 20, tzinfo=timezone.utc),
        "source": "CSV",
    }
    values.update(overrides)
    return Email(**values)


def _csrf_token(client: FlaskClient) -> str:
    response = client.get("/login")
    match = re.search(rb'<meta name="csrf-token" content="([^"]+)"', response.data)
    assert match is not None
    return match.group(1).decode()


def _sign_in(
    client: FlaskClient,
    username: str,
    password: str,
    csrf_token: str,
) -> None:
    response = client.post(
        "/login",
        data={"username": username, "password": password, "next": "/"},
        headers={"X-CSRFToken": csrf_token},
    )
    assert response.status_code == 302


def test_all_eight_categories_map_to_configured_departments() -> None:
    rules = load_routing_rules()

    expected = {
        "General Inquiry": "Administration",
        "Technical Support": "IT Support",
        "Billing and Payments": "Finance",
        "Sales and Marketing": "Sales",
        "Human Resources": "Human Resources",
        "Customer Complaints": "Customer Relations",
        "Meeting and Scheduling": "Administration",
        "Project and Business Operations": "Operations",
    }
    assert rules["category_to_department"] == expected

    for category, department in expected.items():
        result = recommend_routing(category, "Critical", 95)
        assert result["recommended_department"] == department
        assert "Immediate attention" in result["handling_instruction"]


def test_category_drives_department_and_explicit_action_drives_next_step() -> None:
    result = recommend_routing(
        "Billing and Payments",
        "Low",
        15,
        extracted_entities=[
            {"entity_type": "INVOICE_ID", "entity_value": "INV-TEST-105"}
        ],
        action_items=[
            {
                "action_text": "Verify invoice INV-TEST-105",
                "action_type": "Payment",
            }
        ],
        category_confidence=0.93,
    )

    assert result["recommended_department"] == "Finance"
    assert result["recommended_action"] == "Verify invoice INV-TEST-105"
    assert result["routing_reliability"] == "high"
    assert any(item["source"] == "extracted_entity" for item in result["routing_evidence"])


def test_missing_or_low_confidence_category_requires_human_review() -> None:
    missing = recommend_routing(None, subject="Fictional request")
    uncertain = recommend_routing(
        "Technical Support",
        category_confidence=0.2,
    )

    assert missing["recommended_department"] is None
    assert missing["requires_manual_review"] is True
    assert uncertain["recommended_department"] == "IT Support"
    assert uncertain["requires_manual_review"] is True


def test_workflow_recommendation_is_idempotent_and_does_not_replace_override(
    app: Flask,
) -> None:
    with app.app_context():
        email = _email(category="Billing and Payments")
        db.session.add(email)
        db.session.flush()
        recommendation = recommend_routing("Billing and Payments")

        workflow, created = save_routing_recommendation(email.id, recommendation)
        db.session.commit()
        assert created is True
        workflow.assigned_department = "Operations"
        workflow.recommended_action = "Manually review the fictional invoice."
        workflow.is_manually_overridden = True
        db.session.commit()

        refreshed, created_again = save_routing_recommendation(
            email.id, recommend_routing("Billing and Payments", "High")
        )
        db.session.commit()

        assert created_again is False
        assert refreshed.id == workflow.id
        assert refreshed.assigned_department == "Operations"
        assert refreshed.recommended_action == "Manually review the fictional invoice."
        assert refreshed.recommended_department == "Finance"
        assert Workflow.query.filter_by(email_id=email.id).count() == 1


def test_manual_changes_are_audited_and_completed_workflow_is_locked(
    app: Flask,
) -> None:
    with app.app_context():
        admin = User(
            username="routing-admin",
            email="routing-admin@fictional.example.com",
            is_admin=True,
        )
        admin.set_password("fictional-admin-password")
        email = _email(category="Technical Support")
        workflow = Workflow(
            email=email,
            assigned_department="IT Support",
            recommended_department="IT Support",
        )
        db.session.add_all([admin, email, workflow])
        db.session.commit()

        audit = apply_workflow_changes(
            workflow,
            {"assigned_department": "Operations", "workflow_status": "In Progress"},
            actor=admin,
            reason="Operations owns this fictional project request.",
            allowed_departments={"IT Support", "Operations"},
        )
        db.session.commit()
        assert workflow.is_manually_overridden is True
        assert {entry.field_name for entry in audit} == {
            "assigned_department",
            "workflow_status",
        }
        assert WorkflowChange.query.count() == 2

        apply_workflow_changes(
            workflow,
            {"workflow_status": "Completed"},
            actor=admin,
            reason="The fictional request has been completed.",
            allowed_departments={"IT Support", "Operations"},
        )
        db.session.commit()
        with pytest.raises(WorkflowValidationError, match="read-only"):
            apply_workflow_changes(
                workflow,
                {"assigned_department": "IT Support"},
                actor=admin,
                reason="Attempted change after completion.",
                allowed_departments={"IT Support", "Operations"},
            )


def test_workflow_api_requires_admin_and_records_valid_updates(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        regular = User(
            username="routing-user",
            email="routing-user@fictional.example.com",
        )
        regular.set_password("fictional-user-password")
        admin = User(
            username="routing-admin-api",
            email="routing-admin-api@fictional.example.com",
            is_admin=True,
        )
        admin.set_password("fictional-admin-password")
        email = _email(category="Billing and Payments")
        db.session.add_all([regular, admin, email])
        db.session.commit()
        email_id = email.id

    token = _csrf_token(client)
    _sign_in(client, "routing-user", "fictional-user-password", token)
    forbidden = client.post(
        f"/api/emails/{email_id}/workflow",
        headers={"X-CSRFToken": token},
    )
    assert forbidden.status_code == 403
    assert forbidden.get_json()["error"] == "administrator_required"

    client.post("/logout", headers={"X-CSRFToken": token})
    _sign_in(client, "routing-admin-api", "fictional-admin-password", token)
    created = client.post(
        f"/api/emails/{email_id}/workflow",
        headers={"X-CSRFToken": token},
    )
    assert created.status_code == 201
    workflow_id = created.get_json()["workflow"]["workflow_id"]

    changed = client.patch(
        f"/api/workflows/{workflow_id}",
        json={
            "assigned_department": "Operations",
            "recommended_action": "Manually review the fictional billing record.",
            "reason": "A reviewer selected the fictional operations team.",
        },
        headers={"X-CSRFToken": token},
    )
    assert changed.status_code == 200
    assert changed.get_json()["workflow"]["assigned_department"] == "Operations"
    assert changed.get_json()["workflow"]["recommended_action"] == (
        "Manually review the fictional billing record."
    )
    assert changed.get_json()["changed_fields"] == [
        "assigned_department",
        "recommended_action",
    ]

    invalid = client.patch(
        f"/api/workflows/{workflow_id}/status",
        json={"workflow_status": "Archived", "reason": "Invalid test status."},
        headers={"X-CSRFToken": token},
    )
    assert invalid.status_code == 400


def test_hr_email_is_hidden_from_non_admin_pages_and_apis(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        regular = User(
            username="privacy-user",
            email="privacy-user@fictional.example.com",
        )
        regular.set_password("fictional-user-password")
        private_email = _email(
            category="Human Resources",
            subject="Fictional confidential employee request",
        )
        db.session.add_all([regular, private_email])
        db.session.flush()
        workflow = Workflow(
            email=private_email,
            assigned_department="Human Resources",
        )
        db.session.add(workflow)
        db.session.commit()
        email_id = private_email.id
        workflow_id = workflow.id

    token = _csrf_token(client)
    _sign_in(client, "privacy-user", "fictional-user-password", token)
    assert client.get(f"/emails/{email_id}").status_code == 404
    assert client.get(f"/api/emails/{email_id}/routing").status_code == 404
    assert client.get(f"/api/emails/{email_id}/related").status_code == 404
    assert client.get(f"/api/workflows/{workflow_id}").status_code == 404
    assert client.get("/api/workflows/pending").get_json()["total"] == 0
    assert client.get("/api/analytics").get_json()["is_sample"] is False
    assert all(
        item["count"] == 0
        for item in client.get("/api/analytics").get_json()["categories"]
    )


def test_configured_department_mapping_is_used_by_routing_page(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        email = _email(category="Sales and Marketing")
        db.session.add(email)
        db.session.commit()
    rules = load_routing_rules()
    rules["category_to_department"]["Sales and Marketing"] = "Fictional Growth"
    app.config["DEPARTMENT_ROUTING_RULES"] = rules

    response = client.get("/routing")

    assert response.status_code == 200
    assert b"Fictional Growth" in response.data
    assert b"1 email" in response.data
