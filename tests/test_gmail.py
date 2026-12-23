"""Mocked OAuth, MIME parsing, synchronization, and ownership tests."""

import base64
from collections.abc import Iterator
from datetime import datetime, timezone
import re
from urllib.parse import parse_qs, urlparse, urlsplit

import pytest
from cryptography.fernet import Fernet
from flask import Flask
from flask.testing import FlaskClient
from google.oauth2.credentials import Credentials
from google.auth.exceptions import RefreshError

from app import create_app
from app.extensions import db
from app.models import Email, GmailConnection, GmailSyncRun, User
from app.services.gmail_api import (
    GmailMessageParseError,
    fetch_gmail_messages,
    parse_gmail_message,
)
from app.services.gmail_oauth import (
    GMAIL_READONLY_SCOPE,
    GmailAuthorizationRevoked,
    GmailCredentialsUnavailable,
    authorize_gmail,
    decrypt_credentials,
    encrypt_credentials,
    refresh_credentials,
)
from app.services.gmail_sync import (
    GmailSyncAlreadyRunning,
    save_gmail_email,
    synchronize_gmail_inbox,
)


@pytest.fixture
def app() -> Iterator[Flask]:
    application = create_app(
        {
            "APP_ENV": "testing",
            "SECRET_KEY": "gmail-test-secret",
            "SQLALCHEMY_DATABASE_URI": "sqlite://",
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
            "GOOGLE_REDIRECT_URI": "http://127.0.0.1:5000/gmail/oauth/callback",
            "GOOGLE_TOKEN_ENCRYPTION_KEY": Fernet.generate_key().decode("ascii"),
            "GMAIL_MAX_EMAILS": 25,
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


def _user(username: str) -> User:
    user = User(username=username, email=f"{username}@example.com")
    user.set_password("test-password")
    db.session.add(user)
    db.session.flush()
    return user


def _sign_in(client: FlaskClient, username: str) -> None:
    login_page = client.get("/login")
    match = re.search(
        rb'<meta name="csrf-token" content="([^"]+)"',
        login_page.data,
    )
    assert match is not None
    response = client.post(
        "/login",
        data={"username": username, "password": "test-password", "next": "/"},
        headers={"X-CSRFToken": match.group(1).decode()},
    )
    assert response.status_code == 302


def _gmail_email(connection: GmailConnection, message_id: str) -> Email:
    return Email(
        external_email_id=message_id,
        sender="sender@gmail.com",
        recipient="owner@gmail.com",
        subject="Inbox message",
        body="Message body",
        received_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        source="Gmail",
        gmail_connection=connection,
    )


def test_authorization_url_uses_only_readonly_scope() -> None:
    authorization_url, state = authorize_gmail(
        "client-id",
        "client-secret",
        "http://127.0.0.1:5000/gmail/oauth/callback",
    )
    query = parse_qs(urlparse(authorization_url).query)

    assert state
    assert query["scope"] == [GMAIL_READONLY_SCOPE]
    assert query["access_type"] == ["offline"]


def test_connect_route_uses_configured_callback_and_stores_oauth_state(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        user = _user("connect-owner")
        db.session.commit()
        user_id = user.id
    _sign_in(client, "connect-owner")

    response = client.get("/gmail/connect")

    assert response.status_code == 302
    authorization = urlparse(response.headers["Location"])
    query = parse_qs(authorization.query)
    assert authorization.scheme == "https"
    assert authorization.netloc == "accounts.google.com"
    assert query["redirect_uri"] == [
        "http://127.0.0.1:5000/gmail/oauth/callback"
    ]
    assert query["scope"] == [GMAIL_READONLY_SCOPE]
    with client.session_transaction() as user_session:
        assert user_session["gmail_oauth_state"] == query["state"][0]
        assert user_session["gmail_oauth_user_id"] == user_id


def test_gmail_config_status_reports_booleans_without_secrets(app: Flask) -> None:
    output = app.test_cli_runner().invoke(args=["gmail-config-status"])

    assert output.exit_code == 0
    assert "GOOGLE_CLIENT_ID_CONFIGURED=True" in output.output
    assert "GOOGLE_CLIENT_SECRET_CONFIGURED=True" in output.output
    assert "GOOGLE_REDIRECT_URI_MATCHES_LOCAL_CALLBACK=True" in output.output
    assert "GOOGLE_TOKEN_ENCRYPTION_KEY_VALID=True" in output.output
    assert "GMAIL_CONFIG_READY=True" in output.output
    assert "test-client-secret" not in output.output
    assert app.config["GOOGLE_TOKEN_ENCRYPTION_KEY"] not in output.output


def test_gmail_config_status_marks_invalid_encryption_key_not_ready(
    app: Flask,
) -> None:
    app.config["GOOGLE_TOKEN_ENCRYPTION_KEY"] = "not-a-fernet-key"

    output = app.test_cli_runner().invoke(args=["gmail-config-status"])

    assert output.exit_code == 0
    assert "GOOGLE_TOKEN_ENCRYPTION_KEY_VALID=False" in output.output
    assert "GMAIL_CONFIG_READY=False" in output.output
    assert "not-a-fernet-key" not in output.output


def test_configuration_ready_requires_exact_local_callback(
    app: Flask,
) -> None:
    from app.routes.gmail import _configuration_ready

    with app.app_context():
        assert _configuration_ready() is True
        app.config["GOOGLE_REDIRECT_URI"] = "http://localhost:5000/gmail/oauth/callback"
        assert _configuration_ready() is False


def test_credentials_are_encrypted_and_bound_to_encryption_key(app: Flask) -> None:
    with app.app_context():
        key = app.config["GOOGLE_TOKEN_ENCRYPTION_KEY"]
        credentials = Credentials(
            token="private-access-token",
            refresh_token="private-refresh-token",
            token_uri="https://oauth2.googleapis.com/token",
            client_id="test-client-id",
            client_secret="test-client-secret",
            scopes=[GMAIL_READONLY_SCOPE],
        )
        ciphertext = encrypt_credentials(credentials, key)

        assert "private-access-token" not in ciphertext
        restored = decrypt_credentials(
            ciphertext,
            key,
            "test-client-id",
            "test-client-secret",
        )
        assert restored.token == "private-access-token"
        assert restored.refresh_token == "private-refresh-token"
        with pytest.raises(GmailCredentialsUnavailable):
            decrypt_credentials(
                ciphertext,
                Fernet.generate_key().decode("ascii"),
                "test-client-id",
                "test-client-secret",
            )


def test_expired_tokens_refresh_and_revoked_tokens_require_reauthorization() -> None:
    class ExpiredCredentials:
        expired = True
        refresh_token = "refresh-token"

        def __init__(self):
            self.refreshed = False

        def refresh(self, request):
            self.refreshed = True

    credentials = ExpiredCredentials()
    assert refresh_credentials(credentials) is True
    assert credentials.refreshed is True

    without_refresh_token = ExpiredCredentials()
    without_refresh_token.refresh_token = None
    with pytest.raises(GmailAuthorizationRevoked, match="Reconnect"):
        refresh_credentials(without_refresh_token)

    revoked_credentials = ExpiredCredentials()

    def fail_refresh(request):
        raise RefreshError("revoked")

    revoked_credentials.refresh = fail_refresh
    with pytest.raises(GmailAuthorizationRevoked, match="Reconnect"):
        refresh_credentials(revoked_credentials)


def test_gmail_callback_validates_state_and_stores_ciphertext(
    app: Flask,
    client: FlaskClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with app.app_context():
        user = _user("owner")
        db.session.commit()
        user_id = user.id
    _sign_in(client, "owner")

    class FakeRequest:
        def execute(self, **kwargs):
            assert kwargs == {"num_retries": 3}
            return {"emailAddress": "Owner@gmail.com"}

    class FakeUsers:
        def getProfile(self, **kwargs):
            assert kwargs == {"userId": "me"}
            return FakeRequest()

    class FakeService:
        def users(self):
            return FakeUsers()

    credentials = Credentials(
        token="do-not-store-plaintext",
        refresh_token="refresh-token",
        token_uri="https://oauth2.googleapis.com/token",
        client_id="test-client-id",
        client_secret="test-client-secret",
        scopes=[GMAIL_READONLY_SCOPE],
    )
    monkeypatch.setattr(
        "app.routes.gmail.exchange_gmail_code",
        lambda *args: credentials,
    )
    monkeypatch.setattr(
        "app.routes.gmail.build_gmail_api",
        lambda unused_credentials: FakeService(),
    )
    monkeypatch.setattr(
        "app.routes.gmail.synchronize_gmail_inbox",
        lambda *args, **kwargs: {
            "synchronization_status": "success",
            "newly_imported": 0,
        },
    )

    with client.session_transaction() as session:
        session["gmail_oauth_state"] = "expected-state"
        session["gmail_oauth_user_id"] = user_id
    response = client.get(
        "/gmail/oauth/callback?state=wrong-state&code=authorization-code"
    )
    assert response.status_code == 400

    with client.session_transaction() as session:
        session["gmail_oauth_state"] = "expected-state"
        session["gmail_oauth_user_id"] = user_id
    response = client.get(
        "/gmail/oauth/callback?state=expected-state&code=authorization-code"
    )
    assert response.status_code == 302
    assert "gmail_connected=1" in response.headers["Location"]
    assert client.get("/api/gmail/status").get_json()["connected"] is True

    with app.app_context():
        connection = GmailConnection.query.one()
        assert connection.email_address == "owner@gmail.com"
        assert connection.is_connected
        assert "do-not-store-plaintext" not in connection.encrypted_credentials


def test_authorization_denial_is_handled_after_state_validation(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        user = _user("denied")
        db.session.commit()
        user_id = user.id
    _sign_in(client, "denied")
    with client.session_transaction() as session:
        session["gmail_oauth_state"] = "valid-state"
        session["gmail_oauth_user_id"] = user_id

    response = client.get(
        "/gmail/oauth/callback?error=access_denied&state=valid-state"
    )
    assert response.status_code == 302
    assert "gmail_error=authorization_denied" in response.headers["Location"]


def test_nested_mime_message_decodes_headers_body_and_attachment_metadata() -> None:
    def encoded(value: str) -> str:
        return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")

    message = {
        "id": "gmail-123",
        "threadId": "thread-456",
        "internalDate": "1798761600000",
        "payload": {
            "headers": [
                {"name": "From", "value": "=?utf-8?b?Sm9yZGFuIEV4YW1wbGU=?= <jordan@gmail.com>"},
                {"name": "To", "value": "owner@example.com"},
                {"name": "Cc", "value": "Copy Person <copy@example.com>"},
                {"name": "Subject", "value": "=?utf-8?b?SW52b2ljZSB1cGRhdGU=?="},
                {"name": "Message-ID", "value": "<message-123@example.com>"},
                {"name": "In-Reply-To", "value": "<parent@example.com>"},
                {"name": "References", "value": "<root@example.com> <parent@example.com>"},
            ],
            "mimeType": "multipart/mixed",
            "parts": [
                {
                    "mimeType": "multipart/alternative",
                    "parts": [
                        {
                            "mimeType": "text/plain",
                            "body": {"data": encoded("Please review invoice INV-123.")},
                        },
                        {
                            "mimeType": "text/html",
                            "body": {"data": encoded("<p>HTML fallback</p>")},
                        },
                    ],
                },
                {
                    "mimeType": "application/pdf",
                    "filename": "=?utf-8?b?aW52b2ljZS5wZGY=?=",
                    "body": {"attachmentId": "not-downloaded", "size": 1234},
                },
            ],
        },
    }

    parsed = parse_gmail_message(message)

    assert parsed["external_email_id"] == "gmail-123"
    assert parsed["gmail_thread_id"] == "thread-456"
    assert parsed["sender"] == "Jordan Example <jordan@gmail.com>"
    assert parsed["subject"] == "Invoice update"
    assert parsed["body"] == "Please review invoice INV-123."
    assert parsed["cc_recipients"] == ["Copy Person <copy@example.com>"]
    assert parsed["message_id"] == "<message-123@example.com>"
    assert parsed["in_reply_to"] == "<parent@example.com>"
    assert parsed["references"] == "<root@example.com> <parent@example.com>"
    assert parsed["attachment_metadata"] == [
        {"filename": "invoice.pdf", "mime_type": "application/pdf", "size": 1234}
    ]
    assert parsed["received_at"].tzinfo is not None


def test_message_listing_paginates_until_requested_count() -> None:
    calls: list[dict[str, object]] = []

    class FakeRequest:
        def __init__(self, arguments):
            self.arguments = arguments

        def execute(self, **kwargs):
            assert kwargs == {"num_retries": 3}
            calls.append(self.arguments)
            if "pageToken" not in self.arguments:
                return {
                    "messages": [{"id": "one"}, {"id": "two"}],
                    "nextPageToken": "next-page",
                }
            return {"messages": [{"id": "three"}]}

    class FakeMessages:
        def list(self, **kwargs):
            return FakeRequest(kwargs)

    class FakeUsers:
        def messages(self):
            return FakeMessages()

    class FakeService:
        def users(self):
            return FakeUsers()

    results = fetch_gmail_messages(FakeService(), max_results=3)
    assert results == [{"id": "one"}, {"id": "two"}, {"id": "three"}]
    assert calls[0]["labelIds"] == ["INBOX"]
    assert calls[1]["pageToken"] == "next-page"


def test_duplicate_message_is_not_overwritten(app: Flask) -> None:
    with app.app_context():
        owner = _user("duplicate-owner")
        connection = GmailConnection(user=owner, encrypted_credentials="encrypted")
        db.session.add(connection)
        db.session.flush()
        parsed = {
            "external_email_id": "duplicate-id",
            "sender": "sender@gmail.com",
            "recipient": "owner@gmail.com",
            "received_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
            "subject": "First subject",
            "body": "First body",
        }
        email, result = save_gmail_email(connection, parsed)
        assert result == "newly_imported"
        db.session.commit()
        email.category = "Manually corrected"
        email.priority = "High"
        db.session.commit()

        repeated, result = save_gmail_email(
            connection,
            {**parsed, "subject": "Changed subject", "body": "Changed body"},
        )

        assert result == "already_existing"
        assert repeated.id == email.id
        assert repeated.subject == "First subject"
        assert repeated.category == "Manually corrected"
        assert repeated.priority == "High"


def test_duplicate_sync_is_rejected_while_connection_is_running(
    app: Flask,
) -> None:
    from app.services.gmail_sync import _lock_for_connection

    with app.app_context():
        owner = _user("lock-owner")
        connection = GmailConnection(user=owner, encrypted_credentials="encrypted")
        db.session.add(connection)
        db.session.commit()
        lock = _lock_for_connection(connection.id)
        assert lock.acquire(blocking=False)
        try:
            with pytest.raises(GmailSyncAlreadyRunning):
                synchronize_gmail_inbox(
                    connection,
                    client_id="test-client-id",
                    client_secret="test-client-secret",
                    encryption_key=Fernet.generate_key().decode("ascii"),
                )
        finally:
            lock.release()


def test_sync_keeps_imported_messages_when_another_message_is_malformed(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with app.app_context():
        owner = _user("sync-owner")
        connection = GmailConnection(user=owner, encrypted_credentials="encrypted")
        db.session.add(connection)
        db.session.commit()

        class FakeCredentials:
            pass

        monkeypatch.setattr(
            "app.services.gmail_sync.decrypt_credentials",
            lambda *args: FakeCredentials(),
        )
        monkeypatch.setattr(
            "app.services.gmail_sync.refresh_credentials",
            lambda credentials: False,
        )
        monkeypatch.setattr(
            "app.services.gmail_sync.build_gmail_api",
            lambda credentials: object(),
        )
        monkeypatch.setattr(
            "app.services.gmail_sync.fetch_gmail_messages",
            lambda *args, **kwargs: [{"id": "good"}, {"id": "malformed"}],
        )
        monkeypatch.setattr(
            "app.services.gmail_sync.fetch_gmail_message_details",
            lambda service, message_id: {"id": message_id},
        )

        def parse(message):
            if message["id"] == "malformed":
                raise GmailMessageParseError("Invalid message")
            return {
                "external_email_id": "good",
                "sender": "sender@gmail.com",
                "recipient": "owner@gmail.com",
                "received_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
                "subject": "Stored message",
                "body": "Stored body",
            }

        monkeypatch.setattr("app.services.gmail_sync.parse_gmail_message", parse)

        summary = synchronize_gmail_inbox(
            connection,
            client_id="client",
            client_secret="secret",
            encryption_key=app.config["GOOGLE_TOKEN_ENCRYPTION_KEY"],
            max_emails=2,
        )

        assert summary["total_fetched"] == 2
        assert summary["newly_imported"] == 1
        assert summary["skipped"] == 1
        assert summary["synchronization_status"] == "partial"
        assert Email.query.filter_by(external_email_id="good").one().subject == "Stored message"
        assert GmailSyncRun.query.one().synchronization_status == "Partial"


def test_gmail_email_and_history_are_isolated_by_application_user(
    app: Flask,
    client: FlaskClient,
) -> None:
    with app.app_context():
        owner = _user("mail-owner")
        other = _user("mail-other")
        connection = GmailConnection(
            user=owner,
            email_address="owner@gmail.com",
            encrypted_credentials="encrypted",
        )
        db.session.add(connection)
        db.session.flush()
        email = _gmail_email(connection, "owner-message")
        db.session.add(email)
        db.session.commit()
        email_id = email.id

    assert client.get("/api/gmail/status").status_code == 401

    other_client = app.test_client()
    _sign_in(other_client, "mail-other")
    status = other_client.get("/api/gmail/status").get_json()
    assert status["connected"] is False
    assert status["configured"] is True
    assert status["scope"] == GMAIL_READONLY_SCOPE
    assert other_client.get("/api/gmail/emails").get_json()["total"] == 0
    all_emails = other_client.get("/api/emails").get_json()
    assert all(item["id"] != email_id for item in all_emails["emails"])
    assert other_client.get("/api/emails?source=Gmail").get_json()["total"] == 0
    inbox_page = other_client.get("/inbox?source=Gmail")
    assert inbox_page.status_code == 200
    assert b'name="source"' in inbox_page.data
    settings_page = other_client.get("/settings")
    assert b"data-gmail-sync" in settings_page.data
    assert b"data-gmail-disconnect" in settings_page.data
    connect_link = re.search(
        rb'data-gmail-connect href="([^"]+)"',
        settings_page.data,
    )
    assert connect_link is not None
    assert urlsplit(connect_link.group(1).decode()).path == "/gmail/connect"


def test_gmail_sync_api_validates_options_before_running(
    app: Flask,
) -> None:
    with app.app_context():
        user = _user("validation-user")
        db.session.commit()
    validation_client = app.test_client()
    _sign_in(validation_client, "validation-user")
    settings_page = validation_client.get("/settings")
    match = re.search(
        rb'<meta name="csrf-token" content="([^"]+)"',
        settings_page.data,
    )
    assert match is not None

    response = validation_client.post(
        "/api/gmail/sync",
        json={"max_emails": True},
        headers={"X-CSRFToken": match.group(1).decode()},
    )

    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_request"


def test_conversation_sync_for_one_user_does_not_delete_other_users_conversation(
    app: Flask,
) -> None:
    from app.services.conversation_service import group_conversations, persist_conversations
    from app.models import Conversation

    with app.app_context():
        first_user = _user("conversation-owner-one")
        second_user = _user("conversation-owner-two")
        first_connection = GmailConnection(user=first_user, encrypted_credentials="one")
        second_connection = GmailConnection(user=second_user, encrypted_credentials="two")
        db.session.add_all([first_connection, second_connection])
        db.session.flush()
        first_email = _gmail_email(first_connection, "conversation-one")
        first_email.message_id = "<conversation-one@example.com>"
        first_reply = _gmail_email(first_connection, "conversation-one-reply")
        first_reply.in_reply_to = "<conversation-one@example.com>"
        second_email = _gmail_email(second_connection, "conversation-two")
        db.session.add_all([first_email, first_reply, second_email])
        db.session.flush()

        first_group = group_conversations([first_email, first_reply])
        persist_conversations(first_group, [first_email.id, first_reply.id])
        db.session.commit()
        first_conversation = Conversation.query.one()
        first_key = first_conversation.conversation_key

        second_group = group_conversations([second_email])
        persist_conversations(second_group, [second_email.id])
        db.session.commit()

        assert Conversation.query.filter_by(conversation_key=first_key).one().emails == [
            first_email,
            first_reply,
        ]


def test_database_initialization_is_repeatable_and_preserves_records(
    app: Flask,
) -> None:
    with app.app_context():
        user = _user("migration-user")
        email = Email(
            external_email_id="preserved-record",
            sender="sender@example.com",
            recipient="recipient@example.com",
            subject="Keep this message",
            body="Existing data must remain.",
            received_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
            source="CSV",
        )
        db.session.add(email)
        db.session.commit()
        user_id = user.id
        email_id = email.id

    runner = app.test_cli_runner()
    first = runner.invoke(args=["init-db"])
    second = runner.invoke(args=["init-db"])

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    with app.app_context():
        assert db.session.get(User, user_id) is not None
        assert db.session.get(Email, email_id).subject == "Keep this message"
