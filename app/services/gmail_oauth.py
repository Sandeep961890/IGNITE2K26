"""Google OAuth helpers with encrypted, per-user credential serialization."""

import json
from datetime import datetime
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from oauthlib.oauth2 import OAuth2Error
from requests import RequestException

GMAIL_READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
GOOGLE_AUTH_URI = "https://accounts.google.com/o/oauth2/auth"
GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"


class GmailOAuthError(RuntimeError):
    """A safe, user-displayable Gmail authorization failure."""


class GmailCredentialsUnavailable(GmailOAuthError):
    """Encrypted credentials cannot be safely loaded or refreshed."""


class GmailAuthorizationRevoked(GmailCredentialsUnavailable):
    """Google no longer accepts an account's previously stored refresh token."""


def validate_encryption_key(encryption_key: str | None) -> None:
    """Fail early unless the configured Fernet key can encrypt local tokens."""
    if not isinstance(encryption_key, str) or not encryption_key.strip():
        raise GmailCredentialsUnavailable(
            "GOOGLE_TOKEN_ENCRYPTION_KEY is required for secure credential storage."
        )
    try:
        Fernet(encryption_key.strip().encode("ascii"))
    except (UnicodeEncodeError, ValueError) as error:
        raise GmailCredentialsUnavailable(
            "GOOGLE_TOKEN_ENCRYPTION_KEY must be a valid Fernet key."
        ) from error


def _client_config(
    client_id: str | None,
    client_secret: str | None,
    redirect_uri: str | None,
) -> dict[str, dict[str, Any]]:
    if not all(
        isinstance(value, str) and value.strip()
        for value in (client_id, client_secret, redirect_uri)
    ):
        raise GmailOAuthError(
            "Gmail OAuth is not configured. Set the Google client ID, secret, "
            "and redirect URI in the local environment."
        )
    return {
        "web": {
            "client_id": client_id.strip(),
            "client_secret": client_secret.strip(),
            "auth_uri": GOOGLE_AUTH_URI,
            "token_uri": GOOGLE_TOKEN_URI,
            "redirect_uris": [redirect_uri.strip()],
        }
    }


def _flow(
    client_id: str | None,
    client_secret: str | None,
    redirect_uri: str | None,
    state: str | None = None,
) -> Flow:
    config = _client_config(client_id, client_secret, redirect_uri)
    flow = Flow.from_client_config(
        config,
        scopes=[GMAIL_READONLY_SCOPE],
        state=state,
    )
    flow.redirect_uri = redirect_uri.strip()
    return flow


def authorize_gmail(
    client_id: str | None,
    client_secret: str | None,
    redirect_uri: str | None,
    state: str | None = None,
) -> tuple[str, str]:
    """Return Google's consent URL and its CSRF state value."""
    flow = _flow(client_id, client_secret, redirect_uri, state)
    authorization_url, returned_state = flow.authorization_url(
        access_type="offline",
        prompt="consent",
    )
    if not returned_state:
        raise GmailOAuthError("Google did not provide an OAuth state value.")
    return authorization_url, returned_state


def exchange_gmail_code(
    code: str,
    state: str,
    client_id: str | None,
    client_secret: str | None,
    redirect_uri: str | None,
) -> Credentials:
    """Exchange an OAuth authorization code and enforce the requested scope."""
    if not isinstance(code, str) or not code.strip():
        raise GmailOAuthError("Google did not return an authorization code.")
    flow = _flow(client_id, client_secret, redirect_uri, state)
    try:
        flow.fetch_token(code=code)
    except (OAuth2Error, RefreshError, RequestException, ValueError) as error:
        raise GmailOAuthError(
            "Google authorization could not be completed. Try connecting again."
        ) from error
    credentials = flow.credentials
    granted_scopes = set(credentials.scopes or [])
    if granted_scopes and granted_scopes != {GMAIL_READONLY_SCOPE}:
        raise GmailOAuthError(
            "Google returned scopes outside the Gmail read-only permission."
        )
    if not credentials.token:
        raise GmailOAuthError("Google did not return usable Gmail credentials.")
    return credentials


def encrypt_credentials(credentials: Credentials, encryption_key: str | None) -> str:
    """Serialize only refreshable OAuth fields and encrypt them using Fernet."""
    validate_encryption_key(encryption_key)
    scopes = list(credentials.scopes or [GMAIL_READONLY_SCOPE])
    if set(scopes) != {GMAIL_READONLY_SCOPE}:
        raise GmailCredentialsUnavailable(
            "Only Gmail read-only credentials can be stored."
        )
    payload = {
        "token": credentials.token,
        "refresh_token": credentials.refresh_token,
        "token_uri": credentials.token_uri or GOOGLE_TOKEN_URI,
        "scopes": scopes,
        "expiry": credentials.expiry.isoformat() if credentials.expiry else None,
    }
    try:
        cipher = Fernet(encryption_key.strip().encode("ascii"))
        return cipher.encrypt(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
    except (UnicodeEncodeError, ValueError) as error:
        raise GmailCredentialsUnavailable(
            "GOOGLE_TOKEN_ENCRYPTION_KEY must be a valid Fernet key."
        ) from error


def decrypt_credentials(
    ciphertext: str | None,
    encryption_key: str | None,
    client_id: str | None,
    client_secret: str | None,
) -> Credentials:
    """Decrypt a user's token and reconstruct credentials using env secrets."""
    if not ciphertext:
        raise GmailCredentialsUnavailable("No connected Gmail credentials were found.")
    validate_encryption_key(encryption_key)
    if not isinstance(client_id, str) or not client_id.strip():
        raise GmailCredentialsUnavailable("Google OAuth client configuration is missing.")
    try:
        cipher = Fernet(encryption_key.strip().encode("ascii"))
        payload = json.loads(cipher.decrypt(ciphertext.encode("ascii")))
    except (InvalidToken, UnicodeEncodeError, ValueError, json.JSONDecodeError) as error:
        raise GmailCredentialsUnavailable(
            "Stored Gmail credentials could not be decrypted. Reconnect the account."
        ) from error
    if not isinstance(payload, dict) or set(payload.get("scopes", [])) != {
        GMAIL_READONLY_SCOPE
    }:
        raise GmailCredentialsUnavailable(
            "Stored Gmail credentials do not have the required read-only scope."
        )
    expiry_value = payload.get("expiry")
    try:
        expiry = datetime.fromisoformat(expiry_value) if expiry_value else None
    except (TypeError, ValueError) as error:
        raise GmailCredentialsUnavailable(
            "Stored Gmail credentials have an invalid expiration time."
        ) from error
    return Credentials(
        token=payload.get("token"),
        refresh_token=payload.get("refresh_token"),
        token_uri=payload.get("token_uri") or GOOGLE_TOKEN_URI,
        client_id=client_id.strip(),
        client_secret=client_secret,
        scopes=[GMAIL_READONLY_SCOPE],
        expiry=expiry,
    )


def refresh_credentials(credentials: Credentials) -> bool:
    """Refresh expired credentials; return whether a refresh was performed."""
    if not credentials.expired:
        return False
    if not credentials.refresh_token:
        raise GmailAuthorizationRevoked(
            "Gmail authorization expired. Reconnect the account."
        )
    try:
        credentials.refresh(Request())
    except RefreshError as error:
        raise GmailAuthorizationRevoked(
            "Gmail authorization was revoked or expired. Reconnect the account."
        ) from error
    return True


def build_gmail_api(credentials: Credentials):
    """Build the official Gmail client without writing discovery cache files."""
    from googleapiclient.discovery import build

    return build("gmail", "v1", credentials=credentials, cache_discovery=False)


__all__ = [
    "GMAIL_READONLY_SCOPE",
    "GmailAuthorizationRevoked",
    "GmailCredentialsUnavailable",
    "GmailOAuthError",
    "authorize_gmail",
    "build_gmail_api",
    "decrypt_credentials",
    "encrypt_credentials",
    "exchange_gmail_code",
    "refresh_credentials",
    "validate_encryption_key",
]
