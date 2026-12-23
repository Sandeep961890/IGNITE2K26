"""Application configuration loaded from the process environment."""

import os
from collections.abc import Mapping
from datetime import timedelta
from typing import Any


class Config:
    """Build and validate configuration for the supported app environments."""

    @staticmethod
    def load() -> dict[str, Any]:
        """Return settings using environment values and safe local defaults."""
        app_env = os.environ.get("APP_ENV", "development").strip().lower()
        secret_key = os.environ.get("SECRET_KEY")

        if not secret_key and app_env == "development":
            # This fallback is only for local development; production must provide a secret.
            secret_key = "development-only-secret-key"
        elif not secret_key and app_env == "testing":
            secret_key = "testing-only-secret-key"

        try:
            gmail_max_emails = int(os.environ.get("GMAIL_MAX_EMAILS", "500"))
        except ValueError as error:
            raise RuntimeError(
                "GMAIL_MAX_EMAILS must be an integer from 1 to 5000."
            ) from error
        try:
            gmail_sync_interval_minutes = int(
                os.environ.get("GMAIL_SYNC_INTERVAL_MINUTES", "30")
            )
        except ValueError as error:
            raise RuntimeError(
                "GMAIL_SYNC_INTERVAL_MINUTES must be an integer from 5 to 1440."
            ) from error
        try:
            ollama_timeout_seconds = int(
                os.environ.get("OLLAMA_TIMEOUT_SECONDS", "120")
            )
        except ValueError as error:
            raise RuntimeError(
                "OLLAMA_TIMEOUT_SECONDS must be an integer from 5 to 300."
            ) from error

        return {
            "APP_ENV": app_env,
            "DEBUG": app_env == "development",
            "TESTING": app_env == "testing",
            "SECRET_KEY": secret_key,
            "SQLALCHEMY_DATABASE_URI": os.environ.get(
                "DATABASE_URL", "sqlite:///email_intelligence.db"
            ),
            "SQLALCHEMY_TRACK_MODIFICATIONS": False,
            "WTF_CSRF_ENABLED": True,
            "SESSION_COOKIE_HTTPONLY": True,
            "SESSION_COOKIE_SAMESITE": "Lax",
            "SESSION_COOKIE_SECURE": app_env == "production",
            "REMEMBER_COOKIE_HTTPONLY": True,
            "REMEMBER_COOKIE_SAMESITE": "Lax",
            "REMEMBER_COOKIE_SECURE": app_env == "production",
            "REMEMBER_COOKIE_DURATION": timedelta(days=14),
            "ROUTING_RULES_PATH": os.path.join(
                os.path.dirname(__file__), "routing_rules.json"
            ),
            "GOOGLE_CLIENT_ID": os.environ.get("GOOGLE_CLIENT_ID"),
            "GOOGLE_CLIENT_SECRET": os.environ.get("GOOGLE_CLIENT_SECRET"),
            "GOOGLE_REDIRECT_URI": os.environ.get("GOOGLE_REDIRECT_URI"),
            "GOOGLE_TOKEN_ENCRYPTION_KEY": os.environ.get(
                "GOOGLE_TOKEN_ENCRYPTION_KEY"
            ),
            "GMAIL_MAX_EMAILS": gmail_max_emails,
            "GMAIL_SYNC_INTERVAL_MINUTES": gmail_sync_interval_minutes,
            "OLLAMA_BASE_URL": os.environ.get(
                "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
            ).rstrip("/"),
            "OLLAMA_MODEL": os.environ.get(
                "OLLAMA_MODEL", "llava-llama3:8b"
            ).strip(),
            "OLLAMA_TIMEOUT_SECONDS": ollama_timeout_seconds,
            # Similarity-based thread detection stays conservative by default.
            "CONVERSATION_THRESHOLDS": {
                "auto_match_score": 0.65,
                "manual_review_score": 0.40,
                "minimum_subject_similarity": 0.55,
                "strong_subject_similarity": 0.72,
                "minimum_body_similarity": 0.25,
                "strong_body_similarity": 0.45,
                "minimum_participant_overlap": 0.20,
                "shared_reference_body_similarity": 0.50,
                "max_subject_token_frequency": 25,
                "max_exact_subject_bucket": 150,
                "max_reference_bucket": 100,
                "max_participant_bucket": 35,
            },
        }

    @staticmethod
    def validate(config: Mapping[str, Any]) -> None:
        """Raise an actionable error when an unsafe or unsupported setting is used."""
        app_env = config.get("APP_ENV")
        if app_env not in {"development", "testing", "production"}:
            raise RuntimeError(
                "APP_ENV must be one of: development, testing, or production."
            )

        secret_key = config.get("SECRET_KEY")
        if not isinstance(secret_key, str) or not secret_key.strip():
            raise RuntimeError(
                "SECRET_KEY must be set to a non-empty value. "
                "Production deployments must provide it through the environment."
            )

        database_uri = config.get("SQLALCHEMY_DATABASE_URI")
        if not isinstance(database_uri, str) or not database_uri.startswith("sqlite:"):
            raise RuntimeError(
                "DATABASE_URL must use SQLite (for example, "
                "'sqlite:///email_intelligence.db')."
            )

        max_emails = config.get("GMAIL_MAX_EMAILS", 500)
        if isinstance(max_emails, bool) or not isinstance(max_emails, int) or not 1 <= max_emails <= 5000:
            raise RuntimeError("GMAIL_MAX_EMAILS must be an integer from 1 to 5000.")
        sync_interval = config.get("GMAIL_SYNC_INTERVAL_MINUTES", 30)
        if (
            isinstance(sync_interval, bool)
            or not isinstance(sync_interval, int)
            or not 5 <= sync_interval <= 1440
        ):
            raise RuntimeError(
                "GMAIL_SYNC_INTERVAL_MINUTES must be an integer from 5 to 1440."
            )
        timeout_seconds = config.get("OLLAMA_TIMEOUT_SECONDS", 120)
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int)
            or not 5 <= timeout_seconds <= 300
        ):
            raise RuntimeError(
                "OLLAMA_TIMEOUT_SECONDS must be an integer from 5 to 300."
            )