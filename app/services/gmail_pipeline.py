"""Compatibility adapter for opt-in processing after Gmail synchronization."""

from typing import Any, Sequence

from ..models import Email, GmailConnection
from .email_intelligence_pipeline import process_email_batch


class GmailProcessingError(RuntimeError):
    """Raised when an imported Gmail email cannot enter the shared pipeline."""


def process_new_gmail_emails(
    emails: Sequence[Email],
    connection: GmailConnection,
) -> dict[str, Any]:
    """Delegate newly imported Gmail records to the unified pipeline."""
    owned_emails = [
        email
        for email in emails
        if email.source == "Gmail"
        and email.gmail_connection_id == connection.id
        and email.processing_status == "Pending"
    ]
    if not owned_emails:
        return {"processed": 0, "failed": 0, "errors": []}

    summary = process_email_batch(owned_emails)
    failures = summary["failed"] + summary["partially_completed"]
    errors = (
        [f"{failures} imported email(s) had processing-stage failures."]
        if failures
        else []
    )
    return {
        "processed": summary["completed"] + summary["partially_completed"],
        "failed": failures,
        "errors": errors,
        "summary": summary,
    }


__all__ = ["GmailProcessingError", "process_new_gmail_emails"]
