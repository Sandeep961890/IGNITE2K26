"""Per-user Gmail import, deduplication, synchronization history, and retry policy."""

import json
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

from googleapiclient.errors import HttpError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from ..extensions import db
from ..models import Email, GmailConnection, GmailSyncRun
from .gmail_api import (
    GmailMessageParseError,
    fetch_gmail_message_details,
    fetch_gmail_messages,
    parse_gmail_message,
)
from .gmail_oauth import (
    GmailAuthorizationRevoked,
    GmailCredentialsUnavailable,
    build_gmail_api,
    decrypt_credentials,
    encrypt_credentials,
    refresh_credentials,
)

MAX_SYNC_EMAILS = 5000
_sync_locks: dict[int, threading.Lock] = {}
_sync_locks_guard = threading.Lock()


class GmailSyncAlreadyRunning(RuntimeError):
    """A synchronization is already active for this Gmail connection."""


def _lock_for_connection(connection_id: int) -> threading.Lock:
    with _sync_locks_guard:
        lock = _sync_locks.get(connection_id)
        if lock is None:
            lock = threading.Lock()
            _sync_locks[connection_id] = lock
        return lock


class GmailProcessingError(RuntimeError):
    """Raised when optional intelligence processing cannot be recorded."""


def save_gmail_email(
    connection: GmailConnection,
    parsed_message: Mapping[str, Any],
) -> tuple[Email | None, str]:
    """Insert one parsed Gmail message without changing an existing email."""
    message_id = parsed_message.get("external_email_id")
    if not isinstance(message_id, str) or not message_id.strip():
        raise GmailMessageParseError("Gmail message ID is missing.")
    existing = Email.query.filter_by(external_email_id=message_id).first()
    if existing is not None:
        if (
            existing.source == "Gmail"
            and existing.gmail_connection_id == connection.id
        ):
            return existing, "already_existing"
        return None, "skipped"

    received_at = parsed_message.get("received_at")
    if not isinstance(received_at, datetime):
        raise GmailMessageParseError("Gmail message received date is missing.")
    if received_at.tzinfo is None:
        raise GmailMessageParseError("Gmail message received date has no timezone.")
    sender = parsed_message.get("sender")
    recipient = parsed_message.get("recipient")
    if not isinstance(sender, str) or not sender.strip():
        raise GmailMessageParseError("Gmail message sender is missing.")
    if not isinstance(recipient, str) or not recipient.strip():
        raise GmailMessageParseError("Gmail message recipient is missing.")

    cc_recipients = parsed_message.get("cc_recipients", [])
    attachment_metadata = parsed_message.get("attachment_metadata", [])
    email = Email(
        external_email_id=message_id.strip(),
        gmail_thread_id=parsed_message.get("gmail_thread_id"),
        message_id=parsed_message.get("message_id"),
        in_reply_to=parsed_message.get("in_reply_to"),
        references=parsed_message.get("references"),
        sender=sender.strip(),
        recipient=recipient.strip(),
        cc_recipients=json.dumps(cc_recipients, ensure_ascii=True),
        subject=parsed_message.get("subject"),
        body=parsed_message.get("body") or "",
        attachment_metadata=json.dumps(attachment_metadata, ensure_ascii=True),
        received_at=received_at,
        source="Gmail",
        category=None,
        priority=None,
        gmail_connection=connection,
    )
    db.session.add(email)
    db.session.flush()
    return email, "newly_imported"


def _is_unauthorized(error: HttpError) -> bool:
    return getattr(error.resp, "status", None) == 401


def _finish_run(
    run: GmailSyncRun,
    connection: GmailConnection,
    *,
    total_fetched: int,
    newly_imported: int,
    already_existing: int,
    failed: int,
    skipped: int,
    errors: Sequence[str],
    fatal: bool = False,
) -> dict[str, Any]:
    finished_at = datetime.now(timezone.utc)
    status = (
        "Failed"
        if fatal and newly_imported == 0
        else "Partial"
        if fatal or failed or skipped
        else "Success"
    )
    run.finished_at = finished_at
    run.synchronization_status = status
    run.total_fetched = total_fetched
    run.newly_imported = newly_imported
    run.already_existing = already_existing
    run.failed = failed
    run.skipped = skipped
    run.error_summary = " ".join(dict.fromkeys(errors)) or None
    connection.last_sync_at = finished_at
    db.session.commit()
    return {
        "sync_run_id": run.id,
        "total_fetched": total_fetched,
        "newly_imported": newly_imported,
        "already_existing": already_existing,
        "failed": failed,
        "skipped": skipped,
        "synchronization_status": status.casefold(),
        "errors": list(dict.fromkeys(errors)),
        "last_sync_at": finished_at.isoformat(),
    }


def synchronize_gmail_inbox(
    connection: GmailConnection,
    *,
    client_id: str | None,
    client_secret: str | None,
    encryption_key: str | None,
    max_emails: int = 500,
    after: datetime | None = None,
    process_new: bool = False,
    process_imported: Callable[
        [Sequence[Email], GmailConnection], Mapping[str, Any]
    ]
    | None = None,
) -> dict[str, Any]:
    """Synchronize one mailbox on demand, committing each imported message."""
    if isinstance(max_emails, bool) or not isinstance(max_emails, int) or not 1 <= max_emails <= MAX_SYNC_EMAILS:
        raise ValueError(f"max_emails must be an integer from 1 to {MAX_SYNC_EMAILS}.")
    if process_new and process_imported is None:
        raise ValueError("process_imported is required when process_new is enabled.")
    lock = _lock_for_connection(connection.id)
    if not lock.acquire(blocking=False):
        raise GmailSyncAlreadyRunning(
            "A Gmail synchronization is already in progress for this account."
        )
    try:
        return _synchronize_gmail_inbox_locked(
            connection,
            client_id=client_id,
            client_secret=client_secret,
            encryption_key=encryption_key,
            max_emails=max_emails,
            after=after,
            process_new=process_new,
            process_imported=process_imported,
        )
    finally:
        lock.release()


def _synchronize_gmail_inbox_locked(
    connection: GmailConnection,
    *,
    client_id: str | None,
    client_secret: str | None,
    encryption_key: str | None,
    max_emails: int,
    after: datetime | None,
    process_new: bool,
    process_imported: Callable[
        [Sequence[Email], GmailConnection], Mapping[str, Any]
    ]
    | None,
) -> dict[str, Any]:

    run = GmailSyncRun(connection_id=connection.id)
    db.session.add(run)
    db.session.commit()
    total_fetched = newly_imported = already_existing = failed = skipped = 0
    errors: list[str] = []
    imported: list[Email] = []
    gmail_service = None

    try:
        credentials = decrypt_credentials(
            connection.encrypted_credentials,
            encryption_key,
            client_id,
            client_secret,
        )
        if refresh_credentials(credentials):
            connection.encrypted_credentials = encrypt_credentials(
                credentials, encryption_key
            )
            db.session.commit()
        gmail_service = build_gmail_api(credentials)
        message_references = fetch_gmail_messages(
            gmail_service,
            max_results=max_emails,
            after=after,
        )
        total_fetched = len(message_references)
    except GmailAuthorizationRevoked:
        connection.encrypted_credentials = None
        db.session.commit()
        failed = 1
        errors.append("Gmail authorization expired or was revoked; reconnect the account.")
        return _finish_run(
            run,
            connection,
            total_fetched=total_fetched,
            newly_imported=newly_imported,
            already_existing=already_existing,
            failed=failed,
            skipped=skipped,
            errors=errors,
            fatal=True,
        )
    except GmailCredentialsUnavailable as error:
        failed = 1
        errors.append(str(error))
        return _finish_run(
            run,
            connection,
            total_fetched=total_fetched,
            newly_imported=newly_imported,
            already_existing=already_existing,
            failed=failed,
            skipped=skipped,
            errors=errors,
            fatal=True,
        )
    except HttpError:
        failed = 1
        errors.append("Gmail could not list inbox messages; verify the connection and retry.")
        return _finish_run(
            run,
            connection,
            total_fetched=total_fetched,
            newly_imported=newly_imported,
            already_existing=already_existing,
            failed=failed,
            skipped=skipped,
            errors=errors,
            fatal=True,
        )

    for reference in message_references:
        try:
            detail = fetch_gmail_message_details(gmail_service, reference["id"])
            parsed = parse_gmail_message(detail)
            email, result = save_gmail_email(connection, parsed)
            if result == "already_existing":
                already_existing += 1
            elif result == "skipped":
                skipped += 1
            elif email is not None:
                db.session.commit()
                newly_imported += 1
                imported.append(email)
        except GmailMessageParseError:
            db.session.rollback()
            skipped += 1
        except IntegrityError:
            db.session.rollback()
            duplicate = Email.query.filter_by(
                external_email_id=reference["id"]
            ).first()
            if (
                duplicate is not None
                and duplicate.source == "Gmail"
                and duplicate.gmail_connection_id == connection.id
            ):
                already_existing += 1
            else:
                failed += 1
                errors.append("A message could not be saved because of a database conflict.")
        except HttpError as error:
            db.session.rollback()
            failed += 1
            errors.append("Gmail failed to retrieve one or more message details.")
            if _is_unauthorized(error):
                connection.encrypted_credentials = None
                break
        except SQLAlchemyError:
            db.session.rollback()
            failed += 1
            errors.append("A retrieved message could not be saved to the database.")

    if process_new and imported and process_imported is not None:
        try:
            processing = process_imported(imported, connection)
            pipeline_failures = processing.get("failed", 0)
            if isinstance(pipeline_failures, int) and pipeline_failures > 0:
                failed += pipeline_failures
                errors.extend(
                    item
                    for item in processing.get("errors", [])
                    if isinstance(item, str)
                )
        except GmailProcessingError as error:
            failed += len(imported)
            errors.append(str(error))

    return _finish_run(
        run,
        connection,
        total_fetched=total_fetched,
        newly_imported=newly_imported,
        already_existing=already_existing,
        failed=failed,
        skipped=skipped,
        errors=errors,
    )


__all__ = [
    "GmailProcessingError",
    "GmailSyncAlreadyRunning",
    "MAX_SYNC_EMAILS",
    "save_gmail_email",
    "synchronize_gmail_inbox",
]
