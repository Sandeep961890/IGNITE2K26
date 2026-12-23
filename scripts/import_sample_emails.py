"""Import the synthetic sample CSV into the configured application database."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import create_app
from app.extensions import db
from app.models import Email

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "sample_emails.csv"
REQUIRED_COLUMNS = (
    "external_email_id",
    "sender",
    "recipient",
    "subject",
    "body",
    "received_at",
)


def _parse_received_at(value: str, row_number: int) -> datetime:
    normalized = value.strip()
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    try:
        received_at = datetime.fromisoformat(normalized)
    except ValueError as error:
        raise ValueError(f"row {row_number}: received_at is not a valid ISO date.") from error
    if received_at.tzinfo is None:
        received_at = received_at.replace(tzinfo=timezone.utc)
    return received_at.astimezone(timezone.utc)


def _email_from_row(row: dict[str, str | None], row_number: int) -> Email:
    values = {
        column: (row.get(column) or "").strip()
        for column in REQUIRED_COLUMNS
    }
    for column in ("external_email_id", "sender", "recipient"):
        if not values[column]:
            raise ValueError(f"row {row_number}: {column} is required.")
    if len(values["external_email_id"]) > 255:
        raise ValueError(f"row {row_number}: external_email_id exceeds 255 characters.")
    if len(values["sender"]) > 320:
        raise ValueError(f"row {row_number}: sender exceeds 320 characters.")
    if len(values["recipient"]) > 320:
        raise ValueError(f"row {row_number}: recipient exceeds 320 characters.")
    if len(values["subject"]) > 998:
        raise ValueError(f"row {row_number}: subject exceeds 998 characters.")
    if not values["subject"] and not values["body"]:
        raise ValueError(f"row {row_number}: subject or body must contain text.")

    return Email(
        external_email_id=values["external_email_id"],
        sender=values["sender"],
        recipient=values["recipient"],
        subject=values["subject"] or None,
        body=values["body"] or None,
        received_at=_parse_received_at(values["received_at"], row_number),
        source="CSV",
        category=None,
        priority=None,
        status="New",
        processing_status="Pending",
        processing_stages="{}",
    )


def import_sample_emails(csv_path: str | Path = DEFAULT_CSV_PATH) -> dict[str, Any]:
    """Insert valid, not-yet-imported CSV rows without changing existing records."""
    path = Path(csv_path)
    records: list[Email] = []
    invalid_rows: list[str] = []
    total_records = 0

    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("The CSV file is empty or has no header row.")
        missing_columns = sorted(set(REQUIRED_COLUMNS) - set(reader.fieldnames))
        if missing_columns:
            raise ValueError(
                "The CSV is missing required columns: "
                + ", ".join(missing_columns)
                + "."
            )

        for row_number, row in enumerate(reader, start=2):
            total_records += 1
            try:
                records.append(_email_from_row(row, row_number))
            except ValueError as error:
                invalid_rows.append(str(error))

    imported = 0
    duplicates = 0
    seen_ids: set[str] = set()
    with Session(db.engine) as session:
        with session.begin():
            external_ids = {record.external_email_id for record in records}
            existing_ids = set()
            if external_ids:
                existing_ids = {
                    external_id
                    for (external_id,) in session.query(Email.external_email_id)
                    .filter(Email.external_email_id.in_(external_ids))
                    .all()
                }

            for record in records:
                external_id = record.external_email_id
                if external_id in existing_ids or external_id in seen_ids:
                    duplicates += 1
                    continue
                seen_ids.add(external_id)
                session.add(record)
                imported += 1

        csv_email_count = session.query(Email).filter_by(source="CSV").count()
        pending_email_count = (
            session.query(Email)
            .filter_by(source="CSV", processing_status="Pending")
            .count()
        )
    return {
        "total_csv_records": total_records,
        "successfully_imported": imported,
        "duplicate_records_skipped": duplicates,
        "invalid_records": len(invalid_rows),
        "invalid_record_details": invalid_rows,
        "total_csv_emails_in_database": csv_email_count,
        "pending_email_count": pending_email_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import sample email CSV records into the configured SQLite database."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help=f"CSV input path (default: {DEFAULT_CSV_PATH})",
    )
    args = parser.parse_args()

    app = create_app()
    with app.app_context():
        try:
            summary = import_sample_emails(args.csv)
        except (OSError, ValueError, csv.Error, SQLAlchemyError) as error:
            db.session.rollback()
            parser.exit(1, f"Import failed: {error}\n")

    print(f"Total CSV records: {summary['total_csv_records']}")
    print(f"Successfully imported: {summary['successfully_imported']}")
    print(f"Duplicate records skipped: {summary['duplicate_records_skipped']}")
    print(f"Invalid records: {summary['invalid_records']}")
    print(
        "Total CSV emails in database: "
        f"{summary['total_csv_emails_in_database']}"
    )
    print(f"Pending CSV emails: {summary['pending_email_count']}")
    for detail in summary["invalid_record_details"]:
        print(f"  {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
