"""Validate generated email CSV files and write an unchanged validated copy."""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scripts.generate_email_dataset import (
    CATEGORY_DEPARTMENTS,
    CATEGORIES,
    DEFAULT_OUTPUT as DEFAULT_INPUT,
    PRIORITIES,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VALIDATED_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "validated_emails.csv"
)
REQUIRED_COLUMNS = (
    "id",
    "external_email_id",
    "sender",
    "recipient",
    "subject",
    "body",
    "received_at",
    "source",
    "category",
    "priority",
    "department",
)
EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)


@dataclass
class ValidationReport:
    """Validation results, including distributions and missing-value counts."""

    row_count: int
    errors: list[str]
    missing_values: dict[str, int]
    category_distribution: dict[str, int]
    priority_distribution: dict[str, int]
    duplicate_body_count: int
    duplicate_body_ids: list[str]
    duplicate_subject_count: int
    duplicate_subject_ids: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def _duplicate_occurrences(values: pd.Series) -> int:
    normalized = _normalize_duplicates(values)
    return int(normalized[normalized.ne("")].duplicated().sum())


def _normalize_duplicates(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .fillna("")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )


def _duplicate_row_ids(dataset: pd.DataFrame, column: str) -> list[str]:
    normalized = _normalize_duplicates(dataset[column])
    duplicate_rows = normalized.ne("") & normalized.duplicated(keep="first")
    if "id" in dataset:
        return [str(value) for value in dataset.loc[duplicate_rows, "id"]]
    return [str(index) for index in dataset.index[duplicate_rows]]


def validate_dataset(dataset: pd.DataFrame) -> ValidationReport:
    """Validate all rows without dropping or repairing invalid records."""
    errors: list[str] = []
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataset]
    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}.")

    missing_values: dict[str, int] = {}
    for column in dataset.columns:
        values = dataset[column]
        blank_values = values.astype("string").str.strip().eq("")
        missing_values[column] = int((values.isna() | blank_values).sum())
    for column in missing_columns:
        missing_values[column] = len(dataset)
    for column in REQUIRED_COLUMNS:
        count = missing_values.get(column, 0)
        if count:
            errors.append(f"Required field '{column}' has {count} missing value(s).")

    category_distribution = {
        category: (
            int(dataset["category"].astype("string").eq(category).sum())
            if "category" in dataset
            else 0
        )
        for category in CATEGORIES
    }
    priority_distribution = {
        priority: (
            int(dataset["priority"].astype("string").eq(priority).sum())
            if "priority" in dataset
            else 0
        )
        for priority in PRIORITIES
    }

    if len(dataset) < 500:
        errors.append(f"Expected at least 500 emails; found {len(dataset)}.")

    if "category" in dataset:
        invalid_categories = sorted(
            set(dataset["category"].dropna().astype(str)) - set(CATEGORIES)
        )
        if invalid_categories:
            errors.append(f"Unknown categories: {', '.join(invalid_categories)}.")
        absent_categories = [
            category
            for category, count in category_distribution.items()
            if count == 0
        ]
        if absent_categories:
            errors.append(f"Categories not represented: {', '.join(absent_categories)}.")

    if "priority" in dataset:
        invalid_priorities = sorted(
            set(dataset["priority"].dropna().astype(str)) - set(PRIORITIES)
        )
        if invalid_priorities:
            errors.append(f"Unknown priorities: {', '.join(invalid_priorities)}.")
        absent_priorities = [
            priority
            for priority, count in priority_distribution.items()
            if count == 0
        ]
        if absent_priorities:
            errors.append(f"Priorities not represented: {', '.join(absent_priorities)}.")

    if "department" in dataset and "category" in dataset:
        expected_departments = dataset["category"].map(CATEGORY_DEPARTMENTS)
        mismatches = (
            expected_departments.notna()
            & dataset["department"].astype("string").ne(expected_departments)
        )
        mismatch_count = int(mismatches.sum())
        if mismatch_count:
            errors.append(
                f"Department does not match category on {mismatch_count} row(s)."
            )

    for column in ("id", "external_email_id"):
        if column in dataset:
            ids = dataset[column].astype("string").str.strip()
            duplicate_count = int(ids[ids.ne("")].duplicated().sum())
            if duplicate_count:
                errors.append(f"Found {duplicate_count} duplicate {column} value(s).")

    if "id" in dataset:
        numeric_ids = pd.to_numeric(dataset["id"], errors="coerce")
        invalid_ids = numeric_ids.isna() | numeric_ids.mod(1).ne(0) | numeric_ids.le(0)
        if int(invalid_ids.sum()):
            errors.append(
                f"Found {int(invalid_ids.sum())} invalid id value(s); IDs must be positive integers."
            )

    for column in ("sender", "recipient"):
        if column in dataset:
            invalid_addresses = [
                str(value)
                for value in dataset[column]
                if pd.notna(value) and str(value).strip()
                and EMAIL_PATTERN.fullmatch(str(value).strip()) is None
            ]
            if invalid_addresses:
                errors.append(
                    f"Found {len(invalid_addresses)} invalid {column} email address(es)."
                )

    if "received_at" in dataset:
        invalid_dates = pd.to_datetime(
            dataset["received_at"], errors="coerce", utc=True
        ).isna()
        if int(invalid_dates.sum()):
            errors.append(
                f"Found {int(invalid_dates.sum())} invalid received_at value(s)."
            )

    if "source" in dataset:
        non_csv_count = int(dataset["source"].astype("string").ne("CSV").sum())
        if non_csv_count:
            errors.append(f"Expected source 'CSV'; found {non_csv_count} other value(s).")

    duplicate_body_count = (
        _duplicate_occurrences(dataset["body"]) if "body" in dataset else 0
    )
    duplicate_body_ids = (
        _duplicate_row_ids(dataset, "body") if "body" in dataset else []
    )
    if duplicate_body_count:
        errors.append(
            f"Found {duplicate_body_count} duplicate email body occurrence(s)."
        )
    duplicate_subject_count = (
        _duplicate_occurrences(dataset["subject"]) if "subject" in dataset else 0
    )
    duplicate_subject_ids = (
        _duplicate_row_ids(dataset, "subject") if "subject" in dataset else []
    )
    if duplicate_subject_count:
        errors.append(
            f"Found {duplicate_subject_count} duplicate subject occurrence(s)."
        )

    return ValidationReport(
        row_count=len(dataset),
        errors=errors,
        missing_values=missing_values,
        category_distribution=category_distribution,
        priority_distribution=priority_distribution,
        duplicate_body_count=duplicate_body_count,
        duplicate_body_ids=duplicate_body_ids,
        duplicate_subject_count=duplicate_subject_count,
        duplicate_subject_ids=duplicate_subject_ids,
    )


def load_dataset(input_path: Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load a CSV while preserving empty cells for explicit missing-value checks."""
    return pd.read_csv(input_path, keep_default_na=False)


def write_validated_copy(
    dataset: pd.DataFrame,
    report: ValidationReport,
    output_path: Path = DEFAULT_VALIDATED_OUTPUT,
) -> None:
    """Write all original rows only when valid; never drop or repair invalid rows."""
    if not report.is_valid:
        raise ValueError("Cannot write a validated copy while validation errors remain.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False, encoding="utf-8")


def print_report(report: ValidationReport) -> None:
    """Print distributions, missing values, duplicate counts, and errors."""
    print(f"Records: {report.row_count}")
    print("Category distribution:")
    for category, count in report.category_distribution.items():
        print(f"  {category}: {count}")
    print("Priority distribution:")
    for priority, count in report.priority_distribution.items():
        print(f"  {priority}: {count}")
    print("Missing values:")
    if report.missing_values:
        for column, count in report.missing_values.items():
            print(f"  {column}: {count}")
    else:
        print("  No columns available to inspect.")
    print(f"Duplicate email body occurrences: {report.duplicate_body_count}")
    if report.duplicate_body_ids:
        print(f"  Duplicate row IDs: {', '.join(report.duplicate_body_ids)}")
    print(f"Duplicate subject occurrences: {report.duplicate_subject_count}")
    if report.duplicate_subject_ids:
        print(f"  Duplicate row IDs: {', '.join(report.duplicate_subject_ids)}")
    if report.errors:
        print("Validation errors:")
        for error in report.errors:
            print(f"  - {error}")
    else:
        print("Validation: PASSED")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_VALIDATED_OUTPUT)
    args = parser.parse_args()

    dataset = load_dataset(args.input)
    report = validate_dataset(dataset)
    print_report(report)
    if not report.is_valid:
        print("No validated output was written; the input file was left unchanged.")
        return 1

    write_validated_copy(dataset, report, args.output)
    print(f"Validated copy written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
