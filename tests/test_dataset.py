"""Tests for synthetic dataset generation and validation."""

import pandas as pd
import pytest

from scripts.generate_email_dataset import (
    CATEGORY_DEPARTMENTS,
    CATEGORIES,
    DEFAULT_COUNT,
    PRIORITIES,
    generate_dataset,
)
from scripts.validate_email_dataset import (
    REQUIRED_COLUMNS,
    load_dataset,
    validate_dataset,
    write_validated_copy,
)


def test_generation_is_reproducible_and_has_required_fields() -> None:
    first = generate_dataset(count=DEFAULT_COUNT, seed=17)
    second = generate_dataset(count=DEFAULT_COUNT, seed=17)

    pd.testing.assert_frame_equal(first, second)
    assert len(first) >= 500
    assert tuple(first.columns) == REQUIRED_COLUMNS
    assert first["id"].is_unique
    assert first["external_email_id"].is_unique
    assert first["subject"].is_unique
    assert first["body"].is_unique
    assert first["source"].eq("CSV").all()


def test_generator_rejects_fewer_than_500_emails() -> None:
    with pytest.raises(ValueError, match="at least 500"):
        generate_dataset(count=499)


def test_all_category_priority_and_department_labels_are_present() -> None:
    dataset = generate_dataset()

    assert set(dataset["category"]) == set(CATEGORIES)
    assert set(dataset["priority"]) == set(PRIORITIES)
    assert dataset.apply(
        lambda row: CATEGORY_DEPARTMENTS[row["category"]] == row["department"],
        axis=1,
    ).all()


def test_validator_reports_missing_values_and_duplicate_bodies() -> None:
    dataset = generate_dataset()
    dataset.loc[0, "subject"] = ""
    dataset.loc[1, "body"] = dataset.loc[0, "body"]

    report = validate_dataset(dataset)

    assert not report.is_valid
    assert report.missing_values["subject"] == 1
    assert report.duplicate_body_count == 1
    assert report.duplicate_body_ids == [str(dataset.loc[1, "id"])]
    assert any("missing value" in error for error in report.errors)
    assert any("duplicate email body" in error for error in report.errors)


def test_csv_loading_and_validated_copy_preserve_every_record(tmp_path) -> None:
    source_path = tmp_path / "sample_emails.csv"
    output_path = tmp_path / "validated_emails.csv"
    original = generate_dataset()
    original.to_csv(source_path, index=False)

    loaded = load_dataset(source_path)
    report = validate_dataset(loaded)
    write_validated_copy(loaded, report, output_path)
    validated = load_dataset(output_path)

    assert report.is_valid
    assert len(validated) == len(original)
    assert list(validated.columns) == list(original.columns)
    assert validated["external_email_id"].is_unique


def test_invalid_dataset_is_not_written_as_validated(tmp_path) -> None:
    dataset = generate_dataset()
    dataset.loc[0, "department"] = "Wrong Department"
    report = validate_dataset(dataset)
    output_path = tmp_path / "validated_emails.csv"

    assert not report.is_valid
    with pytest.raises(ValueError, match="validation errors"):
        write_validated_copy(dataset, report, output_path)
    assert not output_path.exists()
