"""Train and evaluate the subject/body-only email priority classifier."""

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FunctionTransformer, Pipeline

from .email_classifier import CLASSIFICATION_STOP_WORDS, PROJECT_ROOT, RANDOM_SEED
from .preprocessing import combine_subject_body, preprocess_email_text

PRIORITIES = ("Critical", "High", "Medium", "Low")
PRIORITY_MODEL_VERSION = "email-priority-1.0.0"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "validated_emails.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "trained_models" / "email_priority_classifier.joblib"
DEFAULT_METADATA_PATH = (
    PROJECT_ROOT / "trained_models" / "email_priority_classifier_metadata.json"
)
DEFAULT_EVALUATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "priority_model_evaluation.json"
)
DEFAULT_CONFUSION_MATRIX_PATH = (
    PROJECT_ROOT / "data" / "processed" / "priority_confusion_matrix.csv"
)
REQUIRED_COLUMNS = ("id", "subject", "body", "priority")


class PriorityDatasetError(ValueError):
    """Raised when priority training data is invalid or unavailable."""


@dataclass
class PriorityDatasetInspection:
    row_count: int
    priority_distribution: dict[str, int]
    category_distribution: dict[str, int]
    missing_values: dict[str, int]
    duplicate_record_count: int
    duplicate_email_id_count: int
    duplicate_text_pair_count: int
    invalid_priority_labels: list[str]
    errors: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors


@dataclass
class PriorityTrainingResult:
    model_path: Path
    metadata_path: Path
    evaluation_path: Path
    confusion_matrix_path: Path
    metadata: dict[str, Any]
    evaluation: dict[str, Any]


def inspect_priority_dataset(dataset: pd.DataFrame) -> PriorityDatasetInspection:
    """Validate priority labels and detect missing/duplicate training records."""
    errors: list[str] = []
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataset]
    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}.")

    missing_values: dict[str, int] = {}
    for column in REQUIRED_COLUMNS:
        if column not in dataset:
            missing_values[column] = len(dataset)
            continue
        empty = dataset[column].isna() | dataset[column].astype("string").str.strip().eq("")
        count = int(empty.sum())
        missing_values[column] = count
        if count:
            errors.append(f"Column '{column}' has {count} missing value(s).")

    priority_distribution = {
        priority: (
            int(dataset["priority"].astype("string").eq(priority).sum())
            if "priority" in dataset
            else 0
        )
        for priority in PRIORITIES
    }
    invalid_labels = (
        sorted(
            label
            for label in set(dataset["priority"].dropna().astype(str))
            if label.strip() and label not in PRIORITIES
        )
        if "priority" in dataset
        else []
    )
    if invalid_labels:
        errors.append(f"Invalid priority labels: {', '.join(invalid_labels)}.")
    missing_priorities = [
        priority for priority, count in priority_distribution.items() if count == 0
    ]
    if missing_priorities:
        errors.append(
            f"Priority labels not represented: {', '.join(missing_priorities)}."
        )
    if priority_distribution and min(priority_distribution.values()) < 2:
        errors.append("Every priority needs at least two records for a stratified split.")
    if not len(dataset):
        errors.append("The priority training dataset is empty.")

    duplicate_record_count = int(dataset.duplicated().sum()) if len(dataset) else 0
    if duplicate_record_count:
        errors.append(f"Found {duplicate_record_count} duplicate full record(s).")

    duplicate_email_id_count = 0
    for column in ("id", "external_email_id"):
        if column in dataset:
            values = dataset[column].astype("string").str.strip()
            duplicate_email_id_count += int(values[values.ne("")].duplicated().sum())
    if duplicate_email_id_count:
        errors.append(f"Found {duplicate_email_id_count} duplicate email ID value(s).")

    duplicate_text_pair_count = 0
    if {"subject", "body"}.issubset(dataset.columns):
        subject = dataset["subject"].fillna("").astype(str).str.strip().str.casefold()
        body = dataset["body"].fillna("").astype(str).str.strip().str.casefold()
        pairs = subject + "\n" + body
        duplicate_text_pair_count = int(pairs[pairs.ne("\n")].duplicated().sum())
    if duplicate_text_pair_count:
        errors.append(
            f"Found {duplicate_text_pair_count} duplicate subject/body text pair(s)."
        )

    category_distribution = (
        {
            str(category): int(count)
            for category, count in dataset["category"].value_counts(dropna=False).items()
        }
        if "category" in dataset
        else {}
    )
    return PriorityDatasetInspection(
        row_count=len(dataset),
        priority_distribution=priority_distribution,
        category_distribution=category_distribution,
        missing_values=missing_values,
        duplicate_record_count=duplicate_record_count,
        duplicate_email_id_count=duplicate_email_id_count,
        duplicate_text_pair_count=duplicate_text_pair_count,
        invalid_priority_labels=invalid_labels,
        errors=errors,
    )


def load_priority_dataset(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    if not path.is_file():
        raise PriorityDatasetError(f"Priority dataset does not exist: {path}")
    try:
        dataset = pd.read_csv(path, keep_default_na=False)
    except pd.errors.ParserError as error:
        raise PriorityDatasetError(f"Could not parse priority dataset: {error}") from error
    inspection = inspect_priority_dataset(dataset)
    if not inspection.is_valid:
        raise PriorityDatasetError(
            "Priority dataset validation failed:\n"
            + "\n".join(f"- {error}" for error in inspection.errors)
        )
    return dataset


def build_priority_classifier(random_seed: int = RANDOM_SEED) -> Pipeline:
    """Build a pipeline that learns vocabulary only when fit on training rows."""
    return Pipeline(
        steps=[
            ("combine", FunctionTransformer(combine_subject_body, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_email_text,
                    lowercase=False,
                    stop_words=CLASSIFICATION_STOP_WORDS,
                    ngram_range=(1, 2),
                    max_features=20_000,
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1_500,
                    class_weight="balanced",
                    random_state=random_seed,
                ),
            ),
        ]
    )


def train_priority_classifier(
    dataset: pd.DataFrame,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    evaluation_path: Path = DEFAULT_EVALUATION_PATH,
    confusion_matrix_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
    random_seed: int = RANDOM_SEED,
    test_size: float = 0.2,
    dataset_source: str | Path | None = None,
) -> PriorityTrainingResult:
    inspection = inspect_priority_dataset(dataset)
    if not inspection.is_valid:
        raise PriorityDatasetError(
            "Priority dataset validation failed:\n"
            + "\n".join(f"- {error}" for error in inspection.errors)
        )
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer.")
    test_count = math.ceil(len(dataset) * test_size)
    if test_count < len(PRIORITIES) or len(dataset) - test_count < len(PRIORITIES):
        raise PriorityDatasetError(
            "The train/test split must contain at least one row for each priority."
        )

    # Only these two columns enter the feature pipeline; category/department are labels/context only.
    features = dataset.loc[:, ["subject", "body"]].copy()
    labels = dataset["priority"].astype(str)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels,
    )
    pipeline = build_priority_classifier(random_seed)
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    report = classification_report(
        y_test,
        predictions,
        labels=list(PRIORITIES),
        target_names=list(PRIORITIES),
        output_dict=True,
        zero_division=0,
    )
    evaluation: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "classification_report": report,
    }
    metadata: dict[str, Any] = {
        "model_version": PRIORITY_MODEL_VERSION,
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "training_dataset": (
            str(dataset_source) if dataset_source is not None else "in-memory DataFrame"
        ),
        "training_dataset_size": len(dataset),
        "training_rows": len(x_train),
        "test_rows": len(x_test),
        "priority_labels": list(PRIORITIES),
        "random_seed": random_seed,
        "test_size": test_size,
        "class_weight": "balanced",
        "features": ["subject", "body"],
        "feature_parameters": {
            "stop_words": "English stop words, retaining negations",
            "ngram_range": [1, 2],
            "max_features": 20_000,
            "min_df": 2,
            "max_df": 0.98,
        },
        "evaluation_metrics": {
            key: value
            for key, value in evaluation.items()
            if key != "classification_report"
        },
    }

    for output_path in (
        model_path,
        metadata_path,
        evaluation_path,
        confusion_matrix_path,
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, model_path, compress=3)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    evaluation_path.write_text(
        json.dumps(
            {
                **metadata,
                "evaluation": evaluation,
                "dataset_inspection": asdict(inspection),
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    matrix = confusion_matrix(y_test, predictions, labels=list(PRIORITIES))
    pd.DataFrame(matrix, index=PRIORITIES, columns=PRIORITIES).rename_axis(
        "actual_priority"
    ).to_csv(confusion_matrix_path, encoding="utf-8")
    return PriorityTrainingResult(
        model_path=model_path,
        metadata_path=metadata_path,
        evaluation_path=evaluation_path,
        confusion_matrix_path=confusion_matrix_path,
        metadata=metadata,
        evaluation=evaluation,
    )
