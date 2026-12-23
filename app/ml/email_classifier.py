"""Dataset validation, TF-IDF/Logistic Regression training, and evaluation."""

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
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
from sklearn.linear_model import LogisticRegression

from .preprocessing import combine_subject_body, preprocess_email_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "validated_emails.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "trained_models" / "email_classifier.joblib"
DEFAULT_METADATA_PATH = (
    PROJECT_ROOT / "trained_models" / "email_classifier_metadata.json"
)
DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "data" / "processed" / "model_evaluation.json"
DEFAULT_CONFUSION_MATRIX_PATH = (
    PROJECT_ROOT / "data" / "processed" / "confusion_matrix.csv"
)
MODEL_VERSION = "email-classifier-1.0.0"
RANDOM_SEED = 42
TEST_SIZE = 0.2
EMAIL_CATEGORIES = (
    "General Inquiry",
    "Technical Support",
    "Billing and Payments",
    "Sales and Marketing",
    "Human Resources",
    "Customer Complaints",
    "Meeting and Scheduling",
    "Project and Business Operations",
)
REQUIRED_COLUMNS = ("id", "external_email_id", "subject", "body", "category")
PRESERVED_NEGATIONS = {"no", "not", "nor", "never", "without", "cannot"}
CLASSIFICATION_STOP_WORDS = sorted(
    ENGLISH_STOP_WORDS.difference(PRESERVED_NEGATIONS)
)


class DatasetValidationError(ValueError):
    """Raised when the validated training dataset is missing or invalid."""


@dataclass
class DatasetInspection:
    """Summary of the classification-relevant dataset checks."""

    row_count: int
    category_distribution: dict[str, int]
    missing_values: dict[str, int]
    duplicate_record_count: int
    duplicate_email_id_count: int
    duplicate_text_pair_count: int
    errors: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors


@dataclass
class TrainingResult:
    """Trained model artifact paths and held-out evaluation results."""

    model_path: Path
    metadata_path: Path
    evaluation_path: Path
    confusion_matrix_path: Path
    metadata: dict[str, Any]
    evaluation: dict[str, Any]


def inspect_training_dataset(dataset: pd.DataFrame) -> DatasetInspection:
    """Check labels, required text, IDs, and repeated records before training."""
    errors: list[str] = []
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataset]
    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}.")

    missing_values: dict[str, int] = {}
    for column in REQUIRED_COLUMNS:
        if column not in dataset:
            missing_values[column] = len(dataset)
            errors.append(f"Required column '{column}' is missing.")
            continue
        values = dataset[column]
        empty = values.isna() | values.astype("string").str.strip().eq("")
        count = int(empty.sum())
        missing_values[column] = count
        if count:
            errors.append(f"Column '{column}' has {count} missing value(s).")

    category_distribution = {
        category: (
            int(dataset["category"].astype("string").eq(category).sum())
            if "category" in dataset
            else 0
        )
        for category in EMAIL_CATEGORIES
    }
    if len(dataset) == 0:
        errors.append("The training dataset is empty.")

    if "category" in dataset:
        observed_categories = set(dataset["category"].dropna().astype(str))
        unknown_categories = sorted(observed_categories - set(EMAIL_CATEGORIES))
        missing_categories = [
            category
            for category, count in category_distribution.items()
            if count == 0
        ]
        if unknown_categories:
            errors.append(f"Unknown category labels: {', '.join(unknown_categories)}.")
        if missing_categories:
            errors.append(
                f"Categories not represented: {', '.join(missing_categories)}."
            )
        if category_distribution and min(category_distribution.values()) < 2:
            errors.append(
                "Every category needs at least two records for a stratified split."
            )

    duplicate_record_count = int(dataset.duplicated().sum()) if len(dataset) else 0
    if duplicate_record_count:
        errors.append(f"Found {duplicate_record_count} duplicate full record(s).")

    duplicate_email_id_count = 0
    for column in ("id", "external_email_id"):
        if column in dataset:
            values = dataset[column].astype("string").str.strip()
            duplicate_email_id_count += int(
                values[values.ne("")].duplicated().sum()
            )
    if duplicate_email_id_count:
        errors.append(
            f"Found {duplicate_email_id_count} duplicate email ID value(s)."
        )

    duplicate_text_pair_count = 0
    if {"subject", "body"}.issubset(dataset.columns):
        subject = dataset["subject"].fillna("").astype(str).str.strip().str.casefold()
        body = dataset["body"].fillna("").astype(str).str.strip().str.casefold()
        combined = subject + "\n" + body
        duplicate_text_pair_count = int(combined[combined.ne("\n")].duplicated().sum())
    if duplicate_text_pair_count:
        errors.append(
            f"Found {duplicate_text_pair_count} duplicate subject/body text pair(s)."
        )

    return DatasetInspection(
        row_count=len(dataset),
        category_distribution=category_distribution,
        missing_values=missing_values,
        duplicate_record_count=duplicate_record_count,
        duplicate_email_id_count=duplicate_email_id_count,
        duplicate_text_pair_count=duplicate_text_pair_count,
        errors=errors,
    )


def load_validated_dataset(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the requested processed CSV and fail clearly if it is invalid."""
    if not path.is_file():
        raise DatasetValidationError(f"Training dataset does not exist: {path}")
    try:
        dataset = pd.read_csv(path, keep_default_na=False)
    except pd.errors.ParserError as error:
        raise DatasetValidationError(
            f"Could not parse training dataset: {error}"
        ) from error

    inspection = inspect_training_dataset(dataset)
    if not inspection.is_valid:
        details = "\n".join(f"- {error}" for error in inspection.errors)
        raise DatasetValidationError(f"Training dataset validation failed:\n{details}")
    return dataset


def build_classifier(random_seed: int = RANDOM_SEED) -> Pipeline:
    """Build one leakage-safe text pipeline; vectorizer fitting happens in fit()."""
    return Pipeline(
        steps=[
            (
                "combine",
                FunctionTransformer(combine_subject_body, validate=False),
            ),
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
                    class_weight=None,
                    random_state=random_seed,
                ),
            ),
        ]
    )


def train_classifier(
    dataset: pd.DataFrame,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    evaluation_path: Path = DEFAULT_EVALUATION_PATH,
    confusion_matrix_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
    random_seed: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
    dataset_source: str | Path | None = None,
) -> TrainingResult:
    """Train on a stratified training split and evaluate only on held-out rows."""
    inspection = inspect_training_dataset(dataset)
    if not inspection.is_valid:
        details = "\n".join(f"- {error}" for error in inspection.errors)
        raise DatasetValidationError(f"Training dataset validation failed:\n{details}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer.")
    test_count = math.ceil(len(dataset) * test_size)
    if test_count < len(EMAIL_CATEGORIES) or len(dataset) - test_count < len(
        EMAIL_CATEGORIES
    ):
        raise DatasetValidationError(
            "The train/test split must contain at least one record from every category."
        )

    features = dataset.loc[:, ["subject", "body"]].copy()
    labels = dataset["category"].astype(str)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels,
    )

    pipeline = build_classifier(random_seed)
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    report = classification_report(
        y_test,
        predictions,
        labels=list(EMAIL_CATEGORIES),
        target_names=list(EMAIL_CATEGORIES),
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
    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "training_timestamp": trained_at,
        "training_dataset": (
            str(dataset_source) if dataset_source is not None else "in-memory DataFrame"
        ),
        "training_dataset_size": len(dataset),
        "training_rows": len(x_train),
        "test_rows": len(x_test),
        "categories": list(EMAIL_CATEGORIES),
        "random_seed": random_seed,
        "test_size": test_size,
        "class_weight": None,
        "evaluation_metrics": {
            key: value
            for key, value in evaluation.items()
            if key != "classification_report"
        },
        "feature_parameters": {
            "stop_words": "English stop words, retaining negations",
            "ngram_range": [1, 2],
            "max_features": 20_000,
            "min_df": 2,
            "max_df": 0.98,
        },
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, model_path, compress=3)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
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

    matrix = confusion_matrix(y_test, predictions, labels=list(EMAIL_CATEGORIES))
    pd.DataFrame(
        matrix,
        index=EMAIL_CATEGORIES,
        columns=EMAIL_CATEGORIES,
    ).rename_axis("actual_category").to_csv(
        confusion_matrix_path,
        encoding="utf-8",
    )
    return TrainingResult(
        model_path=model_path,
        metadata_path=metadata_path,
        evaluation_path=evaluation_path,
        confusion_matrix_path=confusion_matrix_path,
        metadata=metadata,
        evaluation=evaluation,
    )
