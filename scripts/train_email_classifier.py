"""Validate the processed CSV, train the classifier, and save evaluation output."""

import argparse
from pathlib import Path

from app.ml.email_classifier import (
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_EVALUATION_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DatasetValidationError,
    inspect_training_dataset,
    load_validated_dataset,
    train_classifier,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata-output", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--evaluation-output", type=Path, default=DEFAULT_EVALUATION_PATH)
    parser.add_argument(
        "--confusion-matrix-output",
        type=Path,
        default=DEFAULT_CONFUSION_MATRIX_PATH,
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        dataset = load_validated_dataset(args.dataset)
    except DatasetValidationError as error:
        print(error)
        return 1

    inspection = inspect_training_dataset(dataset)
    print(f"Dataset validation: PASSED ({inspection.row_count} rows)")
    print("Category distribution:")
    for category, count in inspection.category_distribution.items():
        print(f"  {category}: {count}")
    print(f"Duplicate full records: {inspection.duplicate_record_count}")
    print(f"Duplicate email IDs: {inspection.duplicate_email_id_count}")
    print(f"Duplicate subject/body pairs: {inspection.duplicate_text_pair_count}")
    print(
        "Missing subject/body values: "
        f"{inspection.missing_values.get('subject', 0)}/"
        f"{inspection.missing_values.get('body', 0)}"
    )

    try:
        result = train_classifier(
            dataset,
            model_path=args.model_output,
            metadata_path=args.metadata_output,
            evaluation_path=args.evaluation_output,
            confusion_matrix_path=args.confusion_matrix_output,
            random_seed=args.seed,
            dataset_source=args.dataset,
        )
    except (DatasetValidationError, ValueError) as error:
        print(f"Training failed: {error}")
        return 1

    print(f"Model saved: {result.model_path}")
    print(f"Metadata saved: {result.metadata_path}")
    print(f"Evaluation saved: {result.evaluation_path}")
    print(f"Confusion matrix saved: {result.confusion_matrix_path}")
    print("Held-out evaluation:")
    for metric in (
        "accuracy",
        "precision_macro",
        "precision_weighted",
        "recall_macro",
        "recall_weighted",
        "f1_macro",
        "f1_weighted",
    ):
        print(f"  {metric}: {result.evaluation[metric]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
