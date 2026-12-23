"""Machine-learning components for the email intelligence application."""

from .email_classifier import (
    EMAIL_CATEGORIES,
    MODEL_VERSION,
    DatasetValidationError,
    train_classifier,
)
from .preprocessing import combine_subject_body, preprocess_email_text
from .priority_classifier import PRIORITIES, train_priority_classifier

__all__ = [
    "EMAIL_CATEGORIES",
    "MODEL_VERSION",
    "PRIORITIES",
    "DatasetValidationError",
    "combine_subject_body",
    "preprocess_email_text",
    "train_classifier",
    "train_priority_classifier",
]
