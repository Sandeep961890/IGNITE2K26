"""Load a saved email classifier and provide on-demand predictions."""

import pickle
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from ..ml.preprocessing import combine_subject_body, preprocess_email_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "trained_models" / "email_classifier.joblib"
CONFIDENCE_NOTE = "Probability scores are model confidence estimates, not guarantees."


class ClassificationInputError(ValueError):
    """Raised when a subject/body prediction request is empty or malformed."""


class ModelLoadError(RuntimeError):
    """Raised when the trained classifier is missing or cannot be loaded."""


class EmailClassificationService:
    """Make predictions with an already-trained pipeline; never train on startup."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise ModelLoadError(
                f"Classifier model not found at {self.model_path}. "
                "Train it with 'python -m scripts.train_email_classifier'."
            )
        try:
            bundle = joblib.load(self.model_path)
        except (
            AttributeError,
            EOFError,
            ImportError,
            OSError,
            pickle.UnpicklingError,
            TypeError,
            ValueError,
        ) as error:
            raise ModelLoadError(
                f"Could not load classifier model at {self.model_path}."
            ) from error

        if not isinstance(bundle, dict):
            raise ModelLoadError("Classifier artifact has an unsupported format.")
        pipeline = bundle.get("pipeline")
        metadata = bundle.get("metadata")
        if not isinstance(pipeline, Pipeline) or not isinstance(metadata, dict):
            raise ModelLoadError("Classifier artifact is missing its pipeline metadata.")
        required_steps = {"combine", "tfidf", "classifier"}
        if not required_steps.issubset(pipeline.named_steps):
            raise ModelLoadError("Classifier artifact is missing required pipeline steps.")
        model_version = metadata.get("model_version")
        if not isinstance(model_version, str) or not model_version:
            raise ModelLoadError("Classifier artifact has no model version.")

        self.pipeline = pipeline
        self.metadata = metadata
        self.model_version = model_version

    def predict(self, subject: str, body: str) -> dict[str, Any]:
        """Return category, calibrated-as-estimate probabilities, and useful terms."""
        if not isinstance(subject, str) or not isinstance(body, str):
            raise ClassificationInputError("Subject and body must both be strings.")
        if not subject.strip() and not body.strip():
            raise ClassificationInputError("Provide a non-empty subject or body.")

        email = pd.DataFrame([{"subject": subject, "body": body}])
        document = combine_subject_body(email)
        if not preprocess_email_text(document[0]):
            raise ClassificationInputError(
                "The subject and body contain no usable text after normalization."
            )
        vectorizer = self.pipeline.named_steps["tfidf"]
        classifier = self.pipeline.named_steps["classifier"]
        features = vectorizer.transform(document)
        prediction = str(self.pipeline.predict(email)[0])
        probability_values = self.pipeline.predict_proba(email)[0]
        ranked_probabilities = sorted(
            zip(classifier.classes_, probability_values),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        probabilities = {
            str(category): float(probability)
            for category, probability in ranked_probabilities
        }
        matched_vocabulary = bool(features.nnz)
        important_words = self._important_words(
            vectorizer,
            classifier,
            features,
            prediction,
        )
        return {
            "predicted_category": prediction,
            "confidence": probabilities[prediction],
            "probabilities": probabilities,
            "model_version": self.model_version,
            "important_words": important_words,
            "matched_vocabulary": matched_vocabulary,
            "confidence_note": CONFIDENCE_NOTE,
            "input_note": (
                None
                if matched_vocabulary
                else "No input terms matched the training vocabulary; interpret this estimate cautiously."
            ),
        }

    @staticmethod
    def _important_words(
        vectorizer: Any,
        classifier: Any,
        features: Any,
        predicted_category: str,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        classes = list(classifier.classes_)
        class_index = classes.index(predicted_category)
        contributions = features.multiply(classifier.coef_[class_index]).toarray()[0]
        active_indices = features.nonzero()[1]
        feature_names = vectorizer.get_feature_names_out()
        ranked_indices = sorted(
            set(int(index) for index in active_indices),
            key=lambda index: float(contributions[index]),
            reverse=True,
        )
        return [
            {
                "term": str(feature_names[index]),
                "contribution": float(contributions[index]),
            }
            for index in ranked_indices[:limit]
            if contributions[index] > 0
        ]
