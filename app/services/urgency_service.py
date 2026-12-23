"""Combined ML priority estimation and contextual urgency evidence."""

import json
import pickle
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from ..ml.priority_classifier import (
    DEFAULT_MODEL_PATH,
    PRIORITIES,
    PRIORITY_MODEL_VERSION,
)
from ..ml.preprocessing import combine_subject_body, preprocess_email_text

PRIORITY_RANK = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
PRIORITY_SCORE = {"Low": 15.0, "Medium": 45.0, "High": 70.0, "Critical": 90.0}
SCORE_BANDS = ((80, "Critical"), (60, "High"), (30, "Medium"), (0, "Low"))
CRITICAL_PATTERNS = (
    ("system outage", re.compile(r"\b(?:complete\s+)?system outage\b")),
    ("critical service unavailable", re.compile(r"\b(?:critical\s+)?service (?:is )?unavailable\b")),
    ("production service unavailable", re.compile(r"\bproduction (?:service|system|environment) (?:is )?unavailable\b")),
    ("security breach", re.compile(r"\b(?:security breach|data breach|unauthorized access)\b")),
    ("major data loss", re.compile(r"\b(?:major|permanent|critical)?\s*(?:data loss|lost (?:customer )?data|data deleted)\b")),
    ("customers cannot access the service", re.compile(r"\bcustomers? cannot access (?:the )?(?:application|service|portal|system)\b")),
    ("business-critical service is down", re.compile(r"\b(?:business critical|business-critical) (?:service|system) (?:is )?down\b")),
)
HIGH_PATTERNS = (
    ("payment deadline", re.compile(r"\b(?:payment|invoice|balance|installment) (?:is )?(?:due|deadline|cutoff|cut-off)\b")),
    ("payment failure", re.compile(r"\b(?:payment|settlement|transaction) (?:has )?(?:failed|declined|rejected)\b")),
    ("customer escalation", re.compile(r"\b(?:customer|client) escalation\b")),
    ("production issue", re.compile(r"\bproduction (?:issue|incident|failure|error|problem|requests? failing)\b")),
    ("urgent approval request", re.compile(r"\burgent approval\b|\bapproval.{0,24}\b(?:needed|required|today|immediately)\b")),
    ("near-term deadline", re.compile(r"\b(?:due|deadline|closes?|expires?) (?:is )?(?:today|tomorrow|within \d+ hours?)\b|\b(?:today|tomorrow) deadline\b")),
    ("time-sensitive business requirement", re.compile(r"\btime[- ]sensitive\b|\btime critical\b|\bbefore close of business\b")),
    ("customer-impacting service issue", re.compile(r"\b(?:multiple|many|several) (?:customers|users) (?:cannot|are unable to|are experiencing)\b")),
)
MEDIUM_PATTERNS = (
    ("follow-up required", re.compile(r"\bfollow(?:ing)? up (?:is )?(?:required|needed)|\bplease follow up\b")),
    ("pending confirmation", re.compile(r"\bpending confirmation\b|\bawaiting confirmation\b|\bneeds? confirmation\b")),
    ("routine issue", re.compile(r"\broutine (?:issue|question|request)\b")),
    ("standard request", re.compile(r"\bstandard request\b|\bstandard process\b")),
)
LOW_PATTERNS = (
    ("general information request", re.compile(r"\b(?:general information|information request|asking for information)\b")),
    ("explicitly not urgent", re.compile(r"\bnot (?:at all )?urgent\b")),
    ("non-urgent update", re.compile(r"\bnon[- ]urgent\b|\bno rush\b")),
    ("optional suggestion", re.compile(r"\boptional suggestion\b|\bwhen convenient\b|\bif you have time\b")),
    ("routine announcement", re.compile(r"\broutine announcement\b|\bfor your information\b|\bfyi\b")),
)
NEGATION_WORDS = {
    "not",
    "no",
    "never",
    "without",
    "isn't",
    "wasn't",
    "aren't",
    "weren't",
    "isnt",
    "wasnt",
    "arent",
}
RESOLVED_RE = re.compile(
    r"\b(?:resolved|restored|fixed|recovered|back online|working again|"
    r"has been addressed|have been addressed|no longer (?:down|unavailable|failing))\b"
)
ONGOING_RE = re.compile(r"\b(?:still|continues?|remains?|ongoing|yet to)\b")
POST_NEGATION_RE = re.compile(
    r"\b(?:is|was|has|have|had|will|did)\s+not\s+(?:currently\s+)?"
    r"(?:occurred|happening|occurring|exist|existed|existing|affecting|impacting)\b"
)
URGENCY_WEIGHTING = {
    "formula": "0.65 x expected model priority score + 0.35 x strongest rule evidence score",
    "model_priority_scores": PRIORITY_SCORE,
    "rule_priority_scores": {"Low": 15, "Medium": 45, "High": 75, "Critical": 100},
    "rule_floors": {"Low": 0, "Medium": 30, "High": 60, "Critical": 80},
    "bands": {"Critical": "80-100", "High": "60-79", "Medium": "30-59", "Low": "0-29"},
    "review": "Flag if ML and strongest rule differ by at least two priority levels, or top-class probability is below 0.45.",
}


class UrgencyInputError(ValueError):
    """Raised for malformed or empty subject/body input."""


class PriorityModelLoadError(RuntimeError):
    """Raised when the saved priority model is missing or invalid."""


def _sentence_chunks(subject: str, body: str) -> list[str]:
    return [
        chunk
        for chunk in re.split(r"[\r\n.!?;]+", f"{subject}\n{body}")
        if chunk.strip()
    ]


def _is_negated(sentence: str, match_start: int) -> bool:
    preceding = sentence[:match_start].split()[-4:]
    return any(token in NEGATION_WORDS for token in preceding)


def _is_resolved(sentence: str) -> bool:
    if ONGOING_RE.search(sentence):
        return False
    return any(
        not _is_negated(sentence, match.start())
        for match in RESOLVED_RE.finditer(sentence)
    )


def priority_from_urgency_score(score: float) -> str:
    """Map a bounded 0–100 urgency score into the documented priority bands."""
    bounded_score = max(0.0, min(100.0, score))
    return next(priority for threshold, priority in SCORE_BANDS if bounded_score >= threshold)


def detect_urgency_indicators(subject: str, body: str) -> list[dict[str, str]]:
    """Return contextual signals, excluding negated and already-resolved claims."""
    indicators: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    patterns = (
        ("Critical", CRITICAL_PATTERNS),
        ("High", HIGH_PATTERNS),
        ("Medium", MEDIUM_PATTERNS),
        ("Low", LOW_PATTERNS),
    )
    for raw_sentence in _sentence_chunks(subject, body):
        sentence = preprocess_email_text(raw_sentence)
        if not sentence:
            continue
        resolved = _is_resolved(sentence)
        sentence_indicators: list[dict[str, str]] = []
        for priority, entries in patterns:
            for explanation, pattern in entries:
                for match in pattern.finditer(sentence):
                    if _is_negated(sentence, match.start()):
                        continue
                    following = sentence[match.end() : match.end() + 55]
                    if POST_NEGATION_RE.search(following):
                        continue
                    if resolved and priority in {"Critical", "High"}:
                        continue
                    sentence_indicators.append(
                        {
                            "priority": priority,
                            "phrase": match.group(0),
                            "explanation": explanation,
                        }
                    )
        sentence_indicators.sort(
            key=lambda item: len(item["phrase"]),
            reverse=True,
        )
        kept_phrases: list[str] = []
        for indicator in sentence_indicators:
            key = (indicator["priority"], indicator["explanation"])
            if key in seen or any(
                indicator["phrase"] in phrase or phrase in indicator["phrase"]
                for phrase in kept_phrases
            ):
                continue
            seen.add(key)
            kept_phrases.append(indicator["phrase"])
            indicators.append(indicator)
    indicators.sort(
        key=lambda item: (
            -PRIORITY_RANK[item["priority"]],
            item["phrase"],
        )
    )
    return indicators


class UrgencyPredictionService:
    """Load a saved model and blend its estimate with contextual rules."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise PriorityModelLoadError(
                f"Priority classifier model not found at {self.model_path}. "
                "Train it with 'python -m scripts.train_priority_classifier'."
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
            raise PriorityModelLoadError(
                f"Could not load priority classifier model at {self.model_path}."
            ) from error
        if not isinstance(bundle, dict):
            raise PriorityModelLoadError("Priority model artifact format is invalid.")
        pipeline = bundle.get("pipeline")
        metadata = bundle.get("metadata")
        if not isinstance(pipeline, Pipeline) or not isinstance(metadata, dict):
            raise PriorityModelLoadError(
                "Priority model artifact is missing pipeline metadata."
            )
        if not {"combine", "tfidf", "classifier"}.issubset(pipeline.named_steps):
            raise PriorityModelLoadError("Priority model pipeline is incomplete.")
        self.pipeline = pipeline
        self.metadata = metadata
        self.model_version = str(
            metadata.get("model_version", PRIORITY_MODEL_VERSION)
        )

    def predict(self, subject: str, body: str) -> dict[str, Any]:
        if not isinstance(subject, str) or not isinstance(body, str):
            raise UrgencyInputError("Subject and body must both be strings.")
        if not subject.strip() and not body.strip():
            raise UrgencyInputError("Provide a non-empty subject or body.")
        combined = combine_subject_body(
            pd.DataFrame([{"subject": subject, "body": body}])
        )
        if not preprocess_email_text(combined[0]):
            raise UrgencyInputError(
                "The subject and body contain no usable text after normalization."
            )

        ml_probabilities_array = self.pipeline.predict_proba(
            pd.DataFrame([{"subject": subject, "body": body}])
        )[0]
        classifier = self.pipeline.named_steps["classifier"]
        probabilities = {
            str(priority): float(probability)
            for priority, probability in zip(classifier.classes_, ml_probabilities_array)
        }
        probabilities = {priority: probabilities.get(priority, 0.0) for priority in PRIORITIES}
        ml_priority = max(probabilities, key=probabilities.get)
        confidence = probabilities[ml_priority]
        ml_score = sum(
            probabilities[priority] * PRIORITY_SCORE[priority]
            for priority in PRIORITIES
        )

        indicators = detect_urgency_indicators(subject, body)
        strongest_priority = (
            indicators[0]["priority"] if indicators else None
        )
        if strongest_priority:
            rule_score = {
                "Low": 15.0,
                "Medium": 45.0,
                "High": 75.0,
                "Critical": 100.0,
            }[strongest_priority]
            score = 0.65 * ml_score + 0.35 * rule_score
            rule_floor = {
                "Low": 0.0,
                "Medium": 30.0,
                "High": 60.0,
                "Critical": 80.0,
            }[strongest_priority]
            score = max(score, rule_floor)
        else:
            score = ml_score
        score = round(max(0.0, min(100.0, score)), 2)
        predicted_priority = priority_from_urgency_score(score)
        disagreement = (
            abs(PRIORITY_RANK[ml_priority] - PRIORITY_RANK[strongest_priority])
            if strongest_priority
            else 0
        )
        needs_human_review = confidence < 0.45 or disagreement >= 2

        if strongest_priority and disagreement >= 2:
            explanation = (
                f"The model favors {ml_priority}, while contextual evidence suggests "
                f"{strongest_priority}; human review is recommended."
            )
        elif indicators:
            evidence = indicators[0]
            explanation = (
                f"{evidence['explanation'].capitalize()} detected from "
                f"“{evidence['phrase']}”; the urgency score also reflects the "
                "model probability distribution."
            )
        else:
            explanation = (
                "No configured urgency pattern was detected; the score is based on "
                "the model probability distribution."
            )
        if confidence < 0.45 and "human review" not in explanation:
            explanation += " The model is uncertain, so human review is recommended."

        return {
            "predicted_priority": predicted_priority,
            "urgency_score": score,
            "probabilities": probabilities,
            "urgency_indicators": indicators,
            "explanation": explanation,
            "model_version": self.model_version,
            "needs_human_review": needs_human_review,
            "confidence": confidence,
            "ml_predicted_priority": ml_priority,
            "reliability_note": (
                "Model probabilities are estimates, not guarantees. Rule evidence "
                "is contextual guidance; review urgent or conflicting cases."
            ),
            "scoring_method": URGENCY_WEIGHTING["formula"],
        }


def serialize_urgency_reason(result: dict[str, Any]) -> str:
    """Persist the explanation and evidence using the existing text field."""
    return json.dumps(
        {
            "explanation": result["explanation"],
            "urgency_indicators": result["urgency_indicators"],
            "needs_human_review": result["needs_human_review"],
            "ml_predicted_priority": result["ml_predicted_priority"],
            "confidence": result["confidence"],
            "scoring_method": result["scoring_method"],
        },
        ensure_ascii=True,
    )


def parse_urgency_reason(value: str | None) -> dict[str, Any] | None:
    """Decode structured urgency evidence while allowing earlier free-form notes."""
    if not value:
        return None
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return {
            "explanation": value,
            "urgency_indicators": [],
            "needs_human_review": False,
        }
    return payload if isinstance(payload, dict) else None
