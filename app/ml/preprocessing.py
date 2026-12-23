"""Reusable text normalization for subject/body email classification."""

import html
import re

import pandas as pd

HTML_TAG_RE = re.compile(r"<[^>]*>")
URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>()]+", flags=re.IGNORECASE)
EMAIL_RE = re.compile(
    r"\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    flags=re.IGNORECASE,
)
PUNCTUATION_RE = re.compile(r"[^\w\s+#]", flags=re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")


def preprocess_email_text(value: object) -> str:
    """Normalize HTML, links, addresses, punctuation, and whitespace."""
    if value is None or value is pd.NA or pd.isna(value):
        return ""

    text = html.unescape(str(value))
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" url ", text)
    text = EMAIL_RE.sub(" emailaddress ", text)
    text = text.lower()
    text = PUNCTUATION_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def combine_subject_body(rows: object) -> list[str]:
    """Combine both email fields while preserving subject and body context."""
    if not isinstance(rows, pd.DataFrame):
        raise TypeError("Email text input must be a pandas DataFrame.")

    missing_columns = {"subject", "body"} - set(rows.columns)
    if missing_columns:
        raise ValueError(
            f"Email text input is missing columns: {', '.join(sorted(missing_columns))}."
        )

    subjects = rows["subject"].fillna("").astype(str)
    bodies = rows["body"].fillna("").astype(str)
    return (subjects + " " + bodies).tolist()
