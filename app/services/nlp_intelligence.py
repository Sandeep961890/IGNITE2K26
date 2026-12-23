"""Extract email entities, explicit deadlines, and requested actions."""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from ..ml.preprocessing import preprocess_email_text

NLP_MODEL_NAME = "en_core_web_sm"
NLP_PROCESSOR_VERSION = "email-nlp-regex-spacy-1.0.0"
HTML_TAG_RE = re.compile(r"<[^>]*>")
WHITESPACE_RUN_RE = re.compile(r"\s+")
HTML_CONTENT_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
EMAIL_RE = re.compile(
    r"\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)
URL_RE = re.compile(
    r"\b(?:https?://|www\.)[^\s<>()\"']*[^\s<>()\"'.,;:!?]",
    re.IGNORECASE,
)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s().-]*)?(?:\(?\d{2,4}\)?[\s.-]*)\d{3,4}[\s.-]*\d{3,4}(?!\w)"
)
TIME_RE = re.compile(
    r"\b(?:1[0-2]|0?[1-9])(?::[0-5]\d)\s*(?:a\.?m\.?|p\.?m\.?)\b|"
    r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b|\b(?:noon|midnight)\b",
    re.IGNORECASE,
)
MONEY_RE = re.compile(
    r"(?<!\w)(?:Rs\.?|INR|USD|EUR|GBP|[$€£])\s*\d[\d,]*(?:\.\d{1,2})?(?!\w)",
    re.IGNORECASE,
)
REFERENCE_PATTERNS = (
    ("Invoice ID", re.compile(r"\bINV(?:[-\s:#]+[A-Z0-9][A-Z0-9-]*|\d[A-Z0-9-]*)\b|\bINVOICE\s+(?:ID|NO\.?)\s*[:#-]?\s*[A-Z0-9][A-Z0-9-]*\b", re.IGNORECASE)),
    ("Ticket ID", re.compile(r"\b(?:TKT|INC|CASE)(?:[-\s:#]+[A-Z0-9][A-Z0-9-]*|\d[A-Z0-9-]*)\b|\bTICKET\s+(?:ID|NO\.?)\s*[:#-]?\s*[A-Z0-9][A-Z0-9-]*\b", re.IGNORECASE)),
    ("Order ID", re.compile(r"\bORD(?:[-\s:#]+[A-Z0-9][A-Z0-9-]*|\d[A-Z0-9-]*)\b|\bORDER\s+(?:ID|NO\.?)\s*[:#-]?\s*[A-Z0-9][A-Z0-9-]*\b", re.IGNORECASE)),
    ("Reference Number", re.compile(r"\b(?:REF|REFERENCE)[-\s:#]*(?:NO\.?\s*)?[A-Z0-9][A-Z0-9-]*\b", re.IGNORECASE)),
)
DATE_PATTERNS = (
    re.compile(
        r"\b(?:\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
        r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)(?:\s+\d{4})?|"
        r"(?:\d{1,2}\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
        r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"),
    re.compile(r"\b(?:today|tomorrow|yesterday|this week|end of this week|"
               r"next week|this month|next month|within\s+\d+\s+(?:hours?|days?|weeks?))\b", re.IGNORECASE),
    re.compile(r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", re.IGNORECASE),
)
DEADLINE_RE = re.compile(
    r"\b(?:by|before|on|no later than|due (?:on|by)?|deadline (?:is|of|by)?|"
    r"within|until|not after)\s+"
    r"(?:the end of this week|end of this week|"
    r"\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)(?:\s+\d{4})?|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?|"
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"(?:today|tomorrow|this week|next week|this month|next month|"
    r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|"
    r"\d+\s+(?:hours?|days?|weeks?))\b",
    re.IGNORECASE,
)
ACTION_VERBS = {
    "approve": "Approval",
    "authorize": "Approval",
    "sign off": "Approval",
    "pay": "Payment",
    "process": "General Task",
    "settle": "Payment",
    "schedule": "Meeting",
    "book": "Meeting",
    "arrange": "Meeting",
    "submit": "Documentation",
    "send": "Communication",
    "share": "Communication",
    "contact": "Communication",
    "notify": "Communication",
    "reply": "Communication",
    "follow up": "Follow-up",
    "check back": "Follow-up",
    "resolve": "Technical Resolution",
    "investigate": "Technical Resolution",
    "restore": "Technical Resolution",
    "fix": "Technical Resolution",
    "review": "Documentation",
    "attach": "Documentation",
    "complete": "General Task",
    "update": "General Task",
    "confirm": "General Task",
    "provide": "General Task",
    "prepare": "General Task",
}
ACTION_LEAD_RE = re.compile(
    r"\b(?:please|kindly|could you|would you|can you|will you)\s+", re.IGNORECASE
)
ACTION_START_RE = re.compile(
    r"^\s*(?:please\s+|kindly\s+)?"
    r"(approve|authorize|sign off|pay|process|settle|schedule|book|arrange|"
    r"submit|send|share|contact|notify|reply|follow up|check back|resolve|"
    r"investigate|restore|fix|review|attach|complete|update|confirm|provide|prepare)\b",
    re.IGNORECASE,
)
ACTION_AFTER_LEAD_RE = re.compile(
    r"\b(?:please|kindly|could you|would you|can you|will you)\s+"
    r"(approve|authorize|sign off|pay|process|settle|schedule|book|arrange|"
    r"submit|send|share|contact|notify|reply|follow up|check back|resolve|"
    r"investigate|restore|fix|review|attach|complete|update|confirm|provide|prepare)\b",
    re.IGNORECASE,
)
SENTENCE_RE = re.compile(
    r"[^!?\r\n]+?(?:[!?]+(?=\s|$)|\.(?=\s|$)(?<![Rr][Ss])|(?=[\r\n]|$))"
)
MONTHS = {
    name.lower(): number
    for number, names in enumerate(
        (
            ("January", "Jan"),
            ("February", "Feb"),
            ("March", "Mar"),
            ("April", "Apr"),
            ("May",),
            ("June", "Jun"),
            ("July", "Jul"),
            ("August", "Aug"),
            ("September", "Sep"),
            ("October", "Oct"),
            ("November", "Nov"),
            ("December", "Dec"),
        ),
        start=1,
    )
    for name in names
}
NER_LABELS = {
    "PERSON": "Person",
    "ORG": "Organization",
    "GPE": "Location",
    "LOC": "Location",
    "DATE": "Date",
    "TIME": "Time",
    "MONEY": "Money",
    "CARDINAL": "Number",
}
_NLP_PIPELINE: Any | None = None
_NLP_LOAD_ATTEMPTED = False
_NLP_UNAVAILABLE_REASON: str | None = None


class NLPInputError(ValueError):
    """Raised when an extraction request is malformed or contains no text."""


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int


def _load_nlp_pipeline() -> Any | None:
    """Load spaCy lazily so a missing model never prevents Flask startup."""
    global _NLP_PIPELINE, _NLP_LOAD_ATTEMPTED, _NLP_UNAVAILABLE_REASON
    if _NLP_LOAD_ATTEMPTED:
        return _NLP_PIPELINE
    _NLP_LOAD_ATTEMPTED = True
    try:
        import spacy

        _NLP_PIPELINE = spacy.load(NLP_MODEL_NAME)
    except (ImportError, OSError) as error:
        _NLP_UNAVAILABLE_REASON = (
            f"spaCy model '{NLP_MODEL_NAME}' is not installed; using regex extraction only. "
            f"Install it with: python -m spacy download {NLP_MODEL_NAME}"
        )
    return _NLP_PIPELINE


def _prepare_email_content(
    subject: str,
    body: str,
) -> tuple[str, str, list[int]]:
    """Normalize whitespace while retaining offsets into sanitized source text."""
    raw = f"{subject}\n{body}"
    raw = HTML_CONTENT_RE.sub(
        lambda match: "".join("\n" if char == "\n" else " " for char in match.group(0)),
        raw,
    )
    source = HTML_TAG_RE.sub(lambda match: " " * len(match.group(0)), raw)
    normalized_chars: list[str] = []
    source_offsets: list[int] = []
    cursor = 0
    for whitespace in WHITESPACE_RUN_RE.finditer(source):
        for index in range(cursor, whitespace.start()):
            normalized_chars.append(source[index])
            source_offsets.append(index)
        whitespace_text = whitespace.group(0)
        newline_offset = next(
            (
                whitespace.start() + index
                for index, character in enumerate(whitespace_text)
                if character in "\r\n"
            ),
            whitespace.start(),
        )
        normalized_chars.append(
            "\n" if "\n" in whitespace_text or "\r" in whitespace_text else " "
        )
        source_offsets.append(newline_offset)
        cursor = whitespace.end()
    for index in range(cursor, len(source)):
        normalized_chars.append(source[index])
        source_offsets.append(index)
    normalized = "".join(normalized_chars)
    if not preprocess_email_text(normalized):
        return "", source, source_offsets
    return normalized, source, source_offsets


def prepare_email_text(subject: str, body: str) -> str:
    """Join the fields, safely mask HTML, and normalize excessive whitespace."""
    return _prepare_email_content(subject, body)[0]


def _restore_source_offsets(
    records: list[dict[str, Any]],
    source: str,
    offsets: list[int],
    text_key: str | None = None,
) -> None:
    for record in records:
        start = record["start_position"]
        end = record["end_position"]
        if start >= len(offsets) or end <= start:
            continue
        source_start = offsets[start]
        source_end = offsets[end - 1] + 1
        record["start_position"] = source_start
        record["end_position"] = source_end
        if text_key:
            original_text = source[source_start:source_end].strip()
            record[text_key] = original_text
            if text_key == "entity_value":
                record["source_text"] = original_text
            elif text_key == "expression" and "source_text" in record:
                record["source_text"] = original_text


def _sentences(text: str) -> list[Sentence]:
    sentences = []
    for match in SENTENCE_RE.finditer(text):
        raw_sentence = match.group(0)
        sentence = raw_sentence.strip()
        if sentence:
            start = match.start() + len(raw_sentence) - len(raw_sentence.lstrip())
            sentences.append(Sentence(sentence, start, start + len(sentence)))
    return sentences


def _add_entity(
    entities: list[dict[str, Any]],
    seen: set[tuple[str, int, int, str]],
    source: str,
    entity_type: str,
    start: int,
    end: int,
    method: str,
) -> None:
    value = source[start:end].strip()
    if not value:
        return
    leading_trim = len(source[start:end]) - len(source[start:end].lstrip())
    trailing_trim = len(source[start:end]) - len(source[start:end].rstrip())
    actual_start = start + leading_trim
    actual_end = end - trailing_trim
    value = source[actual_start:actual_end]
    key = (entity_type.casefold(), actual_start, actual_end, value.casefold())
    if key in seen:
        return
    seen.add(key)
    entities.append(
        {
            "entity_type": entity_type,
            "entity_value": value,
            "start_position": actual_start,
            "end_position": actual_end,
            "source_text": source[actual_start:actual_end],
            "extraction_method": method,
            "confidence": None,
        }
    )


def _extract_regex_entities(source: str) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int, str]] = set()
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("Email", EMAIL_RE),
        ("URL", URL_RE),
        ("Phone", PHONE_RE),
        ("Time", TIME_RE),
        ("Money", MONEY_RE),
        ("Date", DATE_PATTERNS[0]),
        ("Date", DATE_PATTERNS[1]),
        ("Date", DATE_PATTERNS[2]),
        ("Date", DATE_PATTERNS[3]),
    ]
    patterns.extend(REFERENCE_PATTERNS)
    for entity_type, pattern in patterns:
        for match in pattern.finditer(source):
            _add_entity(
                entities,
                seen,
                source,
                entity_type,
                match.start(),
                match.end(),
                "regex",
            )
    return entities


def _extract_ner_entities(source: str, nlp: Any) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int, str]] = set()
    document = nlp(source)
    for entity in document.ents:
        entity_type = NER_LABELS.get(entity.label_)
        if entity_type:
            _add_entity(
                entities,
                seen,
                source,
                entity_type,
                entity.start_char,
                entity.end_char,
                "spacy_ner",
            )
    return entities


def _date_parts(value: str, reference_date: date | None) -> date | None:
    cleaned = value.strip().rstrip(".,")
    normalized = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    for fmt in ("%B %d %Y", "%B %d, %Y", "%b %d %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(normalized, fmt).date()
        except ValueError:
            continue

    for fmt in ("%B %d", "%b %d", "%d %B", "%d %b"):
        try:
            parsed = datetime.strptime(normalized, fmt)
        except ValueError:
            continue
        if reference_date is None:
            return None
        try:
            candidate = parsed.date().replace(year=reference_date.year)
        except ValueError:
            return None
        return candidate

    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(normalized, fmt).date()
        except ValueError:
            continue
    if reference_date is not None:
        for fmt in ("%m/%d", "%d/%m"):
            try:
                parsed = datetime.strptime(normalized, fmt)
                return parsed.date().replace(year=reference_date.year)
            except ValueError:
                continue
    return None


def _normalize_deadline(expression: str, reference: datetime | None) -> tuple[str | None, bool]:
    if reference is None:
        return None, False
    reference_dt = reference
    if reference_dt.tzinfo is None:
        reference_dt = reference_dt.replace(tzinfo=timezone.utc)
    reference_date = reference_dt.date()
    value = expression.strip().lower()
    if not value.startswith("within "):
        value = re.sub(
            r"^(?:by|before|no later than|due (?:on|by)?|deadline (?:is|of|by)?|"
            r"until|not after)\s+",
            "",
            value,
        )
    if value == "today":
        return reference_date.isoformat(), True
    if value == "tomorrow":
        return (reference_date + timedelta(days=1)).isoformat(), True
    if value == "this week":
        return reference_date.isoformat(), True
    if value in {"end of this week", "the end of this week"}:
        return (reference_date + timedelta(days=(6 - reference_date.weekday()))).isoformat(), True
    if value == "next week":
        return (reference_date + timedelta(days=7 - reference_date.weekday())).isoformat(), True
    if value == "this month":
        return reference_date.isoformat(), True
    if value == "next month":
        month = reference_date.month % 12 + 1
        year = reference_date.year + (1 if reference_date.month == 12 else 0)
        return date(year, month, 1).isoformat(), True

    relative = re.fullmatch(r"within\s+(\d+)\s+(hours?|days?|weeks?)", value)
    if relative:
        count = int(relative.group(1))
        unit = relative.group(2)
        delta = (
            timedelta(hours=count)
            if unit.startswith("hour")
            else timedelta(days=count * (7 if unit.startswith("week") else 1))
        )
        return (reference_dt + delta).isoformat(), True
    relative = re.fullmatch(r"(\d+)\s+(hours?|days?|weeks?)", value)
    if relative:
        count = int(relative.group(1))
        unit = relative.group(2)
        delta = (
            timedelta(hours=count)
            if unit.startswith("hour")
            else timedelta(days=count * (7 if unit.startswith("week") else 1))
        )
        return (reference_dt + delta).isoformat(), True

    if value in {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}:
        target_weekday = (
            "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
        ).index(value)
        days = (target_weekday - reference_date.weekday()) % 7
        return (reference_date + timedelta(days=days or 7)).isoformat(), True
    parsed_date = _date_parts(expression, reference_date)
    if parsed_date is not None:
        return parsed_date.isoformat(), True
    return None, False


def detect_deadlines(
    text: str,
    received_at: datetime | None = None,
) -> list[dict[str, Any]]:
    deadlines: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    for sentence in _sentences(text):
        for match in DEADLINE_RE.finditer(sentence.text):
            expression = match.group(0).strip().rstrip(".,;")
            absolute_start = sentence.start + match.start()
            absolute_end = absolute_start + len(expression)
            key = (absolute_start, absolute_end, expression.casefold())
            if key in seen:
                continue
            seen.add(key)
            normalized, resolved = _normalize_deadline(expression, received_at)
            deadlines.append(
                {
                    "expression": expression,
                    "normalized_date": normalized,
                    "resolved": resolved,
                    "start_position": absolute_start,
                    "end_position": absolute_end,
                    "source_text": text[absolute_start:absolute_end],
                }
            )
    return deadlines


def _action_type(verb: str, action_text: str) -> str:
    normalized = re.sub(r"\s+", " ", verb.lower()).strip()
    category = ACTION_VERBS[normalized]
    if category == "General Task" and any(
        term in action_text.casefold()
        for term in ("invoice", "payment", "refund", "balance")
    ):
        return "Payment"
    if category == "General Task" and any(
        term in action_text.casefold()
        for term in ("report", "document", "form", "file", "attachment")
    ):
        return "Documentation"
    return category


def _explicit_responsible_person(sentence: str, action_match_start: int) -> str | None:
    prefix = sentence[:action_match_start]
    match = re.search(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*,\s*"
        r"(?:(?:please|kindly|could you|would you)\s+)?$",
        prefix,
    )
    return match.group(1) if match else None


def detect_action_items(
    text: str,
    deadlines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for sentence in _sentences(text):
        lead_match = ACTION_AFTER_LEAD_RE.search(sentence.text)
        start_match = ACTION_START_RE.search(sentence.text)
        match = lead_match or start_match
        if match is None:
            continue
        verb = re.sub(r"\s+", " ", match.group(1).lower()).strip()
        source_sentence = sentence.text.strip()
        absolute_start = sentence.start + match.start(1)
        key = (sentence.start, preprocess_email_text(source_sentence))
        if key in seen:
            continue
        seen.add(key)
        sentence_end = sentence.start + len(sentence.text)
        sentence_deadline = next(
            (
                deadline
                for deadline in deadlines
                if sentence.start <= deadline["start_position"] < sentence_end
            ),
            None,
        )
        actions.append(
            {
                "action_text": source_sentence,
                "action_type": _action_type(verb, source_sentence),
                "responsible_person": _explicit_responsible_person(
                    sentence.text, match.start(1)
                ),
                "deadline": (
                    {
                        "expression": sentence_deadline["expression"],
                        "normalized_date": sentence_deadline["normalized_date"],
                        "resolved": sentence_deadline["resolved"],
                        "start_position": sentence_deadline["start_position"],
                        "end_position": sentence_deadline["end_position"],
                    }
                    if sentence_deadline
                    else None
                ),
                "source_sentence": source_sentence,
                "start_position": sentence.start,
                "end_position": sentence_end,
                "extraction_method": "rule_based_action",
            }
        )
    return actions


def extract_email_intelligence(
    subject: str,
    body: str,
    received_at: datetime | None = None,
) -> dict[str, Any]:
    """Extract entities and actionable requests without inventing missing facts."""
    if not isinstance(subject, str) or not isinstance(body, str):
        raise NLPInputError("Subject and body must both be strings.")
    if received_at is not None and not isinstance(received_at, datetime):
        raise NLPInputError("received_at must be a datetime when provided.")
    text, source, source_offsets = _prepare_email_content(subject, body)
    if not text:
        raise NLPInputError("Provide a non-empty subject or body.")

    pipeline = _load_nlp_pipeline()
    entities = _extract_ner_entities(text, pipeline) if pipeline is not None else []
    entities.extend(_extract_regex_entities(text))
    seen: set[tuple[str, int, int, str]] = set()
    unique_entities: list[dict[str, Any]] = []
    for entity in entities:
        key = (
            entity["entity_type"].casefold(),
            entity["start_position"],
            entity["end_position"],
            entity["entity_value"].casefold(),
        )
        if key not in seen:
            seen.add(key)
            unique_entities.append(entity)

    deadlines = detect_deadlines(text, received_at)
    for deadline in deadlines:
        key = (
            "date",
            deadline["start_position"],
            deadline["end_position"],
            deadline["expression"].casefold(),
        )
        if key not in seen:
            seen.add(key)
            unique_entities.append(
                {
                    "entity_type": "Deadline",
                    "entity_value": deadline["expression"],
                    "start_position": deadline["start_position"],
                    "end_position": deadline["end_position"],
                    "source_text": deadline["source_text"],
                    "extraction_method": "regex_deadline",
                    "confidence": None,
                }
            )
    unique_entities.sort(key=lambda entity: (entity["start_position"], entity["end_position"]))
    actions = detect_action_items(text, deadlines)
    _restore_source_offsets(unique_entities, source, source_offsets, "entity_value")
    _restore_source_offsets(deadlines, source, source_offsets, "expression")
    for action in actions:
        action_range = [action]
        _restore_source_offsets(
            action_range,
            source,
            source_offsets,
            "action_text",
        )
        action["source_sentence"] = action["action_text"]
        action_deadline = action["deadline"]
        if action_deadline:
            _restore_source_offsets(
                [action_deadline],
                source,
                source_offsets,
                "expression",
            )
    warnings = (
        []
        if pipeline is not None
        else [
            _NLP_UNAVAILABLE_REASON
            or (
                f"spaCy model '{NLP_MODEL_NAME}' is not installed; using regex "
                f"extraction only. Install it with: python -m spacy download {NLP_MODEL_NAME}"
            )
        ]
    )
    return {
        "entities": unique_entities,
        "action_items": actions,
        "deadlines": deadlines,
        "processing_status": "success" if pipeline is not None else "partial",
        "warnings": warnings,
        "model_version": (
            f"{NLP_PROCESSOR_VERSION}+{NLP_MODEL_NAME}"
            if pipeline is not None
            else f"{NLP_PROCESSOR_VERSION}+regex-only"
        ),
    }


def serialize_action_items(result: dict[str, Any]) -> str:
    """Store action data as JSON in the existing EmailAnalysis field."""
    return json.dumps(
        {
            "action_items": result["action_items"],
            "deadlines": result["deadlines"],
            "processing_status": result["processing_status"],
            "warnings": result["warnings"],
        },
        ensure_ascii=True,
    )


def parse_action_items(value: str | None) -> dict[str, Any] | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
