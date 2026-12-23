"""Conservative subject/header/body matching and conversation persistence."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from email.utils import getaddresses
from typing import Any, Mapping, Sequence

from sqlalchemy import delete, insert
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..extensions import db
from ..ml.preprocessing import preprocess_email_text
from ..models import Conversation, Email, conversation_emails
from .nlp_intelligence import REFERENCE_PATTERNS

REPLY_PREFIX_RE = re.compile(r"^(?:(?:re|fw|fwd)\s*:\s*)+", re.IGNORECASE)
SUBJECT_PUNCTUATION_RE = re.compile(r"[^\w\s#-]", re.UNICODE)
HEADER_ID_RE = re.compile(r"<([^<>]+)>")


@dataclass(frozen=True)
class ConversationThresholds:
    """Candidate limits and similarity scores used by conversation detection.

    Similarity-based auto-grouping requires corroborating body/participant or
    shared-reference evidence; subject similarity alone is never sufficient.
    The combined score weights subject, TF-IDF body, participants, and a shared
    reference at 0.30, 0.35, 0.20, and 0.15 respectively.
    """

    auto_match_score: float = 0.65
    manual_review_score: float = 0.40
    minimum_subject_similarity: float = 0.55
    strong_subject_similarity: float = 0.72
    minimum_body_similarity: float = 0.25
    strong_body_similarity: float = 0.45
    minimum_participant_overlap: float = 0.20
    shared_reference_body_similarity: float = 0.50
    max_subject_token_frequency: int = 25
    max_exact_subject_bucket: int = 150
    max_reference_bucket: int = 100
    max_participant_bucket: int = 35

    @classmethod
    def from_value(
        cls,
        value: "ConversationThresholds | Mapping[str, object] | None",
    ) -> "ConversationThresholds":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        permitted = cls.__dataclass_fields__
        try:
            return cls(
                **{
                    name: value[name]
                    for name in permitted
                    if name in value
                }
            )
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid conversation detection thresholds.") from error


def normalize_subject(subject: str | None) -> str:
    """Remove reply/forward prefixes and normalize subject punctuation."""
    if not isinstance(subject, str) or not subject.strip():
        return ""
    value = REPLY_PREFIX_RE.sub("", subject.strip()).lower()
    value = SUBJECT_PUNCTUATION_RE.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip()


def calculate_subject_similarity(subject_a: str | None, subject_b: str | None) -> float:
    """Return the stronger of ordered-text and token-overlap subject similarity."""
    first = normalize_subject(subject_a)
    second = normalize_subject(subject_b)
    if not first or not second:
        return 0.0
    sequence_score = SequenceMatcher(None, first, second).ratio()
    first_tokens = set(first.split())
    second_tokens = set(second.split())
    overlap_score = (
        len(first_tokens & second_tokens) / len(first_tokens | second_tokens)
        if first_tokens | second_tokens
        else 0.0
    )
    return max(sequence_score, overlap_score)


def _clean_body(body: str | None) -> str:
    return preprocess_email_text(body or "")


def calculate_body_similarity(body_a: str | None, body_b: str | None) -> float:
    """Return TF-IDF/cosine similarity for a pair of normalized email bodies."""
    documents = [_clean_body(body_a), _clean_body(body_b)]
    if not any(documents):
        return 0.0
    try:
        vectors = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
        ).fit_transform(documents)
    except ValueError:
        return 0.0
    return float(cosine_similarity(vectors[0], vectors[1])[0, 0])


def _header_values(value: str | None) -> set[str]:
    if not isinstance(value, str) or not value.strip():
        return set()
    bracketed = HEADER_ID_RE.findall(value)
    values = bracketed if bracketed else re.split(r"[\s,]+", value.strip())
    return {
        item.strip().strip("<>").casefold()
        for item in values
        if item.strip().strip("<>")
    }


def _parent_header_ids(email: Email) -> set[str]:
    return _header_values(email.in_reply_to) | _header_values(email.references)


def detect_header_relationship(email_a: Email, email_b: Email) -> dict[str, Any]:
    """Identify a reply/thread relationship using actual RFC header IDs only."""
    id_a = _header_values(email_a.message_id)
    id_b = _header_values(email_b.message_id)
    parents_a = _parent_header_ids(email_a)
    parents_b = _parent_header_ids(email_b)

    evidence: list[str] = []
    if id_a & parents_b:
        evidence.append("One email's In-Reply-To/References header contains the other's Message-ID.")
    if id_b & parents_a:
        evidence.append("One email's In-Reply-To/References header contains the other's Message-ID.")
    shared_thread_ids = parents_a & parents_b
    if shared_thread_ids:
        evidence.append("Both emails share an explicit reply-chain reference.")

    matched = bool(evidence)
    return {
        "matched": matched,
        "relationship_type": "exact_header" if matched else None,
        "similarity_score": 1.0 if matched else 0.0,
        "matching_evidence": evidence,
        "needs_manual_review": False,
    }


def _participant_addresses(email: Email) -> set[str]:
    addresses = {
        address.strip().casefold()
        for _, address in getaddresses([email.sender or "", email.recipient or ""])
        if "@" in address
    }
    return addresses


def _reference_values(email: Email) -> set[str]:
    text = f"{email.subject or ''}\n{email.body or ''}"
    return {
        re.sub(r"[\W_]+", "", match.group(0)).casefold()
        for _, pattern in REFERENCE_PATTERNS
        for match in pattern.finditer(text)
    }


def _jaccard(first: set[str], second: set[str]) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def _candidate_pairs(
    emails: Sequence[Email],
    thresholds: ConversationThresholds,
) -> set[tuple[int, int]]:
    """Block comparisons by headers, uncommon subject terms, refs, and parties."""
    exact_subjects: dict[str, list[int]] = defaultdict(list)
    subject_tokens: dict[str, list[int]] = defaultdict(list)
    participant_buckets: dict[str, list[int]] = defaultdict(list)
    reference_buckets: dict[str, list[int]] = defaultdict(list)
    message_ids: dict[str, list[int]] = defaultdict(list)

    for index, email in enumerate(emails):
        normalized = normalize_subject(email.subject)
        if normalized:
            exact_subjects[normalized].append(index)
            for token in set(re.findall(r"[\w#-]{3,}", normalized)):
                subject_tokens[token].append(index)
        for participant in _participant_addresses(email):
            participant_buckets[participant].append(index)
        for reference in _reference_values(email):
            reference_buckets[reference].append(index)
        for message_id in _header_values(email.message_id):
            message_ids[message_id].append(index)

    pairs: set[tuple[int, int]] = set()

    def add_bucket(indices: list[int], limit: int) -> None:
        if len(indices) > limit:
            return
        for position, first in enumerate(indices):
            for second in indices[position + 1 :]:
                pairs.add((first, second))

    for indices in exact_subjects.values():
        add_bucket(indices, thresholds.max_exact_subject_bucket)
    for indices in subject_tokens.values():
        if len(indices) <= thresholds.max_subject_token_frequency:
            add_bucket(indices, thresholds.max_subject_token_frequency)
    for indices in reference_buckets.values():
        add_bucket(indices, thresholds.max_reference_bucket)
    for indices in participant_buckets.values():
        add_bucket(indices, thresholds.max_participant_bucket)

    for child_index, child in enumerate(emails):
        parent_ids = _parent_header_ids(child)
        for parent_id in parent_ids:
            for parent_index in message_ids.get(parent_id, []):
                if parent_index != child_index:
                    pairs.add(tuple(sorted((child_index, parent_index))))
    return pairs


def _body_similarity_map(
    emails: Sequence[Email],
    pairs: set[tuple[int, int]],
) -> dict[tuple[int, int], float]:
    involved = sorted({index for pair in pairs for index in pair})
    if not involved:
        return {}
    documents = [_clean_body(emails[index].body) for index in involved]
    try:
        vectors = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
        ).fit_transform(documents)
    except ValueError:
        return {pair: 0.0 for pair in pairs}
    row_by_email_index = {email_index: row for row, email_index in enumerate(involved)}
    ordered_pairs = sorted(pairs)
    first_rows = [row_by_email_index[first] for first, _ in ordered_pairs]
    second_rows = [row_by_email_index[second] for _, second in ordered_pairs]
    # L2-normalized TF-IDF rows have cosine similarity equal to their dot product.
    scores = vectors[first_rows].multiply(vectors[second_rows]).sum(axis=1).tolist()
    return {
        pair: float(score[0])
        for pair, score in zip(ordered_pairs, scores)
    }


def _compare_emails(
    email_a: Email,
    email_b: Email,
    thresholds: ConversationThresholds,
    body_similarity: float,
) -> dict[str, Any]:
    header_match = detect_header_relationship(email_a, email_b)
    if header_match["matched"]:
        return {
            **header_match,
            "grouping_decision": "matched",
            "email_id": email_b.id,
        }

    subject_score = calculate_subject_similarity(email_a.subject, email_b.subject)
    participant_score = _jaccard(
        _participant_addresses(email_a),
        _participant_addresses(email_b),
    )
    shared_references = _reference_values(email_a) & _reference_values(email_b)
    reference_score = 1.0 if shared_references else 0.0
    score = (
        0.30 * subject_score
        + 0.35 * body_similarity
        + 0.20 * participant_score
        + 0.15 * reference_score
    )
    evidence: list[str] = []
    if subject_score >= thresholds.minimum_subject_similarity:
        evidence.append(f"Normalized subjects have similarity {subject_score:.2f}.")
    if body_similarity >= thresholds.minimum_body_similarity:
        evidence.append(f"Email bodies have TF-IDF cosine similarity {body_similarity:.2f}.")
    if participant_score > 0:
        evidence.append(f"Participant addresses overlap (Jaccard {participant_score:.2f}).")
    if shared_references:
        evidence.append(
            "Both messages contain shared reference(s): "
            + ", ".join(sorted(shared_references))
            + "."
        )

    has_reference_support = bool(shared_references) and (
        participant_score >= thresholds.minimum_participant_overlap
        or body_similarity >= thresholds.shared_reference_body_similarity
    )
    has_subject_body_support = (
        subject_score >= thresholds.strong_subject_similarity
        and body_similarity >= thresholds.minimum_body_similarity
        and participant_score >= thresholds.minimum_participant_overlap
    ) or (
        subject_score >= thresholds.minimum_subject_similarity
        and body_similarity >= thresholds.strong_body_similarity
        and participant_score >= thresholds.minimum_participant_overlap
    )
    qualified = has_reference_support or has_subject_body_support
    matched = qualified and score >= thresholds.auto_match_score
    needs_review = (
        not matched
        and qualified
        and score >= thresholds.manual_review_score
    )
    return {
        "matched": matched,
        "relationship_type": "similarity" if matched else None,
        "similarity_score": round(score, 4),
        "subject_similarity": round(subject_score, 4),
        "body_similarity": round(body_similarity, 4),
        "participant_overlap": round(participant_score, 4),
        "matching_evidence": evidence,
        "grouping_decision": (
            "matched" if matched else "manual_review" if needs_review else "rejected"
        ),
        "needs_manual_review": needs_review,
        "email_id": email_b.id,
    }


def identify_related_emails(
    email: Email,
    candidates: Sequence[Email],
    thresholds: ConversationThresholds | Mapping[str, object] | None = None,
) -> list[dict[str, Any]]:
    """Return strong matches and qualified borderline candidates for review."""
    policy = ConversationThresholds.from_value(thresholds)
    emails = [email] + [candidate for candidate in candidates if candidate is not email]
    pair_set = _candidate_pairs(emails, policy)
    body_scores = _body_similarity_map(emails, pair_set)
    results: list[dict[str, Any]] = []
    for first, second in sorted(pair_set):
        if first != 0:
            continue
        result = _compare_emails(
            emails[first],
            emails[second],
            policy,
            body_scores.get((first, second), 0.0),
        )
        if result["grouping_decision"] != "rejected":
            results.append(result)
    return sorted(
        results,
        key=lambda item: (
            item["grouping_decision"] != "matched",
            -item["similarity_score"],
            item["email_id"] or 0,
        ),
    )


def group_conversations(
    emails: Sequence[Email],
    thresholds: ConversationThresholds | Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Group accepted header/similarity edges; return borderline pairs separately."""
    policy = ConversationThresholds.from_value(thresholds)
    pairs = _candidate_pairs(emails, policy)
    body_scores = _body_similarity_map(emails, pairs)
    parent = list(range(len(emails)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(first: int, second: int) -> None:
        root_a = find(first)
        root_b = find(second)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    accepted_edges: list[dict[str, Any]] = []
    review_edges: list[dict[str, Any]] = []
    for first, second in sorted(pairs):
        result = _compare_emails(
            emails[first],
            emails[second],
            policy,
            body_scores.get((first, second), 0.0),
        )
        if result["grouping_decision"] == "matched":
            union(first, second)
            accepted_edges.append(
                {
                    "email_ids": [emails[first].id, emails[second].id],
                    "relationship_type": result["relationship_type"],
                    "similarity_score": result["similarity_score"],
                    "matching_evidence": result["matching_evidence"],
                }
            )
        elif result["grouping_decision"] == "manual_review":
            review_edges.append(
                {
                    "email_ids": [emails[first].id, emails[second].id],
                    "similarity_score": result["similarity_score"],
                    "matching_evidence": result["matching_evidence"],
                    "needs_manual_review": True,
                }
            )

    members_by_root: dict[int, list[int]] = defaultdict(list)
    for index in range(len(emails)):
        members_by_root[find(index)].append(index)

    groups: list[dict[str, Any]] = []
    for member_indices in members_by_root.values():
        if len(member_indices) < 2:
            continue
        member_ids = sorted(int(emails[index].id) for index in member_indices)
        member_set = set(member_ids)
        group_edges = [
            edge
            for edge in accepted_edges
            if set(edge["email_ids"]).issubset(member_set)
        ]
        normalized_subjects = [
            normalize_subject(emails[index].subject)
            for index in member_indices
            if normalize_subject(emails[index].subject)
        ]
        normalized_subject = (
            Counter(normalized_subjects).most_common(1)[0][0]
            if normalized_subjects
            else ""
        )
        ordered_emails = sorted(
            (emails[index] for index in member_indices),
            key=lambda item: (
                item.received_at is None,
                item.received_at,
                item.id or 0,
            ),
        )
        methods = {edge["relationship_type"] for edge in group_edges}
        detection_method = (
            "mixed"
            if len(methods) > 1
            else "header"
            if methods == {"exact_header"}
            else "similarity"
        )
        groups.append(
            {
                "email_ids": member_ids,
                "emails": ordered_emails,
                "normalized_subject": normalized_subject,
                "first_received_at": next(
                    (item.received_at for item in ordered_emails if item.received_at),
                    None,
                ),
                "last_received_at": next(
                    (
                        item.received_at
                        for item in reversed(ordered_emails)
                        if item.received_at
                    ),
                    None,
                ),
                "conversation_status": _conversation_status(ordered_emails),
                "detection_method": detection_method,
                "matching_evidence": group_edges,
                "conversation_key": _conversation_key(member_ids),
            }
        )
    groups.sort(key=lambda group: (group["first_received_at"] is None, group["first_received_at"]))
    return {
        "groups": groups,
        "manual_review_candidates": review_edges,
        "unmatched_email_count": len(emails) - sum(
            len(group["email_ids"]) for group in groups
        ),
    }


def _conversation_status(emails: Sequence[Email]) -> str:
    """Only explicit status values can infer resolution or waiting for a reply."""
    latest = next(
        (email for email in reversed(emails) if email.status),
        None,
    )
    status = latest.status.strip().casefold() if latest else ""
    if status in {"resolved", "closed", "complete", "completed"}:
        return Conversation.STATUS_RESOLVED
    if status in {"waiting for reply", "waiting"}:
        return Conversation.STATUS_WAITING
    return Conversation.STATUS_OPEN


def _conversation_key(email_ids: Sequence[int]) -> str:
    stable_ids = ",".join(str(email_id) for email_id in sorted(email_ids))
    return hashlib.sha256(stable_ids.encode("ascii")).hexdigest()


def persist_conversations(
    grouping: Mapping[str, Any],
    processed_email_ids: Sequence[int],
) -> dict[str, int]:
    """Idempotently synchronize detected groups without deleting email records."""
    ids = sorted(set(processed_email_ids))
    groups = grouping["groups"]
    keys = {group["conversation_key"] for group in groups}
    affected_conversations = (
        Conversation.query.filter(
            Conversation.emails.any(Email.id.in_(ids))
        ).all()
        if ids
        else []
    )
    conversations_by_key = {
        conversation.conversation_key: conversation
        for conversation in Conversation.query.filter(
            Conversation.conversation_key.in_(keys)
        ).all()
    } if keys else {}

    created = 0
    updated = 0
    if ids:
        db.session.execute(
            delete(conversation_emails).where(conversation_emails.c.email_id.in_(ids))
        )
    db.session.expire_all()
    for conversation in affected_conversations:
        if conversation.conversation_key not in keys and not conversation.emails:
            db.session.delete(conversation)

    for group in groups:
        conversation = conversations_by_key.get(group["conversation_key"])
        if conversation is None:
            conversation = Conversation(conversation_key=group["conversation_key"])
            db.session.add(conversation)
            conversations_by_key[group["conversation_key"]] = conversation
            created += 1
        else:
            updated += 1
        conversation.normalized_subject = group["normalized_subject"]
        conversation.conversation_status = group["conversation_status"]
        conversation.first_received_at = group["first_received_at"]
        conversation.last_received_at = group["last_received_at"]
        conversation.detection_method = group["detection_method"]
        conversation.matching_evidence = json.dumps(
            group["matching_evidence"],
            ensure_ascii=True,
        )
    db.session.flush()
    for group in groups:
        conversation = conversations_by_key[group["conversation_key"]]
        db.session.execute(
            insert(conversation_emails),
            [
                {"conversation_id": conversation.id, "email_id": email_id}
                for email_id in group["email_ids"]
            ],
        )
    db.session.expire_all()
    return {
        "created": created,
        "updated": updated,
        "conversation_count": len(groups),
        "unmatched_email_count": grouping["unmatched_email_count"],
    }


def retrieve_conversation_details(conversation_id: int) -> Conversation | None:
    """Load a stored conversation with its emails in chronological order."""
    return db.session.get(Conversation, conversation_id)


__all__ = [
    "ConversationThresholds",
    "calculate_body_similarity",
    "calculate_subject_similarity",
    "detect_header_relationship",
    "group_conversations",
    "identify_related_emails",
    "normalize_subject",
    "persist_conversations",
    "retrieve_conversation_details",
]
