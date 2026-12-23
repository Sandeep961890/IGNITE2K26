"""Explainable category-led department routing and next-action recommendations."""

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..ml.preprocessing import preprocess_email_text

PRIORITY_RANK = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}


class RoutingConfigurationError(RuntimeError):
    """Raised when external routing rules are missing or malformed."""


def load_routing_rules(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load routing policy separately from the routing decision logic."""
    if overrides is not None:
        rules = dict(overrides)
    else:
        rules_path = Path(path) if path is not None else Path(__file__).parents[1] / "routing_rules.json"
        try:
            with rules_path.open("r", encoding="utf-8") as rules_file:
                rules = json.load(rules_file)
        except (OSError, json.JSONDecodeError) as error:
            raise RoutingConfigurationError(
                f"Could not load department routing rules from {rules_path}."
            ) from error

    required_mappings = (
        "category_to_department",
        "next_actions",
        "priority_handling",
    )
    if not isinstance(rules, dict) or any(
        not isinstance(rules.get(key), dict) for key in required_mappings
    ):
        raise RoutingConfigurationError(
            "Routing rules must define category mappings, next actions, and priority handling."
        )
    return rules


def _contains_term(text: str, term: str) -> bool:
    normalized_term = preprocess_email_text(term)
    if not normalized_term:
        return False
    return f" {normalized_term} " in f" {text} "


def _action_list(
    value: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None,
) -> list[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        actions = value.get("action_items", [])
        if isinstance(actions, list):
            return [item for item in actions if isinstance(item, Mapping)]
        return []
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [item for item in value if isinstance(item, Mapping)]
    return []


def _choose_configured_action(
    category: str,
    content: str,
    rules: Mapping[str, Any],
) -> tuple[str, str]:
    category_rules = rules["next_actions"].get(category, {})
    if not isinstance(category_rules, Mapping):
        return "Review the request and identify an appropriate next step.", "safe fallback"
    matches = category_rules.get("matches", [])
    if isinstance(matches, list):
        for match in matches:
            if not isinstance(match, Mapping):
                continue
            all_terms = match.get("all_terms", [])
            any_terms = match.get("any_terms", [])
            has_all_terms = isinstance(all_terms, list) and all(
                _contains_term(content, str(term)) for term in all_terms
            )
            has_any_terms = isinstance(any_terms, list) and any(
                _contains_term(content, str(term)) for term in any_terms
            )
            if (all_terms and has_all_terms) or (any_terms and has_any_terms):
                action = match.get("action")
                if isinstance(action, str) and action.strip():
                    return action.strip(), "content rule"
    fallback = category_rules.get("default")
    if isinstance(fallback, str) and fallback.strip():
        return fallback.strip(), "category default"
    return "Review the request and identify an appropriate next step.", "safe fallback"


def _urgency_priority(score: float) -> str:
    if score >= 80:
        return "Critical"
    if score >= 60:
        return "High"
    if score >= 30:
        return "Medium"
    return "Low"


def recommend_routing(
    category: str | None,
    priority: str | None = None,
    urgency_score: float | None = None,
    extracted_entities: Sequence[Mapping[str, Any]] | None = None,
    action_items: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    conversation: Mapping[str, Any] | None = None,
    *,
    category_confidence: float | None = None,
    subject: str = "",
    body: str = "",
    rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recommend a department/action; urgency affects handling, not destination."""
    if category is not None and not isinstance(category, str):
        raise ValueError("category must be a string or null.")
    if priority is not None and not isinstance(priority, str):
        raise ValueError("priority must be a string or null.")
    if not isinstance(subject, str) or not isinstance(body, str):
        raise ValueError("subject and body must be strings.")
    policy = load_routing_rules(overrides=rules) if rules is not None else load_routing_rules()
    categories = policy["category_to_department"]
    category_value = category.strip() if isinstance(category, str) else ""
    department = categories.get(category_value)

    if category_confidence is not None and (
        isinstance(category_confidence, bool)
        or not isinstance(category_confidence, (int, float))
        or not 0 <= category_confidence <= 1
    ):
        raise ValueError("category_confidence must be between 0 and 1.")
    if urgency_score is not None and (
        isinstance(urgency_score, bool)
        or not isinstance(urgency_score, (int, float))
        or not 0 <= urgency_score <= 100
    ):
        raise ValueError("urgency_score must be between 0 and 100.")

    confidence = (
        float(category_confidence)
        if category_confidence is not None
        else 0.75 if department else 0.0
    )
    minimum_confidence = policy.get("minimum_category_confidence", 0.55)
    if (
        isinstance(minimum_confidence, bool)
        or not isinstance(minimum_confidence, (int, float))
        or not 0 <= minimum_confidence <= 1
    ):
        raise RoutingConfigurationError(
            "minimum_category_confidence must be between 0 and 1."
        )

    selected_priority = priority if priority in PRIORITY_RANK else None
    if selected_priority is None and urgency_score is not None:
        selected_priority = _urgency_priority(float(urgency_score))
    handling = policy["priority_handling"].get(selected_priority, "Standard departmental processing.")
    evidence: list[dict[str, str]] = []
    review_reasons: list[str] = []

    if department:
        evidence.append(
            {
                "source": "category",
                "detail": f"{category_value} maps to {department} in the configured routing rules.",
            }
        )
        if category_confidence is not None:
            evidence.append(
                {
                    "source": "classification",
                    "detail": f"Category confidence is {confidence:.2f}.",
                }
            )
    else:
        review_reasons.append(
            "A known email category is required to select a department."
        )

    if selected_priority:
        evidence.append(
            {
                "source": "priority",
                "detail": f"{selected_priority} priority: {handling}",
            }
        )
    if urgency_score is not None:
        evidence.append(
            {
                "source": "urgency",
                "detail": f"Stored urgency score is {float(urgency_score):.0f}/100; it affects handling order only.",
            }
        )
        if priority and priority in PRIORITY_RANK:
            urgency_priority = _urgency_priority(float(urgency_score))
            if abs(PRIORITY_RANK[priority] - PRIORITY_RANK[urgency_priority]) >= 2:
                review_reasons.append(
                    "Stored priority and urgency score disagree by at least two levels."
                )
                evidence.append(
                    {
                        "source": "consistency_check",
                        "detail": f"Priority is {priority}, while the score band corresponds to {urgency_priority}.",
                    }
                )

    if department and confidence < float(minimum_confidence):
        review_reasons.append(
            "Category confidence is below the configured routing threshold."
        )

    entities = [
        entity
        for entity in extracted_entities or []
        if isinstance(entity, Mapping)
        and isinstance(entity.get("entity_value"), str)
        and entity["entity_value"].strip()
    ]
    for entity in entities[:5]:
        entity_type = entity.get("entity_type", "Entity")
        evidence.append(
            {
                "source": "extracted_entity",
                "detail": f"{entity_type}: {entity['entity_value'].strip()}",
            }
        )

    actions = _action_list(action_items)
    if actions:
        explicit_action = actions[0].get("action_text")
        if isinstance(explicit_action, str) and explicit_action.strip():
            recommended_action = explicit_action.strip()
            action_source = "explicit extracted action"
            action_type = actions[0].get("action_type")
            detail = f"Recommended action follows an explicitly detected request: {recommended_action}"
            if isinstance(action_type, str) and action_type:
                detail += f" ({action_type})"
            evidence.append({"source": action_source, "detail": detail})
        else:
            recommended_action, action_source = _choose_configured_action(
                category_value,
                preprocess_email_text(f"{subject}\n{body}"),
                policy,
            )
    else:
        recommended_action, action_source = _choose_configured_action(
            category_value,
            preprocess_email_text(f"{subject}\n{body}"),
            policy,
        )
    if action_source != "explicit extracted action":
        evidence.append(
            {
                "source": action_source,
                "detail": f"Selected from configured guidance for {category_value or 'unclassified'} content.",
            }
        )

    if conversation:
        conversation_id = conversation.get("conversation_id")
        email_count = conversation.get("email_count")
        status = conversation.get("conversation_status")
        if conversation_id is not None:
            detail = f"Email belongs to conversation {conversation_id}."
            if isinstance(email_count, int):
                detail += f" The conversation contains {email_count} email(s)."
            if isinstance(status, str) and status:
                detail += f" Current conversation status: {status}."
            evidence.append({"source": "conversation", "detail": detail})

    requires_manual_review = bool(review_reasons)
    routing_reason = (
        f"Category {category_value!r} routes to {department}."
        if department
        else "No department was selected because the email category is missing or unsupported."
    )
    if selected_priority:
        routing_reason += f" {handling}"
    if review_reasons:
        routing_reason += " Human review required: " + " ".join(review_reasons)

    reliability = (
        "high" if confidence >= 0.80 else "medium" if confidence >= minimum_confidence else "low"
    )
    return {
        "recommended_department": department,
        "routing_reason": routing_reason,
        "routing_confidence": round(confidence, 4),
        "routing_reliability": reliability,
        "routing_evidence": evidence,
        "recommended_action": recommended_action,
        "handling_instruction": handling,
        "requires_manual_review": requires_manual_review,
    }


__all__ = [
    "RoutingConfigurationError",
    "load_routing_rules",
    "recommend_routing",
]
