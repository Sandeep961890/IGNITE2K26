"""Authenticated local-Ollama assistant API."""

import uuid
from typing import Any

from flask import Blueprint, jsonify, request, session
from flask_login import current_user

from ..security import authenticated_json
from ..services.assistant_service import (
    AssistantError,
    AssistantModelUnavailable,
    AssistantOffline,
    generate_reply,
    model_status,
    validate_message,
)

assistant_bp = Blueprint("assistant", __name__)
HISTORY_KEY = "assistant_conversations"
MAX_TURNS = 20


def _history(conversation_id: str) -> list[dict[str, str]]:
    conversations = session.get(HISTORY_KEY)
    if not isinstance(conversations, dict):
        return []
    history = conversations.get(f"{current_user.id}:{conversation_id}")
    return history if isinstance(history, list) else []


def _save_turn(
    conversation_id: str,
    history: list[dict[str, str]],
) -> None:
    conversations = session.get(HISTORY_KEY)
    if not isinstance(conversations, dict):
        conversations = {}
    conversations[f"{current_user.id}:{conversation_id}"] = history[-MAX_TURNS:]
    session[HISTORY_KEY] = conversations
    session.modified = True


@assistant_bp.get("/api/assistant/status")
@authenticated_json
def assistant_status():
    return jsonify(model_status())


@assistant_bp.post("/api/assistant/chat")
@authenticated_json
def assistant_chat():
    if not request.is_json:
        return jsonify(
            success=False,
            error="unsupported_media_type",
            message="Send JSON.",
        ), 415
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(
            success=False,
            error="invalid_request",
            message="The request body must be a JSON object.",
        ), 400
    if set(payload) - {"message", "conversation_id"}:
        return jsonify(
            success=False,
            error="invalid_request",
            message="Unsupported assistant field.",
        ), 400
    try:
        message = validate_message(payload.get("message"))
    except ValueError as error:
        return jsonify(
            success=False,
            error="invalid_message",
            message=str(error),
        ), 400

    conversation_id = payload.get("conversation_id")
    if conversation_id is not None:
        if not isinstance(conversation_id, str):
            return jsonify(
                success=False,
                error="invalid_request",
                message="conversation_id must be a string.",
            ), 400
        conversation_id = conversation_id.strip()[:128]
        if not conversation_id:
            conversation_id = str(uuid.uuid4())
    else:
        conversation_id = str(uuid.uuid4())

    history = _history(conversation_id)
    try:
        reply = generate_reply(message, history)
    except AssistantModelUnavailable as error:
        return jsonify(
            success=False,
            error="model_unavailable",
            message=str(error),
            conversation_id=conversation_id,
            model=generate_model_name(),
        ), 503
    except AssistantOffline as error:
        return jsonify(
            success=False,
            error="ollama_offline",
            message=str(error),
            conversation_id=conversation_id,
            model=generate_model_name(),
        ), 503
    except AssistantError as error:
        return jsonify(
            success=False,
            error="assistant_error",
            message=str(error),
            conversation_id=conversation_id,
            model=generate_model_name(),
        ), 502

    updated = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    _save_turn(conversation_id, updated)
    return jsonify(
        success=True,
        reply=reply,
        conversation_id=conversation_id,
        model=generate_model_name(),
    )


def generate_model_name() -> str:
    from flask import current_app
    return str(current_app.config["OLLAMA_MODEL"])


@assistant_bp.post("/api/assistant/clear")
@authenticated_json
def assistant_clear():
    payload = request.get_json(silent=True)
    conversation_id = (
        payload.get("conversation_id")
        if isinstance(payload, dict)
        else None
    )
    conversations = session.get(HISTORY_KEY)
    if isinstance(conversations, dict):
        if isinstance(conversation_id, str):
            conversations.pop(
                f"{current_user.id}:{conversation_id}",
                None,
            )
        else:
            prefix = f"{current_user.id}:"
            for key in list(conversations):
                if isinstance(key, str) and key.startswith(prefix):
                    conversations.pop(key, None)
        session[HISTORY_KEY] = conversations
        session.modified = True
    return jsonify(success=True)


__all__ = ["assistant_bp"]
