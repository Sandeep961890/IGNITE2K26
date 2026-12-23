"""Read-only Gmail message listing, retrieval, and MIME parsing."""

import base64
import binascii
import json
import re
from datetime import datetime, timezone
from email.header import decode_header, make_header
from email.message import Message
from email.parser import HeaderParser
from email.policy import default
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any, Mapping

from googleapiclient.errors import HttpError


class GmailMessageParseError(ValueError):
    """Raised when a Gmail message lacks required, trustworthy fields."""


class _VisibleHTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.fragments: list[str] = []
        self.suppressed_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag.casefold() in {"script", "style"}:
            self.suppressed_tags.append(tag.casefold())

    def handle_endtag(self, tag: str) -> None:
        if self.suppressed_tags and self.suppressed_tags[-1] == tag.casefold():
            self.suppressed_tags.pop()

    def handle_data(self, data: str) -> None:
        if not self.suppressed_tags:
            text = data.strip()
            if text:
                self.fragments.append(text)


def _decode_header(value: str | None) -> str:
    if not isinstance(value, str):
        return ""
    try:
        return str(make_header(decode_header(value))).strip()
    except (LookupError, UnicodeError, ValueError):
        return value.strip()


def _header_values(payload: Mapping[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    for header in payload.get("headers", []):
        if not isinstance(header, Mapping):
            continue
        name = header.get("name")
        value = header.get("value")
        if isinstance(name, str) and isinstance(value, str):
            values[name.casefold()] = _decode_header(value)
    return values


def _format_addresses(value: str) -> list[str]:
    addresses: list[str] = []
    for display_name, address in getaddresses([value]):
        clean_address = address.strip()
        if not clean_address or "@" not in clean_address:
            continue
        name = display_name.strip()
        addresses.append(f"{name} <{clean_address}>" if name else clean_address)
    return addresses


def _mime_charset(part: Mapping[str, Any]) -> str:
    for header in part.get("headers", []):
        if (
            isinstance(header, Mapping)
            and isinstance(header.get("name"), str)
            and header["name"].casefold() == "content-type"
            and isinstance(header.get("value"), str)
        ):
            parser = HeaderParser(policy=default)
            message: Message = parser.parsestr(
                f"Content-Type: {header['value']}\n\n"
            )
            return message.get_content_charset() or "utf-8"
    return "utf-8"


def _decode_part(part: Mapping[str, Any]) -> str:
    body = part.get("body")
    data = body.get("data") if isinstance(body, Mapping) else None
    if not isinstance(data, str) or not data:
        return ""
    padded = data + ("=" * (-len(data) % 4))
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (binascii.Error, UnicodeEncodeError, ValueError):
        return ""
    try:
        return raw.decode(_mime_charset(part), errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _walk_parts(payload: Mapping[str, Any]):
    parts = payload.get("parts")
    if isinstance(parts, list) and parts:
        for part in parts:
            if isinstance(part, Mapping):
                yield from _walk_parts(part)
        return
    yield payload


def _html_to_text(value: str) -> str:
    parser = _VisibleHTMLText()
    try:
        parser.feed(value)
        parser.close()
    except (AssertionError, ValueError):
        return re.sub(r"<[^>]*>", " ", value)
    return " ".join(parser.fragments)


def _extract_body(payload: Mapping[str, Any]) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []
    for part in _walk_parts(payload):
        if part.get("filename"):
            continue
        body = part.get("body")
        if isinstance(body, Mapping) and body.get("attachmentId"):
            continue
        mime_type = part.get("mimeType")
        if not isinstance(mime_type, str):
            continue
        decoded = _decode_part(part)
        if not decoded:
            continue
        if mime_type.casefold() == "text/plain":
            plain_parts.append(decoded)
        elif mime_type.casefold() == "text/html":
            html_parts.append(decoded)
    content = "\n".join(plain_parts).strip()
    if content:
        return content
    return _html_to_text("\n".join(html_parts)).strip()


def _received_at(message: Mapping[str, Any], headers: Mapping[str, str]) -> datetime:
    internal_date = message.get("internalDate")
    if isinstance(internal_date, (str, int)) and not isinstance(internal_date, bool):
        try:
            timestamp = int(internal_date) / 1000
            return datetime.fromtimestamp(timestamp, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            pass
    date_header = headers.get("date")
    if date_header:
        try:
            parsed = parsedate_to_datetime(date_header)
            return (
                parsed.replace(tzinfo=timezone.utc)
                if parsed.tzinfo is None
                else parsed.astimezone(timezone.utc)
            )
        except (TypeError, ValueError, OverflowError):
            pass
    raise GmailMessageParseError("The message has no valid received date.")


def _attachment_metadata(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    attachments: list[dict[str, Any]] = []
    for part in _walk_parts(payload):
        filename = _decode_header(part.get("filename"))
        body = part.get("body")
        has_attachment = bool(
            filename or (isinstance(body, Mapping) and body.get("attachmentId"))
        )
        if not has_attachment:
            continue
        attachments.append(
            {
                "filename": filename or None,
                "mime_type": part.get("mimeType")
                if isinstance(part.get("mimeType"), str)
                else "application/octet-stream",
                "size": (
                    body.get("size")
                    if isinstance(body, Mapping)
                    and isinstance(body.get("size"), int)
                    else None
                ),
            }
        )
    return attachments


def fetch_gmail_messages(
    gmail_service: Any,
    max_results: int = 500,
    after: datetime | None = None,
) -> list[dict[str, str]]:
    """List inbox message IDs across Gmail pages, with bounded result counts."""
    if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= 5000:
        raise ValueError("max_results must be an integer from 1 to 5000.")
    if after is not None and not isinstance(after, datetime):
        raise ValueError("after must be a datetime when provided.")
    query = None
    if after is not None:
        if after.tzinfo is None:
            raise ValueError("after must include a timezone.")
        query = f"after:{int(after.timestamp())}"

    messages: list[dict[str, str]] = []
    page_token: str | None = None
    while len(messages) < max_results:
        page_size = min(500, max_results - len(messages))
        arguments: dict[str, Any] = {
            "userId": "me",
            "labelIds": ["INBOX"],
            "maxResults": page_size,
        }
        if page_token:
            arguments["pageToken"] = page_token
        if query:
            arguments["q"] = query
        try:
            response = (
                gmail_service.users()
                .messages()
                .list(**arguments)
                .execute(num_retries=3)
            )
        except HttpError:
            raise
        if not isinstance(response, Mapping):
            raise GmailMessageParseError("Gmail returned an invalid message page.")
        page_messages = response.get("messages", [])
        if isinstance(page_messages, list):
            for item in page_messages:
                message_id = item.get("id") if isinstance(item, Mapping) else None
                if isinstance(message_id, str) and message_id.strip():
                    messages.append({"id": message_id.strip()})
                    if len(messages) == max_results:
                        break
        next_page = response.get("nextPageToken")
        page_token = next_page if isinstance(next_page, str) and next_page else None
        if not page_token or not page_messages:
            break
    return messages


def fetch_gmail_message_details(gmail_service: Any, message_id: str) -> dict[str, Any]:
    """Fetch a single message's headers and MIME content; never fetch attachments."""
    if not isinstance(message_id, str) or not message_id.strip():
        raise ValueError("message_id must be a non-empty string.")
    result = (
        gmail_service.users()
        .messages()
        .get(userId="me", id=message_id, format="full")
        .execute(num_retries=3)
    )
    if not isinstance(result, dict):
        raise GmailMessageParseError("Gmail returned an invalid message detail.")
    return result


def parse_gmail_message(message: Mapping[str, Any]) -> dict[str, Any]:
    """Extract useful message fields without retaining the raw Gmail payload."""
    if not isinstance(message, Mapping):
        raise GmailMessageParseError("Gmail returned an invalid message.")
    message_id = message.get("id")
    thread_id = message.get("threadId")
    payload = message.get("payload")
    if not isinstance(message_id, str) or not message_id.strip():
        raise GmailMessageParseError("Gmail message ID is missing.")
    if not isinstance(payload, Mapping):
        raise GmailMessageParseError("Gmail message content is missing.")

    headers = _header_values(payload)
    senders = _format_addresses(headers.get("from", ""))
    recipients = _format_addresses(headers.get("to", ""))
    if not senders or not recipients:
        raise GmailMessageParseError("Gmail message sender or recipient is missing.")

    return {
        "external_email_id": message_id.strip(),
        "gmail_thread_id": thread_id.strip()
        if isinstance(thread_id, str) and thread_id.strip()
        else None,
        "message_id": headers.get("message-id") or None,
        "in_reply_to": headers.get("in-reply-to") or None,
        "references": headers.get("references") or None,
        "sender": ", ".join(senders),
        "recipient": ", ".join(recipients),
        "cc_recipients": _format_addresses(headers.get("cc", "")),
        "subject": headers.get("subject") or None,
        "body": _extract_body(payload),
        "received_at": _received_at(message, headers),
        "attachment_metadata": _attachment_metadata(payload),
    }


__all__ = [
    "GmailMessageParseError",
    "fetch_gmail_message_details",
    "fetch_gmail_messages",
    "parse_gmail_message",
]
