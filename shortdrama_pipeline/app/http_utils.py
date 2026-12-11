"""Small protocol helpers shared by the HTTP application and its tests."""

from __future__ import annotations

import mimetypes
from http.server import BaseHTTPRequestHandler


CLIENT_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionAbortedError,
    ConnectionResetError,
)


def file_content_type(path: str) -> str:
    """Serve project text files as UTF-8 without changing binary MIME types."""
    content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
    if content_type.startswith("text/"):
        content_type += "; charset=utf-8"
    return content_type


def is_client_disconnect(error: BaseException | str) -> bool:
    return isinstance(error, CLIENT_DISCONNECT_ERRORS)


def cookie_value(cookie_header: str, name: str) -> str:
    for part in cookie_header.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        if key.strip() == name:
            return value.strip()
    return ""


def request_base_url(handler: BaseHTTPRequestHandler) -> str:
    host, port = handler.server.server_address[:2]
    if host in {"", "0.0.0.0", "::"}:
        host = "127.0.0.1"
    return f"http://{host}:{port}"


def parse_http_byte_range(value: str, size: int) -> tuple[int, int]:
    """Parse one RFC 7233 byte range and return inclusive offsets."""

    text = str(value or "").strip()
    if not text.lower().startswith("bytes=") or size <= 0:
        raise ValueError("invalid byte range")
    spec = text[6:].strip()
    if not spec or "," in spec or "-" not in spec:
        raise ValueError("invalid byte range")
    start_text, end_text = spec.split("-", 1)
    if not start_text:
        try:
            suffix = int(end_text)
        except ValueError as exc:
            raise ValueError("invalid byte range") from exc
        if suffix <= 0:
            raise ValueError("invalid byte range")
        return max(0, size - suffix), size - 1
    try:
        start = int(start_text)
        end = int(end_text) if end_text else size - 1
    except ValueError as exc:
        raise ValueError("invalid byte range") from exc
    if start < 0 or start >= size or end < start:
        raise ValueError("invalid byte range")
    return start, min(end, size - 1)
