from __future__ import annotations

import re
from pathlib import Path
from typing import Any


SUPPORTED_DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md", ".json", ".csv", ".srt"}


def extract_document_text(path: Path, *, max_chars: int = 100_000) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise ValueError(f"unsupported document type: {suffix or '<none>'}")
    if suffix == ".pdf":
        text, page_count = _extract_pdf(path)
    else:
        text = _decode_text(path.read_bytes())
        page_count = None
    text = _normalize_text(text)
    if not text:
        if suffix == ".pdf":
            raise ValueError("PDF has no extractable text layer; OCR is required for scanned pages")
        raise ValueError("document is empty")
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars].rstrip() + "\n[Document truncated by input limit]"
    return {
        "text": text,
        "page_count": page_count,
        "truncated": truncated,
        "characters": len(text),
    }


def _extract_pdf(path: Path) -> tuple[str, int]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - deployment dependency check
        raise RuntimeError("PDF support requires the pypdf package") from exc
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("encrypted PDF cannot be read without a password") from exc
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        content = str(page.extract_text() or "").strip()
        if content:
            pages.append(f"[Page {index}]\n{content}")
    return "\n\n".join(pages), len(reader.pages)


def _decode_text(data: bytes) -> str:
    errors = []
    for encoding in ("utf-8-sig", "utf-16", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError as exc:
            errors.append(exc)
    raise ValueError("text document encoding is not UTF-8, UTF-16, or GB18030") from errors[-1]


def _normalize_text(text: str) -> str:
    text = str(text or "").replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()
