"""Parse Outlook ``.msg`` files into emails and triaged attachments."""

import hashlib
import logging
import mimetypes
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import extract_msg
from sqlalchemy.orm import Session

from nasa_disruptions.db.models import Email
from nasa_disruptions.db.repositories import upsert_email_with_attachments
from nasa_disruptions.ingestion.blob_store import save_blob
from nasa_disruptions.ingestion.cleaner import clean_email_body

logger = logging.getLogger(__name__)

BERLIN = ZoneInfo("Europe/Berlin")

_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt"}
_TABULAR_EXTENSIONS = {".xlsx", ".xls", ".csv", ".pkt", ".zip", ".aus"}
_KEPT_EXTENSIONS = _DOCUMENT_EXTENSIONS | _TABULAR_EXTENSIONS
_SIGNATURE_EXTENSIONS = {".p7s", ".vcf", ".ics"}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg"}
_SMALL_IMAGE_BYTES = 25_000
_IMAGE_MAGICS = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
)
_SENDER_DOMAIN_RE = re.compile(r"@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


@dataclass(frozen=True)
class ParsedAttachment:
    """One attachment, kept even when triage marks it ignored."""

    filename: str
    extension: str | None
    mime_type: str | None
    content_id: str | None
    size_bytes: int
    sha256_hash: str
    blob_path: str
    is_ignored: bool
    ignore_reason: str | None


@dataclass(frozen=True)
class ParsedEmail:
    """Plain fields ready to insert into ``emails`` and ``email_attachments``."""

    email_id: str
    rfc_message_id: str | None
    in_reply_to: str | None
    references_hdr: list[str] | None
    original_filename: str
    raw_blob_path: str
    sender_domain: str | None
    received_at: datetime
    subject: str | None
    body_raw: str
    body_clean: str
    attachments: list[ParsedAttachment]


def _normalized_extension(extension: str | None) -> str:
    """Return a lower-case suffix, or ``""`` when the attachment has none.

    ``Path(".PDF").suffix`` is empty: pathlib treats a leading-dot name as
    having no extension. A value that is already only a suffix keeps it.
    """
    if not extension:
        return ""
    suffix = Path(extension).suffix.lower().strip()
    if suffix:
        return suffix
    text = extension.lower().strip()
    if text.startswith(".") and "." not in text[1:]:
        return text
    return ""


def attachment_ignore_reason(
    extension: str | None,
    content_id: str | None,
    raw: bytes,
    size_bytes: int,
) -> str | None:
    """Return why an attachment is junk, or ``None`` when it should be kept.

    Document and tabular extensions are never junk, even with a content id or
    a small size. Content-id and small-image rules apply only to images and
    extensionless files. Signature and contact metadata are always ignored.
    """
    ext = _normalized_extension(extension)
    if ext in _KEPT_EXTENSIONS:
        return None
    if ext in _SIGNATURE_EXTENSIONS:
        return "signature_or_metadata_file"
    if ext not in _IMAGE_EXTENSIONS and ext != "":
        return None
    if content_id:
        return "inline_cid_asset"
    looks_like_image = ext in _IMAGE_EXTENSIONS or _has_image_magic(raw)
    if looks_like_image and size_bytes < _SMALL_IMAGE_BYTES:
        return "small_inline_image"
    return None


def compute_email_id(
    received_at: datetime,
    subject: str | None,
    body_raw: str,
    attachments: list[ParsedAttachment],
) -> str:
    """SHA-256 of the cover text plus the sorted hashes of real attachments."""
    real_hashes = sorted(
        attachment.sha256_hash for attachment in attachments if not attachment.is_ignored
    )
    material = (
        f"{received_at.isoformat()}|{subject or ''}|{body_raw}|{'|'.join(real_hashes)}"
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def parse_msg_file(msg_path: Path, blob_dir: Path) -> ParsedEmail:
    """Read one ``.msg`` file, store its blobs, and return the parsed email."""
    path = Path(msg_path)
    storage = Path(blob_dir)
    raw_msg = path.read_bytes()
    _digest, raw_blob_path = save_blob(raw_msg, ".msg", storage)
    with extract_msg.openMsg(str(path)) as msg:
        return _parse_open_message(
            msg,
            original_filename=path.name,
            raw_blob_path=raw_blob_path,
            blob_dir=storage,
        )


def ingest_msg_file(session: Session, msg_path: Path, blob_dir: Path) -> Email:
    """Parse ``msg_path`` and insert it once. The caller owns the transaction."""
    parsed = parse_msg_file(msg_path, blob_dir)
    attachments_payload = [
        {
            "filename": attachment.filename,
            "extension": attachment.extension,
            "mime_type": attachment.mime_type,
            "content_id": attachment.content_id,
            "size_bytes": attachment.size_bytes,
            "sha256_hash": attachment.sha256_hash,
            "blob_path": attachment.blob_path,
            "is_ignored": attachment.is_ignored,
            "ignore_reason": attachment.ignore_reason,
        }
        for attachment in parsed.attachments
    ]
    return upsert_email_with_attachments(
        session,
        {
            "email_id": parsed.email_id,
            "rfc_message_id": parsed.rfc_message_id,
            "in_reply_to": parsed.in_reply_to,
            "references_hdr": parsed.references_hdr,
            "original_filename": parsed.original_filename,
            "raw_blob_path": parsed.raw_blob_path,
            "sender_domain": parsed.sender_domain,
            "received_at": parsed.received_at,
            "subject": parsed.subject,
            "body_raw": parsed.body_raw,
            "body_clean": parsed.body_clean,
            "ingestion_status": "ingested",
        },
        attachments_payload,
    )


def _parse_open_message(
    msg: object,
    *,
    original_filename: str,
    raw_blob_path: str,
    blob_dir: Path,
) -> ParsedEmail:
    received_at = _received_at(msg, original_filename)
    # Read these before ``header``. extract-msg prefers the header once it
    # has been initialized, and an empty generated header would hide the stream.
    rfc_message_id = _optional_text(msg, "messageId")
    in_reply_to = _optional_text(msg, "inReplyTo")
    header = _safe_header(msg, original_filename)
    references_hdr = _references(header)
    sender = _optional_text(msg, "sender")
    if sender is None or "@" not in sender:
        from_header = _header_get(header, "From") or _header_get(header, "from")
        if from_header:
            sender = from_header
    subject = _optional_text(msg, "subject")
    body_raw = _body_text(msg)
    sender_domain = _sender_domain(sender)
    attachments = _attachments(msg, original_filename, blob_dir)
    return ParsedEmail(
        email_id=compute_email_id(received_at, subject, body_raw, attachments),
        rfc_message_id=rfc_message_id,
        in_reply_to=in_reply_to,
        references_hdr=references_hdr,
        original_filename=original_filename,
        raw_blob_path=raw_blob_path,
        sender_domain=sender_domain,
        received_at=received_at,
        subject=subject,
        body_raw=body_raw,
        body_clean=clean_email_body(body_raw, sender_domain or ""),
        attachments=attachments,
    )


def _received_at(msg: object, original_filename: str) -> datetime:
    try:
        value = getattr(msg, "date", None)
    except Exception as exc:
        raise ValueError(f"{original_filename} has no usable date") from exc
    if value is None:
        raise ValueError(f"{original_filename} has no usable date")
    if not isinstance(value, datetime):
        raise TypeError(f"{original_filename} has no usable date")
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        return value.replace(tzinfo=BERLIN)
    return value


def _body_text(msg: object) -> str:
    try:
        body = getattr(msg, "body", None)
    except Exception:
        logger.warning("Message body could not be read", exc_info=True)
        return ""
    if isinstance(body, str):
        return body
    return ""


def _attachments(msg: object, original_filename: str, blob_dir: Path) -> list[ParsedAttachment]:
    try:
        raw_attachments = list(getattr(msg, "attachments", None) or [])
    except Exception:
        logger.warning(
            "Attachment list could not be read for %s",
            original_filename,
            exc_info=True,
        )
        return []

    parsed: list[ParsedAttachment] = []
    for att in raw_attachments:
        filename = _attachment_filename(att)
        try:
            data = att.data
        except Exception:
            logger.warning(
                "Skipping attachment %s in %s: data could not be read",
                filename,
                original_filename,
                exc_info=True,
            )
            continue
        if isinstance(data, bytearray):
            data = bytes(data)
        if not isinstance(data, bytes):
            logger.warning(
                "Skipping attachment %s in %s: data is %s, not bytes",
                filename,
                original_filename,
                type(data).__name__,
            )
            continue
        extension = _filename_extension(filename)
        content_id = _content_id(att)
        mime_type = _mime_type(att, filename)
        size_bytes = len(data)
        digest, blob_path = save_blob(data, extension or "", blob_dir)
        reason = attachment_ignore_reason(extension, content_id, data, size_bytes)
        parsed.append(
            ParsedAttachment(
                filename=filename,
                extension=extension,
                mime_type=mime_type,
                content_id=content_id,
                size_bytes=size_bytes,
                sha256_hash=digest,
                blob_path=blob_path,
                is_ignored=reason is not None,
                ignore_reason=reason,
            )
        )
    return parsed


def _attachment_filename(att: object) -> str:
    for attr in ("longFilename", "shortFilename"):
        try:
            value = getattr(att, attr, None)
        except Exception:
            logger.warning(
                "Could not read attachment filename attribute %s",
                attr,
                exc_info=True,
            )
            continue
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unnamed"


def _filename_extension(filename: str) -> str | None:
    suffix = Path(filename).suffix.lower().strip()
    return suffix or None


def _content_id(att: object) -> str | None:
    try:
        value = getattr(att, "cid", None)
    except Exception:
        logger.warning("Could not read attachment content id", exc_info=True)
        return None
    if isinstance(value, str):
        return value.strip() or None
    if value:
        text = str(value).strip()
        return text or None
    return None


def _mime_type(att: object, filename: str) -> str | None:
    try:
        value = getattr(att, "mimetype", None)
    except Exception:
        logger.warning("Could not read attachment mime type", exc_info=True)
        value = None
    if isinstance(value, str) and value.strip():
        return value.strip()
    guessed, _encoding = mimetypes.guess_type(filename)
    return guessed


def _has_image_magic(raw: bytes) -> bool:
    return raw.startswith(_IMAGE_MAGICS)


def _sender_domain(sender: str | None) -> str | None:
    if not sender:
        return None
    match = _SENDER_DOMAIN_RE.search(sender)
    if match is None:
        return None
    return match.group(1).lower().rstrip(".")


def _optional_text(msg: object, attr: str) -> str | None:
    try:
        value = getattr(msg, attr, None)
    except Exception:
        logger.warning("Could not read message attribute %s", attr, exc_info=True)
        return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _safe_header(msg: object, original_filename: str) -> object | None:
    try:
        return getattr(msg, "header", None)
    except Exception:
        logger.warning("Could not read headers from %s", original_filename, exc_info=True)
        return None


def _header_get(header: object | None, name: str) -> str | None:
    if header is None:
        return None
    value = None
    getter = getattr(header, "get", None)
    if callable(getter):
        try:
            value = getter(name)
        except Exception:
            logger.warning("Could not read header field %s", name, exc_info=True)
            value = None
    if value is None:
        try:
            value = header[name]  # type: ignore[index]
        except (KeyError, IndexError, TypeError):
            return None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _references(header: object | None) -> list[str] | None:
    raw = _header_get(header, "References") or _header_get(header, "references")
    if raw is None:
        return None
    parts = [part for part in raw.split() if part]
    return parts or None
