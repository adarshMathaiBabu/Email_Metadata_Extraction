"""Extract text from non-ignored email attachments, reusing SHA-256 parses."""

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pymupdf4llm
from sqlalchemy import select
from sqlalchemy.orm import Session

from nasa_disruptions.db.models import EmailAttachment
from nasa_disruptions.db.repositories import get_cached_attachment_markdown

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

_SKIP_EXTENSIONS = {".pkt", ".zip", ".xlsx", ".xls", ".csv", ".aus"}
_PARSE_EXTENSIONS = {".pdf", ".txt", ".docx"}
_SKIPPED_PARSER = "skipped_tabular_or_archive"
_TRUNCATION_MARKER = "\n\n[... Text gekürzt, vollständiger Text liegt in der Datenbank ...]"


def parse_email_attachments(
    session: Session,
    email_id: str,
    blob_dir: Path,
) -> list[EmailAttachment]:
    """Parse parseable attachments for one email and flush the updated rows.

    Tabular and archive files are marked skipped and are not opened. PDF, text,
    and DOCX files reuse markdown already stored for the same SHA-256 before
    reading the blob. The full text is stored; ``slice_for_llm`` is a separate
    helper for later prompt construction. The caller owns the transaction.
    """
    statement = (
        select(EmailAttachment)
        .where(
            EmailAttachment.email_id == email_id,
            EmailAttachment.is_ignored.is_(False),
        )
        .order_by(EmailAttachment.attachment_id)
    )
    attachments = list(session.scalars(statement))
    for attachment in attachments:
        _parse_attachment(session, attachment, Path(blob_dir))
    session.flush()
    return attachments


def slice_for_llm(text: str, max_chars: int = 8000) -> str:
    """Trim ``text`` to ``max_chars`` on a whitespace boundary when it is longer.

    Short texts are returned unchanged. The marker says the database still holds
    the full attachment text.
    """
    if max_chars < 0:
        raise ValueError("max_chars must be >= 0")
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNCATION_MARKER):
        return text[:max_chars]

    budget = max_chars - len(_TRUNCATION_MARKER)
    window = text[:budget]
    cut = _last_whitespace_index(window)
    if cut is None or cut < budget // 2:
        snippet = window.rstrip()
    else:
        snippet = window[:cut].rstrip()
    return snippet + _TRUNCATION_MARKER


def _parse_attachment(
    session: Session,
    attachment: EmailAttachment,
    blob_dir: Path,
) -> None:
    extension = _normalize_extension(attachment.extension)
    if extension in _SKIP_EXTENSIONS:
        attachment.parser_used = _SKIPPED_PARSER
        attachment.parsed_markdown = None
        return
    if extension not in _PARSE_EXTENSIONS:
        return

    session.flush()
    cached = _cached_markdown(session, attachment.sha256_hash)
    if cached is not None:
        attachment.parsed_markdown = cached
        attachment.parser_used = "cache_hit"
        return

    file_path = _resolve_blob_path(attachment.blob_path, blob_dir)
    if extension == ".pdf":
        attachment.parsed_markdown = pymupdf4llm.to_markdown(str(file_path))
        attachment.parser_used = "pymupdf4llm"
    elif extension == ".txt":
        attachment.parsed_markdown = _read_text(file_path)
        attachment.parser_used = "plain_text"
    else:
        attachment.parsed_markdown = _read_docx(file_path)
        attachment.parser_used = "docx_xml"


def _cached_markdown(session: Session, sha256_hash: str | None) -> str | None:
    if not sha256_hash or not sha256_hash.strip():
        return None
    return get_cached_attachment_markdown(session, sha256_hash.strip())


def _resolve_blob_path(blob_path: str | None, blob_dir: Path) -> Path:
    """Resolve a Step 3 relative blob path against storage, then the project root."""
    if not blob_path or not blob_path.strip():
        raise FileNotFoundError("Attachment has no blob_path")
    raw = Path(blob_path.strip())
    if raw.is_absolute():
        return raw
    under_storage = blob_dir / raw
    if under_storage.is_file():
        return under_storage
    return _PROJECT_ROOT / raw


def _read_text(path: Path) -> str:
    payload = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode("latin-1")


def _read_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        try:
            payload = archive.read("word/document.xml")
        except KeyError as exc:
            raise ValueError(f"DOCX has no word/document.xml: {path}") from exc
    root = ET.fromstring(payload)
    body = next((node for node in root.iter() if _local_name(node.tag) == "body"), None)
    if body is None:
        return ""

    blocks: list[str] = []
    for child in list(body):
        kind = _local_name(child.tag)
        if kind == "p":
            text = _paragraph_text(child)
            if text:
                blocks.append(text)
        elif kind == "tbl":
            blocks.extend(_table_rows(child))
    return "\n\n".join(blocks)


def _table_rows(table: ET.Element) -> list[str]:
    rows: list[str] = []
    for row in list(table):
        if _local_name(row.tag) != "tr":
            continue
        cells: list[str] = []
        for cell in list(row):
            if _local_name(cell.tag) != "tc":
                continue
            parts = [
                _paragraph_text(paragraph)
                for paragraph in cell.iter()
                if _local_name(paragraph.tag) == "p"
            ]
            cells.append(" ".join(part for part in parts if part))
        if any(cell.strip() for cell in cells):
            rows.append(" | ".join(cells))
    return rows


def _paragraph_text(paragraph: ET.Element) -> str:
    parts: list[str] = []
    for node in paragraph.iter():
        name = _local_name(node.tag)
        if name == "t" and node.text:
            parts.append(node.text)
        elif name == "tab":
            parts.append("\t")
        elif name == "br":
            parts.append("\n")
    return "".join(parts).strip()


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _normalize_extension(extension: str | None) -> str:
    if not extension:
        return ""
    cleaned = extension.strip().lower()
    if cleaned in {"no_ext", "none"}:
        return ""
    if not cleaned.startswith("."):
        cleaned = f".{cleaned}"
    return cleaned


def _last_whitespace_index(window: str) -> int | None:
    for index in range(len(window) - 1, -1, -1):
        if window[index].isspace():
            return index
    return None
