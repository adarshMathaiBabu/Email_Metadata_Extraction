"""Attachment parsing, SHA-256 reuse, and prompt slicing."""

import hashlib
import zipfile
from pathlib import Path

import pymupdf
import pymupdf4llm
import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from nasa_disruptions.db.models import EmailAttachment
from nasa_disruptions.db.repositories import upsert_email_with_attachments
from nasa_disruptions.db.session import engine
from nasa_disruptions.ingestion import attachment_parser
from nasa_disruptions.ingestion.attachment_parser import parse_email_attachments, slice_for_llm


@pytest.fixture
def session():
    """Session bound to a connection transaction that always rolls back."""
    try:
        connection = engine.connect()
    except OperationalError as exc:
        pytest.fail(f"Cannot connect to the configured database: {exc}")

    transaction = connection.begin()
    db_session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )
    try:
        yield db_session
    finally:
        db_session.close()
        transaction.rollback()
        connection.close()


def _store_email(session: Session, label: str, attachments: list[dict]) -> str:
    email_id = hashlib.sha256(label.encode()).hexdigest()
    upsert_email_with_attachments(
        session,
        {"email_id": email_id, "subject": label, "sender_domain": "example.de"},
        attachments,
    )
    return email_id


def test_cache_hit_skips_reparsing(
    session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared_hash = hashlib.sha256(b"same-pdf-bytes").hexdigest()
    cached_text = "Gecachter Fahrplan Halberstadt"
    _store_email(
        session,
        "cache-source",
        [
            {
                "filename": "quelle.pdf",
                "extension": ".pdf",
                "sha256_hash": shared_hash,
                "blob_path": "missing/quelle.pdf",
                "parsed_markdown": cached_text,
                "parser_used": "pymupdf4llm",
            }
        ],
    )
    target_id = _store_email(
        session,
        "cache-target",
        [
            {
                "filename": "kopie.pdf",
                "extension": ".pdf",
                "sha256_hash": shared_hash,
                "blob_path": "missing/kopie.pdf",
            }
        ],
    )

    def fail_parse(path: str) -> str:
        raise AssertionError(f"cache hit should not parse {path}")

    monkeypatch.setattr(attachment_parser.pymupdf4llm, "to_markdown", fail_parse)

    parsed = parse_email_attachments(session, target_id, tmp_path)

    assert len(parsed) == 1
    assert parsed[0].parser_used == "cache_hit"
    assert parsed[0].parsed_markdown == cached_text
    assert not (tmp_path / "missing" / "kopie.pdf").exists()


def test_tabular_and_archive_attachments_are_skipped(
    session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_parse(path: str) -> str:
        raise AssertionError(f"skipped attachment should not parse {path}")

    monkeypatch.setattr(attachment_parser.pymupdf4llm, "to_markdown", fail_parse)
    email_id = _store_email(
        session,
        "tabular-skip",
        [
            {"filename": "ausfall.xlsx", "extension": ".xlsx", "blob_path": "missing/a.xlsx"},
            {"filename": "tag.pkt", "extension": ".pkt", "blob_path": "missing/a.pkt"},
            {"filename": "anlagen.zip", "extension": ".zip", "blob_path": "missing/a.zip"},
            {
                "filename": "logo.png",
                "extension": ".png",
                "blob_path": "missing/logo.png",
                "is_ignored": True,
                "ignore_reason": "inline_image",
            },
        ],
    )

    parsed = parse_email_attachments(session, email_id, tmp_path)

    by_extension = {row.extension: row for row in parsed}
    assert set(by_extension) == {".xlsx", ".pkt", ".zip"}
    for row in parsed:
        assert row.parser_used == "skipped_tabular_or_archive"
        assert row.parsed_markdown is None

    ignored = session.scalar(
        select(EmailAttachment).where(
            EmailAttachment.email_id == email_id,
            EmailAttachment.is_ignored.is_(True),
        )
    )
    assert ignored is not None
    assert ignored.parser_used is None
    assert ignored.parsed_markdown is None


def test_slice_for_llm_keeps_short_text_and_truncates_on_a_word() -> None:
    assert slice_for_llm("Halberstadt") == "Halberstadt"

    text = "Halberstadt " * 40
    sliced = slice_for_llm(text, max_chars=80)

    assert len(sliced) <= 80
    assert len(sliced) < len(text)
    assert "Text gekürzt" in sliced
    head, _, _tail = sliced.partition("[")
    assert head.rstrip() == "Halberstadt"
    assert sliced.endswith("...]")


def test_synthetic_pdf_is_parsed_with_pymupdf4llm(session: Session, tmp_path: Path) -> None:
    relative = Path("sha256") / "ab" / "fahrplan.pdf"
    pdf_path = tmp_path / relative
    pdf_path.parent.mkdir(parents=True)
    document = pymupdf.open()
    try:
        page = document.new_page()
        page.insert_text((72, 72), "Halberstadt Streckensperrung")
        document.save(pdf_path)
    finally:
        document.close()

    email_id = _store_email(
        session,
        "synthetic-pdf",
        [
            {
                "filename": "fahrplan.pdf",
                "extension": ".pdf",
                "sha256_hash": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
                "blob_path": relative.as_posix(),
            }
        ],
    )

    parsed = parse_email_attachments(session, email_id, tmp_path)

    assert len(parsed) == 1
    assert parsed[0].parser_used == "pymupdf4llm"
    assert parsed[0].parsed_markdown == pymupdf4llm.to_markdown(str(pdf_path))
    assert "Halberstadt" in parsed[0].parsed_markdown
    assert "Streckensperrung" in parsed[0].parsed_markdown


def test_plain_text_falls_back_to_cp1252(session: Session, tmp_path: Path) -> None:
    relative = Path("notes") / "stoerung.txt"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes("St\u00f6rung an der Strecke".encode("cp1252"))
    email_id = _store_email(
        session,
        "cp1252-text",
        [
            {
                "filename": "stoerung.txt",
                "extension": ".txt",
                "sha256_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
                "blob_path": relative.as_posix(),
            }
        ],
    )

    parsed = parse_email_attachments(session, email_id, tmp_path)

    assert parsed[0].parser_used == "plain_text"
    assert parsed[0].parsed_markdown == "Störung an der Strecke"


def test_docx_xml_extracts_paragraphs_and_tables(session: Session, tmp_path: Path) -> None:
    relative = Path("notes") / "meldung.docx"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Halberstadt gesperrt</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>RE11</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Ausfall</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>
"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)
    email_id = _store_email(
        session,
        "docx-xml",
        [
            {
                "filename": "meldung.docx",
                "extension": ".docx",
                "sha256_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
                "blob_path": relative.as_posix(),
            }
        ],
    )

    parsed = parse_email_attachments(session, email_id, tmp_path)

    assert parsed[0].parser_used == "docx_xml"
    assert parsed[0].parsed_markdown == "Halberstadt gesperrt\n\nRE11 | Ausfall"


def test_blob_path_falls_back_to_project_root(
    session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    storage = tmp_path / "empty-storage"
    storage.mkdir()
    relative = Path("data") / "blobs" / "note.txt"
    file_path = project / relative
    file_path.parent.mkdir(parents=True)
    file_path.write_text("Hinweis Halberstadt", encoding="utf-8")
    monkeypatch.setattr(attachment_parser, "_PROJECT_ROOT", project)
    email_id = _store_email(
        session,
        "project-root-blob",
        [
            {
                "filename": "note.txt",
                "extension": ".txt",
                "sha256_hash": hashlib.sha256(file_path.read_bytes()).hexdigest(),
                "blob_path": relative.as_posix(),
            }
        ],
    )

    parsed = parse_email_attachments(session, email_id, storage)

    assert parsed[0].parser_used == "plain_text"
    assert parsed[0].parsed_markdown == "Hinweis Halberstadt"
