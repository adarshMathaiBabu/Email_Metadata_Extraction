"""Blob layout, attachment triage, email ids, and ingest idempotency."""

import hashlib
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from nasa_disruptions.db.models import Email, EmailAttachment
from nasa_disruptions.db.session import engine
from nasa_disruptions.ingestion.blob_store import save_blob
from nasa_disruptions.ingestion.msg_reader import (
    ParsedAttachment,
    attachment_ignore_reason,
    compute_email_id,
    ingest_msg_file,
    parse_msg_file,
)

BERLIN = ZoneInfo("Europe/Berlin")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class FakeAttachment:
    def __init__(
        self,
        data: object,
        long_filename: str | None = None,
        short_filename: str | None = None,
        cid: str | None = None,
        mimetype: str | None = None,
    ) -> None:
        self.data = data
        self.longFilename = long_filename
        self.shortFilename = short_filename
        self.cid = cid
        self.mimetype = mimetype


class FakeHeader:
    def __init__(self, values: dict[str, str]) -> None:
        self._values = {key.lower(): value for key, value in values.items()}

    def get(self, name: str, default: str | None = None) -> str | None:
        return self._values.get(name.lower(), default)


class FakeMessage:
    def __init__(self, **kwargs: object) -> None:
        self.date = kwargs.get("date", datetime(2026, 10, 10, 10, 40, 28, tzinfo=BERLIN))
        self.subject = kwargs.get("subject", "DISA-Meldung")
        self.body = kwargs.get("body", "Halberstadt\n")
        self.sender = kwargs.get("sender", "Leitstelle <disa@deutschebahn.com>")
        self.messageId = kwargs.get("message_id", "<abc@deutschebahn.com>")
        self.inReplyTo = kwargs.get("in_reply_to")
        self.header = kwargs.get("header")
        self.attachments = kwargs.get("attachments", [])


class _OpenMsg:
    def __init__(self, holder: dict[str, FakeMessage]) -> None:
        self._holder = holder

    def __call__(self, _path: str) -> "_OpenMsg":
        return self

    def __enter__(self) -> FakeMessage:
        return self._holder["message"]

    def __exit__(self, *_args: object) -> bool:
        return False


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


def _write_msg(directory: Path, payload: bytes = b"ole-placeholder") -> Path:
    path = directory / "note.msg"
    path.write_bytes(payload)
    return path


def _use_message(monkeypatch: pytest.MonkeyPatch, message: FakeMessage) -> dict[str, FakeMessage]:
    holder = {"message": message}
    monkeypatch.setattr(
        "nasa_disruptions.ingestion.msg_reader.extract_msg.openMsg",
        _OpenMsg(holder),
    )
    return holder


def _attachment(
    sha256_hash: str,
    *,
    ignored: bool = False,
) -> ParsedAttachment:
    return ParsedAttachment(
        filename="logo" if ignored else "meldung.pdf",
        extension=None if ignored else ".pdf",
        mime_type=None,
        content_id="cid" if ignored else None,
        size_bytes=10,
        sha256_hash=sha256_hash,
        blob_path=f"sha256/{sha256_hash[:2]}/{sha256_hash}",
        is_ignored=ignored,
        ignore_reason="inline_cid_asset" if ignored else None,
    )


def test_save_blob_layout_and_second_write_keeps_the_file(tmp_path: Path) -> None:
    payload = b"outlook-bytes"
    digest, relative = save_blob(payload, ".msg", tmp_path)
    target = tmp_path / "sha256" / digest[:2] / f"{digest}.msg"

    assert digest == hashlib.sha256(payload).hexdigest()
    assert relative == f"sha256/{digest[:2]}/{digest}.msg"
    assert "\\" not in relative
    assert target.read_bytes() == payload

    os.utime(target, (1_700_000_000, 1_700_000_000))
    stamped = target.stat().st_mtime_ns
    again_digest, again_relative = save_blob(payload, ".MSG", tmp_path)

    assert again_digest == digest
    assert again_relative == relative
    assert target.stat().st_mtime_ns == stamped
    assert target.read_bytes() == payload


def test_save_blob_without_extension_has_no_suffix(tmp_path: Path) -> None:
    digest, relative = save_blob(b"apache-logo", "", tmp_path)

    assert relative == f"sha256/{digest[:2]}/{digest}"
    assert (tmp_path / "sha256" / digest[:2] / digest).read_bytes() == b"apache-logo"


def test_signature_cid_and_small_image_rules() -> None:
    png = PNG_MAGIC + b"\x00" * 100
    assert attachment_ignore_reason(".p7s", "cid-1", b"sig", 10) == "signature_or_metadata_file"
    assert attachment_ignore_reason(".vcf", None, b"card", 10) == "signature_or_metadata_file"
    assert attachment_ignore_reason(".ics", None, b"cal", 10) == "signature_or_metadata_file"
    assert attachment_ignore_reason(None, "lfudzdoilc", png, 4875) == "inline_cid_asset"
    assert attachment_ignore_reason(None, None, png, len(png)) == "small_inline_image"
    assert attachment_ignore_reason(".png", None, png, 24_999) == "small_inline_image"
    assert attachment_ignore_reason(".png", None, png, 25_000) is None
    assert attachment_ignore_reason(".jpg", None, b"\xff\xd8\xffrest", 20) == "small_inline_image"
    assert attachment_ignore_reason(None, None, b"GIF89a-pixels", 12) == "small_inline_image"
    assert attachment_ignore_reason(".pdf", None, b"%PDF-1.7", 8) is None
    assert attachment_ignore_reason(".xlsx", None, b"PK\x03\x04", 8) is None


def test_inline_pdf_with_content_id_is_not_ignored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"%PDF-1.7" + b"\x00" * (15_000 - len(b"%PDF-1.7"))
    assert attachment_ignore_reason(".PDF", "cid-1", payload, 15_000) is None

    message = FakeMessage(
        attachments=[
            FakeAttachment(payload, long_filename="bericht.PDF", cid="cid-bericht"),
        ],
    )
    _use_message(monkeypatch, message)

    parsed = parse_msg_file(_write_msg(tmp_path), tmp_path / "blobs")

    assert len(parsed.attachments) == 1
    pdf = parsed.attachments[0]
    assert pdf.filename == "bericht.PDF"
    assert pdf.extension == ".pdf"
    assert pdf.content_id == "cid-bericht"
    assert pdf.size_bytes == 15_000
    assert pdf.is_ignored is False
    assert pdf.ignore_reason is None


def test_parse_triages_logos_signatures_and_real_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    png = PNG_MAGIC + b"\x00" * (4875 - len(PNG_MAGIC))
    message = FakeMessage(
        sender="Disposition <alert@rz.etc-consult.de>",
        attachments=[
            FakeAttachment(png, long_filename="Apache logo", cid="lfudzdoilc"),
            FakeAttachment(b"pkcs7-signature", long_filename="smime.p7s"),
            FakeAttachment(b"%PDF-1.7 real report", long_filename="meldung.PDF"),
            FakeAttachment(b"PK\x03\x04sheet", long_filename="daten.xlsx"),
            FakeAttachment("not-binary", long_filename="broken.bin"),
            FakeAttachment(bytearray(b"%PDF-from-bytearray"), short_filename="extra.PDF"),
        ],
    )
    _use_message(monkeypatch, message)
    blob_dir = tmp_path / "blobs"

    parsed = parse_msg_file(_write_msg(tmp_path), blob_dir)

    by_name = {attachment.filename: attachment for attachment in parsed.attachments}
    assert set(by_name) == {"Apache logo", "smime.p7s", "meldung.PDF", "daten.xlsx", "extra.PDF"}
    assert "not bytes" in caplog.text

    logo = by_name["Apache logo"]
    assert logo.extension is None
    assert logo.content_id == "lfudzdoilc"
    assert logo.size_bytes == 4875
    assert logo.is_ignored is True
    assert logo.ignore_reason == "inline_cid_asset"
    assert (blob_dir / logo.blob_path).is_file()

    signature = by_name["smime.p7s"]
    assert signature.extension == ".p7s"
    assert signature.is_ignored is True
    assert signature.ignore_reason == "signature_or_metadata_file"

    pdf = by_name["meldung.PDF"]
    assert pdf.extension == ".pdf"
    assert pdf.mime_type == "application/pdf"
    assert pdf.is_ignored is False
    assert pdf.ignore_reason is None
    assert (blob_dir / pdf.blob_path).read_bytes() == b"%PDF-1.7 real report"

    workbook = by_name["daten.xlsx"]
    assert workbook.extension == ".xlsx"
    assert workbook.is_ignored is False

    extra = by_name["extra.PDF"]
    assert extra.extension == ".pdf"
    assert extra.is_ignored is False
    assert extra.sha256_hash == hashlib.sha256(b"%PDF-from-bytearray").hexdigest()


def test_email_id_tracks_real_attachment_hashes_only() -> None:
    received_at = datetime(2026, 10, 10, 10, 0, tzinfo=BERLIN)
    real_a = _attachment("a" * 64)
    real_b = _attachment("b" * 64)
    logo_a = _attachment("c" * 64, ignored=True)
    logo_b = _attachment("d" * 64, ignored=True)

    cover_a = compute_email_id(received_at, "Ausfall", "gleicher text", [real_a, logo_a])
    cover_b = compute_email_id(received_at, "Ausfall", "gleicher text", [real_b, logo_a])
    cover_same = compute_email_id(received_at, "Ausfall", "gleicher text", [real_a, logo_b])

    assert cover_a != cover_b
    assert cover_a == cover_same
    assert len(cover_a) == 64


def test_parsed_cover_bodies_differ_only_by_real_attachments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder = _use_message(
        monkeypatch,
        FakeMessage(attachments=[FakeAttachment(b"%PDF-one", long_filename="a.pdf")]),
    )
    blob_dir = tmp_path / "blobs"
    msg_path = _write_msg(tmp_path)
    first = parse_msg_file(msg_path, blob_dir)

    holder["message"] = FakeMessage(
        attachments=[FakeAttachment(b"%PDF-two", long_filename="a.pdf")]
    )
    second = parse_msg_file(msg_path, blob_dir)

    holder["message"] = FakeMessage(
        attachments=[
            FakeAttachment(b"%PDF-one", long_filename="a.pdf"),
            FakeAttachment(PNG_MAGIC + b"logo-a", long_filename="Apache logo", cid="cid-a"),
        ]
    )
    with_logo_a = parse_msg_file(msg_path, blob_dir)
    holder["message"] = FakeMessage(
        attachments=[
            FakeAttachment(b"%PDF-one", long_filename="a.pdf"),
            FakeAttachment(PNG_MAGIC + b"logo-b", long_filename="Apache logo", cid="cid-b"),
        ]
    )
    with_logo_b = parse_msg_file(msg_path, blob_dir)

    assert first.email_id != second.email_id
    assert with_logo_a.email_id == with_logo_b.email_id
    assert with_logo_a.email_id == first.email_id


def test_naive_dates_use_berlin_and_aware_dates_are_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder = _use_message(monkeypatch, FakeMessage(date=datetime(2026, 10, 6, 1, 8, 35)))
    msg_path = _write_msg(tmp_path)
    summer = parse_msg_file(msg_path, tmp_path / "blobs")
    assert summer.received_at.isoformat() == "2026-10-06T01:08:35+02:00"
    assert summer.received_at.utcoffset() == timedelta(hours=2)

    holder["message"] = FakeMessage(date=datetime(2026, 11, 3, 5, 34, 44))
    winter = parse_msg_file(msg_path, tmp_path / "blobs")
    assert winter.received_at.isoformat() == "2026-11-03T05:34:44+01:00"
    assert winter.received_at.utcoffset() == timedelta(hours=1)

    holder["message"] = FakeMessage(
        date=datetime(2026, 10, 6, 0, 8, 35, tzinfo=UTC)
    )
    aware = parse_msg_file(msg_path, tmp_path / "blobs")
    assert aware.received_at.utcoffset() == timedelta(0)


def test_missing_date_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_message(monkeypatch, FakeMessage(date=None))

    with pytest.raises(ValueError, match="no usable date"):
        parse_msg_file(_write_msg(tmp_path), tmp_path / "blobs")


def test_sender_domain_falls_back_to_from_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_message(
        monkeypatch,
        FakeMessage(
            sender="Leitstelle ohne Adresse",
            header=FakeHeader({"From": "Ops <Ops@ODEG.de>"}),
            message_id="  <id@odeg.de>  ",
            in_reply_to="<parent@odeg.de>",
            body="Teilausfall RE1\n\nMit freundlichen Grüßen\nTelefon",
        ),
    )

    parsed = parse_msg_file(_write_msg(tmp_path, b"msg-bytes"), tmp_path / "blobs")

    assert parsed.sender_domain == "odeg.de"
    assert parsed.rfc_message_id == "<id@odeg.de>"
    assert parsed.in_reply_to == "<parent@odeg.de>"
    assert parsed.references_hdr is None
    assert "Teilausfall RE1" in parsed.body_clean
    assert "Telefon" not in parsed.body_clean
    assert parsed.raw_blob_path == (
        f"sha256/{hashlib.sha256(b'msg-bytes').hexdigest()[:2]}/"
        f"{hashlib.sha256(b'msg-bytes').hexdigest()}.msg"
    )


def test_references_header_is_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_message(
        monkeypatch,
        FakeMessage(header=FakeHeader({"References": "<a@x>\n <b@y>"})),
    )

    parsed = parse_msg_file(_write_msg(tmp_path), tmp_path / "blobs")

    assert parsed.references_hdr == ["<a@x>", "<b@y>"]


def test_ingest_msg_file_is_idempotent(
    session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = (
        "Datum/Uhrzeit: 10.10.2026 10:00 Uhr\n"
        "TA 80426 LHB-LTL\n"
        "Mit freundlichen Grüßen\n"
        "Pflichtangaben anzeigen\n"
    )
    message = FakeMessage(
        subject="DISA-Meldung Halberstadt",
        body=body,
        header=FakeHeader({"References": "<root@deutschebahn.com> <mid@deutschebahn.com>"}),
        in_reply_to="<root@deutschebahn.com>",
        attachments=[
            FakeAttachment(b"%PDF-disa", long_filename="disa.pdf"),
            FakeAttachment(PNG_MAGIC + b"logo", long_filename="Apache logo", cid="logo-cid"),
        ],
    )
    _use_message(monkeypatch, message)
    blob_dir = tmp_path / "blobs"
    msg_path = _write_msg(tmp_path, b"same-msg")

    first = ingest_msg_file(session, msg_path, blob_dir)
    second = ingest_msg_file(session, msg_path, blob_dir)

    assert first.email_id.strip() == second.email_id.strip()
    assert len(first.email_id.strip()) == 64
    email_count = session.scalar(
        select(func.count()).select_from(Email).where(Email.email_id == first.email_id)
    )
    attachment_count = session.scalar(
        select(func.count())
        .select_from(EmailAttachment)
        .where(EmailAttachment.email_id == first.email_id)
    )
    ignored = session.scalar(
        select(func.count())
        .select_from(EmailAttachment)
        .where(
            EmailAttachment.email_id == first.email_id,
            EmailAttachment.is_ignored.is_(True),
        )
    )
    assert email_count == 1
    assert attachment_count == 2
    assert ignored == 1
    assert first.sender_domain == "deutschebahn.com"
    assert first.ingestion_status == "ingested"
    assert first.original_filename == "note.msg"
    assert first.subject == "DISA-Meldung Halberstadt"
    assert "10.10.2026 10:00" in first.body_clean
    assert "TA 80426 LHB-LTL" in first.body_clean
    assert "Pflichtangaben" not in first.body_clean
    assert list(first.references_hdr) == ["<root@deutschebahn.com>", "<mid@deutschebahn.com>"]
    assert "\\" not in (first.raw_blob_path or "")
    assert (blob_dir / first.raw_blob_path).read_bytes() == b"same-msg"
