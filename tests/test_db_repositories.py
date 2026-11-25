"""Integration tests for repository helpers against the running Postgres."""

import hashlib

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from nasa_disruptions.db.models import (
    CanonicalEvent,
    Email,
    EmailAttachment,
    ExtractionRun,
)
from nasa_disruptions.db.repositories import (
    fuzzy_lookup_station,
    get_cached_attachment_markdown,
    get_or_create_run,
    lookup_station_by_ds100,
    upsert_email_with_attachments,
)
from nasa_disruptions.db.session import engine


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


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


def test_get_or_create_run_is_idempotent(session: Session) -> None:
    first = get_or_create_run(
        session,
        run_name="step2-idempotent-run",
        model_name="model-a",
        prompt_version="v3.0-de",
        schema_version="3.0-de",
        rag_enabled=True,
        config_json={"bucket": "A"},
    )
    second = get_or_create_run(
        session,
        run_name="step2-idempotent-run",
        model_name="model-b",
        prompt_version="other",
        schema_version="9",
    )

    assert first.run_id == second.run_id
    assert second.model_name == "model-a"
    assert second.rag_enabled is True
    stored = session.scalar(
        select(func.count())
        .select_from(ExtractionRun)
        .where(ExtractionRun.run_name == "step2-idempotent-run")
    )
    assert stored == 1


def test_upsert_email_with_attachments_skips_duplicate_email_id(session: Session) -> None:
    email_id = _digest("email-once")
    attachment_hash = _digest("attachment-once")
    payload = {
        "email_id": email_id,
        "subject": "Störung Halberstadt",
        "sender_domain": "example.de",
    }
    attachments = [
        {
            "filename": "meldung.pdf",
            "sha256_hash": attachment_hash,
            "parsed_markdown": "Halberstadt gesperrt",
        }
    ]

    first = upsert_email_with_attachments(session, payload, attachments)
    second = upsert_email_with_attachments(
        session,
        payload,
        [{"filename": "andere.txt", "sha256_hash": _digest("attachment-extra")}],
    )

    assert first.email_id.strip() == email_id
    assert second.email_id.strip() == email_id
    email_count = session.scalar(
        select(func.count()).select_from(Email).where(Email.email_id == email_id)
    )
    attachment_count = session.scalar(
        select(func.count())
        .select_from(EmailAttachment)
        .where(EmailAttachment.email_id == email_id)
    )
    assert email_count == 1
    assert attachment_count == 1


def test_get_cached_attachment_markdown_by_hash(session: Session) -> None:
    cached_hash = _digest("cached-markdown")
    empty_hash = _digest("empty-markdown")
    upsert_email_with_attachments(
        session,
        {"email_id": _digest("email-cached"), "subject": "Cache"},
        [
            {
                "filename": "a.pdf",
                "sha256_hash": cached_hash,
                "parsed_markdown": "Zwischengespeicherter Text",
            }
        ],
    )
    upsert_email_with_attachments(
        session,
        {"email_id": _digest("email-empty-markdown"), "subject": "Leer"},
        [{"filename": "b.pdf", "sha256_hash": empty_hash, "parsed_markdown": None}],
    )

    assert get_cached_attachment_markdown(session, cached_hash) == "Zwischengespeicherter Text"
    assert get_cached_attachment_markdown(session, _digest("missing-hash")) is None
    assert get_cached_attachment_markdown(session, empty_hash) is None


def test_canonical_event_insert_does_not_write_search_tsv(session: Session) -> None:
    run = get_or_create_run(
        session,
        run_name="step2-canonical-event",
        model_name=None,
        prompt_version=None,
        schema_version="3.0-de",
    )
    event = CanonicalEvent(
        run_id=run.run_id,
        status="AKTIV",
        location_official="Halberstadt",
    )
    session.add(event)
    session.flush()
    session.refresh(event)

    assert event.event_id is not None
    assert event.search_tsv is not None
    assert "halberstadt" in event.search_tsv


def test_lookup_station_by_ds100_is_case_insensitive(session: Session) -> None:
    _replace_sample_stations(session)

    station = lookup_station_by_ds100(session, "lhb")

    assert station is not None
    assert station.ds100_code == "LHB"
    assert station.official_name == "Halberstadt"


def test_fuzzy_lookup_station_matches_halberstadt_typo(session: Session) -> None:
    _replace_sample_stations(session)

    # pg_trgm similarity("Halberstadt", "Halberstat") is 0.643, just under the
    # function's default cutoff of 0.65, so this typo uses an explicit threshold.
    station = fuzzy_lookup_station(session, "Halberstat", min_similarity=0.64)

    assert station is not None
    assert station.ds100_code == "LHB"
    assert station.official_name == "Halberstadt"


def _replace_sample_stations(session: Session) -> None:
    """Hide committed stations for this transaction, then insert the fixture."""
    session.execute(text("DELETE FROM reference_stations"))
    session.execute(
        text(
            """
            INSERT INTO reference_stations (ds100_code, official_name)
            VALUES ('LHB', 'Halberstadt'), ('LM', 'Magdeburg Hbf')
            """
        )
    )
