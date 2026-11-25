"""Session-scoped reads and idempotent writes for the disruption schema.

Callers own the transaction. These functions flush so generated keys are
visible, and they do not commit.
"""

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from nasa_disruptions.db.models import Email, EmailAttachment, ExtractionRun, ReferenceStation


def _column_payload(model: type, payload: dict[str, Any]) -> dict[str, Any]:
    """Keep only keys that are real columns on ``model``."""
    columns = set(model.__table__.columns.keys())
    return {key: value for key, value in payload.items() if key in columns}


def get_or_create_run(
    session: Session,
    run_name: str,
    model_name: str | None,
    prompt_version: str | None,
    schema_version: str | None,
    rag_enabled: bool = False,
    is_production: bool = False,
    config_json: Any | None = None,
) -> ExtractionRun:
    """Return the run named ``run_name``, inserting it only on the first call."""
    existing = session.scalar(select(ExtractionRun).where(ExtractionRun.run_name == run_name))
    if existing is not None:
        return existing

    run = ExtractionRun(
        run_name=run_name,
        model_name=model_name,
        prompt_version=prompt_version,
        schema_version=schema_version,
        rag_enabled=rag_enabled,
        is_production=is_production,
        config_json=config_json,
    )
    try:
        with session.begin_nested():
            session.add(run)
            session.flush()
    except IntegrityError:
        if run in session:
            session.expunge(run)
        existing = session.scalar(select(ExtractionRun).where(ExtractionRun.run_name == run_name))
        if existing is None:
            raise
        return existing
    session.refresh(run)
    return run


def upsert_email_with_attachments(
    session: Session,
    email_payload: dict[str, Any],
    attachments_payload: list[dict[str, Any]],
) -> Email:
    """Insert an email and its attachments, or return the row already stored."""
    email_id = email_payload["email_id"]
    existing = session.get(Email, email_id)
    if existing is not None:
        return existing

    email = Email(**_column_payload(Email, email_payload))
    try:
        with session.begin_nested():
            session.add(email)
            session.flush()
            for attachment_payload in attachments_payload:
                data = _column_payload(EmailAttachment, attachment_payload)
                data["email_id"] = email.email_id
                session.add(EmailAttachment(**data))
            session.flush()
    except IntegrityError:
        if email in session:
            session.expunge(email)
        existing = session.get(Email, email_id)
        if existing is None:
            raise
        return existing
    session.refresh(email)
    return email


def get_cached_attachment_markdown(session: Session, sha256_hash: str) -> str | None:
    """Return parsed markdown previously stored for this attachment hash."""
    statement = (
        select(EmailAttachment.parsed_markdown)
        .where(
            EmailAttachment.sha256_hash == sha256_hash,
            EmailAttachment.parsed_markdown.is_not(None),
        )
        .limit(1)
    )
    return session.scalar(statement)


def lookup_station_by_ds100(session: Session, code: str) -> ReferenceStation | None:
    """Find a station by DS100 code, ignoring case and surrounding space."""
    normalized = code.strip().upper()
    statement = select(ReferenceStation).where(
        func.upper(func.trim(ReferenceStation.ds100_code)) == normalized
    )
    return session.scalar(statement)


def fuzzy_lookup_station(
    session: Session,
    query_name: str,
    min_similarity: float = 0.65,
) -> ReferenceStation | None:
    """Return the ``official_name`` whose pg_trgm similarity is highest."""
    score = func.similarity(ReferenceStation.official_name, query_name)
    statement = (
        select(ReferenceStation)
        .where(score >= min_similarity)
        .order_by(score.desc())
        .limit(1)
    )
    return session.scalar(statement)
