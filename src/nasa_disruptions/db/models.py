"""ORM models kept in column-level parity with ``db/init_schema.sql``."""

import uuid
from datetime import date, datetime, time
from typing import Any

from geoalchemy2 import Geometry
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CHAR,
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    Text,
    Time,
    UniqueConstraint,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.schema import Computed

_SEARCH_TSV_SQL = (
    "setweight(to_tsvector('german', coalesce(location_official, '')), 'A') "
    "|| setweight(to_tsvector('german', coalesce(consolidated_summary_de, '')), 'A') "
    "|| setweight(to_tsvector('german', coalesce(cause_latest_raw, '')), 'B') "
    "|| setweight(to_tsvector('german', coalesce(effect_latest, '')), 'B') "
    "|| setweight("
    "to_tsvector('simple', coalesce(immutable_array_to_string(lines, ' '), '')), 'A'"
    ") "
    "|| setweight("
    "to_tsvector('simple', coalesce(immutable_array_to_string(station_codes, ' '), '')), "
    "'A') "
    "|| setweight("
    "to_tsvector('simple', coalesce(immutable_array_to_string(train_numbers, ' '), '')), "
    "'B')"
)


class Base(DeclarativeBase):
    """Declarative base for the disruption schema."""


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )


def _now() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


def _text_array() -> Mapped[list[str] | None]:
    return mapped_column(ARRAY(Text))


def _geometry(geometry_type: str) -> Mapped[Any | None]:
    return mapped_column(
        Geometry(geometry_type=geometry_type, srid=4326, spatial_index=False),
    )


def _embedding() -> Mapped[list[float] | None]:
    return mapped_column(Vector(1024))


class Email(Base):
    """One ingested message, keyed by the pipeline's SHA-256 ``email_id``."""

    __tablename__ = "emails"
    __table_args__ = (
        Index("emails_received_at_idx", "received_at"),
        Index("emails_rfc_message_id_idx", "rfc_message_id"),
        Index("emails_sender_domain_idx", "sender_domain"),
        Index("emails_references_hdr_gin", "references_hdr", postgresql_using="gin"),
        Index(
            "emails_subject_trgm",
            "subject",
            postgresql_using="gin",
            postgresql_ops={"subject": "gin_trgm_ops"},
        ),
    )

    email_id: Mapped[str] = mapped_column(CHAR(64), primary_key=True)
    rfc_message_id: Mapped[str | None] = mapped_column(Text)
    in_reply_to: Mapped[str | None] = mapped_column(Text)
    references_hdr: Mapped[list[str] | None] = _text_array()
    original_filename: Mapped[str | None] = mapped_column(Text)
    raw_blob_path: Mapped[str | None] = mapped_column(Text)
    sender_domain: Mapped[str | None] = mapped_column(Text)
    received_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    subject: Mapped[str | None] = mapped_column(Text)
    body_raw: Mapped[str | None] = mapped_column(Text)
    body_clean: Mapped[str | None] = mapped_column(Text)
    ingestion_status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'pending'"),
    )
    created_at: Mapped[datetime] = _now()


class EmailAttachment(Base):
    """A file attached to an email, including ignored inline parts."""

    __tablename__ = "email_attachments"
    __table_args__ = (
        Index("email_attachments_email_id_idx", "email_id"),
        Index("email_attachments_sha256_hash_idx", "sha256_hash"),
        Index("email_attachments_parent_att_id_idx", "parent_att_id"),
    )

    attachment_id: Mapped[uuid.UUID] = _uuid_pk()
    email_id: Mapped[str] = mapped_column(
        CHAR(64),
        ForeignKey("emails.email_id", ondelete="CASCADE"),
        nullable=False,
    )
    parent_att_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("email_attachments.attachment_id", ondelete="SET NULL"),
    )
    filename: Mapped[str | None] = mapped_column(Text)
    extension: Mapped[str | None] = mapped_column(Text)
    mime_type: Mapped[str | None] = mapped_column(Text)
    content_id: Mapped[str | None] = mapped_column(Text)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    sha256_hash: Mapped[str | None] = mapped_column(CHAR(64))
    blob_path: Mapped[str | None] = mapped_column(Text)
    is_ignored: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=false(),
    )
    ignore_reason: Mapped[str | None] = mapped_column(Text)
    parser_used: Mapped[str | None] = mapped_column(Text)
    parsed_markdown: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now()


class ExtractionRun(Base):
    """One extraction batch, uniquely named so reruns stay idempotent."""

    __tablename__ = "extraction_runs"

    run_id: Mapped[uuid.UUID] = _uuid_pk()
    run_name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    model_name: Mapped[str | None] = mapped_column(Text)
    prompt_version: Mapped[str | None] = mapped_column(Text)
    schema_version: Mapped[str | None] = mapped_column(Text)
    rag_enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=false(),
    )
    is_production: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=false(),
    )
    config_json: Mapped[Any | None] = mapped_column(JSONB)
    started_at: Mapped[datetime] = _now()
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EmailExtraction(Base):
    """Per-email extraction output for a single run."""

    __tablename__ = "email_extractions"
    __table_args__ = (
        UniqueConstraint("run_id", "email_id", name="email_extractions_run_id_email_id_key"),
        Index("email_extractions_email_id_idx", "email_id"),
        Index(
            "email_extractions_raw_output_json_gin",
            "raw_output_json",
            postgresql_using="gin",
            postgresql_ops={"raw_output_json": "jsonb_ops"},
        ),
    )

    extraction_id: Mapped[uuid.UUID] = _uuid_pk()
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("extraction_runs.run_id", ondelete="CASCADE"),
        nullable=False,
    )
    email_id: Mapped[str] = mapped_column(
        CHAR(64),
        ForeignKey("emails.email_id", ondelete="CASCADE"),
        nullable=False,
    )
    routing_method: Mapped[str | None] = mapped_column(Text)
    email_type: Mapped[str | None] = mapped_column(Text)
    operator: Mapped[str | None] = mapped_column(Text)
    network: Mapped[str | None] = mapped_column(Text)
    case_id: Mapped[str | None] = mapped_column(Text)
    report_stage: Mapped[str | None] = mapped_column(Text)
    summary_de: Mapped[str | None] = mapped_column(Text)
    missing_fields: Mapped[list[str] | None] = _text_array()
    raw_output_json: Mapped[Any | None] = mapped_column(JSONB)
    validation_retries: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("0"),
    )
    tokens_input: Mapped[int | None] = mapped_column(Integer)
    tokens_output: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    extracted_at: Mapped[datetime] = _now()


class CanonicalEvent(Base):
    """Consolidated disruption. ``search_tsv`` is generated by Postgres."""

    __tablename__ = "canonical_events"
    __table_args__ = (
        CheckConstraint(
            "status IN ('AKTIV', 'BEENDET', 'ABGELAUFEN')",
            name="canonical_events_status_check",
        ),
        Index("canonical_events_run_id_idx", "run_id"),
        Index("canonical_events_status_idx", "status"),
        Index("canonical_events_start_ts_idx", "start_ts"),
        Index("canonical_events_case_ids_gin", "case_ids", postgresql_using="gin"),
        Index("canonical_events_station_codes_gin", "station_codes", postgresql_using="gin"),
        Index("canonical_events_lines_gin", "lines", postgresql_using="gin"),
        Index("canonical_events_train_numbers_gin", "train_numbers", postgresql_using="gin"),
        Index("canonical_events_search_tsv_gin", "search_tsv", postgresql_using="gin"),
        Index(
            "canonical_events_location_official_trgm",
            "location_official",
            postgresql_using="gin",
            postgresql_ops={"location_official": "gin_trgm_ops"},
        ),
        Index("canonical_events_geom_gist", "geom", postgresql_using="gist"),
        Index(
            "canonical_events_event_embedding_hnsw",
            "event_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"event_embedding": "vector_cosine_ops"},
        ),
    )

    event_id: Mapped[uuid.UUID] = _uuid_pk()
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("extraction_runs.run_id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(Text, nullable=False)
    planned: Mapped[bool | None] = mapped_column(Boolean)
    operator_primary: Mapped[str | None] = mapped_column(Text)
    network: Mapped[str | None] = mapped_column(Text)
    case_ids: Mapped[list[str] | None] = _text_array()
    location_official: Mapped[str | None] = mapped_column(Text)
    station_codes: Mapped[list[str] | None] = _text_array()
    track_ref: Mapped[str | None] = mapped_column(Text)
    geom: Mapped[Any | None] = _geometry("GEOMETRY")
    lines: Mapped[list[str] | None] = _text_array()
    train_numbers: Mapped[list[str] | None] = _text_array()
    vehicles: Mapped[list[str] | None] = _text_array()
    cause_category: Mapped[str | None] = mapped_column(Text)
    cause_latest_raw: Mapped[str | None] = mapped_column(Text)
    effect_latest: Mapped[str | None] = mapped_column(Text)
    replacement_latest: Mapped[Any | None] = mapped_column(JSONB)
    start_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expected_end_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    first_reported_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mention_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("0"),
    )
    consolidated_summary_de: Mapped[str | None] = mapped_column(Text)
    event_embedding: Mapped[list[float] | None] = _embedding()
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(_SEARCH_TSV_SQL, persisted=True),
    )


class ExtractedDisruption(Base):
    """One disruption mention extracted from an email."""

    __tablename__ = "extracted_disruptions"
    __table_args__ = (
        Index("extracted_disruptions_extraction_id_idx", "extraction_id"),
        Index("extracted_disruptions_run_id_idx", "run_id"),
        Index("extracted_disruptions_email_id_idx", "email_id"),
        Index("extracted_disruptions_canonical_event_id_idx", "canonical_event_id"),
        Index("extracted_disruptions_lines_gin", "lines", postgresql_using="gin"),
        Index(
            "extracted_disruptions_train_numbers_gin",
            "train_numbers",
            postgresql_using="gin",
        ),
        Index(
            "extracted_disruptions_derived_station_codes_gin",
            "derived_station_codes",
            postgresql_using="gin",
        ),
        Index(
            "extracted_disruptions_location_name_trgm",
            "location_name",
            postgresql_using="gin",
            postgresql_ops={"location_name": "gin_trgm_ops"},
        ),
        Index("extracted_disruptions_derived_geom_gist", "derived_geom", postgresql_using="gist"),
        Index(
            "extracted_disruptions_mention_embedding_hnsw",
            "mention_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"mention_embedding": "vector_cosine_ops"},
        ),
    )

    mention_id: Mapped[uuid.UUID] = _uuid_pk()
    extraction_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("email_extractions.extraction_id", ondelete="CASCADE"),
        nullable=False,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("extraction_runs.run_id", ondelete="CASCADE"),
        nullable=False,
    )
    email_id: Mapped[str] = mapped_column(
        CHAR(64),
        ForeignKey("emails.email_id", ondelete="CASCADE"),
        nullable=False,
    )
    source_includes_body: Mapped[bool | None] = mapped_column(Boolean)
    source_attachment_ids: Mapped[list[uuid.UUID] | None] = mapped_column(
        ARRAY(UUID(as_uuid=True)),
    )
    planned: Mapped[bool | None] = mapped_column(Boolean)
    start_date: Mapped[date | None] = mapped_column(Date)
    start_time: Mapped[time | None] = mapped_column(Time)
    end_date: Mapped[date | None] = mapped_column(Date)
    end_time: Mapped[time | None] = mapped_column(Time)
    end_kind: Mapped[str | None] = mapped_column(Text)
    time_text_raw: Mapped[str | None] = mapped_column(Text)
    location_code: Mapped[str | None] = mapped_column(Text)
    location_name: Mapped[str | None] = mapped_column(Text)
    track_ref: Mapped[str | None] = mapped_column(Text)
    affected_sections_json: Mapped[Any | None] = mapped_column(JSONB)
    lines: Mapped[list[str] | None] = _text_array()
    train_numbers: Mapped[list[str] | None] = _text_array()
    vehicles: Mapped[list[str] | None] = _text_array()
    cause_category: Mapped[str | None] = mapped_column(Text)
    cause_short: Mapped[str | None] = mapped_column(Text)
    cause_raw: Mapped[str | None] = mapped_column(Text)
    effect_primary: Mapped[str | None] = mapped_column(Text)
    impact_summary: Mapped[str | None] = mapped_column(Text)
    replacement_json: Mapped[Any | None] = mapped_column(JSONB)
    notes: Mapped[list[str] | None] = _text_array()
    derived_station_codes: Mapped[list[str] | None] = _text_array()
    derived_geom: Mapped[Any | None] = _geometry("GEOMETRY")
    mention_embedding: Mapped[list[float] | None] = _embedding()
    canonical_event_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("canonical_events.event_id", ondelete="SET NULL"),
    )


class EventStateHistory(Base):
    """One recorded change to a canonical event."""

    __tablename__ = "event_state_history"
    __table_args__ = (
        Index("event_state_history_event_id_idx", "event_id"),
        Index("event_state_history_mention_id_idx", "mention_id"),
        Index("event_state_history_changed_at_idx", "changed_at"),
        Index(
            "event_state_history_field_diff_json_gin",
            "field_diff_json",
            postgresql_using="gin",
            postgresql_ops={"field_diff_json": "jsonb_ops"},
        ),
    )

    history_id: Mapped[uuid.UUID] = _uuid_pk()
    event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("canonical_events.event_id", ondelete="CASCADE"),
        nullable=False,
    )
    mention_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("extracted_disruptions.mention_id", ondelete="CASCADE"),
        nullable=False,
    )
    action: Mapped[str | None] = mapped_column(Text)
    match_method: Mapped[str | None] = mapped_column(Text)
    similarity_score: Mapped[float | None] = mapped_column(Double)
    adjudication_reasoning: Mapped[str | None] = mapped_column(Text)
    field_diff_json: Mapped[Any | None] = mapped_column(JSONB)
    changed_at: Mapped[datetime] = _now()


class DisruptionCluster(Base):
    """A group of related canonical events inside one run."""

    __tablename__ = "disruption_clusters"
    __table_args__ = (
        Index("disruption_clusters_run_id_idx", "run_id"),
        Index("disruption_clusters_station_codes_gin", "station_codes", postgresql_using="gin"),
        Index("disruption_clusters_lines_gin", "lines", postgresql_using="gin"),
        Index("disruption_clusters_geom_gist", "geom", postgresql_using="gist"),
        Index(
            "disruption_clusters_embedding_hnsw",
            "cluster_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"cluster_embedding": "vector_cosine_ops"},
        ),
    )

    cluster_id: Mapped[uuid.UUID] = _uuid_pk()
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("extraction_runs.run_id", ondelete="CASCADE"),
        nullable=False,
    )
    label: Mapped[str | None] = mapped_column(Text)
    cause_category: Mapped[str | None] = mapped_column(Text)
    operator_primary: Mapped[str | None] = mapped_column(Text)
    network: Mapped[str | None] = mapped_column(Text)
    station_codes: Mapped[list[str] | None] = _text_array()
    lines: Mapped[list[str] | None] = _text_array()
    geom: Mapped[Any | None] = _geometry("GEOMETRY")
    start_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    member_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("0"),
    )
    summary_de: Mapped[str | None] = mapped_column(Text)
    cluster_embedding: Mapped[list[float] | None] = _embedding()
    created_at: Mapped[datetime] = _now()


class ClusterMember(Base):
    """Membership of a canonical event in a disruption cluster."""

    __tablename__ = "cluster_members"
    __table_args__ = (Index("cluster_members_event_id_idx", "event_id"),)

    cluster_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("disruption_clusters.cluster_id", ondelete="CASCADE"),
        primary_key=True,
    )
    event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("canonical_events.event_id", ondelete="CASCADE"),
        primary_key=True,
    )
    similarity_score: Mapped[float | None] = mapped_column(Double)
    added_at: Mapped[datetime] = _now()


class ReferenceStation(Base):
    """DS100 Betriebsstelle used to resolve station codes and names."""

    __tablename__ = "reference_stations"
    __table_args__ = (
        Index("reference_stations_aliases_gin", "aliases", postgresql_using="gin"),
        Index(
            "reference_stations_official_name_trgm",
            "official_name",
            postgresql_using="gin",
            postgresql_ops={"official_name": "gin_trgm_ops"},
        ),
        Index("reference_stations_geom_gist", "geom", postgresql_using="gist"),
        Index(
            "reference_stations_name_embedding_hnsw",
            "name_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"name_embedding": "vector_cosine_ops"},
        ),
    )

    ds100_code: Mapped[str] = mapped_column(Text, primary_key=True)
    official_name: Mapped[str | None] = mapped_column(Text)
    aliases: Mapped[list[str] | None] = _text_array()
    federal_state: Mapped[str | None] = mapped_column(Text)
    geom: Mapped[Any | None] = _geometry("POINT")
    name_embedding: Mapped[list[float] | None] = _embedding()
