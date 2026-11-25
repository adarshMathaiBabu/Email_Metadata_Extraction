-- NASA disruption pipeline schema 3.0-de.
-- English identifiers. German full-text config and canonical status values.
-- Loaded once, on an empty Postgres data volume, via docker-entrypoint-initdb.d.

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ---------------------------------------------------------------------------
-- emails
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS emails (
    email_id CHAR(64) PRIMARY KEY,
    rfc_message_id TEXT,
    in_reply_to TEXT,
    references_hdr TEXT[],
    original_filename TEXT,
    raw_blob_path TEXT,
    sender_domain TEXT,
    received_at TIMESTAMPTZ,
    subject TEXT,
    body_raw TEXT,
    body_clean TEXT,
    ingestion_status TEXT NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS emails_received_at_idx ON emails (received_at);
CREATE INDEX IF NOT EXISTS emails_rfc_message_id_idx ON emails (rfc_message_id);
CREATE INDEX IF NOT EXISTS emails_sender_domain_idx ON emails (sender_domain);
CREATE INDEX IF NOT EXISTS emails_references_hdr_gin ON emails USING gin (references_hdr);
CREATE INDEX IF NOT EXISTS emails_subject_trgm ON emails USING gin (subject gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- email_attachments
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS email_attachments (
    attachment_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email_id CHAR(64) NOT NULL REFERENCES emails (email_id) ON DELETE CASCADE,
    parent_att_id UUID REFERENCES email_attachments (attachment_id) ON DELETE SET NULL,
    filename TEXT,
    extension TEXT,
    mime_type TEXT,
    content_id TEXT,
    size_bytes BIGINT,
    sha256_hash CHAR(64),
    blob_path TEXT,
    is_ignored BOOLEAN NOT NULL DEFAULT false,
    ignore_reason TEXT,
    parser_used TEXT,
    parsed_markdown TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS email_attachments_email_id_idx
    ON email_attachments (email_id);
CREATE INDEX IF NOT EXISTS email_attachments_sha256_hash_idx
    ON email_attachments (sha256_hash);
CREATE INDEX IF NOT EXISTS email_attachments_parent_att_id_idx
    ON email_attachments (parent_att_id);

-- ---------------------------------------------------------------------------
-- extraction_runs
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS extraction_runs (
    run_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_name TEXT NOT NULL UNIQUE,
    model_name TEXT,
    prompt_version TEXT,
    schema_version TEXT,
    rag_enabled BOOLEAN NOT NULL DEFAULT false,
    is_production BOOLEAN NOT NULL DEFAULT false,
    config_json JSONB,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

-- ---------------------------------------------------------------------------
-- email_extractions
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS email_extractions (
    extraction_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID NOT NULL REFERENCES extraction_runs (run_id) ON DELETE CASCADE,
    email_id CHAR(64) NOT NULL REFERENCES emails (email_id) ON DELETE CASCADE,
    routing_method TEXT,
    email_type TEXT,
    operator TEXT,
    network TEXT,
    case_id TEXT,
    report_stage TEXT,
    summary_de TEXT,
    missing_fields TEXT[],
    raw_output_json JSONB,
    validation_retries INTEGER NOT NULL DEFAULT 0,
    tokens_input INTEGER,
    tokens_output INTEGER,
    latency_ms INTEGER,
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id, email_id)
);

CREATE INDEX IF NOT EXISTS email_extractions_email_id_idx
    ON email_extractions (email_id);
CREATE INDEX IF NOT EXISTS email_extractions_raw_output_json_gin
    ON email_extractions USING gin (raw_output_json jsonb_ops);

-- array_to_string(anyarray, text) is STABLE. A generated column can only
-- call immutable functions. For text[] the result does not depend on session state.
CREATE FUNCTION immutable_array_to_string(items text[], separator text)
RETURNS text
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT array_to_string(items, separator);
$$;

-- ---------------------------------------------------------------------------
-- canonical_events
-- Created before extracted_disruptions so mention.canonical_event_id can FK here.
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS canonical_events (
    event_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID NOT NULL REFERENCES extraction_runs (run_id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK (status IN ('AKTIV', 'BEENDET', 'ABGELAUFEN')),
    planned BOOLEAN,
    operator_primary TEXT,
    network TEXT,
    case_ids TEXT[],
    location_official TEXT,
    station_codes TEXT[],
    track_ref TEXT,
    geom GEOMETRY(Geometry, 4326),
    lines TEXT[],
    train_numbers TEXT[],
    vehicles TEXT[],
    cause_category TEXT,
    cause_latest_raw TEXT,
    effect_latest TEXT,
    replacement_latest JSONB,
    start_ts TIMESTAMPTZ,
    expected_end_ts TIMESTAMPTZ,
    resolved_at TIMESTAMPTZ,
    first_reported_at TIMESTAMPTZ,
    last_updated_at TIMESTAMPTZ,
    mention_count INTEGER NOT NULL DEFAULT 0,
    consolidated_summary_de TEXT,
    event_embedding VECTOR(1024),
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('german', coalesce(location_official, '')), 'A')
        || setweight(to_tsvector('german', coalesce(consolidated_summary_de, '')), 'A')
        || setweight(to_tsvector('german', coalesce(cause_latest_raw, '')), 'B')
        || setweight(to_tsvector('german', coalesce(effect_latest, '')), 'B')
        || setweight(to_tsvector('simple', coalesce(immutable_array_to_string(lines, ' '), '')), 'A')
        || setweight(
            to_tsvector('simple', coalesce(immutable_array_to_string(station_codes, ' '), '')),
            'A'
        )
        || setweight(
            to_tsvector('simple', coalesce(immutable_array_to_string(train_numbers, ' '), '')),
            'B'
        )
    ) STORED
);

CREATE INDEX IF NOT EXISTS canonical_events_run_id_idx ON canonical_events (run_id);
CREATE INDEX IF NOT EXISTS canonical_events_status_idx ON canonical_events (status);
CREATE INDEX IF NOT EXISTS canonical_events_start_ts_idx ON canonical_events (start_ts);
CREATE INDEX IF NOT EXISTS canonical_events_case_ids_gin
    ON canonical_events USING gin (case_ids);
CREATE INDEX IF NOT EXISTS canonical_events_station_codes_gin
    ON canonical_events USING gin (station_codes);
CREATE INDEX IF NOT EXISTS canonical_events_lines_gin
    ON canonical_events USING gin (lines);
CREATE INDEX IF NOT EXISTS canonical_events_train_numbers_gin
    ON canonical_events USING gin (train_numbers);
CREATE INDEX IF NOT EXISTS canonical_events_search_tsv_gin
    ON canonical_events USING gin (search_tsv);
CREATE INDEX IF NOT EXISTS canonical_events_location_official_trgm
    ON canonical_events USING gin (location_official gin_trgm_ops);
CREATE INDEX IF NOT EXISTS canonical_events_geom_gist
    ON canonical_events USING gist (geom);
CREATE INDEX IF NOT EXISTS canonical_events_event_embedding_hnsw
    ON canonical_events USING hnsw (event_embedding vector_cosine_ops);

-- ---------------------------------------------------------------------------
-- extracted_disruptions
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS extracted_disruptions (
    mention_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    extraction_id UUID NOT NULL REFERENCES email_extractions (extraction_id) ON DELETE CASCADE,
    run_id UUID NOT NULL REFERENCES extraction_runs (run_id) ON DELETE CASCADE,
    email_id CHAR(64) NOT NULL REFERENCES emails (email_id) ON DELETE CASCADE,
    source_includes_body BOOLEAN,
    source_attachment_ids UUID[],
    planned BOOLEAN,
    start_date DATE,
    start_time TIME,
    end_date DATE,
    end_time TIME,
    end_kind TEXT,
    time_text_raw TEXT,
    location_code TEXT,
    location_name TEXT,
    track_ref TEXT,
    affected_sections_json JSONB,
    lines TEXT[],
    train_numbers TEXT[],
    vehicles TEXT[],
    cause_category TEXT,
    cause_short TEXT,
    cause_raw TEXT,
    effect_primary TEXT,
    impact_summary TEXT,
    replacement_json JSONB,
    notes TEXT[],
    derived_station_codes TEXT[],
    derived_geom GEOMETRY(Geometry, 4326),
    mention_embedding VECTOR(1024),
    canonical_event_id UUID REFERENCES canonical_events (event_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS extracted_disruptions_extraction_id_idx
    ON extracted_disruptions (extraction_id);
CREATE INDEX IF NOT EXISTS extracted_disruptions_run_id_idx
    ON extracted_disruptions (run_id);
CREATE INDEX IF NOT EXISTS extracted_disruptions_email_id_idx
    ON extracted_disruptions (email_id);
CREATE INDEX IF NOT EXISTS extracted_disruptions_canonical_event_id_idx
    ON extracted_disruptions (canonical_event_id);
CREATE INDEX IF NOT EXISTS extracted_disruptions_lines_gin
    ON extracted_disruptions USING gin (lines);
CREATE INDEX IF NOT EXISTS extracted_disruptions_train_numbers_gin
    ON extracted_disruptions USING gin (train_numbers);
CREATE INDEX IF NOT EXISTS extracted_disruptions_derived_station_codes_gin
    ON extracted_disruptions USING gin (derived_station_codes);
CREATE INDEX IF NOT EXISTS extracted_disruptions_location_name_trgm
    ON extracted_disruptions USING gin (location_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS extracted_disruptions_derived_geom_gist
    ON extracted_disruptions USING gist (derived_geom);
CREATE INDEX IF NOT EXISTS extracted_disruptions_mention_embedding_hnsw
    ON extracted_disruptions USING hnsw (mention_embedding vector_cosine_ops);

-- ---------------------------------------------------------------------------
-- event_state_history
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS event_state_history (
    history_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_id UUID NOT NULL REFERENCES canonical_events (event_id) ON DELETE CASCADE,
    mention_id UUID NOT NULL REFERENCES extracted_disruptions (mention_id) ON DELETE CASCADE,
    action TEXT,
    match_method TEXT,
    similarity_score DOUBLE PRECISION,
    adjudication_reasoning TEXT,
    field_diff_json JSONB,
    changed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS event_state_history_event_id_idx
    ON event_state_history (event_id);
CREATE INDEX IF NOT EXISTS event_state_history_mention_id_idx
    ON event_state_history (mention_id);
CREATE INDEX IF NOT EXISTS event_state_history_changed_at_idx
    ON event_state_history (changed_at);
CREATE INDEX IF NOT EXISTS event_state_history_field_diff_json_gin
    ON event_state_history USING gin (field_diff_json jsonb_ops);

-- ---------------------------------------------------------------------------
-- disruption_clusters + cluster_members
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS disruption_clusters (
    cluster_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID NOT NULL REFERENCES extraction_runs (run_id) ON DELETE CASCADE,
    label TEXT,
    cause_category TEXT,
    operator_primary TEXT,
    network TEXT,
    station_codes TEXT[],
    lines TEXT[],
    geom GEOMETRY(Geometry, 4326),
    start_ts TIMESTAMPTZ,
    end_ts TIMESTAMPTZ,
    member_count INTEGER NOT NULL DEFAULT 0,
    summary_de TEXT,
    cluster_embedding VECTOR(1024),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS disruption_clusters_run_id_idx
    ON disruption_clusters (run_id);
CREATE INDEX IF NOT EXISTS disruption_clusters_station_codes_gin
    ON disruption_clusters USING gin (station_codes);
CREATE INDEX IF NOT EXISTS disruption_clusters_lines_gin
    ON disruption_clusters USING gin (lines);
CREATE INDEX IF NOT EXISTS disruption_clusters_geom_gist
    ON disruption_clusters USING gist (geom);
CREATE INDEX IF NOT EXISTS disruption_clusters_embedding_hnsw
    ON disruption_clusters USING hnsw (cluster_embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS cluster_members (
    cluster_id UUID NOT NULL REFERENCES disruption_clusters (cluster_id) ON DELETE CASCADE,
    event_id UUID NOT NULL REFERENCES canonical_events (event_id) ON DELETE CASCADE,
    similarity_score DOUBLE PRECISION,
    added_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (cluster_id, event_id)
);

CREATE INDEX IF NOT EXISTS cluster_members_event_id_idx ON cluster_members (event_id);

-- ---------------------------------------------------------------------------
-- reference_stations
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS reference_stations (
    ds100_code TEXT PRIMARY KEY,
    official_name TEXT,
    aliases TEXT[],
    federal_state TEXT,
    geom GEOMETRY(Point, 4326),
    name_embedding VECTOR(1024)
);

CREATE INDEX IF NOT EXISTS reference_stations_aliases_gin
    ON reference_stations USING gin (aliases);
CREATE INDEX IF NOT EXISTS reference_stations_official_name_trgm
    ON reference_stations USING gin (official_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS reference_stations_geom_gist
    ON reference_stations USING gist (geom);
CREATE INDEX IF NOT EXISTS reference_stations_name_embedding_hnsw
    ON reference_stations USING hnsw (name_embedding vector_cosine_ops);
