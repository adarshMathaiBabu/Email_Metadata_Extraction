"""Smoke test: PostGIS, pgvector, pg_trgm, and the core tables are present."""

import psycopg
import pytest

from nasa_disruptions.config import get_settings


def _libpq_url(database_url: str) -> str:
    """Drop SQLAlchemy's ``+psycopg`` driver suffix so libpq can parse the URL."""
    prefix = "postgresql+psycopg://"
    if database_url.startswith(prefix):
        return "postgresql://" + database_url[len(prefix) :]
    return database_url


EXPECTED_EXTENSIONS = frozenset({"postgis", "vector", "pg_trgm"})
EXPECTED_TABLES = frozenset(
    {
        "emails",
        "email_attachments",
        "extraction_runs",
        "email_extractions",
        "extracted_disruptions",
        "canonical_events",
        "event_state_history",
        "disruption_clusters",
        "cluster_members",
        "reference_stations",
    }
)


def test_extensions_and_tables_exist() -> None:
    settings = get_settings()
    database_url = _libpq_url(settings.database_url)
    try:
        connection = psycopg.connect(database_url, connect_timeout=5)
    except psycopg.OperationalError as exc:
        pytest.fail(f"Cannot connect to the configured database: {exc}")

    with connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT extname FROM pg_extension WHERE extname = ANY(%s)",
            (list(EXPECTED_EXTENSIONS),),
        )
        found_extensions = {row[0] for row in cursor.fetchall()}

        cursor.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_type = 'BASE TABLE'
            """
        )
        found_tables = {row[0] for row in cursor.fetchall()}

    assert found_extensions == EXPECTED_EXTENSIONS
    assert EXPECTED_TABLES <= found_tables
