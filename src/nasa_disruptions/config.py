"""Runtime settings loaded from the environment and an optional .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Academic Cloud SAIA and local Postgres configuration.

    ``database_url`` uses a plain ``postgresql://`` URL so psycopg can connect
    directly. SQLAlchemy's ``postgresql+psycopg://`` driver suffix belongs with
    the ORM layer, not this step.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://nasa:nasa@localhost:5432/nasa_disruptions"
    blob_storage_dir: str = "data/blobs"
    saia_base_url: str = "https://chat-ai.academiccloud.de/v1"
    saia_api_key: str = ""
    llm_model: str = ""
    embedding_model: str = "qwen3-embedding-4b"
    embedding_dim: int = 1024
    schema_version: str = "3.0-de"
    prompt_version: str = "v3.0-de"


def get_settings() -> Settings:
    """Build settings from the process environment and ``.env``."""
    return Settings()
