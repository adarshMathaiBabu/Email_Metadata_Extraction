"""Runtime settings loaded from the environment and an optional .env file."""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_STRUCTURED_METHODS = frozenset({"json_schema", "function_calling", "json_mode"})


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
    llm_structured_method: str = "json_schema"
    # Empty until an embedding model is available. Extraction uses llm_model only.
    embedding_model: str = ""
    embedding_dim: int = 1024
    schema_version: str = "3.0-de"
    prompt_version: str = "v3.0-de"

    @field_validator("llm_structured_method")
    @classmethod
    def _structured_method(cls, value: str) -> str:
        if value not in _STRUCTURED_METHODS:
            allowed = ", ".join(sorted(_STRUCTURED_METHODS))
            raise ValueError(f"llm_structured_method must be one of: {allowed}")
        return value


def get_settings() -> Settings:
    """Build settings from the process environment and ``.env``."""
    return Settings()
