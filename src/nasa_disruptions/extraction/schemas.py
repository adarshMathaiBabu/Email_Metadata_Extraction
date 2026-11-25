"""German 3.0-de extraction schema.

The LLM fills ``LLMEmailExtraction`` only. Python assembles the envelope
around it (schema version, email metadata, missing fields, extraction stats).
"""

import re
from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class _Strict(BaseModel):
    """Reject keys the schema does not define."""

    model_config = ConfigDict(extra="forbid")


class EmailType(StrEnum):
    """How the message should be routed."""

    STOERUNGSMELDUNG = "Störungsmeldung"
    BAUARBEITEN = "Bauarbeiten"
    TAGESMELDUNG = "Tagesmeldung"
    MONATSBERICHT = "Monatsbericht"
    IT_MELDUNG = "IT_Meldung"
    SONSTIGES = "Sonstiges"


class ReportStage(StrEnum):
    """Which update in a disruption thread this message is."""

    ERSTMELDUNG = "Erstmeldung"
    ZWISCHENMELDUNG = "Zwischenmeldung"
    ABSCHLUSSMELDUNG = "Abschlussmeldung"
    EINZELMELDUNG = "Einzelmeldung"
    UNBEKANNT = "Unbekannt"


class EndKind(StrEnum):
    """Whether the stated end is a forecast or an actual end."""

    VORAUSSICHTLICH = "Voraussichtlich"
    TATSAECHLICH = "Tatsächlich"
    UNBEKANNT = "Unbekannt"


class CauseCategory(StrEnum):
    """Root-cause bucket. Operational effects belong in ``EffectType``."""

    INFRASTRUKTUR = "Infrastruktur"
    FAHRZEUG = "Fahrzeug"
    PERSONAL = "Personal"
    WETTER = "Wetter"
    BEHOERDLICHE_MASSNAHME = "Behördliche Maßnahme"
    BAUARBEITEN = "Bauarbeiten"
    BETRIEBLICH = "Betrieblich"
    SONSTIGES = "Sonstiges"
    UNBEKANNT = "Unbekannt"


class EffectType(StrEnum):
    """Operational consequence of a disruption."""

    STRECKENSPERRUNG = "Streckensperrung"
    ZUGAUSFALL = "Zugausfall"
    TEILAUSFALL = "Teilausfall"
    VERSPAETUNG = "Verspätung"
    UMLEITUNG = "Umleitung"
    EINGLEISIGKEIT = "Eingleisigkeit"
    LANGSAMFAHRSTELLE = "Langsamfahrstelle"
    HALTAUSFALL = "Haltausfall"
    SONSTIGES = "Sonstiges"


class ReplacementType(StrEnum):
    """Kind of passenger replacement, when the email states one."""

    SEV_BUS = "SEV_Bus"
    TAXI = "Taxi"
    ERSATZZUG = "Ersatzzug"
    OEPNV = "ÖPNV"
    KEIN_ERSATZ = "Kein_Ersatz"
    UNBEKANNT = "Unbekannt"


class ReplacementStatus(StrEnum):
    """How far the replacement has progressed."""

    BESTELLT = "Bestellt"
    BESTAETIGT = "Bestätigt"
    AKTIV = "Aktiv"
    ENTFAELLT = "Entfällt"
    NICHT_MOEGLICH = "Nicht_möglich"
    UNBEKANNT = "Unbekannt"


def _blank_to_none(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _validate_date(value: object) -> str | None:
    cleaned = _blank_to_none(value)
    if cleaned is None:
        return None
    if not isinstance(cleaned, str):
        # Pydantic turns ValueError into ValidationError. TypeError would escape.
        raise ValueError("date must be a YYYY-MM-DD string")  # noqa: TRY004
    text = cleaned.strip()
    if _DATE.fullmatch(text) is None:
        raise ValueError("date must be YYYY-MM-DD")
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("date must be a real calendar day") from exc
    return text


def _validate_time(value: object) -> str | None:
    cleaned = _blank_to_none(value)
    if cleaned is None:
        return None
    if not isinstance(cleaned, str):
        # Pydantic turns ValueError into ValidationError. TypeError would escape.
        raise ValueError("time must be an HH:MM string")  # noqa: TRY004
    text = cleaned.strip()
    if _TIME.fullmatch(text) is None:
        raise ValueError("time must be HH:MM")
    return text


class AffectedSection(_Strict):
    """One directed stretch named in the email."""

    from_code: str | None = None
    from_name: str | None = None
    to_code: str | None = None
    to_name: str | None = None
    effect: EffectType


class ReplacementInfo(_Strict):
    """Replacement service stated for one disruption."""

    type: ReplacementType
    status: ReplacementStatus
    details: str | None = None


class DisruptionItem(_Strict):
    """One disruption mention. A new item is a distinct cause or a distinct day."""

    sources: list[str] = Field(default_factory=list)
    planned: bool
    start_date: str | None = None
    start_time: str | None = None
    end_date: str | None = None
    end_time: str | None = None
    end_kind: EndKind
    time_text_raw: str | None = None
    location_code: str | None = None
    location_name: str | None = None
    track_ref: str | None = None
    affected_sections: list[AffectedSection] = Field(default_factory=list)
    lines: list[str] = Field(default_factory=list)
    train_numbers: list[str] = Field(default_factory=list)
    vehicles: list[str] = Field(default_factory=list)
    cause_category: CauseCategory
    cause_short: str | None = None
    cause_raw: str | None = None
    effect_primary: EffectType
    impact_summary: str
    replacement: ReplacementInfo | None = None
    notes: list[str] = Field(default_factory=list)

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _dates(cls, value: object) -> str | None:
        return _validate_date(value)

    @field_validator("start_time", "end_time", mode="before")
    @classmethod
    def _times(cls, value: object) -> str | None:
        return _validate_time(value)


class LLMEmailExtraction(_Strict):
    """Payload the model is allowed to return. Python owns every other key."""

    email_type: EmailType
    operator: str | None = None
    network: str | None = None
    case_id: str | None = None
    report_stage: ReportStage
    summary: str
    disruptions: list[DisruptionItem] = Field(default_factory=list)


class EmailAttachmentRef(_Strict):
    """Non-ignored attachment linked from the stored email."""

    attachment_id: UUID | None = None
    filename: str


class EmailHeaderMeta(_Strict):
    """Identity of the message the extraction belongs to."""

    email_id: str
    subject: str | None = None
    sender_domain: str | None = None
    received_at: datetime | None = None
    attachments: list[EmailAttachmentRef] = Field(default_factory=list)


class ExtractionMeta(_Strict):
    """Run statistics. The rule pre-router leaves token counts at zero."""

    routing_method: str
    model_name: str | None = None
    prompt_version: str
    structured_output_method: str | None = None
    validation_retries: int = 0
    tokens_input: int = 0
    tokens_output: int = 0
    latency_ms: int = 0


class FullExtractionEnvelope(_Strict):
    """Stored document: Python metadata plus the normalized LLM payload."""

    schema_version: str
    email: EmailHeaderMeta
    missing_fields: list[str] = Field(default_factory=list)
    extraction: ExtractionMeta
    llm: LLMEmailExtraction
