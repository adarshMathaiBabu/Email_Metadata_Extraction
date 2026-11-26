"""Schema, normalization, and persistence tests for German 3.0-de extraction.

The default tests mock the LangChain runnable. ``live_llm`` calls Academic Cloud.
"""

import hashlib
import json
from datetime import UTC, date, datetime, time
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from nasa_disruptions.config import Settings
from nasa_disruptions.db.models import (
    Email,
    EmailAttachment,
    EmailExtraction,
    ExtractedDisruption,
    ExtractionRun,
)
from nasa_disruptions.db.repositories import get_or_create_run, upsert_email_with_attachments
from nasa_disruptions.db.session import engine
from nasa_disruptions.extraction.extractor import (
    ExtractionValidationError,
    StructuredOutputMethodError,
    extract_and_persist_email,
    extract_llm,
)
from nasa_disruptions.extraction.postprocess import (
    assemble_envelope,
    coerce_llm_payload,
    compute_missing_fields,
    normalize_extraction,
)
from nasa_disruptions.extraction.prompts import SYSTEM_PROMPT, build_user_prompt
from nasa_disruptions.extraction.schemas import (
    AffectedSection,
    CauseCategory,
    DisruptionItem,
    EffectType,
    EmailType,
    EndKind,
    FullExtractionEnvelope,
    LLMEmailExtraction,
    ReplacementInfo,
    ReplacementStatus,
    ReplacementType,
    ReportStage,
)

_SAMPLES = Path(__file__).resolve().parents[1] / "docs" / "representative_samples.json"
_TRUNCATED = "Text gekürzt"


@pytest.fixture(autouse=True)
def _keep_prompt_dumps_out_of_the_repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the debug dump at a temp file so tests never write raw mail into data/."""
    monkeypatch.setattr(
        "nasa_disruptions.extraction.extractor._LAST_PROMPT_PATH",
        tmp_path / "last_prompt.txt",
    )


class _Raw:
    def __init__(self, usage_metadata=None, response_metadata=None) -> None:
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata or {}


class _HttpError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class ScriptedChat:
    """Stand-in for ``ChatOpenAI.with_structured_output``."""

    def __init__(self, events: list[object]) -> None:
        self.events = list(events)
        self.methods: list[str] = []
        self.prompts: list[list[object]] = []

    def with_structured_output(
        self, schema, *, method: str = "json_schema", include_raw: bool = True
    ):
        self.methods.append(method)
        chat = self

        class _Runnable:
            def invoke(self, messages):
                chat.prompts.append(messages)
                event = chat.events.pop(0)
                if isinstance(event, Exception):
                    raise event
                return event

        return _Runnable()


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "llm_model": "test-model",
        "saia_api_key": "test-key",
        "llm_structured_method": "json_schema",
        "schema_version": "3.0-de",
        "prompt_version": "v3.0-de",
    }
    values.update(overrides)
    return Settings(**values)


def _item(**overrides: object) -> DisruptionItem:
    payload: dict[str, object] = {
        "sources": ["body"],
        "planned": False,
        "start_date": "2026-10-10",
        "start_time": "10:00",
        "end_date": "2026-10-10",
        "end_time": "11:49",
        "end_kind": EndKind.VORAUSSICHTLICH,
        "location_name": "Halberstadt",
        "lines": ["RE11"],
        "cause_category": CauseCategory.BETRIEBLICH,
        "cause_raw": "Verspätungsabbau (+ 20)",
        "effect_primary": EffectType.VERSPAETUNG,
        "impact_summary": "Zug verspätet sich in Halberstadt.",
    }
    payload.update(overrides)
    return DisruptionItem(**payload)


def _llm(**overrides: object) -> LLMEmailExtraction:
    payload: dict[str, object] = {
        "email_type": EmailType.STOERUNGSMELDUNG,
        "operator": "DB Regio",
        "report_stage": ReportStage.ERSTMELDUNG,
        "summary": "Verspätung in Halberstadt.",
        "disruptions": [_item()],
    }
    payload.update(overrides)
    return LLMEmailExtraction(**payload)


def _success(extraction: LLMEmailExtraction, raw: _Raw | None = None) -> dict[str, object]:
    return {"raw": raw if raw is not None else _Raw(), "parsed": extraction, "parsing_error": None}


def _message_text(message: object) -> str:
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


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


def test_german_enums_and_extra_fields_are_rejected() -> None:
    assert EmailType.STOERUNGSMELDUNG == "Störungsmeldung"
    assert ReportStage.EINZELMELDUNG == "Einzelmeldung"
    assert EndKind.TATSAECHLICH == "Tatsächlich"
    assert CauseCategory.BEHOERDLICHE_MASSNAHME == "Behördliche Maßnahme"
    assert EffectType.VERSPAETUNG == "Verspätung"
    assert ReplacementType.SEV_BUS == "SEV_Bus"
    assert ReplacementType.KEIN_ERSATZ == "Kein_Ersatz"
    assert ReplacementStatus.NICHT_MOEGLICH == "Nicht_möglich"
    assert EffectType("Verspätung") is EffectType.VERSPAETUNG

    with pytest.raises(ValueError):
        EmailType("delay")

    schema = json.dumps(LLMEmailExtraction.model_json_schema(), ensure_ascii=False)
    assert "Störungsmeldung" in schema
    assert "Behördliche Maßnahme" in schema

    with pytest.raises(ValidationError):
        LLMEmailExtraction(
            email_type=EmailType.SONSTIGES,
            report_stage=ReportStage.EINZELMELDUNG,
            summary="Hinweis",
            unexpected=True,
        )
    with pytest.raises(ValidationError):
        _item(unexpected=True)
    with pytest.raises(ValidationError):
        _item(start_date="10.10.2026")
    with pytest.raises(ValidationError):
        _item(start_time="10:00:00")
    with pytest.raises(ValidationError):
        _item(email_type="not-a-german-enum")

    blank = _item(start_date="", end_time="  ")
    assert blank.start_date is None
    assert blank.end_time is None


def test_settings_reject_an_unknown_structured_method() -> None:
    with pytest.raises(ValidationError):
        _settings(llm_structured_method="yaml")


def test_system_prompt_states_the_extraction_rules() -> None:
    assert "DS100" in SYSTEM_PROMPT
    assert "LHB" in SYSTEM_PROMPT
    assert "rz.etc-consult.de" in SYSTEM_PROMPT
    assert "attachment:<filename>" in SYSTEM_PROMPT
    assert "disruptions: []" in SYSTEM_PROMPT
    assert "German" in SYSTEM_PROMPT
    assert "Never use line_id" in SYSTEM_PROMPT
    assert "Never use date" in SYSTEM_PROMPT


def test_user_prompt_slices_long_attachments_and_escapes_filenames() -> None:
    long_text = "Wort " * 2000
    prompt = build_user_prompt(
        "DISA-Meldung",
        datetime(2026, 10, 10, 8, 40, tzinfo=UTC),
        "deutschebahn.com",
        "Ort: Halberstadt",
        [("lage.pdf", "kurz"), ('say "hi".pdf', long_text)],
    )

    assert "Subject: DISA-Meldung" in prompt
    assert "2026-10-10T08:40:00+00:00" in prompt
    assert "Ort: Halberstadt" in prompt
    assert '<attachment filename="lage.pdf">' in prompt
    assert "kurz" in prompt
    assert 'filename="say &quot;hi&quot;.pdf"' in prompt
    assert _TRUNCATED in prompt
    assert len(prompt) < len(long_text)


def test_line_normalization_trims_and_deduplicates() -> None:
    extraction = _llm(
        operator="  DB Regio  ",
        summary="  Verspätung in Halberstadt.  ",
        disruptions=[
            _item(
                sources=["body", " body ", "attachment:lage.pdf", "attachment:lage.pdf"],
                lines=["RE 15", "re15", "S 5 X", "S5X", "  "],
                train_numbers=[" 26936 ", "26936", ""],
                vehicles=[" 642 ", "642"],
                cause_short="  ",
                notes=["  Hinweis  ", "   ", "Hinweis"],
                affected_sections=[
                    AffectedSection(
                        from_code=" LHB ",
                        from_name="  ",
                        to_name=" Leipzig Hbf ",
                        effect=EffectType.TEILAUSFALL,
                    )
                ],
                replacement=ReplacementInfo(
                    type=ReplacementType.SEV_BUS,
                    status=ReplacementStatus.NICHT_MOEGLICH,
                    details="  SEV entfällt  ",
                ),
            )
        ],
    )

    normalized = normalize_extraction(extraction)
    item = normalized.disruptions[0]

    assert normalized.operator == "DB Regio"
    assert normalized.summary == "Verspätung in Halberstadt."
    assert item.lines == ["RE15", "S5X"]
    assert item.train_numbers == ["26936"]
    assert item.vehicles == ["642"]
    assert item.sources == ["body", "attachment:lage.pdf"]
    assert item.cause_short is None
    assert item.notes == ["Hinweis", "Hinweis"]
    assert item.affected_sections[0].from_code == "LHB"
    assert item.affected_sections[0].from_name is None
    assert item.affected_sections[0].to_name == "Leipzig Hbf"
    assert item.replacement is not None
    assert item.replacement.details == "SEV entfällt"


def test_missing_fields_cover_partial_items_and_skip_bucket_c() -> None:
    complete = _llm()
    assert compute_missing_fields(complete) == []

    routine = _llm(
        email_type=EmailType.MONATSBERICHT,
        report_stage=ReportStage.EINZELMELDUNG,
        summary="Routinemeldung: Monatsbericht",
        disruptions=[],
    )
    assert compute_missing_fields(routine) == []

    code_only = _llm(disruptions=[_item(location_name=None, location_code="LHB")])
    assert "location" not in compute_missing_fields(code_only)

    section_only = _llm(
        disruptions=[
            _item(
                location_name=None,
                location_code=None,
                affected_sections=[
                    AffectedSection(from_code="LHB", to_code="LL", effect=EffectType.TEILAUSFALL)
                ],
            )
        ]
    )
    assert "location" not in compute_missing_fields(section_only)

    partial = _llm(
        disruptions=[
            _item(end_time=None, lines=["   "], location_name="Halberstadt", cause_raw="Text"),
            _item(
                location_name=None,
                location_code=None,
                lines=["RB33"],
                end_time="12:00",
                cause_raw=None,
                affected_sections=[
                    AffectedSection(
                        from_name="Stendal", to_name="Tangermünde", effect=EffectType.ZUGAUSFALL
                    )
                ],
            ),
        ]
    )
    assert compute_missing_fields(partial) == ["end_time", "lines", "cause_raw"]

    unlocated = _llm(disruptions=[_item(location_name=None, location_code=None, lines=[])])
    assert compute_missing_fields(unlocated) == ["location", "lines"]


def test_assemble_envelope_is_python_owned_and_round_trips() -> None:
    email = Email(
        email_id="a" * 64,
        subject="DISA-Meldung",
        sender_domain="deutschebahn.com",
        received_at=datetime(2026, 10, 10, 8, 40, tzinfo=UTC),
        body_clean="Ort: Halberstadt",
    )
    kept = EmailAttachment(
        attachment_id=uuid4(),
        email_id=email.email_id,
        filename="lage.pdf",
        is_ignored=False,
    )
    ignored = EmailAttachment(
        attachment_id=uuid4(),
        email_id=email.email_id,
        filename="logo.png",
        is_ignored=True,
    )
    messy = _llm(disruptions=[_item(lines=["RE 15", "RE15"])])

    envelope = assemble_envelope(
        settings=_settings(),
        email=email,
        attachments=[kept, ignored],
        llm_extraction=messy,
        routing_method="llm",
        validation_retries=1,
        tokens_input=20,
        tokens_output=8,
        latency_ms=15,
        structured_output_method="json_schema",
        model_name="test-model",
    )

    assert envelope.schema_version == "3.0-de"
    assert envelope.extraction.prompt_version == "v3.0-de"
    assert envelope.extraction.validation_retries == 1
    assert [item.filename for item in envelope.email.attachments] == ["lage.pdf"]
    assert envelope.llm.disruptions[0].lines == ["RE15"]
    assert envelope.missing_fields == []
    restored = FullExtractionEnvelope.model_validate(envelope.model_dump(mode="json"))
    assert restored == envelope


def test_json_mode_aliases_are_mapped_onto_the_schema() -> None:
    payload = {
        "email_type": "Störungsmeldung",
        "report_stage": "Erstmeldung",
        "summary": "Teilausfall auf Linie S5 im Netz MDSB.",
        "operator": "Die Länderbahn GmbH DLB",
        "received_at": "2026-10-09 20:30:14+02:00",
        "sender_domain": "laenderbahn.com",
        "disruptions": [
            {
                "line_id": "S5",
                "date": "2026-10-09",
                "planned": False,
                "effect_primary": "Teilausfall",
                "impact_summary": "Zug 26936 fällt zwischen Leipzig Hbf und Halle-Trotha aus.",
                "cause_category": "Personal",
                "cause_short": "Betriebliches Personal DB",
                "cause_raw": "Betriebliches Personal DB",
                "sources": ["body"],
                "end_kind": "Unbekannt",
                "replacement": {"type": "Kein_Ersatz", "status": "Nicht_möglich"},
                "notes": [],
            }
        ],
    }
    chat = ScriptedChat(
        [
            {
                "raw": _RawMessage(json.dumps(payload)),
                "parsed": None,
                "parsing_error": ValueError("extra fields"),
            }
        ]
    )

    result = extract_llm(
        settings=_settings(llm_structured_method="json_mode"),
        subject="Ausfallmeldung Linie S5",
        received_at="2026-10-09 20:30:14+02:00",
        sender_domain="laenderbahn.com",
        body_clean="Teilausfall Linie S5",
        llm_client=chat,
    )

    item = result.extraction.disruptions[0]
    dumped = result.extraction.model_dump()
    assert result.validation_retries == 0
    assert len(chat.prompts) == 1
    assert item.lines == ["S5"]
    assert item.start_date == "2026-10-09"
    assert "received_at" not in dumped
    assert "sender_domain" not in dumped


def test_unknown_replacement_status_becomes_unbekannt() -> None:
    payload = {
        "email_type": "Störungsmeldung",
        "report_stage": "Erstmeldung",
        "summary": "Störung auf der RE 15.",
        "disruptions": [
            {
                "planned": False,
                "start_date": "2026-10-06",
                "lines": ["RE15"],
                "end_kind": "Voraussichtlich",
                "cause_category": "Behördliche Maßnahme",
                "effect_primary": "Verspätung",
                "impact_summary": "Abweichungen vom Fahrplan.",
                "sources": ["body"],
                "replacement": {
                    "type": "Ersatzzug",
                    "status": "angekündigt",
                    "details": "auf den nachfolgenden Zug ausweichen",
                },
            }
        ],
    }

    extraction = LLMEmailExtraction.model_validate(coerce_llm_payload(payload))
    replacement = extraction.disruptions[0].replacement

    assert replacement is not None
    assert replacement.status == ReplacementStatus.UNBEKANNT
    assert replacement.type == ReplacementType.ERSATZZUG
    assert replacement.details == "auf den nachfolgenden Zug ausweichen"


class _RawMessage:
    def __init__(self, content: str) -> None:
        self.content = content
        self.usage_metadata = {"input_tokens": 3, "output_tokens": 2}


def test_retry_increments_counter_and_accumulates_tokens() -> None:
    chat = ScriptedChat(
        [
            {
                "raw": _Raw(usage_metadata={"input_tokens": 10, "output_tokens": 4}),
                "parsed": None,
                "parsing_error": ValueError("bad end_kind"),
            },
            _success(
                _llm(),
                _Raw(
                    response_metadata={"token_usage": {"prompt_tokens": 12, "completion_tokens": 8}}
                ),
            ),
        ]
    )

    result = extract_llm(
        settings=_settings(),
        subject="DISA-Meldung",
        received_at="2026-10-10T10:40:28+02:00",
        sender_domain="deutschebahn.com",
        body_clean="Ort: Halberstadt",
        attachments_markdown=[("lage.pdf", "Wort " * 2000)],
        llm_client=chat,
    )

    assert result.validation_retries == 1
    assert result.tokens_input == 22
    assert result.tokens_output == 12
    assert result.structured_output_method == "json_schema"
    assert result.latency_ms >= 0
    assert chat.methods == ["json_schema", "json_schema"]
    assert "DISA-Meldung" in _message_text(chat.prompts[0][1])
    assert _TRUNCATED in _message_text(chat.prompts[0][1])
    retry_text = _message_text(chat.prompts[1][-1])
    assert "failed validation" in retry_text
    assert "bad end_kind" in retry_text
    assert isinstance(result.extraction, LLMEmailExtraction)


def test_llm_call_writes_last_prompt_and_survives_a_dump_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prompt_path = tmp_path / "last_prompt.txt"
    monkeypatch.setattr(
        "nasa_disruptions.extraction.extractor._LAST_PROMPT_PATH",
        prompt_path,
    )
    chat = ScriptedChat([_success(_llm())])

    result = extract_llm(
        settings=_settings(),
        subject="DISA-Meldung",
        received_at="2026-10-10T10:40:28+02:00",
        sender_domain="deutschebahn.com",
        body_clean="Ort: Halberstadt\nLinie RE11",
        attachments_markdown=[("lage.pdf", "Teilausfall ab Halberstadt.")],
        llm_client=chat,
        email_id="a" * 64,
        original_filename="meldung.msg",
    )

    text = prompt_path.read_text(encoding="utf-8")
    system_at = text.index("=== SYSTEM ===")
    user_at = text.index("=== USER ===")
    assert result.extraction.summary
    assert text.startswith("timestamp_utc: ")
    assert "timestamp_local: " in text[:system_at]
    assert f"email_id: {'a' * 64}" in text[:system_at]
    assert "original_filename: meldung.msg" in text[:system_at]
    assert "model_name: test-model" in text[:system_at]
    assert system_at < user_at
    assert SYSTEM_PROMPT in text[system_at:user_at]
    assert "Ort: Halberstadt" in text[user_at:]
    assert '<attachment filename="lage.pdf">' in text[user_at:]
    assert "Teilausfall ab Halberstadt." in text[user_at:]

    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(
        "nasa_disruptions.extraction.extractor._LAST_PROMPT_PATH",
        blocked / "last_prompt.txt",
    )
    again = extract_llm(
        settings=_settings(),
        subject="DISA-Meldung",
        received_at=None,
        sender_domain=None,
        body_clean="Ort: Halberstadt",
        llm_client=ScriptedChat([_success(_llm())]),
    )
    assert isinstance(again.extraction, LLMEmailExtraction)


def test_validation_error_after_two_retries() -> None:
    chat = ScriptedChat(
        [
            {"raw": _Raw(), "parsed": None, "parsing_error": ValueError("one")},
            {"raw": _Raw(), "parsed": None, "parsing_error": ValueError("two")},
            {"raw": _Raw(), "parsed": None, "parsing_error": ValueError("three")},
        ]
    )

    with pytest.raises(ExtractionValidationError) as caught:
        extract_llm(
            settings=_settings(),
            subject="DISA",
            received_at=None,
            sender_domain=None,
            body_clean="Ort: Halberstadt",
            llm_client=chat,
        )

    assert caught.value.validation_retries == 2
    assert chat.methods == ["json_schema", "json_schema", "json_schema"]


def test_json_schema_rejection_falls_back_once() -> None:
    chat = ScriptedChat(
        [
            _HttpError(400, "response_format json_schema is unsupported"),
            _success(_llm()),
        ]
    )

    result = extract_llm(
        settings=_settings(),
        subject="DISA",
        received_at=None,
        sender_domain=None,
        body_clean="Ort: Halberstadt",
        llm_client=chat,
    )

    assert chat.methods == ["json_schema", "function_calling"]
    assert result.validation_retries == 0
    assert result.structured_output_method == "function_calling"


def test_both_structured_methods_rejected_raises_a_clear_error() -> None:
    chat = ScriptedChat(
        [
            _HttpError(400, "json_schema unsupported"),
            _HttpError(422, "function_calling unsupported"),
        ]
    )

    with pytest.raises(StructuredOutputMethodError, match="function_calling fallback"):
        extract_llm(
            settings=_settings(),
            subject="DISA",
            received_at=None,
            sender_domain=None,
            body_clean="Ort: Halberstadt",
            llm_client=chat,
        )

    assert chat.methods == ["json_schema", "function_calling"]


def test_server_error_does_not_switch_structured_method() -> None:
    chat = ScriptedChat([_HttpError(500, "upstream failed")])

    with pytest.raises(_HttpError):
        extract_llm(
            settings=_settings(),
            subject="DISA",
            received_at=None,
            sender_domain=None,
            body_clean="Ort: Halberstadt",
            llm_client=chat,
        )

    assert chat.methods == ["json_schema"]


def _store_email(
    session: Session, *, subject: str, body: str, domain: str, attachments: list[dict]
) -> Email:
    email_id = _digest(f"{subject}-{uuid4()}")
    return upsert_email_with_attachments(
        session,
        {
            "email_id": email_id,
            "subject": subject,
            "sender_domain": domain,
            "body_clean": body,
            "received_at": datetime(2026, 10, 15, 9, 0, tzinfo=UTC),
        },
        attachments,
    )


def _run(session: Session) -> ExtractionRun:
    return get_or_create_run(
        session,
        run_name=f"step5-{uuid4()}",
        model_name="test-model",
        prompt_version="v3.0-de",
        schema_version="3.0-de",
    )


def _extraction_count(session: Session, run_id: object, email_id: str) -> int:
    return session.scalar(
        select(func.count())
        .select_from(EmailExtraction)
        .where(EmailExtraction.run_id == run_id, EmailExtraction.email_id == email_id)
    )


def test_bucket_c_pre_router_skips_the_llm(session: Session) -> None:
    email = _store_email(
        session,
        subject="Monatsbericht September 2026",
        body="anbei der Bericht fuer September",
        domain="hsb-wr.de",
        attachments=[],
    )
    run = _run(session)
    chat = ScriptedChat([])

    envelope = extract_and_persist_email(session, email, run, _settings(), llm_client=chat)
    again = extract_and_persist_email(session, email, run, _settings(), llm_client=chat)

    assert envelope is not None
    assert again is not None
    assert chat.methods == []
    assert envelope.extraction.routing_method == "rule_pre_router"
    assert envelope.extraction.tokens_input == 0
    assert envelope.extraction.tokens_output == 0
    assert envelope.extraction.latency_ms == 0
    assert envelope.extraction.validation_retries == 0
    assert envelope.extraction.structured_output_method is None
    assert envelope.llm.email_type == EmailType.MONATSBERICHT
    assert envelope.llm.report_stage == ReportStage.EINZELMELDUNG
    assert envelope.llm.operator == "HSB"
    assert envelope.llm.summary == "Routinemeldung: Monatsbericht"
    assert envelope.llm.disruptions == []
    assert envelope.missing_fields == []
    assert _extraction_count(session, run.run_id, email.email_id) == 1

    stored = session.scalar(
        select(EmailExtraction).where(
            EmailExtraction.run_id == run.run_id,
            EmailExtraction.email_id == email.email_id,
        )
    )
    assert stored is not None
    assert stored.tokens_input == 0
    assert stored.tokens_output == 0
    mention_count = session.scalar(
        select(func.count())
        .select_from(ExtractedDisruption)
        .where(ExtractedDisruption.extraction_id == stored.extraction_id)
    )
    assert mention_count == 0


def test_bucket_ab_persists_both_tables_and_is_unique(session: Session) -> None:
    email = _store_email(
        session,
        subject="DISA-Meldung Halberstadt",
        body="Ort: Halberstadt\nBetroffene Züge: RE 15",
        domain="deutschebahn.com",
        attachments=[
            {
                "filename": "lage.pdf",
                "parsed_markdown": "Teilausfall ab Halberstadt.",
                "is_ignored": False,
            },
            {
                "filename": "logo.png",
                "parsed_markdown": "LOGO SHOULD NOT APPEAR",
                "is_ignored": True,
            },
            {"filename": "tages.xlsx", "parsed_markdown": None, "is_ignored": False},
        ],
    )
    run = _run(session)
    messy = _llm(
        disruptions=[
            _item(
                sources=["body", "body", "attachment:lage.pdf"],
                lines=["RE 15", "S 5 X"],
                train_numbers=["80426", "80426"],
                location_code="LHB",
                cause_short="  ",
                notes=["  Widerspruch im Datum  "],
                affected_sections=[
                    AffectedSection(
                        from_code="LHB",
                        from_name=None,
                        to_name="Leipzig Hbf",
                        effect=EffectType.TEILAUSFALL,
                    )
                ],
                replacement=ReplacementInfo(
                    type=ReplacementType.SEV_BUS,
                    status=ReplacementStatus.NICHT_MOEGLICH,
                    details="  SEV entfällt  ",
                ),
            )
        ]
    )
    chat = ScriptedChat([_success(messy)])
    settings = _settings()

    with pytest.raises(ValueError, match="on_existing"):
        extract_and_persist_email(
            session,
            email,
            run,
            settings,
            llm_client=chat,
            on_existing="drop",
        )
    assert chat.prompts == []

    first = extract_and_persist_email(session, email, run, settings, llm_client=chat)
    second = extract_and_persist_email(
        session,
        email,
        run,
        settings,
        llm_client=chat,
        on_existing="return",
    )
    skipped = extract_and_persist_email(
        session,
        email,
        run,
        settings,
        llm_client=chat,
        on_existing="skip",
    )

    assert first is not None
    assert second is not None
    assert skipped is None
    assert len(chat.prompts) == 1
    prompt = _message_text(chat.prompts[0][1])
    assert '<attachment filename="lage.pdf">' in prompt
    assert "Teilausfall ab Halberstadt." in prompt
    assert "LOGO SHOULD NOT APPEAR" not in prompt
    assert "tages.xlsx" not in prompt
    assert first.llm.disruptions[0].lines == ["RE15", "S5X"]
    assert second.llm.summary == first.llm.summary
    assert _extraction_count(session, run.run_id, email.email_id) == 1

    stored = session.scalar(
        select(EmailExtraction).where(
            EmailExtraction.run_id == run.run_id,
            EmailExtraction.email_id == email.email_id,
        )
    )
    assert stored is not None
    assert stored.routing_method == "llm"
    assert stored.email_type == "Störungsmeldung"
    assert stored.raw_output_json["schema_version"] == "3.0-de"
    assert stored.raw_output_json["llm"]["disruptions"][0]["lines"] == ["RE15", "S5X"]
    filenames = [item["filename"] for item in stored.raw_output_json["email"]["attachments"]]
    assert filenames == ["lage.pdf", "tages.xlsx"] or filenames == ["tages.xlsx", "lage.pdf"]

    row = session.scalar(
        select(ExtractedDisruption).where(ExtractedDisruption.extraction_id == stored.extraction_id)
    )
    pdf = session.scalar(
        select(EmailAttachment).where(
            EmailAttachment.email_id == email.email_id,
            EmailAttachment.filename == "lage.pdf",
        )
    )
    assert row is not None
    assert pdf is not None
    assert row.source_includes_body is True
    assert row.source_attachment_ids == [pdf.attachment_id]
    assert row.lines == ["RE15", "S5X"]
    assert row.train_numbers == ["80426"]
    assert row.start_date == date(2026, 10, 10)
    assert row.start_time == time(10, 0)
    assert row.end_time == time(11, 49)
    assert row.location_code == "LHB"
    assert row.location_name == "Halberstadt"
    assert row.cause_short is None
    assert row.effect_primary == "Verspätung"
    assert row.affected_sections_json[0]["from_code"] == "LHB"
    assert row.affected_sections_json[0]["from_name"] is None
    assert row.affected_sections_json[0]["effect"] == "Teilausfall"
    assert row.replacement_json["type"] == "SEV_Bus"
    assert row.replacement_json["status"] == "Nicht_möglich"
    assert row.replacement_json["details"] == "SEV entfällt"
    assert row.notes == ["Widerspruch im Datum"]
    assert row.derived_station_codes is None
    assert row.derived_geom is None
    assert row.mention_embedding is None
    assert row.canonical_event_id is None
    mention_count = session.scalar(
        select(func.count())
        .select_from(ExtractedDisruption)
        .where(ExtractedDisruption.extraction_id == stored.extraction_id)
    )
    assert mention_count == 1


def test_disruption_insert_failure_rolls_back_the_extraction(session: Session, monkeypatch) -> None:
    email = _store_email(
        session,
        subject="DISA-Meldung Rollback",
        body="Ort: Halberstadt",
        domain="deutschebahn.com",
        attachments=[],
    )
    run = _run(session)
    chat = ScriptedChat([_success(_llm())])

    def boom(*_args, **_kwargs):
        raise RuntimeError("disruption insert failed")

    monkeypatch.setattr(
        "nasa_disruptions.extraction.extractor._disruption_rows",
        boom,
    )

    with pytest.raises(RuntimeError, match="disruption insert failed"):
        extract_and_persist_email(session, email, run, _settings(), llm_client=chat)

    assert _extraction_count(session, run.run_id, email.email_id) == 0
    mention_count = session.scalar(
        select(func.count())
        .select_from(ExtractedDisruption)
        .where(ExtractedDisruption.email_id == email.email_id)
    )
    assert mention_count == 0


def _representative(domain: str, predicate) -> dict:
    document = json.loads(_SAMPLES.read_text(encoding="utf-8"))
    for sample in document["samples_by_top_domain"][domain]:
        if predicate(sample):
            return sample
    raise AssertionError(f"No representative sample matched in {domain}")


@pytest.mark.live_llm
def test_live_saia_three_representative_samples() -> None:
    settings = Settings()
    if not settings.saia_api_key or not settings.llm_model:
        pytest.skip("SAIA_API_KEY and LLM_MODEL are required for live_llm")

    samples = [
        _representative(
            "deutschebahn.com", lambda sample: sample["subject"].startswith("DISA-Meldung")
        ),
        _representative("laenderbahn.com", lambda sample: "Ausfallmeldung" in sample["subject"]),
        _representative("odeg.de", lambda sample: "Fahrgastinformation" in sample["subject"]),
    ]
    for sample in samples:
        result = extract_llm(
            settings=settings,
            subject=sample["subject"],
            received_at=sample["date"],
            sender_domain=sample["sender_domain"],
            body_clean=sample["body_preview"],
            attachments_markdown=(),
        )
        normalized = normalize_extraction(result.extraction)
        restored = LLMEmailExtraction.model_validate(normalized.model_dump(mode="json"))
        assert restored.summary.strip()
        assert isinstance(restored.email_type, EmailType)
        assert isinstance(restored.report_stage, ReportStage)
        for item in restored.disruptions:
            assert isinstance(item.cause_category, CauseCategory)
            assert isinstance(item.effect_primary, EffectType)
            assert isinstance(item.end_kind, EndKind)
            assert item.impact_summary.strip()
            for line in item.lines:
                assert " " not in line
                assert line == line.upper()
