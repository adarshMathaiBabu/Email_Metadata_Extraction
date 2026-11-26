"""HTTP tests for health and .msg extraction. The pipeline is mocked."""

from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from nasa_disruptions.api.main import app
from nasa_disruptions.extraction.schemas import (
    EmailHeaderMeta,
    EmailType,
    ExtractionMeta,
    FullExtractionEnvelope,
    LLMEmailExtraction,
    ReportStage,
)

client = TestClient(app)


def _envelope() -> FullExtractionEnvelope:
    return FullExtractionEnvelope(
        schema_version="3.0-de",
        email=EmailHeaderMeta(email_id="a" * 64, subject="Tagesmeldung"),
        missing_fields=[],
        extraction=ExtractionMeta(
            routing_method="rule_pre_router",
            prompt_version="v3.0-de",
        ),
        llm=LLMEmailExtraction(
            email_type=EmailType.TAGESMELDUNG,
            report_stage=ReportStage.EINZELMELDUNG,
            summary="Routinemeldung ohne Einzelstörung.",
            disruptions=[],
        ),
    )


def test_health() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_reject_non_msg(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("pipeline must not run for a non-.msg upload")

    monkeypatch.setattr("nasa_disruptions.api.main.get_session", _forbidden)
    monkeypatch.setattr("nasa_disruptions.api.main.get_or_create_run", _forbidden)
    monkeypatch.setattr("nasa_disruptions.api.main.ingest_msg_file", _forbidden)
    monkeypatch.setattr("nasa_disruptions.api.main.parse_email_attachments", _forbidden)
    monkeypatch.setattr("nasa_disruptions.api.main.extract_and_persist_email", _forbidden)

    response = client.post(
        "/api/extract/msg",
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400


def test_extract_msg_returns_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    @contextmanager
    def fake_session():
        yield object()

    def fake_run(*_args: object, **_kwargs: object) -> object:
        return object()

    def fake_ingest(*_args: object, **_kwargs: object) -> object:
        return type("Email", (), {"email_id": "a" * 64})()

    def fake_parse(*_args: object, **_kwargs: object) -> list[object]:
        return []

    def fake_extract(*args: object, **_kwargs: object) -> FullExtractionEnvelope:
        calls.append(args)
        return _envelope()

    monkeypatch.setattr("nasa_disruptions.api.main.get_session", fake_session)
    monkeypatch.setattr("nasa_disruptions.api.main.get_or_create_run", fake_run)
    monkeypatch.setattr("nasa_disruptions.api.main.ingest_msg_file", fake_ingest)
    monkeypatch.setattr("nasa_disruptions.api.main.parse_email_attachments", fake_parse)
    monkeypatch.setattr("nasa_disruptions.api.main.extract_and_persist_email", fake_extract)

    response = client.post(
        "/api/extract/msg",
        files={"file": ("alert.msg", b"not-a-real-msg", "application/vnd.ms-outlook")},
        params={"run_name": "api-live-v1"},
    )

    assert response.status_code == 200
    restored = FullExtractionEnvelope.model_validate(response.json())
    assert restored == _envelope()
    assert len(calls) == 1
