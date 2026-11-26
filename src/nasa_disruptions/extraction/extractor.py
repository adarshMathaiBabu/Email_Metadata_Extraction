"""Call Academic Cloud SAIA and store one extraction per email and run."""

import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from datetime import time as clock_time
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from nasa_disruptions.config import Settings
from nasa_disruptions.db.models import (
    Email,
    EmailAttachment,
    EmailExtraction,
    ExtractedDisruption,
    ExtractionRun,
)
from nasa_disruptions.extraction.postprocess import assemble_envelope, coerce_llm_payload
from nasa_disruptions.extraction.pre_router import pre_route_email
from nasa_disruptions.extraction.prompts import SYSTEM_PROMPT, build_user_prompt
from nasa_disruptions.extraction.schemas import (
    EmailType,
    FullExtractionEnvelope,
    LLMEmailExtraction,
    ReportStage,
)

logger = logging.getLogger(__name__)

_MAX_VALIDATION_RETRIES = 2
_SCHEMA_FALLBACK = "function_calling"
_STATUS_IN_MESSAGE = re.compile(r"error code:\s*(400|422)\b", re.IGNORECASE)
_LAST_PROMPT_PATH = Path("data/last_prompt.txt")


class StructuredOutputMethodError(RuntimeError):
    """``json_schema`` and ``function_calling`` were both rejected."""


class ExtractionValidationError(RuntimeError):
    """The model output still failed schema validation after retries."""

    def __init__(self, detail: object, *, validation_retries: int) -> None:
        self.validation_retries = validation_retries
        super().__init__(
            f"Extraction failed validation after {validation_retries} retries: {detail}"
        )


@dataclass(frozen=True)
class LlmCallResult:
    """One successful structured extraction, including retries and token use."""

    extraction: LLMEmailExtraction
    validation_retries: int
    tokens_input: int
    tokens_output: int
    latency_ms: int
    structured_output_method: str


def build_chat_model(settings: Settings) -> ChatOpenAI:
    """OpenAI-compatible chat client pointed at Academic Cloud SAIA."""
    return ChatOpenAI(
        base_url=settings.saia_base_url,
        api_key=settings.saia_api_key or "not-set",
        model=settings.llm_model or "unset",
        temperature=0,
        timeout=120,
    )


def _dump_last_prompt(
    messages: Sequence[BaseMessage],
    *,
    settings: Settings,
    email_id: str | None,
    original_filename: str | None,
) -> None:
    """Overwrite ``data/last_prompt.txt`` with the prompt about to be sent.

    Bucket C mail never reaches this helper. A write failure is logged and
    does not affect extraction.
    """
    try:
        system_text = _message_text(messages[0]) if messages else ""
        user_text = _message_text(messages[1]) if len(messages) > 1 else ""
        local_now = datetime.now().astimezone()
        utc_now = local_now.astimezone(UTC)
        header = "\n".join(
            [
                f"timestamp_utc: {utc_now.isoformat()}",
                f"timestamp_local: {local_now.isoformat()}",
                f"email_id: {email_id or ''}",
                f"original_filename: {original_filename or ''}",
                f"model_name: {settings.llm_model or ''}",
            ]
        )
        body = (
            f"{header}\n\n=== SYSTEM ===\n{system_text}\n\n=== USER ===\n{user_text}\n"
        )
        _LAST_PROMPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        _LAST_PROMPT_PATH.write_text(body, encoding="utf-8")
    except Exception:
        logger.warning("Could not write LLM prompt debug file", exc_info=True)


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def extract_llm(
    *,
    settings: Settings,
    subject: str | None,
    received_at: datetime | str | None,
    sender_domain: str | None,
    body_clean: str | None,
    attachments_markdown: Sequence[tuple[str, str]] | None = None,
    llm_client: Any | None = None,
    email_id: str | None = None,
    original_filename: str | None = None,
) -> LlmCallResult:
    """Run structured extraction, retrying twice on a schema parse failure.

    A ``json_schema`` HTTP 400 or 422 rebuilds the runnable with
    ``function_calling`` once. That switch is not a validation retry. Token
    counts and latency accumulate across every attempt.
    """
    client = llm_client if llm_client is not None else build_chat_model(settings)
    method = settings.llm_structured_method
    messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=build_user_prompt(
                subject,
                received_at,
                sender_domain,
                body_clean,
                attachments_markdown,
            )
        ),
    ]
    validation_retries = 0
    tokens_input = 0
    tokens_output = 0
    latency_ms = 0
    fell_back = False
    _dump_last_prompt(
        messages,
        settings=settings,
        email_id=email_id,
        original_filename=original_filename,
    )

    while True:
        started = time.perf_counter()
        try:
            runnable = client.with_structured_output(
                LLMEmailExtraction,
                method=method,
                include_raw=True,
            )
            result = runnable.invoke(messages)
        except Exception as exc:
            latency_ms += _elapsed_ms(started)
            if method == "json_schema" and not fell_back and _is_schema_rejected(exc):
                method = _SCHEMA_FALLBACK
                fell_back = True
                continue
            if fell_back and method == _SCHEMA_FALLBACK and _is_schema_rejected(exc):
                status = _status_code(exc)
                raise StructuredOutputMethodError(
                    "The model endpoint rejected json_schema and the "
                    f"function_calling fallback (HTTP {status}). Set "
                    "llm_structured_method to a method this endpoint accepts."
                ) from exc
            raise
        latency_ms += _elapsed_ms(started)

        raw, parsed, parsing_error = _split_result(result)
        input_tokens, output_tokens = _token_counts(raw)
        tokens_input += input_tokens
        tokens_output += output_tokens
        if isinstance(parsed, LLMEmailExtraction) and not parsing_error:
            return LlmCallResult(
                extraction=parsed,
                validation_retries=validation_retries,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                latency_ms=latency_ms,
                structured_output_method=method,
            )
        if validation_retries >= _MAX_VALIDATION_RETRIES:
            cause = parsing_error if isinstance(parsing_error, BaseException) else None
            raise ExtractionValidationError(
                parsing_error,
                validation_retries=validation_retries,
            ) from cause
        validation_retries += 1
        if isinstance(raw, BaseMessage):
            messages.append(raw)
        messages.append(HumanMessage(content=_retry_text(parsing_error)))


def extract_and_persist_email(
    session: Session,
    email: Email,
    run: ExtractionRun,
    settings: Settings,
    llm_client: Any | None = None,
    on_existing: str = "return",
) -> FullExtractionEnvelope | None:
    """Extract one email and insert it once for this run.

    The caller owns the transaction. This flushes both tables inside one
    savepoint and does not commit. A second call for the same run and email
    returns the stored envelope, or ``None`` when ``on_existing`` is ``"skip"``.
    Derived station, geometry, embedding, and canonical-event columns stay null.
    """
    if on_existing not in {"return", "skip"}:
        raise ValueError("on_existing must be 'return' or 'skip'")

    existing = _existing_extraction(session, run.run_id, email.email_id)
    if existing is not None:
        return _envelope_from_row(existing, on_existing)

    attachments = _load_attachments(session, email.email_id)
    decision = pre_route_email(
        email.subject,
        _route_body(email),
        email.sender_domain,
        attachments,
    )
    if decision.skip_llm:
        if not decision.email_type:
            raise RuntimeError("Bucket C route did not set an email_type")
        llm_extraction = LLMEmailExtraction(
            email_type=EmailType(decision.email_type),
            operator=decision.operator_hint,
            network=decision.network_hint,
            case_id=None,
            report_stage=ReportStage.EINZELMELDUNG,
            summary=decision.summary_de or f"Routinemeldung: {decision.email_type}",
            disruptions=[],
        )
        envelope = assemble_envelope(
            settings=settings,
            email=email,
            attachments=attachments,
            llm_extraction=llm_extraction,
            routing_method="rule_pre_router",
            model_name=None,
        )
    else:
        result = extract_llm(
            settings=settings,
            subject=email.subject,
            received_at=email.received_at,
            sender_domain=email.sender_domain,
            body_clean=email.body_clean or "",
            attachments_markdown=_prompt_attachments(attachments),
            llm_client=llm_client,
            email_id=email.email_id,
            original_filename=email.original_filename,
        )
        envelope = assemble_envelope(
            settings=settings,
            email=email,
            attachments=attachments,
            llm_extraction=result.extraction,
            routing_method="llm",
            validation_retries=result.validation_retries,
            tokens_input=result.tokens_input,
            tokens_output=result.tokens_output,
            latency_ms=result.latency_ms,
            structured_output_method=result.structured_output_method,
            model_name=settings.llm_model or None,
        )
    return _persist_envelope(session, envelope, email, run, attachments, on_existing)


def _persist_envelope(
    session: Session,
    envelope: FullExtractionEnvelope,
    email: Email,
    run: ExtractionRun,
    attachments: Sequence[EmailAttachment],
    on_existing: str,
) -> FullExtractionEnvelope | None:
    extraction = EmailExtraction(
        run_id=run.run_id,
        email_id=email.email_id,
        routing_method=envelope.extraction.routing_method,
        email_type=envelope.llm.email_type.value,
        operator=envelope.llm.operator,
        network=envelope.llm.network,
        case_id=envelope.llm.case_id,
        report_stage=envelope.llm.report_stage.value,
        summary_de=envelope.llm.summary,
        missing_fields=list(envelope.missing_fields),
        raw_output_json=envelope.model_dump(mode="json"),
        validation_retries=envelope.extraction.validation_retries,
        tokens_input=envelope.extraction.tokens_input,
        tokens_output=envelope.extraction.tokens_output,
        latency_ms=envelope.extraction.latency_ms,
    )
    try:
        with session.begin_nested():
            session.add(extraction)
            session.flush()
            if extraction.extraction_id is None:
                session.refresh(extraction)
            session.add_all(
                _disruption_rows(
                    extraction.extraction_id,
                    run.run_id,
                    email.email_id,
                    envelope,
                    attachments,
                )
            )
            session.flush()
    except IntegrityError:
        if extraction in session:
            session.expunge(extraction)
        existing = _existing_extraction(session, run.run_id, email.email_id)
        if existing is None:
            raise
        return _envelope_from_row(existing, on_existing)
    return envelope


def _disruption_rows(
    extraction_id: UUID,
    run_id: UUID,
    email_id: str,
    envelope: FullExtractionEnvelope,
    attachments: Sequence[EmailAttachment],
) -> list[ExtractedDisruption]:
    rows: list[ExtractedDisruption] = []
    for item in envelope.llm.disruptions:
        includes_body, attachment_ids = _source_links(item.sources, attachments)
        rows.append(
            ExtractedDisruption(
                extraction_id=extraction_id,
                run_id=run_id,
                email_id=email_id,
                source_includes_body=includes_body,
                source_attachment_ids=attachment_ids,
                planned=item.planned,
                start_date=_as_date(item.start_date),
                start_time=_as_time(item.start_time),
                end_date=_as_date(item.end_date),
                end_time=_as_time(item.end_time),
                end_kind=item.end_kind.value,
                time_text_raw=item.time_text_raw,
                location_code=item.location_code,
                location_name=item.location_name,
                track_ref=item.track_ref,
                affected_sections_json=[
                    section.model_dump(mode="json") for section in item.affected_sections
                ],
                lines=list(item.lines),
                train_numbers=list(item.train_numbers),
                vehicles=list(item.vehicles),
                cause_category=item.cause_category.value,
                cause_short=item.cause_short,
                cause_raw=item.cause_raw,
                effect_primary=item.effect_primary.value,
                impact_summary=item.impact_summary,
                replacement_json=(
                    item.replacement.model_dump(mode="json")
                    if item.replacement is not None
                    else None
                ),
                notes=list(item.notes),
                derived_station_codes=None,
                derived_geom=None,
                mention_embedding=None,
                canonical_event_id=None,
            )
        )
    return rows


def _source_links(
    sources: Sequence[str],
    attachments: Sequence[EmailAttachment],
) -> tuple[bool, list[UUID] | None]:
    by_name: dict[str, list[UUID]] = {}
    for attachment in attachments:
        if attachment.is_ignored or not attachment.filename or attachment.attachment_id is None:
            continue
        by_name.setdefault(attachment.filename, []).append(attachment.attachment_id)

    includes_body = False
    ids: list[UUID] = []
    seen: set[UUID] = set()
    for source in sources:
        token = source.strip()
        if token == "body":
            includes_body = True
            continue
        prefix = "attachment:"
        if not token.startswith(prefix):
            continue
        filename = token[len(prefix) :].strip()
        for attachment_id in by_name.get(filename, []):
            if attachment_id in seen:
                continue
            seen.add(attachment_id)
            ids.append(attachment_id)
    return includes_body, ids or None


def _prompt_attachments(attachments: Sequence[EmailAttachment]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for attachment in attachments:
        if attachment.is_ignored or not attachment.parsed_markdown:
            continue
        pairs.append((attachment.filename or "attachment", attachment.parsed_markdown))
    return pairs


def _route_body(email: Email) -> str:
    if email.body_clean is not None:
        return email.body_clean
    return email.body_raw or ""


def _load_attachments(session: Session, email_id: str) -> list[EmailAttachment]:
    statement = (
        select(EmailAttachment)
        .where(EmailAttachment.email_id == email_id)
        .order_by(EmailAttachment.attachment_id)
    )
    return list(session.scalars(statement))


def _existing_extraction(
    session: Session,
    run_id: UUID,
    email_id: str,
) -> EmailExtraction | None:
    statement = select(EmailExtraction).where(
        EmailExtraction.run_id == run_id,
        EmailExtraction.email_id == email_id,
    )
    return session.scalar(statement)


def _envelope_from_row(row: EmailExtraction, on_existing: str) -> FullExtractionEnvelope | None:
    if on_existing == "skip":
        return None
    if row.raw_output_json is None:
        raise RuntimeError("Stored extraction has no raw_output_json")
    return FullExtractionEnvelope.model_validate(row.raw_output_json)


def _split_result(result: object) -> tuple[Any, Any, Any]:
    if isinstance(result, LLMEmailExtraction):
        return None, result, None
    if not isinstance(result, dict):
        return None, None, f"Unexpected structured output type: {type(result).__name__}"
    raw = result.get("raw")
    parsed = result.get("parsed")
    parsing_error = result.get("parsing_error")
    recovered = _recover_model(parsed) or _recover_model(_json_payload(raw))
    if recovered is not None:
        return raw, recovered, None
    if isinstance(parsed, dict):
        parsing_error = parsing_error or "The response did not match the schema."
        parsed = None
    return raw, parsed if isinstance(parsed, LLMEmailExtraction) else None, parsing_error


def _recover_model(payload: object) -> LLMEmailExtraction | None:
    if isinstance(payload, LLMEmailExtraction):
        return payload
    if not isinstance(payload, dict):
        return None
    try:
        return LLMEmailExtraction.model_validate(coerce_llm_payload(payload))
    except ValidationError:
        return None


def _json_payload(raw: Any) -> dict | None:
    text = _message_text(raw).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _message_text(raw: Any) -> str:
    content = getattr(raw, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def _retry_text(error: object) -> str:
    detail = str(error) if error else "The response did not match the schema."
    return f"The previous response failed validation:\n{detail}\nReturn corrected JSON only."


def _token_counts(raw: Any) -> tuple[int, int]:
    if raw is None:
        return 0, 0
    usage = getattr(raw, "usage_metadata", None)
    if isinstance(usage, dict) and ("input_tokens" in usage or "output_tokens" in usage):
        return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
    if usage is not None and not isinstance(usage, dict):
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        if input_tokens is not None or output_tokens is not None:
            return int(input_tokens or 0), int(output_tokens or 0)
    meta = getattr(raw, "response_metadata", None)
    token_usage = meta.get("token_usage") if isinstance(meta, dict) else None
    if isinstance(token_usage, dict):
        prompt = token_usage.get("prompt_tokens", token_usage.get("input_tokens"))
        completion = token_usage.get("completion_tokens", token_usage.get("output_tokens"))
        return int(prompt or 0), int(completion or 0)
    return 0, 0


def _is_schema_rejected(exc: BaseException) -> bool:
    return _status_code(exc) in {400, 422}


def _status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    match = _STATUS_IN_MESSAGE.search(str(exc))
    if match:
        return int(match.group(1))
    return None


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _as_date(value: str | None) -> date | None:
    if value is None:
        return None
    return date.fromisoformat(value)


def _as_time(value: str | None) -> clock_time | None:
    if value is None:
        return None
    return clock_time.fromisoformat(value)
