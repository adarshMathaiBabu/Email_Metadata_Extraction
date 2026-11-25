"""Deterministic cleanup of an LLM extraction and the stored envelope."""

import re
from collections.abc import Iterable, Sequence

from nasa_disruptions.config import Settings
from nasa_disruptions.db.models import Email, EmailAttachment
from nasa_disruptions.extraction.schemas import (
    AffectedSection,
    CauseCategory,
    DisruptionItem,
    EffectType,
    EmailAttachmentRef,
    EmailHeaderMeta,
    EmailType,
    EndKind,
    ExtractionMeta,
    FullExtractionEnvelope,
    LLMEmailExtraction,
    ReplacementInfo,
    ReplacementStatus,
    ReplacementType,
    ReportStage,
)

_WHITESPACE = re.compile(r"\s+")

_OPTIONAL_ITEM_STRINGS = (
    "start_date",
    "start_time",
    "end_date",
    "end_time",
    "time_text_raw",
    "location_code",
    "location_name",
    "track_ref",
    "cause_short",
    "cause_raw",
)
_SECTION_STRINGS = ("from_code", "from_name", "to_code", "to_name")
_MUST_HAVE = ("start_date", "start_time", "end_time", "location", "lines", "cause_raw")


def coerce_llm_payload(payload: dict) -> dict:
    """Move near-miss JSON keys onto the schema and drop every other key.

    JSON mode does not constrain field names or enum values. Models echo
    ``received_at`` and ``sender_domain`` from the prompt, write ``line_id`` or
    ``date`` instead of ``lines`` and ``start_date``, and invent status words
    such as ``angekündigt``. Unknown enum values become the schema fallback.
    """
    data = _keep(payload, set(LLMEmailExtraction.model_fields))
    _snap_field(data, "email_type", EmailType, EmailType.SONSTIGES)
    _snap_field(data, "report_stage", ReportStage, ReportStage.UNBEKANNT)
    items = data.get("disruptions")
    if isinstance(items, list):
        data["disruptions"] = [_coerce_disruption(item) for item in items if isinstance(item, dict)]
    return data


def normalize_extraction(extraction: LLMEmailExtraction) -> LLMEmailExtraction:
    """Trim text, collapse line codes, and drop duplicate list entries.

    Line codes lose every internal space and are uppercased (``RE 15`` becomes
    ``RE15``, ``S 5 X`` becomes ``S5X``). Order of first occurrence is kept.
    Empty optional strings become null.
    """
    data = extraction.model_dump()
    data["operator"] = _blank(data.get("operator"))
    data["network"] = _blank(data.get("network"))
    data["case_id"] = _blank(data.get("case_id"))
    data["summary"] = (data.get("summary") or "").strip()
    data["disruptions"] = [_normalize_item(item) for item in data.get("disruptions") or []]
    return LLMEmailExtraction.model_validate(data)


def compute_missing_fields(extraction: LLMEmailExtraction) -> list[str]:
    """List must-have disruption fields that at least one item failed to fill.

    An email with no disruptions is routine Bucket C mail and has nothing
    missing. ``location`` is missing only when an item has no location name,
    no location code, and no affected section.
    """
    if not extraction.disruptions:
        return []
    missing: list[str] = []
    for name in _MUST_HAVE:
        if any(_lacks(item, name) for item in extraction.disruptions):
            missing.append(name)
    return missing


def assemble_envelope(
    *,
    settings: Settings,
    email: Email,
    attachments: Sequence[EmailAttachment],
    llm_extraction: LLMEmailExtraction,
    routing_method: str,
    validation_retries: int = 0,
    tokens_input: int = 0,
    tokens_output: int = 0,
    latency_ms: int = 0,
    structured_output_method: str | None = None,
    model_name: str | None = None,
) -> FullExtractionEnvelope:
    """Combine Python-owned metadata with a normalized LLM extraction."""
    normalized = normalize_extraction(llm_extraction)
    header_attachments = [
        EmailAttachmentRef(
            attachment_id=attachment.attachment_id,
            filename=attachment.filename or "",
        )
        for attachment in attachments
        if not attachment.is_ignored
    ]
    return FullExtractionEnvelope(
        schema_version=settings.schema_version,
        email=EmailHeaderMeta(
            email_id=email.email_id,
            subject=email.subject,
            sender_domain=email.sender_domain,
            received_at=email.received_at,
            attachments=header_attachments,
        ),
        missing_fields=compute_missing_fields(normalized),
        extraction=ExtractionMeta(
            routing_method=routing_method,
            model_name=model_name or None,
            prompt_version=settings.prompt_version,
            structured_output_method=structured_output_method,
            validation_retries=validation_retries,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            latency_ms=latency_ms,
        ),
        llm=normalized,
    )


def _coerce_disruption(item: dict) -> dict:
    mapped = dict(item)
    _move_to_list(mapped, "line_id", "lines")
    _move_to_list(mapped, "line", "lines")
    _move_scalar(mapped, "date", "start_date")
    kept = _keep(mapped, set(DisruptionItem.model_fields))
    _snap_field(kept, "end_kind", EndKind, EndKind.UNBEKANNT)
    _snap_field(kept, "cause_category", CauseCategory, CauseCategory.UNBEKANNT)
    _snap_field(kept, "effect_primary", EffectType, EffectType.SONSTIGES)
    if "affected_sections" in kept:
        kept["affected_sections"] = [
            _coerce_section(section)
            for section in kept["affected_sections"] or []
            if isinstance(section, dict)
        ]
    replacement = kept.get("replacement")
    if isinstance(replacement, dict):
        kept["replacement"] = _coerce_replacement(replacement)
    return kept


def _coerce_section(section: dict) -> dict:
    kept = _keep(section, set(AffectedSection.model_fields))
    _snap_field(kept, "effect", EffectType, EffectType.SONSTIGES)
    return kept


def _coerce_replacement(replacement: dict) -> dict:
    kept = _keep(replacement, set(ReplacementInfo.model_fields))
    _snap_field(kept, "type", ReplacementType, ReplacementType.UNBEKANNT)
    _snap_field(kept, "status", ReplacementStatus, ReplacementStatus.UNBEKANNT)
    return kept


def _snap_field(data: dict, key: str, enum_cls: type, fallback: str) -> None:
    if key in data:
        data[key] = _snap_enum(data[key], enum_cls, fallback)


def _snap_enum(value: object, enum_cls: type, fallback: str) -> str:
    if isinstance(value, str):
        text = value.strip()
        allowed = {member.value: member.value for member in enum_cls}
        folded = {member.value.casefold(): member.value for member in enum_cls}
        for candidate in (text, text.replace(" ", "_"), text.replace("_", " ")):
            if candidate in allowed:
                return allowed[candidate]
            match = folded.get(candidate.casefold())
            if match is not None:
                return match
    return fallback


def _move_to_list(item: dict, source: str, target: str) -> None:
    if target in item or source not in item:
        return
    value = item.pop(source)
    if value is None:
        return
    item[target] = [value] if isinstance(value, str) else value


def _move_scalar(item: dict, source: str, target: str) -> None:
    if target in item or source not in item:
        return
    item[target] = item.pop(source)


def _keep(data: dict, allowed: set[str]) -> dict:
    return {key: value for key, value in data.items() if key in allowed}


def _normalize_item(item: dict) -> dict:
    for key in _OPTIONAL_ITEM_STRINGS:
        item[key] = _blank(item.get(key))
    item["impact_summary"] = (item.get("impact_summary") or "").strip()
    item["lines"] = _dedupe(_normalize_line(value) for value in item.get("lines") or [])
    item["train_numbers"] = _dedupe(_trimmed(value) for value in item.get("train_numbers") or [])
    item["vehicles"] = _dedupe(_trimmed(value) for value in item.get("vehicles") or [])
    item["sources"] = _dedupe(_trimmed(value) for value in item.get("sources") or [])
    item["notes"] = [note.strip() for note in item.get("notes") or [] if note and note.strip()]
    sections = []
    for section in item.get("affected_sections") or []:
        for key in _SECTION_STRINGS:
            section[key] = _blank(section.get(key))
        sections.append(section)
    item["affected_sections"] = sections
    replacement = item.get("replacement")
    if replacement is not None:
        replacement["details"] = _blank(replacement.get("details"))
    return item


def _normalize_line(value: str) -> str:
    return _WHITESPACE.sub("", value).upper()


def _trimmed(value: str) -> str:
    return value.strip()


def _blank(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _lacks(item: DisruptionItem, name: str) -> bool:
    if name == "location":
        has_name = _present(item.location_name)
        has_code = _present(item.location_code)
        return not has_name and not has_code and not item.affected_sections
    if name == "lines":
        return not any(_present(line) for line in item.lines)
    return not _present(getattr(item, name))


def _present(value: str | None) -> bool:
    return bool(value and value.strip())
