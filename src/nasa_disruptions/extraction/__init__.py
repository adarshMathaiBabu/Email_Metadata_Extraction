"""German 3.0-de extraction: routing, prompting, and persistence."""

from nasa_disruptions.extraction.extractor import (
    ExtractionValidationError,
    LlmCallResult,
    StructuredOutputMethodError,
    extract_and_persist_email,
    extract_llm,
)
from nasa_disruptions.extraction.postprocess import (
    assemble_envelope,
    compute_missing_fields,
    normalize_extraction,
)
from nasa_disruptions.extraction.pre_router import PreRouteDecision, pre_route_email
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

__all__ = [
    "SYSTEM_PROMPT",
    "AffectedSection",
    "CauseCategory",
    "DisruptionItem",
    "EffectType",
    "EmailType",
    "EndKind",
    "ExtractionValidationError",
    "FullExtractionEnvelope",
    "LLMEmailExtraction",
    "LlmCallResult",
    "PreRouteDecision",
    "ReplacementInfo",
    "ReplacementStatus",
    "ReplacementType",
    "ReportStage",
    "StructuredOutputMethodError",
    "assemble_envelope",
    "build_user_prompt",
    "compute_missing_fields",
    "extract_and_persist_email",
    "extract_llm",
    "normalize_extraction",
    "pre_route_email",
]
