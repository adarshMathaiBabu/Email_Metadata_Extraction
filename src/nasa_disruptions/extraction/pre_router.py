"""Deterministic Bucket C routing that runs before any LLM call."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_SHARED_GATEWAY = "rz.etc-consult.de"

_LIVE_SIGNAL = re.compile(
    r"DISA-Meldung|LB-ABRMD|Erstmeldung|Zwischenmeldung|"
    r"Abschlussmeldung|Abschlußmeldung|Ausfallmeldung|"
    r"Teilausfall|Zugausfälle|Zugausfall|"
    r"Betriebsstörung|Streckensperrung|Fahrgastinformation",
    re.IGNORECASE,
)
_MONATSBERICHT = re.compile(
    r"Monatsbericht|Qualitätsbericht|Statusbericht|Berichtswesen|Berichterstattung",
    re.IGNORECASE,
)
_TAGESMELDUNG = re.compile(
    r"Tägl(?:\.|iche)\s+Meldung|Tagesbericht|Tagesmeldung",
    re.IGNORECASE,
)
_SONSTIGES = re.compile(r"Kontrollergebnisse|Fristaufschub", re.IGNORECASE)
_IT_MELDUNG = re.compile(r"kein Zugriff auf RBL|INSA", re.IGNORECASE)
_NETWORK = re.compile(r"\bNetz\s+([A-Z][A-Z0-9]{1,7})\b")

_DAILY_TABULAR_EXTENSIONS = {".pkt", ".xlsx", ".csv"}

_TEXT_OPERATORS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bODEG\b|Ostdeutsche Eisenbahn", re.IGNORECASE), "ODEG"),
    (re.compile(r"\bHANS\b|HANSeatische", re.IGNORECASE), "HANS"),
    (re.compile(r"DB Regio|Deutsche Bahn", re.IGNORECASE), "DB Regio"),
    (re.compile(r"\bAbellio\b", re.IGNORECASE), "Abellio"),
    (re.compile(r"Länderbahn|Laenderbahn", re.IGNORECASE), "Länderbahn"),
    (re.compile(r"\bHSB\b|Harzer Schmalspurbahnen", re.IGNORECASE), "HSB"),
    (re.compile(r"Erfurter Bahn", re.IGNORECASE), "Erfurter Bahn"),
    (re.compile(r"\bVBB\b", re.IGNORECASE), "VBB"),
)

# Operator domains other than the shared ODEG/HANS gateway.
_DOMAIN_OPERATORS = {
    "deutschebahn.com": "DB Regio",
    "abellio.de": "Abellio",
    "laenderbahn.com": "Länderbahn",
    "hsb-wr.de": "HSB",
    "hans-eisenbahn.de": "HANS",
    "odeg.de": "ODEG",
    "erfurter-bahn.de": "Erfurter Bahn",
    "eb-stb.de": "Erfurter Bahn",
    "vbb.de": "VBB",
    "desag-holding.de": "HANS",
}


@dataclass(frozen=True)
class PreRouteDecision:
    """High-precision route chosen without spending LLM tokens."""

    skip_llm: bool
    email_type: str | None
    operator_hint: str | None
    network_hint: str | None
    summary_de: str | None
    rule_matched: str | None


def pre_route_email(
    subject: str | None,
    body: str | None,
    sender_domain: str | None,
    attachments: Sequence[Mapping[str, Any] | Any] = (),
) -> PreRouteDecision:
    """Classify unambiguous routine mail, and leave every other mail for the LLM.

    Live disruption and planned-works signals in the subject or body always win.
    Bucket C patterns are applied to the subject only, and a daily report is
    skipped only when a non-ignored ``.pkt``, ``.xlsx``, or ``.csv`` is attached.
    """
    operator_hint = _operator_hint(subject, body, sender_domain)
    network_hint = _network_hint(subject, body)
    subject_text = subject or ""
    haystack = f"{subject_text}\n{body or ''}"

    if _LIVE_SIGNAL.search(haystack):
        return _decision(
            skip_llm=False,
            email_type=None,
            operator_hint=operator_hint,
            network_hint=network_hint,
            rule_matched="live_or_planned_signal",
        )
    if _MONATSBERICHT.search(subject_text):
        return _decision(
            skip_llm=True,
            email_type="Monatsbericht",
            operator_hint=operator_hint,
            network_hint=network_hint,
            rule_matched="monatsbericht_subject",
        )
    if _TAGESMELDUNG.search(subject_text) and _has_daily_tabular(attachments):
        return _decision(
            skip_llm=True,
            email_type="Tagesmeldung",
            operator_hint=operator_hint,
            network_hint=network_hint,
            rule_matched="tagesmeldung_with_tabular",
        )
    if _SONSTIGES.search(subject_text):
        return _decision(
            skip_llm=True,
            email_type="Sonstiges",
            operator_hint=operator_hint,
            network_hint=network_hint,
            rule_matched="sonstiges_subject",
        )
    if _IT_MELDUNG.search(subject_text):
        return _decision(
            skip_llm=True,
            email_type="IT_Meldung",
            operator_hint=operator_hint,
            network_hint=network_hint,
            rule_matched="it_meldung_subject",
        )
    return _decision(
        skip_llm=False,
        email_type=None,
        operator_hint=operator_hint,
        network_hint=network_hint,
        rule_matched=None,
    )


def _decision(
    *,
    skip_llm: bool,
    email_type: str | None,
    operator_hint: str | None,
    network_hint: str | None,
    rule_matched: str | None,
) -> PreRouteDecision:
    summary_de = f"Routinemeldung: {email_type}" if skip_llm and email_type else None
    return PreRouteDecision(
        skip_llm=skip_llm,
        email_type=email_type,
        operator_hint=operator_hint,
        network_hint=network_hint,
        summary_de=summary_de,
        rule_matched=rule_matched,
    )


def _operator_hint(subject: str | None, body: str | None, sender_domain: str | None) -> str | None:
    for text in (subject or "", body or ""):
        if not text:
            continue
        for pattern, name in _TEXT_OPERATORS:
            if pattern.search(text):
                return name
    return _operator_from_domain(sender_domain)


def _operator_from_domain(sender_domain: str | None) -> str | None:
    if not sender_domain:
        return None
    domain = sender_domain.strip().lower()
    if domain == _SHARED_GATEWAY:
        return None
    return _DOMAIN_OPERATORS.get(domain)


def _network_hint(subject: str | None, body: str | None) -> str | None:
    for text in (subject or "", body or ""):
        match = _NETWORK.search(text)
        if match:
            return match.group(1)
    return None


def _has_daily_tabular(attachments: Sequence[Mapping[str, Any] | Any]) -> bool:
    for attachment in attachments:
        ignored, extension = _attachment_fields(attachment)
        if ignored:
            continue
        if _normalize_extension(extension) in _DAILY_TABULAR_EXTENSIONS:
            return True
    return False


def _attachment_fields(attachment: Mapping[str, Any] | Any) -> tuple[bool, str | None]:
    if isinstance(attachment, Mapping):
        extension = attachment.get("extension", attachment.get("ext"))
        ignored = bool(attachment.get("is_ignored", False))
        return ignored, extension if isinstance(extension, str) else None
    extension = getattr(attachment, "extension", None)
    ignored = bool(getattr(attachment, "is_ignored", False))
    return ignored, extension if isinstance(extension, str) else None


def _normalize_extension(extension: str | None) -> str:
    if not extension:
        return ""
    cleaned = extension.strip().lower()
    if cleaned in {"no_ext", "none"}:
        return ""
    if not cleaned.startswith("."):
        cleaned = f".{cleaned}"
    return cleaned
