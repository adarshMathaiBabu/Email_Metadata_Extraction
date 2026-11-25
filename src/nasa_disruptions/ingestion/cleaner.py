"""Operator-aware plain-text cleaning for NASA disruption emails."""

import re

_LAENDERBAHN_DOMAIN = "laenderbahn.com"

# Sign-offs, legal blocks, and reply banners. Matched case-insensitively.
# None of these patterns look at digits: German dates must survive intact.
_FOOTER_MARKERS: tuple[str, ...] = (
    "mit freundlichen grüßen",
    "freundliche grüße",
    "schöne grüße",
    "pflichtangaben anzeigen",
    "diese e-mail enthält möglicherweise vertrauliche",
    "diese e-mail könnte vertrauliche",
    "diese e-mail enthält vertrauliche",
    ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>",
)

_UNDERSCORE_RUN = re.compile(r"_{10,}")
_OUTLOOK_REPLY = re.compile(r"(?im)^[ \t]*von:[ \t]*")


def clean_email_body(body_raw: str, sender_domain: str) -> str:
    """Strip signatures, legal footers, and quoted replies.

    German dates and times such as ``10.10.2026 10:00`` are left untouched.
    For ``laenderbahn.com``, ``Vorgangsnummer:`` sits below the greeting and
    is kept. The dispatch footer under that line is removed so unrelated
    train lines never reach the extractor.
    """
    text = _normalize_newlines(body_raw or "")
    domain = (sender_domain or "").strip().lower()
    if domain == _LAENDERBAHN_DOMAIN:
        kept = _through_vorgangsnummer(text)
        if kept is not None:
            return _collapse(kept)
    return _collapse(_cut_footer(text))


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _collapse(text: str) -> str:
    lines = [line.rstrip() for line in text.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip()


def _through_vorgangsnummer(text: str) -> str | None:
    """Keep every line through ``Vorgangsnummer:``, including that line."""
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if line.strip().lower().startswith("vorgangsnummer:"):
            return "\n".join(lines[: index + 1])
    return None


def _cut_footer(text: str) -> str:
    """Drop the earliest signature, disclaimer, or Outlook reply."""
    lowered = text.lower()
    cut_at: int | None = None

    def consider(index: int) -> None:
        nonlocal cut_at
        if index >= 0 and (cut_at is None or index < cut_at):
            cut_at = index

    for marker in _FOOTER_MARKERS:
        consider(lowered.find(marker))
    for match in _UNDERSCORE_RUN.finditer(text):
        consider(match.start())
    for match in _OUTLOOK_REPLY.finditer(text):
        consider(match.start())
    if cut_at is None:
        return text
    return text[:cut_at]
