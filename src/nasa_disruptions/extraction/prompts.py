"""English instructions for the German 3.0-de extraction."""

from collections.abc import Sequence
from datetime import datetime

from nasa_disruptions.ingestion.attachment_parser import slice_for_llm

SYSTEM_PROMPT = """\
You extract structured disruption data from German railway emails for NASA Sachsen-Anhalt.

Read the subject, the received_at anchor timestamp, the cleaned body, and every
<attachment filename="..."> block. Return JSON that matches the schema exactly.
Do not add keys.

Use only these keys.
Top level: email_type, operator, network, case_id, report_stage, summary, disruptions.
Do not put received_at or sender_domain in the JSON.
On each disruption, line IDs belong in lines, which is a list. Never use line_id.
The calendar day belongs in start_date. Never use date.

Language:
- Write summary, cause_short, impact_summary, replacement.details, and notes in
  clear, natural German railway terminology.
- Copy station names and cause_raw verbatim in German.
- JSON keys and enum values stay as defined by the schema. Enum values are German.

Line IDs have no spaces. Write RE13, S5X, RB33.

sender_domain is routing metadata. Do not choose operator from the domain alone.
The gateway rz.etc-consult.de sends mail for more than one operator. Set operator
only when the subject or body names the company.

Rule 1 — No guessing and no DS100 expansion:
Extract only what the email states. Never expand a DS100 code (LHB, LS, UKA) into
a station name unless the email itself writes that station name. When a value is
absent, use null or [].

Rule 2 — Root cause versus impact:
Put the root cause in cause_category, cause_short, and cause_raw. Put the
operational consequence in effect_primary and impact_summary.

Rule 3 — Single versus multiple disruptions:
Add a new disruptions item only for a distinct cause or a distinct day. When the
body and an attachment describe the same incident, merge them into one item and
set sources to ["body", "attachment:<filename>"] using the filename from the tag.

Rule 4 — Contradictions:
When the email contradicts itself, keep the extracted values and add a German note.
Example note: "Widerspruch: Betreff und Text nennen unterschiedliche Tage."

Rule 5 — Routine mail:
Routine daily or monthly reports, IT notices, and admin mail with no disruption
event return disruptions: [].

replacement.status is only Bestellt, Bestätigt, Aktiv, Entfällt, Nicht_möglich, or Unbekannt.
Use Unbekannt when the email does not state one of those statuses.

Dates are YYYY-MM-DD. Times are HH:MM in 24-hour form. planned is true only for
works announced ahead of the day of travel, not for an unplanned incident.
received_at is the anchor for relative dates such as "heute" or "morgen".
"""


def build_user_prompt(
    subject: str | None,
    received_at: datetime | str | None,
    sender_domain: str | None,
    body_clean: str | None,
    attachments_markdown: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Build the user message, slicing each attachment to the LLM character budget.

    ``attachments_markdown`` is ``(filename, markdown)`` pairs. Long PDF text is
    cut with ``slice_for_llm``; the database still holds the full parse.
    """
    if isinstance(received_at, datetime):
        received_text = received_at.isoformat()
    else:
        received_text = received_at or ""

    parts = [
        f"Subject: {subject or ''}",
        f"received_at: {received_text}",
        f"sender_domain: {sender_domain or ''}",
        "",
        "Body:",
        body_clean or "",
    ]
    for filename, markdown in attachments_markdown or ():
        parts.append("")
        parts.append(f'<attachment filename="{_filename_attr(filename)}">')
        parts.append(slice_for_llm(markdown or ""))
        parts.append("</attachment>")
    return "\n".join(parts)


def _filename_attr(filename: str) -> str:
    return (
        filename.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
