"""Bucket C pre-router checks against the representative NASA samples."""

import json
from pathlib import Path

import pytest

from nasa_disruptions.extraction.pre_router import pre_route_email

_SAMPLES_PATH = Path(__file__).resolve().parents[1] / "docs" / "representative_samples.json"

# skip_llm, email_type. Live mail stays untyped so Step 5 can extract it.
_EXPECTED_BY_SUBJECT = {
    "AW: Statusbericht ENoRM 09 2026": (True, "Monatsbericht"),
    "DISA-Meldung der Zentralen Leitstelle Leipzig zu Behinderungen im Regionalverkehr der DB Regio Südost": (
        False,
        None,
    ),
    "LB-ABRMD: 10508-1 Erstmeldung": (False, None),
    "STS - Tägl. Meldung 05.10.2026": (True, "Tagesmeldung"),
    "Aktualisierung: ODEG Teilausfall Netz NES RE1 - Linie RE1 / Änderungen gekennzeichnet mit (*)": (
        False,
        None,
    ),
    "Aktualisierung: SPNV (Elbe-Altmark) Zugnummer: 76452: Zugausfall aufgrund von Personal (EVU) / Änderungen gekennzeichnet mit (*)": (
        False,
        None,
    ),
    "Aktualisierung: Ausfallmeldung Linie S5 Netz MDSB / Änderungen gekennzeichnet mit (*)": (
        False,
        None,
    ),
    "kein Zugriff auf RBL/INSA": (True, "IT_Meldung"),
    "Monatsbericht NASA September 2026": (True, "Monatsbericht"),
    "AW:  Tägliche Meldung 19.10.2026_ Korrektur Daten 261019 ELA.pkt": (True, "Tagesmeldung"),
    "Zugausfälle Linie RB33 Stendal Hbf-Tangermünde am 12.10.2026": (False, None),
    "ODEG: Fahrgastinformation RB10 Ausfall Berlin Südkreuz - Nauen am 16.11.2026": (False, None),
    "WG: Fristaufschub - Dokumentationen / Lieferungen für das Folgejahr (Anlage S Abschnitt 9 - VV NES)": (
        True,
        "Sonstiges",
    ),
    "Monatsbericht VV OTN September 2026 (hier: restliche Anlagen sowie Infrastrukturkostenabrechnungen)": (
        True,
        "Monatsbericht",
    ),
    "Kontrollergebnisse RE1, RE3, RE7 vergangene Woche 05.10.2026-11.10.2026": (True, "Sonstiges"),
    "Betriebsstörung (Unregelmäßigkeit)": (False, None),
    "HANS Berichtswesen ELA 09/26": (True, "Monatsbericht"),
}

_RULE_BY_TYPE = {
    "Monatsbericht": "monatsbericht_subject",
    "Tagesmeldung": "tagesmeldung_with_tabular",
    "Sonstiges": "sonstiges_subject",
    "IT_Meldung": "it_meldung_subject",
}


def _load_samples() -> list[tuple[str, dict]]:
    payload = json.loads(_SAMPLES_PATH.read_text(encoding="utf-8"))
    samples: list[tuple[str, dict]] = []
    for domain, rows in payload["samples_by_top_domain"].items():
        for sample in rows:
            samples.append((f"{domain}:{sample['file']}", sample))
    for name, sample in payload["edge_cases"].items():
        samples.append((f"edge:{name}", sample))
    return samples


_SAMPLES = _load_samples()


def _attachments(sample: dict) -> list[dict[str, object]]:
    return [
        {"extension": item["ext"], "is_ignored": False}
        for item in sample.get("real_attachments", [])
    ]


def _expected_network(subject: str) -> str | None:
    if "Netz NES" in subject:
        return "NES"
    if "Netz MDSB" in subject:
        return "MDSB"
    return None


@pytest.mark.parametrize(("sample_id", "sample"), _SAMPLES, ids=[item[0] for item in _SAMPLES])
def test_representative_sample(sample_id: str, sample: dict) -> None:
    subject = sample["subject"]
    assert subject in _EXPECTED_BY_SUBJECT, sample_id
    skip_llm, email_type = _EXPECTED_BY_SUBJECT[subject]

    decision = pre_route_email(
        subject,
        sample.get("body_preview"),
        sample["sender_domain"],
        _attachments(sample),
    )

    assert decision.skip_llm is skip_llm
    assert decision.email_type == email_type
    assert decision.network_hint == _expected_network(subject)
    if skip_llm:
        assert decision.rule_matched == _RULE_BY_TYPE[email_type]
        assert decision.summary_de == f"Routinemeldung: {email_type}"
    else:
        assert decision.rule_matched == "live_or_planned_signal"
        assert decision.summary_de is None
        assert decision.email_type is None

    if sample["sender_domain"] == "rz.etc-consult.de":
        if "ODEG" in subject:
            assert decision.operator_hint == "ODEG"
        else:
            assert decision.operator_hint == "HANS"
        assert decision.operator_hint != "rz.etc-consult.de"


def test_every_representative_sample_is_covered() -> None:
    subjects = {sample["subject"] for _sample_id, sample in _SAMPLES}
    assert subjects == set(_EXPECTED_BY_SUBJECT)
    assert len(_SAMPLES) == 20


def test_gateway_domain_alone_does_not_set_operator() -> None:
    decision = pre_route_email(
        "Hinweis zur Datenlieferung",
        "Bitte um Kenntnisnahme der Unterlagen.",
        "rz.etc-consult.de",
        [],
    )

    assert decision.skip_llm is False
    assert decision.email_type is None
    assert decision.operator_hint is None
    assert decision.rule_matched is None


def test_tagesmeldung_without_tabular_attachment_is_not_skipped() -> None:
    without_files = pre_route_email(
        "Tagesmeldung und Pünktlichkeiten vom 01.11.2026",
        "Die Meldung folgt.",
        "hsb-wr.de",
        [],
    )
    pdf_only = pre_route_email(
        "Tägliche Meldung 19.10.2026",
        "Siehe Anhang.",
        "hans-eisenbahn.de",
        [{"extension": ".pdf", "is_ignored": False}],
    )
    ignored_workbook = pre_route_email(
        "STS - Tägl. Meldung 05.10.2026",
        "Siehe Anhang.",
        "abellio.de",
        [{"extension": ".xlsx", "is_ignored": True}],
    )

    assert without_files.skip_llm is False
    assert pdf_only.skip_llm is False
    assert ignored_workbook.skip_llm is False
    assert ignored_workbook.email_type is None


def test_live_signal_overrides_a_routine_subject() -> None:
    decision = pre_route_email(
        "Monatsbericht zur Betriebsstörung",
        "Tagesmeldung im Anhang.",
        "deutschebahn.com",
        [{"extension": ".xlsx", "is_ignored": False}, {"extension": ".pkt", "is_ignored": False}],
    )

    assert decision.skip_llm is False
    assert decision.email_type is None
    assert decision.rule_matched == "live_or_planned_signal"


@pytest.mark.parametrize(
    "token",
    [
        "DISA-Meldung",
        "LB-ABRMD",
        "Erstmeldung",
        "Zwischenmeldung",
        "Abschlussmeldung",
        "Abschlußmeldung",
        "Ausfallmeldung",
        "Teilausfall",
        "Zugausfall",
        "Zugausfälle",
        "Betriebsstörung",
        "Streckensperrung",
        "Fahrgastinformation",
    ],
)
def test_live_and_planned_tokens_are_not_skipped(token: str) -> None:
    decision = pre_route_email(
        f"Hinweis {token}",
        "",
        "rz.etc-consult.de",
        [{"extension": ".xlsx", "is_ignored": False}],
    )

    assert decision.skip_llm is False
    assert decision.email_type is None
