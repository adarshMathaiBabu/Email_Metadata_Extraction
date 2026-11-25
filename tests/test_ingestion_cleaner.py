"""Body cleaning against the representative NASA operator samples."""

import json
from pathlib import Path

import pytest

from nasa_disruptions.ingestion.cleaner import clean_email_body

_SAMPLES_PATH = Path(__file__).resolve().parents[1] / "docs" / "representative_samples.json"


@pytest.fixture(scope="module")
def samples() -> dict:
    return json.loads(_SAMPLES_PATH.read_text(encoding="utf-8"))


def _preview(samples: dict, domain: str, index: int = 0) -> tuple[str, str]:
    sample = samples["samples_by_top_domain"][domain][index]
    return sample["body_preview"], sample["sender_domain"]


@pytest.mark.parametrize(
    ("domain", "index", "keep", "drop"),
    [
        (
            "laenderbahn.com",
            0,
            [
                "Vorgangsnummer: 3779316",
                "S5",
                "Mit freundlichen Grüßen",
                "Leitstelle der DLB (BLZ)",
            ],
            [
                "RB60",
                "RB38",
                "NETINERA",
                "Die Länderbahn GmbH DLB",
                "Diese E-Mail könnte vertrauliche",
            ],
        ),
        (
            "deutschebahn.com",
            1,
            ["TA 80426 LHB-LTL", "10.10.[PHONE]:00"],
            ["Pflichtangaben"],
        ),
        (
            "deutschebahn.com",
            0,
            ["Korrektur zum Statusbericht"],
            ["Zähldaten", "Pflichtangaben"],
        ),
        (
            "abellio.de",
            0,
            ["RE 15", "74827", "06.10.2026"],
            ["Amtsgericht Stendal"],
        ),
        (
            "abellio.de",
            1,
            ["Saale-Thüringen-Südharz"],
            ["möglicherweise vertrauliche", "Amtsgericht Stendal"],
        ),
        (
            "rz.etc-consult.de",
            0,
            ["33720", "RE1"],
            ["Verkehrsdisposition", ">>>>"],
        ),
        (
            "rz.etc-consult.de",
            1,
            ["679800", "76452"],
            ["Pflichtangaben"],
        ),
        (
            "hsb-wr.de",
            0,
            ["Service Unavailable"],
            ["Amtsgericht Stendal"],
        ),
        (
            "hans-eisenbahn.de",
            0,
            ["Korrektur der Daten"],
            ["w.o. genannt", "könnte vertrauliche"],
        ),
        (
            "hans-eisenbahn.de",
            1,
            ["76453"],
            ["könnte vertrauliche"],
        ),
        (
            "odeg.de",
            0,
            ["Fploen 19628"],
            ["Schöne Grüße", "Servicetelefon"],
        ),
        (
            "odeg.de",
            1,
            ["Abwesenheitsrückmeldungen"],
            ["Freundliche Grüße", "Anlage U"],
        ),
        (
            "erfurter-bahn.de",
            0,
            ["Infrastrukturkostenabrechnungen"],
            ["Amtsgericht Jena"],
        ),
        (
            "vbb.de",
            0,
            ["IVU.control", "RE1"],
            ["Handelsregister", "Amtsgericht Charlottenburg"],
        ),
        (
            "eb-stb.de",
            0,
            ["DS 21802", "03:04"],
            ["Leitstelle Erfurter Bahn"],
        ),
        (
            "desag-holding.de",
            0,
            ["ELA-Netz"],
            ["könnte vertrauliche"],
        ),
    ],
)
def test_operator_samples_keep_disruption_text(
    samples: dict,
    domain: str,
    index: int,
    keep: list[str],
    drop: list[str],
) -> None:
    body, sender_domain = _preview(samples, domain, index)
    cleaned = clean_email_body(body, sender_domain)

    for phrase in keep:
        assert phrase in cleaned
    for phrase in drop:
        assert phrase not in cleaned


def test_db_regio_date_survives_footer_cut(samples: dict) -> None:
    body, sender_domain = _preview(samples, "deutschebahn.com", 1)
    assert "10.10.[PHONE]:00" in body
    dated = body.replace("10.10.[PHONE]:00", "10.10.2026 10:00")

    cleaned = clean_email_body(dated, sender_domain)

    assert "10.10.2026 10:00" in cleaned
    assert "TA 80426 LHB-LTL" in cleaned
    assert "Pflichtangaben" not in cleaned


def test_german_timestamps_are_not_redacted() -> None:
    text = "Beginn: 10.10.2026 10:00 Uhr\nEnde: 11.10.2026 23:59 Uhr"

    assert clean_email_body(text, "deutschebahn.com") == text


def test_line_endings_are_normalized_and_blank_lines_collapsed() -> None:
    raw = "Zeile 1\r\n\r\n\r\n\r\nZeile 2\r\n"

    assert clean_email_body(raw, "hsb-wr.de") == "Zeile 1\n\nZeile 2"


def test_laenderbahn_without_case_number_still_drops_the_footer() -> None:
    raw = "Linie S5 fällt aus.\n\nMit freundlichen Grüßen\n(RB60, RB38)\nNETINERA"

    cleaned = clean_email_body(raw, "laenderbahn.com")

    assert "Linie S5 fällt aus." in cleaned
    assert "RB60" not in cleaned
    assert "RB38" not in cleaned
    assert "NETINERA" not in cleaned
