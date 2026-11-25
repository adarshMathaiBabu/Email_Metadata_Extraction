"""Idempotently load DS100 Betriebsstellen into ``reference_stations``.

Official names come from the Betriebsstellenverzeichnis published at
http://ds100.frankfurtium.de/dumps/orte_de/ (Deutsche Bahn AG, CC-BY 4.0,
stand 07/2021). Rows without latitude and longitude store a NULL geometry.
``name_embedding`` is left untouched on conflict.
"""

import argparse
import csv
import sys
from pathlib import Path

from sqlalchemy import Float, Text, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nasa_disruptions.db.session import get_session

UPSERT_STATIONS = text(
    """
    INSERT INTO reference_stations (
        ds100_code,
        official_name,
        aliases,
        federal_state,
        geom
    )
    VALUES (
        :ds100_code,
        :official_name,
        :aliases,
        :federal_state,
        ST_SetSRID(
            ST_MakePoint(
                CAST(:lon AS double precision),
                CAST(:lat AS double precision)
            ),
            4326
        )
    )
    ON CONFLICT (ds100_code) DO UPDATE SET
        official_name = EXCLUDED.official_name,
        aliases = EXCLUDED.aliases,
        federal_state = EXCLUDED.federal_state,
        geom = EXCLUDED.geom
    """
).bindparams(
    bindparam("aliases", type_=ARRAY(Text)),
    bindparam("lat", type_=Float),
    bindparam("lon", type_=Float),
)

_CHUNK_SIZE = 1000


def _blank_to_none(value: str) -> str | None:
    stripped = value.strip()
    return stripped or None


def _optional_float(value: str, code: str, field: str) -> float | None:
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError as exc:
        raise ValueError(f"{code}: {field} is not a number ({value!r})") from exc


def _aliases(value: str) -> list[str] | None:
    parts = [part.strip() for part in value.split(";") if part.strip()]
    return parts or None


def load_station_rows(csv_path: Path) -> list[dict[str, object]]:
    """Read UTF-8 station rows. Blank coordinates become NULL geometry."""
    rows: list[dict[str, object]] = []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {
            "ds100_code",
            "official_name",
            "lat",
            "lon",
            "federal_state",
            "aliases",
        }
        if reader.fieldnames is None or expected - set(reader.fieldnames):
            missing = expected - set(reader.fieldnames or [])
            raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(missing))}")
        for raw in reader:
            code = (raw.get("ds100_code") or "").strip()
            if not code:
                raise ValueError(f"{csv_path} contains a row without ds100_code")
            lat = _optional_float(raw.get("lat") or "", code, "lat")
            lon = _optional_float(raw.get("lon") or "", code, "lon")
            if (lat is None) != (lon is None):
                raise ValueError(f"{code} must include both lat and lon, or neither")
            rows.append(
                {
                    "ds100_code": code,
                    "official_name": _blank_to_none(raw.get("official_name") or ""),
                    "aliases": _aliases(raw.get("aliases") or ""),
                    "federal_state": _blank_to_none(raw.get("federal_state") or ""),
                    "lat": lat,
                    "lon": lon,
                }
            )
    return rows


def seed_reference_stations(csv_path: Path) -> int:
    """Upsert every CSV row. Returns the number of rows sent."""
    rows = load_station_rows(csv_path)
    with get_session() as session:
        for start in range(0, len(rows), _CHUNK_SIZE):
            session.execute(UPSERT_STATIONS, rows[start : start + _CHUNK_SIZE])
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upsert DS100 reference stations.")
    parser.add_argument("--csv", required=True, type=Path, help="UTF-8 station CSV")
    args = parser.parse_args()
    count = seed_reference_stations(args.csv)
    print(f"Upserted {count} reference stations from {args.csv}")


if __name__ == "__main__":
    main()
