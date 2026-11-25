from pathlib import Path
from nasa_disruptions.config import Settings
from nasa_disruptions.db.session import get_session
from nasa_disruptions.ingestion.msg_reader import ingest_msg_file

RAW_DIR = Path("data/raw_msg/Störmeldungen")
KEYWORDS = [
    "DISA-Meldung",      # DB Regio live alert
    "LB-ABRMD",          # Abellio live alert
    "Ausfallmeldung",    # Länderbahn (Vorgangsnummer + 18-line footer trap)
    "ODEG Teilausfall",  # rz.etc-consult.de (extensionless Apache logo trap)
    "Fahrgastinformation", # ODEG planned works PDF
    "Tägl",              # Daily report bundle (.xlsx + .pkt)
    "Monatsbericht",     # Monthly report (.zip / .csv)
]

def pick_diverse_files(raw_dir: Path, limit_per_key: int = 2) -> list[Path]:
    all_msgs = sorted(raw_dir.rglob("*.msg"))
    selected: list[Path] = []
    seen: set[Path] = set()

    for kw in KEYWORDS:
        matches = [p for p in all_msgs if kw.lower() in p.name.lower() and p not in seen]
        for p in matches[:limit_per_key]:
            selected.append(p)
            seen.add(p)

    # Top up to at least 12 files if some keywords didn't match
    for p in all_msgs:
        if len(selected) >= 12:
            break
        if p not in seen:
            selected.append(p)
            seen.add(p)
    return selected

def main() -> None:
    settings = Settings()
    blob_dir = Path(settings.blob_storage_dir)
    files = pick_diverse_files(RAW_DIR)
    print(f"Smoke-ingesting {len(files)} diverse .msg files...")

    with get_session() as session:
        for path in files:
            # Adjust arguments if Cursor gave ingest_msg_file a slightly different signature
            email = ingest_msg_file(session, path, blob_dir)
            print(f"  OK | {email.sender_domain:<20} | raw={len(email.body_raw):4d} -> clean={len(email.body_clean):4d} | {path.name[:60]}")

if __name__ == "__main__":
    main()