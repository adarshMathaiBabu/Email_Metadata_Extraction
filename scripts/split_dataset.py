"""Copy .msg files into folders A, B, and C without altering original files."""

import csv
import re
import shutil
from collections import Counter
from pathlib import Path

import extract_msg

SOURCE_DIR = Path("data/raw_msg")
OUTPUT_DIR = Path("data/buckets")  # Creates data/buckets/A, B, and C

# Guard: never route live disruptions or planned works into C
NEVER_C_RE = re.compile(
    r"disa-meldung|lb-abrmd|erstmeldung|zwischenmeldung|abschlussmeldung|"
    r"abschlußmeldung|ausfallmeldung|teilausfall|zugausfälle|betriebsstörung|"
    r"streckensperrung|fahrgastinformation",
    re.IGNORECASE,
)

# Bucket C (Routine / Admin / IT reports)
C_MONTHLY_RE = re.compile(
    r"monatsbericht|qualitätsbericht|statusbericht|berichtswesen|berichterstattung",
    re.IGNORECASE,
)
C_DAILY_RE = re.compile(
    r"tägl(\.|iche)\s+meldung|tagesbericht|tagesmeldung",
    re.IGNORECASE,
)
C_OTHER_RE = re.compile(
    r"kontrollergebnisse|fristaufschub|kein zugriff auf rbl|insa",
    re.IGNORECASE,
)

# Bucket B (Planned construction / timetable notices)
BUCKET_B_RE = re.compile(
    r"fahrgastinformation|bauarbeit|baumaßnahme|baufahrplan|fahrplanänderung|"
    r"ankündigung|vorschau",
    re.IGNORECASE,
)

TABULAR_EXTS = {".pkt", ".xlsx", ".xls", ".csv"}


def classify_msg(msg_path: Path) -> tuple[str, str, str]:
    """Return (folder_name ['A'|'B'|'C'], reason, subject)."""
    msg = extract_msg.openMsg(str(msg_path))
    try:
        subject = (msg.subject or "").strip()
        body = (msg.body or "")[:2000]
        att_exts = {
            Path(att.longFilename or att.shortFilename or "").suffix.lower()
            for att in (msg.attachments or [])
        }
    finally:
        msg.close()

    # 1. Check Bucket C (only if no live/planned guard matches)
    if not NEVER_C_RE.search(subject) and not NEVER_C_RE.search(body):
        if C_MONTHLY_RE.search(subject):
            return "C", "monatsbericht", subject
        if C_DAILY_RE.search(subject) and (att_exts & TABULAR_EXTS):
            return "C", "tagesmeldung_tabular", subject
        if C_OTHER_RE.search(subject):
            return "C", "admin_or_it", subject

    # 2. Check Bucket B (Planned works / passenger info)
    if BUCKET_B_RE.search(subject):
        return "B", "planned_keyword", subject

    # 3. Default to Bucket A (Live disruptions)
    return "A", "live_disruption", subject


def safe_copy(src: Path, dest_dir: Path) -> Path:
    """Copy src into dest_dir without overwriting existing files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / src.name
    if not target.exists():
        shutil.copy2(src, target)
        return target

    counter = 1
    while True:
        candidate = dest_dir / f"{src.stem}__{counter}{src.suffix}"
        if not candidate.exists():
            shutil.copy2(src, candidate)
            return candidate
        counter += 1


def main() -> None:
    files = sorted(SOURCE_DIR.rglob("*.msg"))
    counts = Counter()
    manifest = []

    for path in files:
        try:
            folder, reason, subject = classify_msg(path)
            copied_to = safe_copy(path, OUTPUT_DIR / folder)
            counts[folder] += 1
            manifest.append(
                {
                    "folder": folder,
                    "reason": reason,
                    "subject": subject,
                    "original_path": str(path),
                    "copied_path": str(copied_to),
                }
            )
        except Exception as exc:
            counts["ERROR"] += 1
            print(f"ERROR reading {path.name}: {exc}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["folder", "reason", "subject", "original_path", "copied_path"]
        )
        writer.writeheader()
        writer.writerows(manifest)

    print(f"Done! Copied {sum(counts[k] for k in ('A', 'B', 'C'))} of {len(files)} files:")
    for key in ("A", "B", "C", "ERROR"):
        if counts[key]:
            print(f"  Folder {key}: {counts[key]}")
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()