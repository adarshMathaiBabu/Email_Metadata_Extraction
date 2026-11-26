"""Upload a .msg file and return the stored 3.0-de extraction envelope."""

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from nasa_disruptions.config import Settings
from nasa_disruptions.db.repositories import get_or_create_run
from nasa_disruptions.db.session import get_session
from nasa_disruptions.extraction.extractor import extract_and_persist_email
from nasa_disruptions.ingestion.attachment_parser import parse_email_attachments
from nasa_disruptions.ingestion.msg_reader import ingest_msg_file

app = FastAPI()


@app.get("/api/health")
def health() -> dict[str, str]:
    """Report that the process is up. This does not check the database."""
    return {"status": "ok"}


@app.post("/api/extract/msg")
def extract_msg(
    file: UploadFile = File(...),  # noqa: B008
    run_name: str = Query("api-live-v1"),
) -> dict:
    """Ingest one Outlook message and return its persisted extraction JSON."""
    filename = file.filename or ""
    if not filename.endswith(".msg"):
        raise HTTPException(status_code=400, detail="file must be a .msg upload")

    settings = Settings()
    safe_name = Path(filename).name
    with tempfile.TemporaryDirectory() as tmp:
        temp_msg_path = Path(tmp) / safe_name
        temp_msg_path.write_bytes(file.file.read())
        blob_dir = Path(settings.blob_storage_dir)
        with get_session() as session:
            run = get_or_create_run(
                session,
                run_name=run_name,
                model_name=settings.llm_model or None,
                prompt_version=settings.prompt_version,
                schema_version=settings.schema_version,
            )
            email = ingest_msg_file(session, temp_msg_path, blob_dir)
            parse_email_attachments(session, email.email_id, blob_dir)
            envelope = extract_and_persist_email(session, email, run, settings)

    if envelope is None:
        raise HTTPException(status_code=500, detail="extraction produced no envelope")
    return envelope.model_dump(mode="json")
