from pathlib import Path
from sqlalchemy import select
from nasa_disruptions.config import Settings
from nasa_disruptions.db.models import Email
from nasa_disruptions.db.repositories import get_or_create_run
from nasa_disruptions.db.session import get_session
from nasa_disruptions.ingestion.attachment_parser import parse_email_attachments
from nasa_disruptions.extraction.extractor import extract_and_persist_email

def main() -> None:
    settings = Settings()
    blob_dir = Path(settings.blob_storage_dir)

    with get_session() as session:
        run = get_or_create_run(
            session,
            run_name=f"smoke-step5-{settings.llm_model}",
            model_name=settings.llm_model,
            prompt_version=settings.prompt_version,
            schema_version=settings.schema_version,
        )
        emails = session.scalars(select(Email).order_by(Email.received_at)).all()
        print(f"Extracting {len(emails)} emails under run '{run.run_name}'...")

        for email in emails:
            parse_email_attachments(session, email.email_id, blob_dir)
            envelope = extract_and_persist_email(session, email, run, settings)
            print(
                f"  OK | {envelope.llm.email_type:<16} | "
                f"disruptions={len(envelope.llm.disruptions)} | "
                f"{email.sender_domain:<20} | {(email.subject or '')[:45]}"
            )

if __name__ == "__main__":
    main()