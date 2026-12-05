"""The running health record: what a patient has told the assistant about themselves."""
import json
from typing import Optional

from sqlmodel import Session, select

from src.db.models import HealthRecord

_VISIT_ONLY_FIELDS = ("duration",)  # belongs to one consultation, not the long-term record


def _safe_record(raw: Optional[dict]) -> dict:
    """Known fields only, each passed through the input sanitizer before storage."""
    from src.records.health_record import clean_record
    from src.security.sanitize import sanitize_text

    out = clean_record(raw)
    return {k: (sanitize_text(v, 300).model_text if v else "") for k, v in out.items()}


def _load_health_record(db: Session, user_id: int) -> dict:
    row = db.exec(select(HealthRecord).where(HealthRecord.user_id == user_id)).first()
    return json.loads(row.profile) if row and row.profile else {}


def _store_health_record(db: Session, user_id: int, profile: dict) -> dict:
    from datetime import datetime, timezone

    record = {k: v for k, v in _safe_record(profile).items() if k not in _VISIT_ONLY_FIELDS}
    row = db.exec(select(HealthRecord).where(HealthRecord.user_id == user_id)).first()
    if row is None:
        row = HealthRecord(user_id=user_id)
    row.profile = json.dumps(record)
    row.updated_at = datetime.now(timezone.utc)
    db.add(row)
    db.commit()
    return record


