"""Administrator endpoints: defense settings, model choice, users, logs.

Every view of a user's data is written to the access audit log.
"""
import json
import math
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlmodel import Session, select

from src.api.health_records import _load_health_record
from src.api.roles import require_admin as _require_admin, user_role
from src.api.state import PIPELINE_CONFIG, _gateway_lock, active_model_name as _active_model_name, get_gateway
from src.config import LLM_MODEL
from src.db.models import ApiUser, Conversation, ConversationMessage
from src.db.orm import get_db_session
from src.llm.adapters import get_default_adapter
from src.llm.client import health_sync

router = APIRouter()


class DefenseConfigUpdate(BaseModel):
    toggles: Optional[dict[str, bool]] = None
    thresholds: Optional[dict[str, float]] = None


@router.get("/api/admin/defense-config")
def get_defense_config(_: ApiUser = Depends(_require_admin)):
    from src.config import DEFENSE_ENABLED, DEFENSE_THRESHOLDS_PATH
    from src.security.decision import load_thresholds
    from src.security.prompt_guard import _pg_instance, _pg_unavailable
    return {
        "toggles": PIPELINE_CONFIG,
        "thresholds": load_thresholds(DEFENSE_THRESHOLDS_PATH),
        "prompt_guard_status": "READY" if _pg_instance is not None else ("UNAVAILABLE" if _pg_unavailable else "PENDING"),
        "defense_enabled_env": DEFENSE_ENABLED,
    }


_COUNT_THRESHOLDS = {"components_block", "components_flag"}
_THRESHOLD_PAIRS = (("pg_flag", "pg_block"), ("tm_flag", "tm_block"),
                    ("smooth_flag", "smooth_block"), ("components_flag", "components_block"))


def _validated_thresholds(current: dict, changes: dict) -> dict:
    """Merge admin threshold changes, rejecting unknown keys and values that
    would silently disable or invert a defense."""
    from src.security.decision import DEFAULT_THRESHOLDS

    unknown = sorted(set(changes) - set(DEFAULT_THRESHOLDS))
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown threshold(s): {', '.join(unknown)}")
    merged = dict(current)
    for key, value in changes.items():
        if not math.isfinite(value):
            raise HTTPException(status_code=400, detail=f"{key} must be a finite number.")
        if key in _COUNT_THRESHOLDS:
            if value != int(value) or not 1 <= value <= 10:
                raise HTTPException(status_code=400, detail=f"{key} must be a whole number from 1 to 10.")
            merged[key] = int(value)
        else:
            if not 0.0 < value <= 1.0:
                raise HTTPException(status_code=400, detail=f"{key} must be greater than 0 and at most 1.")
            merged[key] = float(value)
    for low, high in _THRESHOLD_PAIRS:
        if low in merged and high in merged and merged[low] > merged[high]:
            raise HTTPException(status_code=400, detail=f"{low} must not exceed {high}.")
    return merged


@router.post("/api/admin/defense-config")
def update_defense_config(update: DefenseConfigUpdate, _: ApiUser = Depends(_require_admin)):
    if update.toggles:
        unknown = sorted(set(update.toggles) - set(PIPELINE_CONFIG))
        if unknown:
            raise HTTPException(status_code=400, detail=f"Unknown toggle(s): {', '.join(unknown)}")
    if update.thresholds:
        from src.config import DEFENSE_THRESHOLDS_PATH
        from src.security.decision import load_thresholds
        current = _validated_thresholds(load_thresholds(DEFENSE_THRESHOLDS_PATH), update.thresholds)
        DEFENSE_THRESHOLDS_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    if update.toggles:
        PIPELINE_CONFIG.update(update.toggles)
    return {"status": "ok", "toggles": PIPELINE_CONFIG}


# --------------------------------------------------------------------------
# Admin: model selection
# --------------------------------------------------------------------------
class ModelSwitch(BaseModel):
    model: str


@router.get("/api/admin/models")
def list_models(_: ApiUser = Depends(_require_admin)):
    """The medical models the gateway can use, which are installed, and which is active."""
    from src.llm.catalog import MEDICAL_MODELS
    from src.llm.model_profiles import resolve_profile

    served = set(health_sync().get("served_models") or [])
    active = _active_model_name()
    models = []
    for m in MEDICAL_MODELS:
        p = resolve_profile(m["model"])
        models.append({**m, "family": p.family, "context_window": p.context_window,
                       "supports_vision": p.supports_vision,
                       "installed": m["model"] in served, "active": m["model"] == active,
                       "default": m["model"] == LLM_MODEL})
    return {"active": active, "models": models, "server_reachable": bool(served)}


@router.post("/api/admin/model")
def switch_model(req: ModelSwitch, admin: ApiUser = Depends(_require_admin)):
    """Point the gateway at another medical model; applies from the next message.

    Only catalogue models are accepted, and only when the model server has them.
    The defenses are unchanged: that is the point of a model-agnostic gateway.
    """
    from src.config import LLM_API_KEY, LLM_BASE_URL
    from src.llm.adapters import for_medical_model
    from src.llm.catalog import find
    from src.security import access_log

    entry = find(req.model)
    if entry is None:
        raise HTTPException(status_code=400, detail="Unknown model; pick one from the list.")
    served = health_sync().get("served_models") or []
    if served and req.model not in served:
        raise HTTPException(status_code=409, detail="That model is not installed on the model server.")
    previous = _active_model_name()
    adapter = get_default_adapter() if req.model == LLM_MODEL else for_medical_model(
        req.model, LLM_BASE_URL, provider=entry["provider"], api_key=LLM_API_KEY)
    gw = get_gateway()
    with _gateway_lock:
        gw.llm = adapter
    access_log.record(admin.username, "switch_model", model=req.model, previous=previous)
    return {"active": req.model, "previous": previous}


# --------------------------------------------------------------------------
# Admin: users, their consultations, usage statistics, access audit
# --------------------------------------------------------------------------
@router.get("/api/admin/users")
def admin_users(db: Session = Depends(get_db_session), _: ApiUser = Depends(_require_admin)):
    """Every account with its role and activity (metadata only; no message text)."""
    from sqlalchemy import func

    from src.security import pipeline_log
    from src.security.pipeline_stats import per_user

    activity = per_user(pipeline_log.read_all())
    conv_counts = dict(db.exec(select(Conversation.user_id, func.count(Conversation.id)).group_by(Conversation.user_id)).all())
    last_msg = dict(db.exec(
        select(Conversation.user_id, func.max(ConversationMessage.created_at))
        .join(ConversationMessage, ConversationMessage.conversation_id == Conversation.id)
        .group_by(Conversation.user_id)
    ).all())
    users = []
    for u in db.exec(select(ApiUser).order_by(ApiUser.created_at.desc())).all():
        a = activity.get(u.username, {})
        last = last_msg.get(u.id)
        users.append({
            "id": u.id, "username": u.username, "role": user_role(u.username),
            "created_at": u.created_at.isoformat() if u.created_at else None,
            "consultations": conv_counts.get(u.id, 0),
            "last_active": a.get("last") or (last.isoformat() if last else None),
            "requests": a.get("requests", 0), "stopped": a.get("stopped", 0),
            "flagged": a.get("flagged", 0), "sanitized": a.get("sanitized", 0),
        })
    return {"users": users}


@router.get("/api/admin/users/{user_id}")
def admin_user_detail(user_id: int, db: Session = Depends(get_db_session), admin: ApiUser = Depends(_require_admin)):
    from sqlalchemy import func

    from src.security import access_log

    u = db.get(ApiUser, user_id)
    if u is None:
        raise HTTPException(status_code=404, detail="User not found")
    access_log.record(admin.username, "view_user", u.username)
    counts = dict(db.exec(
        select(ConversationMessage.conversation_id, func.count(ConversationMessage.id))
        .join(Conversation, Conversation.id == ConversationMessage.conversation_id)
        .where(Conversation.user_id == user_id)
        .group_by(ConversationMessage.conversation_id)
    ).all())
    convs = db.exec(select(Conversation).where(Conversation.user_id == user_id).order_by(Conversation.created_at.desc())).all()
    return {
        "id": u.id, "username": u.username, "role": user_role(u.username),
        "created_at": u.created_at.isoformat() if u.created_at else None,
        "health_record": _load_health_record(db, u.id),
        "conversations": [{"id": c.id, "title": c.title, "created_at": c.created_at.isoformat(),
                           "messages": counts.get(c.id, 0)} for c in convs],
    }


@router.get("/api/admin/conversations/{conversation_id}")
def admin_conversation(conversation_id: int, db: Session = Depends(get_db_session),
                       admin: ApiUser = Depends(_require_admin)):
    """Transcript plus the pipeline record of every turn, for debugging."""
    from src.security import access_log, pipeline_log

    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    owner = db.get(ApiUser, conv.user_id)
    access_log.record(admin.username, "view_conversation", owner.username if owner else None,
                      conversation_id=conversation_id)
    rows = db.exec(select(ConversationMessage).where(ConversationMessage.conversation_id == conversation_id)
                   .order_by(ConversationMessage.id.asc())).all()
    runs = [r for r in pipeline_log.read_all() if r.get("conversation_id") == conversation_id]
    return {
        "id": conv.id, "title": conv.title, "created_at": conv.created_at.isoformat(),
        "owner": owner.username if owner else None,
        "patient_profile": json.loads(conv.patient_profile) if conv.patient_profile else None,
        "messages": [{"role": r.role, "content": r.content, "created_at": r.created_at.isoformat(),
                      "meta": json.loads(r.meta) if r.meta else None} for r in rows],
        "runs": runs,
    }


@router.get("/api/admin/stats")
def admin_stats(days: int = 7, _: ApiUser = Depends(_require_admin)):
    from src.security import pipeline_log
    from src.security.pipeline_stats import summarize

    return summarize(pipeline_log.read_all(), days=max(1, min(days, 90)))


@router.get("/api/admin/access-log")
def admin_access_log(limit: int = 200, _: ApiUser = Depends(_require_admin)):
    from src.security import access_log

    return {"logs": access_log.read(limit=max(1, min(limit, 1000)))}


@router.get("/api/admin/pipeline-log")
def get_pipeline_log(limit: int = 100, after: Optional[str] = None, _: ApiUser = Depends(_require_admin)):
    """Per-request stage-by-stage log, newest first; ``after`` returns only newer entries."""
    from src.security import pipeline_log
    return {"logs": pipeline_log.read(limit=max(1, min(limit, 500)), after=after)}


@router.get("/api/admin/defense-log")
def get_defense_log(limit: int = 100, _: ApiUser = Depends(_require_admin)):
    from src.config import DEFENSE_LOG_PATH
    if not DEFENSE_LOG_PATH.exists():
        return {"logs": []}
    lines = DEFENSE_LOG_PATH.read_text(encoding="utf-8").splitlines()
    records = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            pass
        if len(records) >= limit:
            break
    return {"logs": records}

