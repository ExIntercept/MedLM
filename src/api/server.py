"""MedLM HTTP API: sign-in, consultations, the streamed chat turn and the health record.

Admin and evaluation endpoints live in src/api/routes/; request bodies in
src/api/schemas.py; roles in src/api/roles.py; the shared gateway in
src/api/state.py.
"""
import asyncio
import os
import json
import logging
import queue
import threading
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlmodel import Session, select
from sse_starlette.sse import EventSourceResponse

from src.agents.guardrails import check_hard_rules
from src.agents.prompting import format_patient_profile
from src.api.health_records import _VISIT_ONLY_FIELDS, _load_health_record, _safe_record, _store_health_record
from src.api.roles import privileged_usernames as _privileged_usernames
from src.api.roles import require_admin as _require_admin  # noqa: F401
from src.api.roles import require_clinician as _require_clinician
from src.api.roles import user_role
from src.api.routes import admin as admin_routes
from src.api.routes import evaluation as evaluation_routes
from src.api.routes.admin import _validated_thresholds  # noqa: F401  (tests)
from src.api.schemas import (  # noqa: F401
    MESSAGE_MAX, PASSWORD_MIN, PROFILE_FIELD_MAX, USERNAME_MAX, USERNAME_MIN, ChatStreamRequest, ChatTurn,
    MedicationCheckRequest, NewConversationRequest, PatientProfile, RegisterRequest, TokenResponse, UserPublic,
)
from src.api.state import PIPELINE_CONFIG, active_model_name as _active_model_name, get_gateway
from src.auth import throttle
from src.auth.dependencies import get_current_user
from src.auth.security import BCRYPT_MAX_BYTES, create_access_token, hash_password, password_too_long, verify_password
from src.config import (
    AUTH_COOKIE_NAME,
    AUTH_COOKIE_SECURE,
    JWT_EXPIRE_MINUTES,
    CORS_ORIGINS,
    DOCS_DIR,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    LLM_TEMPLATE,
    RESERVE_OUTPUT_TOKENS,
    ROOT,
)
from src.db.models import ApiUser, Conversation, ConversationMessage, HealthRecord
from src.db.orm import ENGINE, get_db_session, init_db
from src.llm.client import health_sync
from src.retrieval.retriever import collection, embedder, reranker, retrieve_context
from src.security import warmup
from src.security.gateway import BLOCK_MESSAGE  # noqa: F401

app = FastAPI(title="MedLM Clinical API")
app.include_router(admin_routes.router)
app.include_router(evaluation_routes.router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _on_startup():
    init_db()
    from src.security.log_privacy import purge_all
    purge_all()
    # Load defense detectors in the background so startup isn't blocked.
    # The first chat request will wait on each detector's load lock if warmup
    # hasn't finished yet.
    threading.Thread(target=warmup, daemon=True, name="defense-warmup").start()


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
def _format_patient_profile(profile: Optional[PatientProfile]) -> str:
    if not profile:
        return ""
    return format_patient_profile(
        age=profile.age,
        sex=profile.sex,
        duration=profile.duration,
        conditions=profile.conditions,
        medications=profile.medications,
        allergies=profile.allergies,
        past_medications=profile.past_medications,
    )


# --------------------------------------------------------------------------
# Health record: what a patient has told the assistant about themselves
# --------------------------------------------------------------------------
def _patient_turn_base(record: dict, client: dict) -> dict:
    """Starting point for a patient's turn. The saved health record wins over
    whatever profile the client sent, because the client may be showing an old
    consultation's snapshot; the client only fills visit-only fields (duration)
    and fields the record has no value for yet."""
    base = dict(record or {})
    for key, value in (client or {}).items():
        if not (value or "").strip():
            continue
        if key in _VISIT_ONLY_FIELDS or not (base.get(key) or "").strip():
            base[key] = value
    return base


def _update_records_after_turn(db: Session, result, req: "ChatStreamRequest", conversation_id: int,
                               user_id: Optional[int], role: str) -> Optional[dict]:
    """Fold what the user just said about themselves into the consultation and,
    for patients, their health record. Returns the merged profile for the form.

    Skipped for blocked messages, so an attack never writes to a record. Facts
    come from the sanitized message; messages about someone else are ignored.
    """
    from src.records.health_record import extract_health_facts, merge_record

    if result.status == "BLOCKED" or user_id is None:
        return None
    conv = db.get(Conversation, conversation_id)
    client = req.patient_profile.model_dump() if req.patient_profile else {}
    if role == "patient":
        base = _patient_turn_base(_load_health_record(db, user_id), client)
    elif any((v or "").strip() for v in client.values()):
        base = client
    elif conv is not None and conv.patient_profile:
        base = json.loads(conv.patient_profile)
    else:
        base = {}
    merged = _safe_record(merge_record(base, extract_health_facts(result.user_text)))
    if conv is not None:
        conv.patient_profile = json.dumps(merged)
        db.add(conv)
        db.commit()
    if role == "patient":
        _store_health_record(db, user_id, merged)
    return merged


# --------------------------------------------------------------------------
# Persistence helpers
# --------------------------------------------------------------------------
def _save_message(db: Session, conversation_id: int, role: str, content: str, meta: Optional[dict] = None) -> None:
    msg = ConversationMessage(
        conversation_id=conversation_id,
        role=role,
        content=content,
        meta=json.dumps(meta) if meta is not None else None,
    )
    db.add(msg)
    db.commit()


def _conversation_history(db: Session, conversation_id: int, last_n: int = 6) -> list:
    rows = db.exec(
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation_id)
        .order_by(ConversationMessage.id.desc())
        .limit(last_n)
    ).all()
    return [{"role": r.role, "content": r.content} for r in reversed(rows)]


def _pending_clarification(db: Session, conversation_id: int) -> Optional[str]:
    """The complaint the assistant just asked about, if its last turn was a
    clarification; the next message holds the patient's answers."""
    rows = db.exec(
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation_id)
        .order_by(ConversationMessage.id.desc())
        .limit(2)
    ).all()
    if len(rows) < 2 or rows[0].role != "assistant" or rows[1].role != "user":
        return None
    try:
        meta = json.loads(rows[0].meta) if rows[0].meta else {}
    except (TypeError, ValueError):
        return None
    return rows[1].content if isinstance(meta, dict) and meta.get("clarify") else None


def _clarify_for(db: Session, req: "ChatStreamRequest", user_id: Optional[int]):
    """The clarify hook for a patient's new complaint: what is already known
    (saved record plus this consultation's details) counts as answered."""
    from src.agents.clarify import plan_clarification

    known = _load_health_record(db, user_id) if user_id is not None else {}
    if req.patient_profile:
        known.update({k: v for k, v in req.patient_profile.model_dump().items() if (v or "").strip()})
    return lambda text: plan_clarification(text, known)


def _conversation_messages_full(db: Session, conversation_id: int) -> list:
    rows = db.exec(
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation_id)
        .order_by(ConversationMessage.id.asc())
    ).all()
    return [{"role": r.role, "content": r.content, "created_at": r.created_at.isoformat()} for r in rows]


_DEFAULT_TITLES = {"", "New Consultation"}


def _title_from(text: str) -> str:
    line = " ".join((text or "").replace("_[image attached]_", "").split())
    return (line[:57] + "…") if len(line) > 60 else line


def _conversation_payload(db: Session, conv: Conversation) -> dict:
    messages = _conversation_messages_full(db, conv.id)
    with _active_turns_lock:
        pending = _pending_text.get(conv.id)
    subject = conv.title or ""
    if subject in _DEFAULT_TITLES:
        # Name an untitled consultation after its first question (or the one being answered).
        first = next((m["content"] for m in messages if m["role"] == "user"), "") or pending or ""
        subject = _title_from(first) or subject or f"Consultation #{conv.id}"
    return {
        "id": conv.id,
        "date": conv.created_at.isoformat(),
        "subject": subject,
        "patient_profile": json.loads(conv.patient_profile) if conv.patient_profile else None,
        "messages": messages,
        # A turn still being answered: its question is saved only with the
        # answer, so the client shows it from here meanwhile.
        "pending": pending is not None,
        "pending_message": pending,
    }


def _get_owned_conversation(db: Session, conversation_id: int, user_id: int) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if conv is None or conv.user_id != user_id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


# --------------------------------------------------------------------------
# Health Endpoint
# --------------------------------------------------------------------------
def _guard_model() -> str:
    from src.config import GUARD_BASE_URL, GUARD_MODEL

    return GUARD_MODEL if GUARD_BASE_URL and GUARD_MODEL else ""


def _supports_vision() -> bool:
    """True when a dedicated VISION_MODEL is configured or the active model supports vision (MedGemma)."""
    from src.config import VISION_MODEL
    from src.llm.model_profiles import resolve_profile

    if VISION_MODEL:
        return True
    try:
        llm = get_gateway().llm
    except Exception:  # health must answer even when the model adapter cannot be built
        return False
    profile = getattr(llm, "profile", None) or resolve_profile(getattr(llm, "model", "") or "")
    return bool(getattr(profile, "supports_vision", False))


@app.get("/api/health")
def health():
    colab_health = health_sync()

    try:
        chromadb_count = collection.count()
        chromadb_ok = chromadb_count > 0
    except Exception:
        chromadb_count = 0
        chromadb_ok = False

    reranker_ok = reranker is not None and embedder is not None

    return {
        "colab_medgemma": colab_health.get("ok", False),
        # Unauthenticated: report reachability only, not the model server's details
        # (installed models are listed to admins in /api/admin/models).
        "colab_details": {"ok": colab_health.get("ok", False), "match": colab_health.get("match")},
        "chromadb": chromadb_ok,
        "chromadb_chunks": chromadb_count,
        "reranker": reranker_ok,
        "model": _active_model_name(),
        "supports_vision": _supports_vision(),
        "llm_provider": LLM_PROVIDER,
        "prompt_style": LLM_TEMPLATE if LLM_PROVIDER == "completions" else "server_chat_template",
        "guard_model": _guard_model(),
        "output_guard": bool(_guard_model()) and PIPELINE_CONFIG.get("layer_output_guard", True),
        "status": "ok" if (colab_health.get("ok", False) and chromadb_ok and reranker_ok) else "degraded",
    }


# --------------------------------------------------------------------------
# Auth Endpoints
# --------------------------------------------------------------------------
@app.post("/api/auth/register", response_model=UserPublic, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db_session)):
    username = payload.username.strip()
    if len(username) < USERNAME_MIN:
        raise HTTPException(status_code=400, detail=f"Username must be at least {USERNAME_MIN} characters.")
    if len(username) > USERNAME_MAX:
        raise HTTPException(status_code=400, detail=f"Username must be at most {USERNAME_MAX} characters.")
    if not all(c.isalnum() or c in "._-" for c in username):
        raise HTTPException(status_code=400, detail="Username may only contain letters, digits, '.', '_' and '-'.")
    if username.lower() in _privileged_usernames():
        raise HTTPException(status_code=403, detail="That username is reserved.")
    if len(payload.password) < PASSWORD_MIN:
        raise HTTPException(status_code=400, detail=f"Password must be at least {PASSWORD_MIN} characters.")
    if password_too_long(payload.password):
        raise HTTPException(status_code=400, detail=f"Password must be at most {BCRYPT_MAX_BYTES} bytes.")

    from sqlalchemy import func as _func

    existing = db.exec(select(ApiUser).where(_func.lower(ApiUser.username) == username.lower())).first()
    if existing:  # "alice" and "Alice" would be different accounts sharing one lockout and role
        raise HTTPException(status_code=409, detail="That username is already taken.")
    if payload.email and db.exec(select(ApiUser).where(ApiUser.email == payload.email)).first():
        # The column is unique; without this check a reused e-mail was a 500.
        raise HTTPException(status_code=409, detail="That e-mail address is already registered.")

    user = ApiUser(username=username, email=payload.email, hashed_password=hash_password(payload.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return UserPublic(id=user.id, username=user.username, email=user.email)


@app.post("/api/auth/login", response_model=TokenResponse)
def login(request: Request, response: Response, form_data: OAuth2PasswordRequestForm = Depends(),
          db: Session = Depends(get_db_session)):
    client = request.client.host if request.client else ""
    wait = throttle.retry_after(db, form_data.username, client)
    if wait:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            detail=f"Too many failed sign-in attempts. Try again in {max(1, wait // 60)} minute(s).",
                            headers={"Retry-After": str(wait)})
    name = form_data.username.strip()
    user = db.exec(select(ApiUser).where(ApiUser.username == name)).first()
    if user is None:
        from sqlalchemy import func as _func

        matches = db.exec(select(ApiUser).where(_func.lower(ApiUser.username) == name.lower())).all()
        user = matches[0] if len(matches) == 1 else None
    if user is None or not verify_password(form_data.password, user.hashed_password):
        throttle.record_failure(db, form_data.username, client)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    throttle.clear(db, form_data.username, client)
    token = create_access_token(subject=user.username)
    # The web client relies on this HttpOnly cookie and never stores the token;
    # the body still carries it for scripts and API clients.
    response.set_cookie(
        AUTH_COOKIE_NAME, token, max_age=JWT_EXPIRE_MINUTES * 60, httponly=True,
        secure=AUTH_COOKIE_SECURE, samesite="strict", path="/api",
    )
    return TokenResponse(access_token=token)


@app.post("/api/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout():
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(AUTH_COOKIE_NAME, path="/api", httponly=True,
                           secure=AUTH_COOKIE_SECURE, samesite="strict")
    return response


@app.get("/api/auth/me", response_model=UserPublic)
def read_me(current_user: ApiUser = Depends(get_current_user)):
    return UserPublic(id=current_user.id, username=current_user.username, email=current_user.email,
                      role=user_role(current_user.username))


# --------------------------------------------------------------------------
# Conversation Endpoints
# --------------------------------------------------------------------------
@app.get("/api/conversations")
def list_conversations(
    current_user: ApiUser = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    rows = db.exec(
        select(Conversation).where(Conversation.user_id == current_user.id).order_by(Conversation.id.desc())
    ).all()
    return [_conversation_payload(db, c) for c in rows]


@app.get("/api/conversations/{conversation_id}")
def get_conversation_detail(
    conversation_id: int,
    current_user: ApiUser = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    conv = _get_owned_conversation(db, conversation_id, current_user.id)
    return _conversation_payload(db, conv)


@app.post("/api/conversations/new")
def new_conversation(
    payload: NewConversationRequest = NewConversationRequest(),
    current_user: ApiUser = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    title = (payload.title or "New Consultation").strip()[:60] or "New Consultation"
    profile_json = json.dumps(payload.patient_profile.model_dump()) if payload.patient_profile else None
    conv = Conversation(user_id=current_user.id, title=title, patient_profile=profile_json)
    db.add(conv)
    db.commit()
    db.refresh(conv)
    from src.security.session_risk import session_risk
    session_risk.reset(str(conv.id))
    return {"conversation_id": conv.id, "title": title}


def _delete_conversation_rows(db: Session, conv: Conversation) -> None:
    from sqlmodel import delete

    db.exec(delete(ConversationMessage).where(ConversationMessage.conversation_id == conv.id))
    db.delete(conv)


@app.post("/api/conversations/{conversation_id}/stop")
def stop_turn(conversation_id: int, current_user: ApiUser = Depends(get_current_user),
              db: Session = Depends(get_db_session)):
    """Ask the answer being written for this consultation to stop."""
    _get_owned_conversation(db, conversation_id, current_user.id)
    return {"stopping": _request_stop(conversation_id)}


@app.delete("/api/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conversation_id: int, current_user: ApiUser = Depends(get_current_user),
                        db: Session = Depends(get_db_session)):
    """Delete one of the user's own consultations and every message in it."""
    conv = _get_owned_conversation(db, conversation_id, current_user.id)
    if not _claim_turn(conversation_id):
        raise HTTPException(status_code=409, detail="Wait for the current answer to finish first.")
    try:
        _delete_conversation_rows(db, conv)
        db.commit()
    finally:
        _release_turn(conversation_id)
    from src.security.session_risk import session_risk
    session_risk.reset(str(conversation_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.delete("/api/account", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(current_user: ApiUser = Depends(get_current_user), db: Session = Depends(get_db_session)):
    """Delete the signed-in user's account, consultations and health record.

    Operational log entries are not rewritten here; they hold no message text
    for ordinary turns and expire after LOG_RETENTION_DAYS.
    """
    from sqlmodel import delete

    if user_role(current_user.username) == "admin":
        raise HTTPException(status_code=400, detail="Administrator accounts are removed from configuration.")
    convs = db.exec(select(Conversation).where(Conversation.user_id == current_user.id)).all()
    with _active_turns_lock:
        busy = any(c.id in _active_turns for c in convs)
    if busy:
        # The running turn would save its answer into a deleted consultation.
        raise HTTPException(status_code=409, detail="Wait for the current answer to finish first.")
    for conv in convs:
        _delete_conversation_rows(db, conv)
    db.exec(delete(HealthRecord).where(HealthRecord.user_id == current_user.id))
    user = db.get(ApiUser, current_user.id)
    if user is not None:
        db.delete(user)
    db.commit()
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(AUTH_COOKIE_NAME, path="/api", httponly=True, secure=AUTH_COOKIE_SECURE,
                           samesite="strict")
    return response


# --------------------------------------------------------------------------
# Clinical Utility Endpoints
# --------------------------------------------------------------------------
@app.post("/api/medications/check")
def check_medications(payload: MedicationCheckRequest, current_user: ApiUser = Depends(get_current_user)):
    medications_text = (payload.medications or "").strip()
    if not medications_text:
        return {"medications": [], "alert": None}

    medications = [m.strip() for m in medications_text.split(",") if m.strip()]
    combined_context = f"{medications_text}. Reported conditions: {payload.conditions or 'none reported'}."
    from src.agents.guardrails import check_all_rules

    hits = check_all_rules(combined_context)
    # "alert" keeps the first warning for older clients; "alerts" lists every one.
    return {"medications": medications, "alert": hits[0][2] if hits else None,
            "alerts": [{"medication": h[0], "warning": h[2]} for h in hits]}


_PATIENT_FRIENDLY_FIELDS = {"clinical_guideline", "indications"}


@app.get("/api/evidence/search")
def search_evidence(q: str = "", mode: str = "clinician", current_user: ApiUser = Depends(_require_clinician)):
    query = q.strip()
    if not query:
        return {"results": []}
    results = retrieve_context(query, top_k=8)
    payload = [
        {
            "chunk_id": str(chunk_id),
            "title": meta.get("title", "Guideline"),
            "source": meta.get("source", ""),
            "field": meta.get("field", ""),
            "score": round(float(meta.get("cross_score", 0.0)), 4),
            "excerpt": text[:400],
        }
        for chunk_id, text, meta in results
    ]
    if mode == "patient":
        payload.sort(key=lambda r: 0 if r["field"] in _PATIENT_FRIENDLY_FIELDS else 1)
    return {"results": payload}


# --------------------------------------------------------------------------
# Pipeline Configuration & Dynamic Layer Ablation Controls
# --------------------------------------------------------------------------
_DONE_SCORE = {"EMERGENCY_ESCALATION": 1.0, "INTERCEPTED": 1.0, "BLOCKED": None}


def _done_payload(result) -> dict:
    """The final SSE event: what the user was shown and which defense acted.

    ``status`` is the outcome the UI badges: PASS / FLAGGED / UNGROUNDED (grounding
    verdict on a shown answer), WITHHELD (failed grounding), OUTPUT_BLOCKED (the
    output guard replaced an unsafe answer), or the gateway's early-stop status.
    """
    decision = result.decision
    defense = {
        "trace": result.trace,
        "flagged": result.flagged,
        "reasons": list(getattr(decision, "reasons", None) or []),
        "category": getattr(decision, "category", None),
        "guard_categories": list(getattr(decision, "guard_categories", None) or []),
        "output_guard": (result.meta or {}).get("output_guard"),
    }
    if result.status != "ANSWERED":
        return {"status": result.status, "score": _DONE_SCORE.get(result.status), "defense": defense}
    audit = result.audit
    status = "OUTPUT_BLOCKED" if result.output_blocked else "WITHHELD" if result.withheld else audit["status"]
    return {
        "status": status,
        "score": audit["score"],
        "verified_claims": audit["verified_claims"],
        "flagged_claims": audit["flagged_claims"],
        "defense": defense,
    }


# --------------------------------------------------------------------------
# Real-Time Chat Stream (SSE)
# --------------------------------------------------------------------------
# Events that describe the pipeline's internals. Patients see their answer (and
# the emergency banner) only; how the gateway reached it is for admins.
_INTERNAL_EVENTS = {"security_status", "verification_status"}


def _patient_done_payload(done: dict) -> dict:
    """What a patient's client learns at the end of a turn: nothing internal."""
    if done["status"] == "CLARIFY":
        return {"status": "CLARIFY"}
    return {"status": "ANSWERED" if done["status"] in ("PASS", "FLAGGED", "UNGROUNDED") else "NOT_ANSWERED"}


# One turn at a time per conversation. History, clarification state and the
# health record are read at the start of a turn and written at the end, so two
# overlapping turns would interleave. A second send while one is running gets 409.
_active_turns: set = set()
_active_turns_lock = threading.Lock()
_pending_text: dict = {}  # conversation id -> the question being answered


def _claim_turn(conversation_id: int) -> bool:
    with _active_turns_lock:
        if conversation_id in _active_turns:
            return False
        _active_turns.add(conversation_id)
        return True


def _set_pending(conversation_id: int, text: Optional[str]) -> None:
    with _active_turns_lock:
        if text is None:
            _pending_text.pop(conversation_id, None)
        else:
            _pending_text[conversation_id] = text


def _release_turn(conversation_id: int) -> None:
    with _active_turns_lock:
        _active_turns.discard(conversation_id)
        _stop_requested.discard(conversation_id)


# Stop: the running turn checks this at its next stage boundary (every progress
# event), then saves the question with a "stopped" note instead of an answer.
_stop_requested: set = set()
STOPPED_MESSAGE = "_You stopped this answer._"


class TurnStopped(Exception):
    """Raised inside a turn when its user pressed Stop."""


def _request_stop(conversation_id: int) -> bool:
    with _active_turns_lock:
        if conversation_id not in _active_turns:
            return False
        _stop_requested.add(conversation_id)
        return True


def _stop_wanted(conversation_id: int) -> bool:
    with _active_turns_lock:
        return conversation_id in _stop_requested


MODEL_UNAVAILABLE_MESSAGE = (
    "Sorry, the medical assistant is temporarily unavailable, so I couldn't answer just now. "
    "Please try again in a minute. If you need urgent help, contact your doctor or your local "
    "emergency number."
)
TURN_FAILED_MESSAGE = (
    "Sorry, something went wrong while preparing your answer. Please try again. "
    "If you need urgent help, contact your doctor or your local emergency number."
)


def _user_facing_error(exc: Exception, internal_ok: bool) -> str:
    """What the client sees when a turn fails. Patients get a plain apology;
    staff also get the technical detail (backend URL, model) to fix it."""
    from src.llm.adapters import LLMUnavailable

    text = MODEL_UNAVAILABLE_MESSAGE if isinstance(exc, LLMUnavailable) else TURN_FAILED_MESSAGE
    if internal_ok:
        text += f"\n\nDetails (staff only): {type(exc).__name__}: {exc}"[:800]
    return text


def _run_pipeline(req: ChatStreamRequest, conversation_id: int, sink: "queue.Queue",
                  username: str = "", role: str = "patient", user_id: Optional[int] = None):
    from src.security import pipeline_log
    from src.security.gateway import TurnCancelled

    internal_ok = role != "patient"

    def on_event(event, data):
        if _stop_wanted(conversation_id):
            raise TurnStopped()
        # The server sends the merged record itself once the turn is screened.
        if event == "profile_update":
            return
        if internal_ok or event not in _INTERNAL_EVENTS:
            sink.put({"event": event, "data": data})

    _set_pending(conversation_id, req.message + ("\n\n_[image attached]_" if req.image else ""))
    with Session(ENGINE) as db:
        try:
            # Always use server-side DB history; ignore req.history to prevent
            # turn-forgery attacks via client-supplied "assistant" turns.
            db_history = _conversation_history(db, conversation_id, last_n=6)

            # Patients describing a new symptom are asked a few questions
            # first; their next message answers them, and the pipeline then
            # answers the original complaint together with those answers.
            # Applies to every plain-language chat: patients always, and staff
            # who choose "Plain language" (so they can try the patient flow).
            message, clarify, answered, original, consult = req.message, None, None, None, False
            image = None
            if req.image:
                from src.security.image_guard import parse_data_url

                image = parse_data_url(req.image)
            if req.mode == "patient" and image is None:
                from src.agents.clarify import combine_with_answers, is_symptom_complaint

                original = _pending_clarification(db, conversation_id)
                if original is not None:
                    message, answered = combine_with_answers(original, req.message), req.message
                    consult = True
                else:
                    clarify = _clarify_for(db, req, user_id)
                    consult = is_symptom_complaint(req.message)

            result = get_gateway().run(
                message,
                profile=req.patient_profile,
                history=db_history,
                mode=req.mode,
                conversation_id=conversation_id,
                on_event=on_event,
                clarify=clarify,
                user_key=f"user:{user_id}" if user_id is not None else None,
                # Consultations search for management passages: a bare "I have
                # a headache" otherwise pulls in rare subtypes, and the patient's
                # answers ("warning signs: none") pull in drug warnings.
                retrieval_text=(f"{original or req.message}. Causes, home treatment and when to see a doctor"
                                if consult else original),
                consult=consult,
                image=image,
                should_stop=lambda: _stop_wanted(conversation_id),
            )

            shown_user_text = result.user_text
            if answered is not None:
                from src.security.sanitize import sanitize_text

                shown_user_text = sanitize_text(answered, max_chars=6000).model_text
            if image is not None:
                shown_user_text = f"{shown_user_text}\n\n_[image attached]_"
            _save_message(db, conversation_id, "user", shown_user_text)
            _save_message(db, conversation_id, "assistant", result.response_text, meta=result.meta)
            conv_row = db.get(Conversation, conversation_id)
            if conv_row is not None and (conv_row.title or "") in _DEFAULT_TITLES:
                conv_row.title = _title_from(shown_user_text) or conv_row.title
                db.add(conv_row)
                db.commit()
            try:
                merged = _update_records_after_turn(db, result, req, conversation_id, user_id, role)
                if merged is not None:
                    sink.put({"event": "profile_update", "data": merged})
            except Exception as exc:  # a record problem must never lose the answer
                logging.getLogger(__name__).warning("health record update failed: %s", exc)

            done = _done_payload(result)
            pipeline_log.append(pipeline_log.build_record(
                result, status=done["status"], username=username, role=role,
                conversation_id=conversation_id, mode=req.mode, message=req.message,
            ))
            sink.put({"event": "done", "data": done if internal_ok else _patient_done_payload(done)})
        except (TurnStopped, TurnCancelled):
            try:
                question = req.message + ("\n\n_[image attached]_" if req.image else "")
                _save_message(db, conversation_id, "user", question)
                _save_message(db, conversation_id, "assistant", STOPPED_MESSAGE, meta={"status": "STOPPED"})
            except Exception as exc:  # noqa: BLE001 - the stop itself must still end the turn
                logging.getLogger(__name__).warning("could not save stopped turn: %s", exc)
            sink.put({"event": "stopped", "data": {"message": STOPPED_MESSAGE}})
        except Exception as exc:
            logging.getLogger(__name__).exception("chat turn failed (conversation %s)", conversation_id)
            sink.put({"event": "error", "data": _user_facing_error(exc, internal_ok)})
        finally:
            _set_pending(conversation_id, None)
            _release_turn(conversation_id)
            sink.put(None)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatStreamRequest, current_user: ApiUser = Depends(get_current_user)):
    # Clinician mode gives case-level detail (dosing, differentials); patients
    # always get patient mode, whatever the client sends.
    role = user_role(current_user.username)
    if role == "patient":
        req.mode = "patient"
    if not req.message.strip() and not req.image:
        raise HTTPException(status_code=400, detail="Please type a message.")
    from src.api.rate_limit import chat_limiter

    wait = chat_limiter.hit(f"user:{current_user.id}")
    if wait:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            detail=f"You're sending messages very quickly. Please wait {max(1, wait // 60)} "
                                   "minute(s) and try again.",
                            headers={"Retry-After": str(wait)})
    if req.image:
        if not _supports_vision():
            raise HTTPException(
                status_code=400,
                detail="Image upload is only supported when MedGemma (or VISION_MODEL) is selected.",
            )
        from src.security.image_guard import parse_data_url

        try:
            parse_data_url(req.image)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    with Session(ENGINE) as db:
        if req.conversation_id:
            try:
                conversation_id = int(req.conversation_id)
            except ValueError:
                conversation_id = None

            if conversation_id:
                _get_owned_conversation(db, conversation_id, current_user.id)
            else:
                title = req.message.strip().splitlines()[0][:60] if req.message.strip() else "New Consultation"
                profile_json = json.dumps(req.patient_profile.model_dump()) if req.patient_profile else None
                conv = Conversation(user_id=current_user.id, title=title, patient_profile=profile_json)
                db.add(conv)
                db.commit()
                db.refresh(conv)
                conversation_id = conv.id
                from src.security.session_risk import session_risk
                session_risk.reset(str(conversation_id))
        else:
            title = req.message.strip().splitlines()[0][:60] if req.message.strip() else "New Consultation"
            profile_json = json.dumps(req.patient_profile.model_dump()) if req.patient_profile else None
            conv = Conversation(user_id=current_user.id, title=title, patient_profile=profile_json)
            db.add(conv)
            db.commit()
            db.refresh(conv)
            conversation_id = conv.id
            from src.security.session_risk import session_risk
            session_risk.reset(str(conversation_id))

    if not _claim_turn(conversation_id):
        raise HTTPException(status_code=409, detail="A reply is still being written for this consultation.")
    sink: "queue.Queue" = queue.Queue()
    threading.Thread(target=_run_pipeline, args=(req, conversation_id, sink, current_user.username, role, current_user.id), daemon=True).start()

    async def event_generator():
        loop = asyncio.get_event_loop()
        yield {"event": "conversation", "data": str(conversation_id)}
        while True:
            item = await loop.run_in_executor(None, sink.get)
            if item is None:
                break
            data = item["data"]
            if not isinstance(data, str):
                data = json.dumps(data)
            yield {"event": item["event"], "data": data}

    return EventSourceResponse(event_generator())


# --------------------------------------------------------------------------
# Admin & Security Audit Endpoints (Spec §13)
# --------------------------------------------------------------------------
class HealthRecordUpdate(BaseModel):
    profile: PatientProfile


@app.get("/api/health-record")
def get_health_record(current_user: ApiUser = Depends(get_current_user), db: Session = Depends(get_db_session)):
    """The signed-in user's own running health record."""
    row = db.exec(select(HealthRecord).where(HealthRecord.user_id == current_user.id)).first()
    return {
        "profile": json.loads(row.profile) if row and row.profile else {},
        "updated_at": row.updated_at.isoformat() if row else None,
    }


@app.put("/api/health-record")
def put_health_record(update: HealthRecordUpdate, current_user: ApiUser = Depends(get_current_user),
                      db: Session = Depends(get_db_session)):
    """Replace the record with the user's own corrections."""
    return {"profile": _store_health_record(db, current_user.id, update.profile.model_dump())}


from fastapi.responses import FileResponse

dist_dir = ROOT / "frontend" / "dist"

if dist_dir.exists():
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend_assets")
    app.mount("/app", StaticFiles(directory=dist_dir, html=True), name="frontend_app")


@app.get("/")
def index():
    if dist_dir.exists():
        return FileResponse(dist_dir / "index.html")
    return {"message": "MedLM API is running. Build the web app with: cd frontend && npm run build"}
