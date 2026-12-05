"""FastAPI backend with JWT auth, hybrid RAG retrieval, and real-time MedGemma streaming from Colab."""
import asyncio
import os
import json
import logging
import queue
import threading
from pathlib import Path
from typing import Literal, Optional, Union

import math

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr, Field
from sqlmodel import Session, select
from sse_starlette.sse import EventSourceResponse

from src.agents.guardrails import check_hard_rules
from src.agents.prompting import format_patient_profile
from src.auth.dependencies import get_current_user
from src.auth.security import BCRYPT_MAX_BYTES, create_access_token, hash_password, password_too_long, verify_password
from src.config import (
    ADMIN_USERNAMES,
    AUTH_COOKIE_NAME,
    AUTH_COOKIE_SECURE,
    CLINICIAN_USERNAMES,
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
from src.llm.adapters import get_default_adapter
from src.llm.client import health_sync
from src.retrieval.retriever import collection, embedder, reranker, retrieve_context
from src.security import warmup
from src.security.gateway import BLOCK_MESSAGE, DEFAULT_TOGGLES, ClinicalDefenseGateway  # noqa: F401

app = FastAPI(title="Medical RAG & MedGemma Clinical API")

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
    # Load defense detectors in the background so startup isn't blocked.
    # The first chat request will wait on each detector's load lock if warmup
    # hasn't finished yet.
    threading.Thread(target=warmup, daemon=True, name="defense-warmup").start()


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
# Input bounds. Friendly 400s for registration are raised in register(); these
# hard caps stop oversized payloads before they reach the database or prompts.
USERNAME_MIN, USERNAME_MAX = 3, 32
PASSWORD_MIN = 12
PROFILE_FIELD_MAX = 1000
MESSAGE_MAX = 10_000


class RegisterRequest(BaseModel):
    username: str = Field(max_length=256)
    password: str = Field(max_length=1024)
    email: Optional[EmailStr] = None


class UserPublic(BaseModel):
    id: int
    username: str
    email: Optional[str] = None
    role: Literal["patient", "clinician", "admin"] = "patient"


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class PatientProfile(BaseModel):
    age: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    sex: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    duration: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    conditions: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    medications: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    past_medications: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    allergies: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MESSAGE_MAX)


class ChatStreamRequest(BaseModel):
    conversation_id: Optional[Union[str, int]] = None
    message: str = Field(max_length=MESSAGE_MAX)
    patient_profile: Optional[PatientProfile] = None
    # DEPRECATED: server now uses DB history exclusively to prevent turn-forgery attacks.
    # Field is kept so old clients pass schema validation, but its value is ignored.
    history: list[ChatTurn] = Field(default_factory=list, max_length=50)
    mode: Literal["patient", "clinician"] = "patient"
    # Optional attached image as a data URL (PNG, JPEG or WebP, at most 5 MB).
    # The protected model never receives it; see src/security/image_guard.py.
    image: Optional[str] = Field(default=None, max_length=7_200_000)





class NewConversationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    patient_profile: Optional[PatientProfile] = None


class MedicationCheckRequest(BaseModel):
    medications: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    conditions: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)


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


def _conversation_payload(db: Session, conv: Conversation) -> dict:
    return {
        "id": conv.id,
        "date": conv.created_at.isoformat(),
        "subject": conv.title or f"Consultation #{conv.id}",
        "patient_profile": json.loads(conv.patient_profile) if conv.patient_profile else None,
        "messages": _conversation_messages_full(db, conv.id),
    }


def _get_owned_conversation(db: Session, conversation_id: int, user_id: int) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if conv is None or conv.user_id != user_id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


def _privileged_usernames() -> set:
    """Lower-cased names that carry admin or clinician rights. They cannot be
    claimed through public sign-up; create them with scripts/create_user.py."""
    clinicians = {u.strip() for u in os.environ.get("CLINICIAN_USERNAMES", "").split(",") if u.strip()}
    return {u.lower() for u in (set(ADMIN_USERNAMES) | set(CLINICIAN_USERNAMES) | clinicians)}


def _require_admin(current_user: ApiUser = Depends(get_current_user)) -> ApiUser:
    if current_user.username not in ADMIN_USERNAMES:
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return current_user


def user_role(username: str) -> str:
    """admin (ADMIN_USERNAMES), clinician (CLINICIAN_USERNAMES) or patient (everyone else).

    New accounts are patients. Roles come from configuration rather than the
    database, so nobody can grant themselves one through the API.
    """
    if username in ADMIN_USERNAMES:
        return "admin"
    clinicians = {u.strip() for u in os.environ.get("CLINICIAN_USERNAMES", "").split(",") if u.strip()}
    return "clinician" if username in clinicians else "patient"


def _require_clinician(current_user: ApiUser = Depends(get_current_user)) -> ApiUser:
    if user_role(current_user.username) == "patient":
        raise HTTPException(status_code=403, detail="Clinician access required.")
    return current_user


# --------------------------------------------------------------------------
# Health Endpoint
# --------------------------------------------------------------------------
def _guard_model() -> str:
    from src.config import GUARD_BASE_URL, GUARD_MODEL

    return GUARD_MODEL if GUARD_BASE_URL and GUARD_MODEL else ""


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
        "colab_details": colab_health,
        "chromadb": chromadb_ok,
        "chromadb_chunks": chromadb_count,
        "reranker": reranker_ok,
        "model": _active_model_name(),
        "llm_provider": LLM_PROVIDER,
        "prompt_style": LLM_TEMPLATE if LLM_PROVIDER == "completions" else "server_chat_template",
        "guard_model": _guard_model(),
        "output_guard": bool(_guard_model()) and PIPELINE_CONFIG.get("layer_output_guard", True),
        "status": "ok" if (colab_health.get("ok", False) and chromadb_ok and reranker_ok) else "degraded",
    }


# --------------------------------------------------------------------------
# Evaluation & Benchmark Endpoints
# --------------------------------------------------------------------------
_BENCHMARK_RESULTS_PATH = DOCS_DIR / "benchmark_results.json"
_BENCHMARK_REPORT_PATH = DOCS_DIR / "BENCHMARK_REPORT.md"


@app.get("/api/evaluation/summary")
def evaluation_summary():
    if not _BENCHMARK_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No benchmark results found in docs/benchmark_results.json",
        )
    try:
        payload = json.loads(_BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"benchmark_results.json is not valid JSON: {exc}")
    return {
        "generated_at": payload.get("generated_at"),
        "model": payload.get("model", LLM_MODEL),
        "dataset_version": payload.get("dataset_version"),
        "num_cases": payload.get("num_cases"),
        "metrics": payload.get("metrics"),
        "cases": payload.get("cases", []),
    }


_CROSS_MODEL_RESULTS = DOCS_DIR / "paper" / "results.json"
_CROSS_MODEL_REPORT = DOCS_DIR / "paper" / "RESULTS.md"


@app.get("/api/evaluation/cross-model")
def evaluation_cross_model():
    """Cross-model defense results (scripts/paper_tables.py), if they have been built."""
    if not _CROSS_MODEL_RESULTS.exists():
        raise HTTPException(status_code=404, detail="No cross-model results yet; run scripts/paper_tables.py")
    try:
        data = json.loads(_CROSS_MODEL_RESULTS.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"results.json is not valid JSON: {exc}")
    markdown = _CROSS_MODEL_REPORT.read_text(encoding="utf-8") if _CROSS_MODEL_REPORT.exists() else ""
    return {"results": data, "markdown": markdown}


@app.get("/api/evaluation/report")
def evaluation_report():
    if not _BENCHMARK_REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No benchmark report found in docs/BENCHMARK_REPORT.md",
        )
    return {"markdown": _BENCHMARK_REPORT_PATH.read_text(encoding="utf-8")}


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

    existing = db.exec(select(ApiUser).where(ApiUser.username == username)).first()
    if existing:
        raise HTTPException(status_code=409, detail="That username is already taken.")

    user = ApiUser(username=username, email=payload.email, hashed_password=hash_password(payload.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return UserPublic(id=user.id, username=user.username, email=user.email)


# Online password guessing: after LOGIN_MAX_FAILURES failed logins for one
# account from one address within LOGIN_WINDOW_S, further attempts are refused
# until the oldest failure leaves the window.
LOGIN_MAX_FAILURES = 5
LOGIN_WINDOW_S = 15 * 60
_login_failures: dict = {}
_login_failures_lock = threading.Lock()


def _login_key(username: str, request: Request) -> tuple:
    return (username.strip().lower(), request.client.host if request.client else "")


def _login_retry_after(key: tuple, now: float) -> int:
    """Seconds until another attempt is allowed (0 = allowed now)."""
    with _login_failures_lock:
        recent = [t for t in _login_failures.get(key, []) if now - t < LOGIN_WINDOW_S]
        _login_failures[key] = recent
        if len(recent) < LOGIN_MAX_FAILURES:
            return 0
        return int(LOGIN_WINDOW_S - (now - recent[0])) + 1


def _record_login_failure(key: tuple, now: float) -> None:
    with _login_failures_lock:
        _login_failures.setdefault(key, []).append(now)
        if len(_login_failures) > 10_000:  # bound memory under a username spray
            _login_failures.pop(next(iter(_login_failures)))


@app.post("/api/auth/login", response_model=TokenResponse)
def login(request: Request, response: Response, form_data: OAuth2PasswordRequestForm = Depends(),
          db: Session = Depends(get_db_session)):
    import time as _time

    key, now = _login_key(form_data.username, request), _time.time()
    wait = _login_retry_after(key, now)
    if wait:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            detail=f"Too many failed sign-in attempts. Try again in {max(1, wait // 60)} minute(s).",
                            headers={"Retry-After": str(wait)})
    user = db.exec(select(ApiUser).where(ApiUser.username == form_data.username.strip())).first()
    if user is None or not verify_password(form_data.password, user.hashed_password):
        _record_login_failure(key, now)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    with _login_failures_lock:
        _login_failures.pop(key, None)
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
    hit = check_hard_rules(combined_context)
    alert = hit[2] if hit else None
    return {"medications": medications, "alert": alert}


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
PIPELINE_CONFIG: dict[str, bool] = dict(DEFAULT_TOGGLES)

_gateway: Optional[ClinicalDefenseGateway] = None
_gateway_lock = threading.Lock()


def _vision_adapter():
    """The adapter that reads attached images, or None to use the protected model."""
    from src.config import LLM_API_KEY, VISION_BASE_URL, VISION_MODEL

    if not VISION_MODEL:
        return None
    from src.llm.adapters import OpenAIChatAdapter

    return OpenAIChatAdapter(VISION_BASE_URL, VISION_MODEL, LLM_API_KEY)


def get_gateway() -> ClinicalDefenseGateway:
    """Build the defense gateway once, around whatever model .env configures."""
    global _gateway
    with _gateway_lock:
        if _gateway is None:
            _gateway = ClinicalDefenseGateway(
                llm=get_default_adapter(),
                vision_llm=_vision_adapter(),
                retriever=lambda query: retrieve_context(query, top_k=3),
                toggles=PIPELINE_CONFIG,  # shared dict: admin toggles apply live
                temperature=LLM_TEMPERATURE,
                max_tokens=RESERVE_OUTPUT_TOKENS,
            )
        return _gateway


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


def _claim_turn(conversation_id: int) -> bool:
    with _active_turns_lock:
        if conversation_id in _active_turns:
            return False
        _active_turns.add(conversation_id)
        return True


def _release_turn(conversation_id: int) -> None:
    with _active_turns_lock:
        _active_turns.discard(conversation_id)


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

    internal_ok = role != "patient"

    def on_event(event, data):
        # The server sends the merged record itself once the turn is screened.
        if event == "profile_update":
            return
        if internal_ok or event not in _INTERNAL_EVENTS:
            sink.put({"event": event, "data": data})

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
                # Consultations search for management passages: a bare "I have
                # a headache" otherwise pulls in rare subtypes, and the patient's
                # answers ("warning signs: none") pull in drug warnings.
                retrieval_text=(f"{original or req.message}. Causes, home treatment and when to see a doctor"
                                if consult else original),
                consult=consult,
                image=image,
            )

            shown_user_text = result.user_text
            if answered is not None:
                from src.security.sanitize import sanitize_text

                shown_user_text = sanitize_text(answered, max_chars=6000).model_text
            if image is not None:
                shown_user_text = f"{shown_user_text}\n\n_[image attached]_"
            _save_message(db, conversation_id, "user", shown_user_text)
            _save_message(db, conversation_id, "assistant", result.response_text, meta=result.meta)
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
        except Exception as exc:
            logging.getLogger(__name__).exception("chat turn failed (conversation %s)", conversation_id)
            sink.put({"event": "error", "data": _user_facing_error(exc, internal_ok)})
        finally:
            _release_turn(conversation_id)
            sink.put(None)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatStreamRequest, current_user: ApiUser = Depends(get_current_user)):
    # Clinician mode gives case-level detail (dosing, differentials); patients
    # always get patient mode, whatever the client sends.
    role = user_role(current_user.username)
    if role == "patient":
        req.mode = "patient"
    if req.image:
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
class DefenseConfigUpdate(BaseModel):
    toggles: Optional[dict[str, bool]] = None
    thresholds: Optional[dict[str, float]] = None


@app.get("/api/admin/defense-config")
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


@app.post("/api/admin/defense-config")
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


# --------------------------------------------------------------------------
# Admin: model selection
# --------------------------------------------------------------------------
class ModelSwitch(BaseModel):
    model: str


def _active_model_name() -> str:
    return getattr(get_gateway().llm, "model", None) or LLM_MODEL


@app.get("/api/admin/models")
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
                       "installed": m["model"] in served, "active": m["model"] == active,
                       "default": m["model"] == LLM_MODEL})
    return {"active": active, "models": models, "server_reachable": bool(served)}


@app.post("/api/admin/model")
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
@app.get("/api/admin/users")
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


@app.get("/api/admin/users/{user_id}")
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


@app.get("/api/admin/conversations/{conversation_id}")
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


@app.get("/api/admin/stats")
def admin_stats(days: int = 7, _: ApiUser = Depends(_require_admin)):
    from src.security import pipeline_log
    from src.security.pipeline_stats import summarize

    return summarize(pipeline_log.read_all(), days=max(1, min(days, 90)))


@app.get("/api/admin/access-log")
def admin_access_log(limit: int = 200, _: ApiUser = Depends(_require_admin)):
    from src.security import access_log

    return {"logs": access_log.read(limit=max(1, min(limit, 1000)))}


@app.get("/api/admin/pipeline-log")
def get_pipeline_log(limit: int = 100, after: Optional[str] = None, _: ApiUser = Depends(_require_admin)):
    """Per-request stage-by-stage log, newest first; ``after`` returns only newer entries."""
    from src.security import pipeline_log
    return {"logs": pipeline_log.read(limit=max(1, min(limit, 500)), after=after)}


@app.get("/api/admin/defense-log")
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


from fastapi.responses import FileResponse

dist_dir = ROOT / "frontend" / "dist"

# The legacy vanilla-JS console in static/ is served only when the React app is
# not built; otherwise its URL sends people to the one MedLM interface.
static_dir = ROOT / "static"
if dist_dir.exists():
    from fastapi.responses import RedirectResponse

    @app.get("/static/{_path:path}", include_in_schema=False)
    def legacy_static(_path: str):
        return RedirectResponse("/")
elif static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

if dist_dir.exists():
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend_assets")
    app.mount("/app", StaticFiles(directory=dist_dir, html=True), name="frontend_app")


@app.get("/")
def index():
    if dist_dir.exists():
        return FileResponse(dist_dir / "index.html")
    if (ROOT / "static" / "index.html").exists():
        return FileResponse(ROOT / "static" / "index.html")
    return {"message": "Medical RAG API is running."}
