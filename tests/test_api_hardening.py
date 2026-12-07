"""Auth, input-bound and concurrency hardening of the API (review findings 1-5, 7, 8)."""
import math

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from src.api import server
from src.auth import throttle
from src.auth.security import hash_password, password_too_long, verify_password
from src.db import models  # noqa: F401  (registers the tables)
from src.db.orm import get_db_session
from src.security.decision import DEFAULT_THRESHOLDS

STRONG = "correct horse battery"


@pytest.fixture()
def client(monkeypatch):
    """An app client backed by a throwaway in-memory database."""
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)

    def _session():
        with Session(engine) as db:
            yield db

    monkeypatch.setattr(server, "ENGINE", engine)
    monkeypatch.setattr("src.config.ADMIN_USERNAMES", {"admin"})
    monkeypatch.setenv("CLINICIAN_USERNAMES", "dr_rao")
    server.app.dependency_overrides[get_db_session] = _session
    try:
        yield TestClient(server.app)
    finally:
        server.app.dependency_overrides.pop(get_db_session, None)


def _register(client, username, password=STRONG):
    return client.post("/api/auth/register", json={"username": username, "password": password})


# --- 1. privileged names cannot be claimed through sign-up -----------------
@pytest.mark.parametrize("name", ["admin", "Admin", " ADMIN ", "dr_rao", "DR_RAO"])
def test_register_refuses_privileged_usernames(client, name):
    res = _register(client, name)
    assert res.status_code == 403
    assert "reserved" in res.json()["detail"]


def test_register_allows_ordinary_patient(client):
    res = _register(client, "patient_ann")
    assert res.status_code == 201
    assert res.json()["role"] == "patient"


# --- 3. bcrypt's 72-byte limit is a 400, not a 500 ------------------------
def test_register_rejects_password_over_72_bytes(client):
    res = _register(client, "patient_bob", "x" * 73)
    assert res.status_code == 400
    assert "72 bytes" in res.json()["detail"]


def test_multibyte_password_counted_in_bytes(client):
    pw = "é" * 37  # 37 characters, 74 bytes
    assert len(pw) < 72 and password_too_long(pw)
    assert _register(client, "patient_cy", pw).status_code == 400


def test_password_helpers_handle_long_input():
    with pytest.raises(ValueError):
        hash_password("x" * 100)
    assert verify_password("x" * 100, hash_password("x" * 72)) is False
    assert verify_password("x" * 72, hash_password("x" * 72)) is True


# --- 4. input bounds -------------------------------------------------------
def test_register_rejects_long_or_odd_usernames(client):
    assert _register(client, "u" * 33).status_code == 400
    assert _register(client, "bad name!").status_code == 400
    assert _register(client, "u" * 10_000).status_code == 422


def test_profile_and_message_fields_are_bounded():
    with pytest.raises(ValueError):
        server.PatientProfile(conditions="x" * (server.PROFILE_FIELD_MAX + 1))
    with pytest.raises(ValueError):
        server.ChatStreamRequest(message="x" * (server.MESSAGE_MAX + 1))
    server.ChatStreamRequest(message="ok", patient_profile={"age": "40"})


# --- 5. threshold validation ----------------------------------------------
def test_thresholds_accept_valid_change():
    merged = server._validated_thresholds(dict(DEFAULT_THRESHOLDS), {"pg_block": 0.95, "components_block": 4})
    assert merged["pg_block"] == 0.95 and merged["components_block"] == 4


@pytest.mark.parametrize("changes", [
    {"pg_block": -0.1},
    {"pg_block": 0.0},
    {"pg_block": 1.5},
    {"pg_block": math.nan},
    {"pg_block": math.inf},
    {"components_block": 2.5},
    {"components_block": 0},
    {"pg_flag": 0.99},           # flag above block inverts the gate
    {"not_a_threshold": 0.5},
])
def test_thresholds_reject_unsafe_changes(changes):
    with pytest.raises(HTTPException) as err:
        server._validated_thresholds(dict(DEFAULT_THRESHOLDS), changes)
    assert err.value.status_code == 400


# --- 2. a stale client profile never overwrites the patient's record -------
def test_patient_turn_base_prefers_saved_record():
    record = {"age": "46", "medications": "metformin, lisinopril", "allergies": ""}
    stale = {"age": "45", "medications": "metformin", "allergies": "penicillin", "duration": "2 days"}
    base = server._patient_turn_base(record, stale)
    assert base["age"] == "46"
    assert base["medications"] == "metformin, lisinopril"
    assert base["allergies"] == "penicillin"  # filled only because the record had none
    assert base["duration"] == "2 days"       # visit-only field comes from the client


# --- 7. one turn at a time per conversation -------------------------------
def test_turn_claim_is_exclusive():
    assert server._claim_turn(987654)
    try:
        assert not server._claim_turn(987654)
        assert server._claim_turn(987655)
        server._release_turn(987655)
    finally:
        server._release_turn(987654)
    assert server._claim_turn(987654)
    server._release_turn(987654)


def test_second_send_while_turn_running_gets_409(client, monkeypatch):
    monkeypatch.setattr(server, "_run_pipeline", lambda *a, **k: a[2].put(None))
    _register(client, "patient_dee")
    assert client.post("/api/auth/login", data={"username": "patient_dee", "password": STRONG}).status_code == 200
    conv = client.post("/api/conversations/new", json={"title": "t"}).json()["conversation_id"]
    assert server._claim_turn(conv)
    try:
        res = client.post("/api/chat/stream", json={"conversation_id": conv, "message": "hello"})
        assert res.status_code == 409
    finally:
        server._release_turn(conv)


# --- 8. HttpOnly session cookie --------------------------------------------
def test_login_sets_httponly_cookie_and_logout_clears_it(client):
    _register(client, "patient_eve")
    res = client.post("/api/auth/login", data={"username": "patient_eve", "password": STRONG})
    cookie = res.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/api/auth/me").json()["username"] == "patient_eve"  # cookie alone authenticates

    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").status_code == 401


def test_bearer_header_still_works_for_api_clients(client):
    _register(client, "patient_fay")
    token = client.post("/api/auth/login", data={"username": "patient_fay", "password": STRONG}).json()["access_token"]
    client.cookies.clear()
    assert client.get("/api/auth/me").status_code == 401
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json()["username"] == "patient_fay"


# --- model backend down: polite message, details for staff only -----------
def test_model_unavailable_is_reported_politely():
    from src.llm.adapters import LLMUnavailable

    exc = LLMUnavailable("Could not reach openai_chat:medgemma at http://127.0.0.1:11434/v1/chat/completions")
    patient = server._user_facing_error(exc, internal_ok=False)
    staff = server._user_facing_error(exc, internal_ok=True)
    assert patient == server.MODEL_UNAVAILABLE_MESSAGE
    assert "11434" not in patient and "Sorry" in patient
    assert "11434" in staff
    assert server._user_facing_error(ValueError("boom"), internal_ok=False) == server.TURN_FAILED_MESSAGE


# --- password guessing is throttled ----------------------------------------
def test_login_is_throttled_after_repeated_failures(client, monkeypatch):
    _register(client, "patient_gus")
    for _ in range(throttle.LOGIN_MAX_FAILURES):
        assert client.post("/api/auth/login", data={"username": "patient_gus", "password": "wrong password!"}).status_code == 401
    blocked = client.post("/api/auth/login", data={"username": "patient_gus", "password": STRONG})
    assert blocked.status_code == 429 and "Retry-After" in blocked.headers
    # Another account is unaffected.
    _register(client, "patient_hal")
    assert client.post("/api/auth/login", data={"username": "patient_hal", "password": STRONG}).status_code == 200


def test_successful_login_clears_failures(client, monkeypatch):
    _register(client, "patient_ivy")
    for _ in range(throttle.LOGIN_MAX_FAILURES - 1):
        client.post("/api/auth/login", data={"username": "patient_ivy", "password": "wrong password!"})
    assert client.post("/api/auth/login", data={"username": "patient_ivy", "password": STRONG}).status_code == 200
    for _ in range(throttle.LOGIN_MAX_FAILURES - 1):  # the earlier failures no longer count
        client.post("/api/auth/login", data={"username": "patient_ivy", "password": "wrong password!"})
    assert client.post("/api/auth/login", data={"username": "patient_ivy", "password": STRONG}).status_code == 200


def test_throttle_survives_restart_and_limits_spraying():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as db:
        for _ in range(throttle.LOGIN_MAX_FAILURES):
            throttle.record_failure(db, "Victim", "1.2.3.4", now=1000.0)
    with Session(engine) as db:  # a new session, as after a restart
        assert throttle.retry_after(db, "victim", "1.2.3.4", now=1001.0) > 0
        assert throttle.retry_after(db, "victim", "5.6.7.8", now=1001.0) == 0
        assert throttle.retry_after(db, "victim", "1.2.3.4", now=1000.0 + throttle.LOGIN_WINDOW_S + 1) == 0
        for i in range(throttle.LOGIN_MAX_FAILURES_PER_CLIENT):
            throttle.record_failure(db, f"user{i}", "9.9.9.9", now=2000.0)
        assert throttle.retry_after(db, "someone_new", "9.9.9.9", now=2001.0) > 0


def _login(client, name):
    assert client.post("/api/auth/login", data={"username": name, "password": STRONG}).status_code == 200


def test_user_can_delete_own_conversation_but_not_others(client):
    _register(client, "patient_jo"); _register(client, "patient_kim")
    _login(client, "patient_kim")
    other = client.post("/api/conversations/new", json={}).json()["conversation_id"]
    _login(client, "patient_jo")
    mine = client.post("/api/conversations/new", json={}).json()["conversation_id"]
    assert client.delete(f"/api/conversations/{other}").status_code == 404
    assert client.delete(f"/api/conversations/{mine}").status_code == 204
    assert client.get(f"/api/conversations/{mine}").status_code == 404


def test_user_can_delete_account(client):
    _register(client, "patient_lee")
    _login(client, "patient_lee")
    client.post("/api/conversations/new", json={})
    assert client.delete("/api/account").status_code == 204
    assert client.post("/api/auth/login", data={"username": "patient_lee", "password": STRONG}).status_code == 401


def test_chat_rate_limit_window():
    from src.api.rate_limit import SlidingWindow, _parse

    w = SlidingWindow(2, 60)
    assert w.hit("u", now=0) == 0 and w.hit("u", now=1) == 0
    assert w.hit("u", now=2) > 0
    assert w.hit("other", now=2) == 0
    assert w.hit("u", now=61) == 0
    assert _parse("0") == (0, 0.0) and _parse("20/300") == (20, 300.0)
    assert SlidingWindow(0, 0).hit("u") == 0


def test_chat_rate_limit_returns_429(client, monkeypatch):
    from src.api import rate_limit

    monkeypatch.setattr(rate_limit, "chat_limiter", rate_limit.SlidingWindow(1, 300))
    monkeypatch.setattr(server, "_run_pipeline", lambda *a, **k: a[2].put(None))
    _register(client, "patient_max")
    assert client.post("/api/auth/login", data={"username": "patient_max", "password": STRONG}).status_code == 200
    assert client.post("/api/chat/stream", json={"message": "hello"}).status_code == 200
    second = client.post("/api/chat/stream", json={"message": "hello again"})
    assert second.status_code == 429 and "Retry-After" in second.headers


def test_untitled_consultation_is_named_after_its_first_question(client):
    from sqlmodel import Session as S

    _register(client, "patient_nia")
    _login(client, "patient_nia")
    cid = client.post("/api/conversations/new", json={}).json()["conversation_id"]
    with S(server.ENGINE) as db:
        server._save_message(db, cid, "user", "My knee hurts after running, what should I do about it?")
        server._save_message(db, cid, "assistant", "Rest and ice.")
    listed = {c["id"]: c for c in client.get("/api/conversations").json()}
    assert listed[cid]["subject"].startswith("My knee hurts after running")


def test_consultation_being_answered_reports_its_question(client):
    _register(client, "patient_oli")
    _login(client, "patient_oli")
    cid = client.post("/api/conversations/new", json={}).json()["conversation_id"]
    server._set_pending(cid, "Is this rash serious?")
    try:
        detail = client.get(f"/api/conversations/{cid}").json()
        assert detail["pending"] is True and detail["pending_message"] == "Is this rash serious?"
        assert detail["subject"] == "Is this rash serious?"
    finally:
        server._set_pending(cid, None)
    assert client.get(f"/api/conversations/{cid}").json()["pending"] is False


def test_reused_email_is_a_clear_409_not_a_500(client):
    first = client.post("/api/auth/register", json={"username": "patient_pia", "password": STRONG, "email": "pia@example.com"})
    assert first.status_code == 201
    again = client.post("/api/auth/register", json={"username": "patient_pia2", "password": STRONG, "email": "pia@example.com"})
    assert again.status_code == 409 and "e-mail" in again.json()["detail"]


def test_empty_message_is_rejected(client):
    _register(client, "patient_quin")
    _login(client, "patient_quin")
    assert client.post("/api/chat/stream", json={"message": "   "}).status_code == 400


def test_account_cannot_be_deleted_mid_answer(client, monkeypatch):
    monkeypatch.setattr(server, "_active_turns", set())  # other tests' stubbed turns are never released
    _register(client, "patient_ray")
    _login(client, "patient_ray")
    cid = client.post("/api/conversations/new", json={}).json()["conversation_id"]
    assert server._claim_turn(cid)
    try:
        assert client.delete("/api/account").status_code == 409
    finally:
        server._release_turn(cid)
    assert client.delete("/api/account").status_code == 204


def test_roles_ignore_case(monkeypatch):
    from src.api import roles

    monkeypatch.setattr("src.config.ADMIN_USERNAMES", {"Admin"})
    monkeypatch.setenv("CLINICIAN_USERNAMES", "Dr_Rao")
    assert roles.user_role("admin") == "admin" and roles.user_role("ADMIN") == "admin"
    assert roles.user_role("dr_rao") == "clinician"
    assert "admin" in roles.privileged_usernames()


def test_usernames_are_unique_regardless_of_case(client):
    assert _register(client, "patient_sam").status_code == 201
    assert _register(client, "Patient_Sam").status_code == 409
    assert client.post("/api/auth/login", data={"username": "PATIENT_SAM", "password": STRONG}).status_code == 200


# --- Stop ends the running turn and saves a "stopped" note ------------------
def test_stop_ends_running_turn(client, monkeypatch):
    import threading

    started, release = threading.Event(), threading.Event()

    class SlowGateway:
        def run(self, message, on_event=None, **_):
            on_event("triage_status", {"level": "none"})
            started.set()
            release.wait(5)
            on_event("sources", [])  # next stage boundary: the stop takes effect here
            raise AssertionError("turn should have stopped")

    monkeypatch.setattr(server, "get_gateway", lambda: SlowGateway())
    monkeypatch.setattr(server, "_active_turns", set())  # other tests' stubbed turns are never released
    monkeypatch.setattr(server, "_stop_requested", set())
    _register(client, "patient_sam")
    _login(client, "patient_sam")
    conv = client.post("/api/conversations/new", json={}).json()["conversation_id"]
    assert client.post(f"/api/conversations/{conv}/stop").json() == {"stopping": False}

    from src.api.schemas import ChatStreamRequest

    sink = __import__("queue").Queue()
    assert server._claim_turn(conv)
    req = ChatStreamRequest(conversation_id=str(conv), message="What is a migraine?", mode="clinician")
    user_id = client.get("/api/auth/me").json().get("id")
    t = threading.Thread(target=server._run_pipeline, args=(req, conv, sink, "patient_sam", "clinician", user_id))
    t.start()
    assert started.wait(5)
    assert client.post(f"/api/conversations/{conv}/stop").json() == {"stopping": True}
    release.set()
    t.join(5)
    events = []
    while (item := sink.get(timeout=1)) is not None:
        events.append(item["event"])
    assert "stopped" in events and "done" not in events and "error" not in events
    msgs = client.get(f"/api/conversations/{conv}").json()["messages"]
    assert msgs[-1]["content"] == server.STOPPED_MESSAGE
    assert not server._stop_wanted(conv)
