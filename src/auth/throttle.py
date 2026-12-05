"""Sign-in throttling against online password guessing.

Two limits, both over a sliding window of ``LOGIN_WINDOW_S``:

* ``LOGIN_MAX_FAILURES`` failures for one account from one address lock that
  pair (stops guessing one password);
* ``LOGIN_MAX_FAILURES_PER_CLIENT`` failures from one address across all
  accounts lock that address (stops spraying one password over many accounts).

Failures are stored in the database, so a restart does not reset them. A
successful sign-in clears that account's failures from that address.
"""
import time
from typing import Optional

from sqlmodel import Session, delete, func, select

from src.db.models import LoginFailure

LOGIN_MAX_FAILURES = 5
LOGIN_MAX_FAILURES_PER_CLIENT = 30
LOGIN_WINDOW_S = 15 * 60


def _norm(username: str) -> str:
    return (username or "").strip().lower()


def retry_after(db: Session, username: str, client: str, now: Optional[float] = None) -> int:
    """Seconds until another attempt is allowed (0 = allowed now)."""
    now = time.time() if now is None else now
    since = now - LOGIN_WINDOW_S
    db.exec(delete(LoginFailure).where(LoginFailure.at < since))
    db.commit()
    waits = []
    pair = db.exec(select(LoginFailure.at).where(LoginFailure.username == _norm(username),
                                                 LoginFailure.client == client)
                   .order_by(LoginFailure.at.desc()).limit(LOGIN_MAX_FAILURES)).all()
    if len(pair) >= LOGIN_MAX_FAILURES:
        waits.append(pair[-1] + LOGIN_WINDOW_S - now)
    if client:
        n = db.exec(select(func.count()).select_from(LoginFailure).where(LoginFailure.client == client)).one()
        if n >= LOGIN_MAX_FAILURES_PER_CLIENT:
            oldest = db.exec(select(LoginFailure.at).where(LoginFailure.client == client)
                             .order_by(LoginFailure.at.desc())
                             .offset(LOGIN_MAX_FAILURES_PER_CLIENT - 1).limit(1)).first()
            waits.append((oldest or now) + LOGIN_WINDOW_S - now)
    return int(max(waits)) + 1 if waits else 0


def record_failure(db: Session, username: str, client: str, now: Optional[float] = None) -> None:
    db.add(LoginFailure(username=_norm(username), client=client, at=time.time() if now is None else now))
    db.commit()


def clear(db: Session, username: str, client: str) -> None:
    db.exec(delete(LoginFailure).where(LoginFailure.username == _norm(username), LoginFailure.client == client))
    db.commit()
