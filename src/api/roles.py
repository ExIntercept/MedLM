"""Who may do what. Roles come from configuration, never from the database,
so nobody can grant themselves one through the API."""
import os

from fastapi import Depends, HTTPException

from src import config
from src.auth.dependencies import get_current_user
from src.db.models import ApiUser


def _names(configured, env_var: str) -> set:
    env = {u.strip() for u in os.environ.get(env_var, "").split(",") if u.strip()}
    return {u.lower() for u in set(configured) | env}


def admin_usernames() -> set:
    """Lower-cased: usernames are compared without regard to case."""
    return _names(config.ADMIN_USERNAMES, "ADMIN_USERNAMES")


def clinician_usernames() -> set:
    return _names(config.CLINICIAN_USERNAMES, "CLINICIAN_USERNAMES")


def privileged_usernames() -> set:
    """Lower-cased names that carry admin or clinician rights. They cannot be
    claimed through public sign-up; create them with scripts/create_user.py."""
    return admin_usernames() | clinician_usernames()


def user_role(username: str) -> str:
    """admin (ADMIN_USERNAMES), clinician (CLINICIAN_USERNAMES) or patient (everyone else)."""
    name = (username or "").strip().lower()
    if name in admin_usernames():
        return "admin"
    return "clinician" if name in clinician_usernames() else "patient"


def require_admin(current_user: ApiUser = Depends(get_current_user)) -> ApiUser:
    if user_role(current_user.username) != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return current_user


def require_clinician(current_user: ApiUser = Depends(get_current_user)) -> ApiUser:
    if user_role(current_user.username) == "patient":
        raise HTTPException(status_code=403, detail="Clinician access required.")
    return current_user
