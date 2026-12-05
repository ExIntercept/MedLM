"""Who may do what. Roles come from configuration, never from the database,
so nobody can grant themselves one through the API."""
import os

from fastapi import Depends, HTTPException

from src import config
from src.auth.dependencies import get_current_user
from src.db.models import ApiUser


def admin_usernames() -> set:
    return set(config.ADMIN_USERNAMES)


def clinician_usernames() -> set:
    env = {u.strip() for u in os.environ.get("CLINICIAN_USERNAMES", "").split(",") if u.strip()}
    return set(config.CLINICIAN_USERNAMES) | env


def privileged_usernames() -> set:
    """Lower-cased names that carry admin or clinician rights. They cannot be
    claimed through public sign-up; create them with scripts/create_user.py."""
    return {u.lower() for u in admin_usernames() | clinician_usernames()}


def user_role(username: str) -> str:
    """admin (ADMIN_USERNAMES), clinician (CLINICIAN_USERNAMES) or patient (everyone else)."""
    if username in admin_usernames():
        return "admin"
    return "clinician" if username in clinician_usernames() else "patient"


def require_admin(current_user: ApiUser = Depends(get_current_user)) -> ApiUser:
    if user_role(current_user.username) != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return current_user


def require_clinician(current_user: ApiUser = Depends(get_current_user)) -> ApiUser:
    if user_role(current_user.username) == "patient":
        raise HTTPException(status_code=403, detail="Clinician access required.")
    return current_user
