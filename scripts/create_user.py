"""Create (or reset the password of) an account from the command line.

Public sign-up refuses the names listed in ADMIN_USERNAMES and
CLINICIAN_USERNAMES, so privileged accounts are created here, by someone with
access to the server:

    python scripts/create_user.py admin
    python scripts/create_user.py dr_rao --reset

The password is read from a prompt (or MEDLM_NEW_PASSWORD for automation).
"""
import argparse
import getpass
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sqlmodel import Session, select  # noqa: E402

from src.auth.security import BCRYPT_MAX_BYTES, hash_password, password_too_long  # noqa: E402
from src.db.models import ApiUser  # noqa: E402
from src.db.orm import ENGINE, init_db  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("username")
    parser.add_argument("--email", default=None)
    parser.add_argument("--reset", action="store_true", help="set a new password if the user already exists")
    args = parser.parse_args()

    username = args.username.strip()
    password = os.environ.get("MEDLM_NEW_PASSWORD") or getpass.getpass(f"Password for {username}: ")
    if len(password) < 12:
        print("Password must be at least 12 characters.", file=sys.stderr)
        return 1
    if password_too_long(password):
        print(f"Password must be at most {BCRYPT_MAX_BYTES} bytes.", file=sys.stderr)
        return 1

    init_db()
    with Session(ENGINE) as db:
        user = db.exec(select(ApiUser).where(ApiUser.username == username)).first()
        if user is not None and not args.reset:
            print(f"{username} already exists; pass --reset to change its password.", file=sys.stderr)
            return 1
        if user is None:
            user = ApiUser(username=username, email=args.email, hashed_password=hash_password(password))
        else:
            user.hashed_password = hash_password(password)
        db.add(user)
        db.commit()
    print(f"Saved account {username}. Its role comes from ADMIN_USERNAMES / CLINICIAN_USERNAMES in .env.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
