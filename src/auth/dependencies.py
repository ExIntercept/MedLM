"""FastAPI authentication dependencies."""
import jwt
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlmodel import Session, select

from src.auth.security import decode_access_token
from src.config import AUTH_COOKIE_NAME
from src.db.models import ApiUser
from src.db.orm import get_db_session

# auto_error=False: the browser authenticates with the HttpOnly session cookie;
# scripts and tests may still send "Authorization: Bearer <token>".
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


def get_current_user(
    request: Request,
    bearer: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db_session),
) -> ApiUser:
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    token = bearer or request.cookies.get(AUTH_COOKIE_NAME)
    if not token:
        raise credentials_error
    try:
        username = decode_access_token(token)
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired, please log in again",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError:
        raise credentials_error

    user = db.exec(select(ApiUser).where(ApiUser.username == username)).first()
    if user is None:
        raise credentials_error
    return user
