from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select

from app.core.config import get_settings, parse_rate
from app.core.deps import DB, CurrentUser, is_admin
from app.core.ratelimit import rate_limit
from app.core.security import create_access_token, hash_password, verify_password
from app.models import User, UserPreferences
from app.schemas import LoginIn, RegisterIn, TokenOut, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])
_limit = rate_limit("auth", *parse_rate(get_settings().auth_rate_limit))
# Computed once so failed logins for unknown emails take as long as wrong passwords.
_DUMMY_HASH = hash_password("timing-equaliser-1")


def user_out(user: User) -> UserOut:
    out = UserOut.model_validate(user)
    out.is_admin = is_admin(user)
    return out


@router.post("/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(_limit)])
def register(body: RegisterIn, db: DB) -> TokenOut:
    email = body.email.lower()
    if db.scalar(select(func.count()).select_from(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    user = User(email=email, display_name=body.display_name, password_hash=hash_password(body.password))
    user.preferences = UserPreferences(data={})
    db.add(user)
    db.commit()
    return TokenOut(access_token=create_access_token(user.id), user=user_out(user))


@router.post("/login", response_model=TokenOut, dependencies=[Depends(_limit)])
def login(body: LoginIn, db: DB) -> TokenOut:
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if user is None:
        verify_password(body.password, _DUMMY_HASH)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    if not verify_password(body.password, user.password_hash) or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    return TokenOut(access_token=create_access_token(user.id), user=user_out(user))


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> UserOut:
    return user_out(user)


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(user: CurrentUser, db: DB) -> None:
    """Delete the account with its preferences, rooms, call history and captions.
    (Dataset samples are kept: they belong to the consenting participant's pseudonym, not the account.)"""
    db.delete(user)
    db.commit()
