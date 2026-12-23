"""Password hashing (bcrypt) and JWT helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
import jwt

from .config import get_settings

BCRYPT_ROUNDS = 12
_MAX_BCRYPT_BYTES = 72


def hash_password(password: str) -> str:
    # bcrypt only uses the first 72 bytes; reject rather than silently truncate (validated in schemas too).
    raw = password.encode("utf-8")
    if len(raw) > _MAX_BCRYPT_BYTES:
        raise ValueError("password too long")
    return bcrypt.hashpw(raw, bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    raw = password.encode("utf-8")
    if len(raw) > _MAX_BCRYPT_BYTES:
        return False
    try:
        return bcrypt.checkpw(raw, password_hash.encode("ascii"))
    except ValueError:
        return False


def _encode(claims: dict[str, Any], minutes: int) -> str:
    s = get_settings()
    now = datetime.now(timezone.utc)
    payload = {**claims, "iat": now, "exp": now + timedelta(minutes=minutes), "iss": "signbridge-api"}
    return jwt.encode(payload, s.jwt_secret, algorithm=s.jwt_algorithm)


def create_access_token(user_id: int) -> str:
    return _encode({"sub": str(user_id), "typ": "access"}, get_settings().access_token_minutes)


def create_room_token(user_id: int, display_name: str, room_id: str, role: str) -> str:
    """Short-lived token the signaling server checks before letting a socket join a room."""
    return _encode({"sub": str(user_id), "typ": "room", "room": room_id, "name": display_name, "role": role},
                   get_settings().room_token_minutes)


def decode_token(token: str, expected_type: str) -> dict[str, Any]:
    s = get_settings()
    payload = jwt.decode(token, s.jwt_secret, algorithms=[s.jwt_algorithm], issuer="signbridge-api",
                         options={"require": ["exp", "iat", "sub", "typ"]})
    if payload.get("typ") != expected_type:
        raise jwt.InvalidTokenError("wrong token type")
    return payload
