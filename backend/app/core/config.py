"""Application settings, read from environment variables / the repository .env file."""

from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BACKEND_DIR.parent
log = logging.getLogger("signbridge")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(ROOT_DIR / ".env", BACKEND_DIR / ".env"), env_file_encoding="utf-8",
                                      extra="ignore")

    app_env: str = "development"
    app_name: str = "SignBridge AI"
    version: str = "0.1.0"

    # Shared with the signaling server, which verifies room tokens with it.
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 12 * 60
    room_token_minutes: int = 6 * 60

    database_url: str = f"sqlite:///{(BACKEND_DIR / 'data' / 'signbridge.db').as_posix()}"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    dataset_dir: Path = ROOT_DIR / "ai" / "dataset" / "raw"
    vocab_path: Path = ROOT_DIR / "ai" / "dataset" / "annotations" / "vocabulary.json"
    models_dir: Path = ROOT_DIR / "ai" / "models"
    # Built-in starter models shipped in the repository (used when no model has been trained locally).
    pretrained_dir: Path = ROOT_DIR / "ai" / "pretrained"

    # Public URL browsers use for Socket.io. Empty = same origin (Vite dev proxy / reverse proxy).
    signaling_public_url: str = ""
    room_ttl_hours: int = 24
    max_room_participants: int = 2

    stun_urls: str = "stun:stun.l.google.com:19302,stun:stun1.l.google.com:19302"
    turn_urls: str = ""            # e.g. "turn:turn.example.com:3478?transport=udp,turns:turn.example.com:5349"
    turn_secret: str = ""          # coturn `static-auth-secret` -> short-lived credentials (preferred)
    turn_username: str = ""        # or static credentials
    turn_credential: str = ""
    turn_credential_ttl_seconds: int = 6 * 3600

    ollama_url: str = ""           # e.g. http://127.0.0.1:11434 ; empty disables LLM refinement
    ollama_model: str = "llama3.2:1b"
    ollama_timeout_seconds: float = 4.0

    admin_emails: str = ""
    auth_rate_limit: str = "10/60"     # requests / seconds per client IP
    upload_rate_limit: str = "120/60"

    @field_validator("dataset_dir", "vocab_path", "models_dir", "pretrained_dir", mode="before")
    @classmethod
    def _resolve(cls, v: str | Path) -> Path:
        p = Path(v)
        return p if p.is_absolute() else (ROOT_DIR / p).resolve()

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def admin_email_set(self) -> set[str]:
        return {e.strip().lower() for e in self.admin_emails.split(",") if e.strip()}


def parse_rate(rate: str) -> tuple[int, int]:
    count, seconds = rate.split("/")
    return int(count), int(seconds)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if not s.jwt_secret:
        if s.is_production:
            raise RuntimeError("JWT_SECRET must be set in production")
        # Development fallback: random per process. The signaling server cannot
        # verify room tokens without the same secret, so warn loudly.
        s.jwt_secret = secrets.token_urlsafe(48)
        log.warning("JWT_SECRET is not set: using a random secret. Run scripts/setup.sh or scripts\\setup.cmd on Windows (creates .env) "
                    "so the backend and the signaling server share one secret.")
    elif s.is_production and len(s.jwt_secret) < 32:
        raise RuntimeError("JWT_SECRET must be at least 32 characters in production")
    return s

