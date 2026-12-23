"""Pydantic request / response schemas (input validation lives here)."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator

# ---------------------------------------------------------------- auth

class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    display_name: str = Field(min_length=1, max_length=64)

    @field_validator("display_name")
    @classmethod
    def _clean_name(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("display name is required")
        if re.search(r"[<>\x00-\x1f]", v):
            raise ValueError("display name contains invalid characters")
        return v

    @field_validator("password")
    @classmethod
    def _password_strength(cls, v: str) -> str:
        if len(v.encode("utf-8")) > 72:
            raise ValueError("password must be at most 72 bytes")
        if not (re.search(r"[A-Za-z]", v) and re.search(r"\d", v)):
            raise ValueError("password must contain letters and numbers")
        return v


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=200)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    display_name: str
    created_at: datetime
    is_admin: bool = False


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------------------------------------------------------------- preferences

class Preferences(BaseModel):
    """All user-tunable settings with safe defaults. Unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid")

    theme: Literal["system", "light", "dark"] = "system"
    # speech
    speech_enabled: bool = True
    speech_voice: Optional[str] = Field(default=None, max_length=200)
    speech_lang: str = Field(default="en-IN", max_length=20)
    speech_rate: float = Field(default=1.0, ge=0.5, le=2.0)
    # recognition (runs in the browser)
    ai_enabled: bool = True
    target_fps: int = Field(default=8, ge=2, le=15)
    adaptive_fps: bool = True
    delegate: Literal["GPU", "CPU"] = "GPU"
    use_pose: bool = True
    show_landmarks: bool = True
    confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.99)  # None -> model recommendation
    stability_frames: int = Field(default=3, ge=1, le=10)
    sentence_pause_ms: int = Field(default=1500, ge=500, le=6000)
    # captions / translation
    auto_send_captions: bool = True
    llm_refinement: bool = False
    caption_font_scale: float = Field(default=1.0, ge=0.75, le=2.0)
    # privacy
    save_captions: bool = False


class PreferencesPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data: dict[str, Any]


# ---------------------------------------------------------------- rooms / rtc

ROOM_ID_RE = re.compile(r"^[a-z]{3}-[a-z]{4}-[a-z]{3}$")


class RoomCreate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=80)


class RoomOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    title: Optional[str]
    created_at: datetime
    expires_at: datetime
    is_active: bool
    created_by: int
    host_name: Optional[str] = None


class IceServer(BaseModel):
    urls: list[str]
    username: Optional[str] = None
    credential: Optional[str] = None


class RoomJoinOut(BaseModel):
    room: RoomOut
    room_token: str
    role: Literal["host", "guest"]
    signaling_url: str
    ice_servers: list[IceServer]


# ---------------------------------------------------------------- calls / captions

class CallStart(BaseModel):
    room_id: str

    @field_validator("room_id")
    @classmethod
    def _room(cls, v: str) -> str:
        if not ROOM_ID_RE.match(v):
            raise ValueError("invalid room id")
        return v


class CallStats(BaseModel):
    model_config = ConfigDict(extra="forbid")
    duration_seconds: Optional[float] = Field(default=None, ge=0)
    captions_sent: Optional[int] = Field(default=None, ge=0)
    captions_received: Optional[int] = Field(default=None, ge=0)
    signs_recognized: Optional[int] = Field(default=None, ge=0)
    avg_recognition_fps: Optional[float] = Field(default=None, ge=0)
    avg_inference_ms: Optional[float] = Field(default=None, ge=0)
    avg_landmark_ms: Optional[float] = Field(default=None, ge=0)
    avg_caption_rtt_ms: Optional[float] = Field(default=None, ge=0)
    model_version: Optional[str] = Field(default=None, max_length=80)
    connection: Optional[str] = Field(default=None, max_length=40)


class CallUpdate(BaseModel):
    ended: bool = False
    peer_name: Optional[str] = Field(default=None, max_length=64)
    stats: Optional[CallStats] = None


class CaptionIn(BaseModel):
    direction: Literal["sent", "received"]
    source: Literal["sign", "typed"] = "sign"
    text: str = Field(min_length=1, max_length=500)
    glosses: list[str] = Field(default_factory=list, max_length=30)
    confidence: Optional[float] = Field(default=None, ge=0, le=1)


class CaptionOut(CaptionIn):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime


class CallOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    room_id: str
    role: str
    peer_name: Optional[str]
    started_at: datetime
    ended_at: Optional[datetime]
    stats: dict[str, Any]
    caption_count: int = 0


class CallDetail(CallOut):
    captions: list[CaptionOut] = []


# ---------------------------------------------------------------- translation

GLOSS_RE = re.compile(r"^[A-Z0-9_\-]{1,32}$")


class TranslateIn(BaseModel):
    glosses: list[str] = Field(min_length=1, max_length=30)
    refine: bool = False

    @field_validator("glosses")
    @classmethod
    def _glosses(cls, v: list[str]) -> list[str]:
        out = [g.strip().upper() for g in v]
        for g in out:
            if not GLOSS_RE.match(g):
                raise ValueError(f"invalid gloss {g!r}")
        return out


class TranslateOut(BaseModel):
    text: str
    glosses: list[str]
    tokens: list[str]
    rule: str
    source: Literal["rules", "llm"]
    llm_attempted: bool = False
    llm_rejected_reason: Optional[str] = None
    unknown_glosses: list[str] = []


# ---------------------------------------------------------------- dataset

PARTICIPANT_RE = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")


def _finite(values: list[float]) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in values)


class RawFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t: float = Field(ge=0, le=10_000)
    lh: Optional[list[list[float]]] = None
    rh: Optional[list[list[float]]] = None
    pose: Optional[list[list[float]]] = None

    @model_validator(mode="after")
    def _shapes(self) -> "RawFrame":
        for name in ("lh", "rh"):
            pts = getattr(self, name)
            if pts is not None and (len(pts) != 21 or any(len(p) != 3 or not _finite(p) for p in pts)):
                raise ValueError(f"{name} must be 21 points of [x, y, z]")
        if self.pose is not None and (len(self.pose) != 7 or any(len(p) != 4 or not _finite(p) for p in self.pose)):
            raise ValueError("pose must be 7 points of [x, y, z, visibility]")
        return self


class SampleMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")
    width: int = Field(ge=64, le=4096)
    height: int = Field(ge=64, le=4096)
    duration_ms: float = Field(ge=500, le=6000)
    fps: Optional[float] = Field(default=None, ge=0, le=120)
    delegate: Optional[str] = Field(default=None, max_length=8)
    user_agent: Optional[str] = Field(default=None, max_length=300)
    session_id: Optional[str] = Field(default=None, max_length=64)


class SampleIn(BaseModel):
    label: str = Field(min_length=1, max_length=32)
    participant_id: str
    consent: bool
    feature_spec: str = Field(default="fs-1", max_length=16)
    metadata: SampleMetadata
    frames: list[RawFrame] = Field(min_length=5, max_length=300)
    notes: Optional[str] = Field(default=None, max_length=500)

    @field_validator("participant_id")
    @classmethod
    def _pid(cls, v: str) -> str:
        if not PARTICIPANT_RE.match(v):
            raise ValueError("participant id: 1-32 letters, digits, '-' or '_' (use a pseudonym such as P01)")
        return v

    @field_validator("consent")
    @classmethod
    def _consent(cls, v: bool) -> bool:
        if v is not True:
            raise ValueError("the participant's consent is required before storing a sample")
        return v

    @model_validator(mode="after")
    def _times(self) -> "SampleIn":
        ts = [f.t for f in self.frames]
        if any(b < a for a, b in zip(ts, ts[1:])):
            raise ValueError("frame timestamps must be non-decreasing")
        return self


class SampleSummary(BaseModel):
    id: str
    label: str
    participant_id: str
    created_at: Optional[str]
    num_frames: int
    duration_ms: Optional[float]
    hand_presence_ratio: float
    quality: str
    notes: Optional[str] = None
    recorded_by: Optional[int] = None


class SamplePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Optional[str] = Field(default=None, max_length=32)
    quality: Optional[Literal["ok", "bad", "unreviewed"]] = None
    notes: Optional[str] = Field(default=None, max_length=500)
