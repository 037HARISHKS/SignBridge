from __future__ import annotations

import secrets
import string
from datetime import timedelta

from fastapi import APIRouter, HTTPException, status

from app.core.config import get_settings
from app.core.deps import DB, CurrentUser
from app.core.security import create_room_token
from app.database.session import utcnow
from app.models import Room
from app.schemas import ROOM_ID_RE, IceServer, RoomCreate, RoomJoinOut, RoomOut
from app.services.ice import ice_servers

router = APIRouter(prefix="/api", tags=["rooms"])


def new_room_id() -> str:
    """abc-defg-hij: 26^10 ~ 1.4e14 combinations, generated with a CSPRNG (unguessable)."""
    letters = string.ascii_lowercase
    pick = lambda n: "".join(secrets.choice(letters) for _ in range(n))  # noqa: E731
    return f"{pick(3)}-{pick(4)}-{pick(3)}"


def room_out(room: Room) -> RoomOut:
    out = RoomOut.model_validate(room)
    out.host_name = room.creator.display_name if room.creator else None
    return out


def get_open_room(db: DB, room_id: str) -> Room:
    if not ROOM_ID_RE.match(room_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting not found")
    room = db.get(Room, room_id)
    if room is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting not found")
    if not room.is_active or room.expires_at <= utcnow():
        raise HTTPException(status.HTTP_410_GONE, "This meeting has ended or expired")
    return room


@router.post("/rooms", response_model=RoomOut, status_code=status.HTTP_201_CREATED)
def create_room(body: RoomCreate, user: CurrentUser, db: DB) -> RoomOut:
    s = get_settings()
    for _ in range(5):
        rid = new_room_id()
        if db.get(Room, rid) is None:
            break
    room = Room(id=rid, created_by=user.id, title=(body.title or "").strip() or None,
                expires_at=utcnow() + timedelta(hours=s.room_ttl_hours))
    db.add(room)
    db.commit()
    db.refresh(room)
    return room_out(room)


@router.get("/rooms/{room_id}", response_model=RoomOut)
def get_room(room_id: str, user: CurrentUser, db: DB) -> RoomOut:
    return room_out(get_open_room(db, room_id))


@router.post("/rooms/{room_id}/join", response_model=RoomJoinOut)
def join_room(room_id: str, user: CurrentUser, db: DB) -> RoomJoinOut:
    """Authorise the user for this room and hand out a short-lived room token for the signaling server."""
    room = get_open_room(db, room_id)
    role = "host" if room.created_by == user.id else "guest"
    return RoomJoinOut(room=room_out(room), role=role,
                       room_token=create_room_token(user.id, user.display_name, room.id, role),
                       signaling_url=get_settings().signaling_public_url, ice_servers=ice_servers(user.id))


@router.post("/rooms/{room_id}/end", response_model=RoomOut)
def end_room(room_id: str, user: CurrentUser, db: DB) -> RoomOut:
    room = get_open_room(db, room_id)
    if room.created_by != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the host can end the meeting for everyone")
    room.is_active = False
    db.commit()
    return room_out(room)


@router.get("/rtc/ice-servers", response_model=list[IceServer])
def get_ice_servers(user: CurrentUser) -> list[IceServer]:
    return ice_servers(user.id)
