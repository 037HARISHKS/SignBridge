from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import delete, func, select

from app.api.preferences import load_prefs
from app.core.deps import DB, CurrentUser
from app.database.session import utcnow
from app.models import CallSession, CaptionEntry, Room
from app.schemas import CallDetail, CallOut, CallStart, CallUpdate, CaptionIn, CaptionOut

router = APIRouter(prefix="/api/calls", tags=["calls"])


def _own_call(db: DB, call_id: int, user_id: int) -> CallSession:
    call = db.get(CallSession, call_id)
    if call is None or call.user_id != user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Call not found")
    return call


def _out(call: CallSession, count: int) -> CallOut:
    out = CallOut.model_validate(call)
    out.caption_count = count
    return out


@router.post("", response_model=CallOut, status_code=status.HTTP_201_CREATED)
def start_call(body: CallStart, user: CurrentUser, db: DB) -> CallOut:
    room = db.get(Room, body.room_id)
    if room is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting not found")
    call = CallSession(room_id=room.id, user_id=user.id, role="host" if room.created_by == user.id else "guest",
                       stats={})
    db.add(call)
    db.commit()
    return _out(call, 0)


@router.patch("/{call_id}", response_model=CallOut)
def update_call(call_id: int, body: CallUpdate, user: CurrentUser, db: DB) -> CallOut:
    call = _own_call(db, call_id, user.id)
    if body.peer_name is not None:
        call.peer_name = body.peer_name
    if body.stats is not None:
        call.stats = {**(call.stats or {}), **body.stats.model_dump(exclude_none=True)}
    if body.ended and call.ended_at is None:
        call.ended_at = utcnow()
    db.commit()
    return _out(call, len(call.captions))


@router.get("", response_model=list[CallOut])
def list_calls(user: CurrentUser, db: DB, limit: int = Query(50, ge=1, le=200)) -> list[CallOut]:
    counts = dict(db.execute(select(CaptionEntry.session_id, func.count()).join(CallSession)
                             .where(CallSession.user_id == user.id).group_by(CaptionEntry.session_id)).all())
    calls = db.scalars(select(CallSession).where(CallSession.user_id == user.id)
                       .order_by(CallSession.started_at.desc()).limit(limit))
    return [_out(c, counts.get(c.id, 0)) for c in calls]


@router.get("/{call_id}", response_model=CallDetail)
def get_call(call_id: int, user: CurrentUser, db: DB) -> CallDetail:
    call = _own_call(db, call_id, user.id)
    detail = CallDetail.model_validate(call)
    detail.caption_count = len(call.captions)
    detail.captions = [CaptionOut.model_validate(c) for c in call.captions]
    return detail


@router.post("/{call_id}/captions")
def add_caption(call_id: int, body: CaptionIn, user: CurrentUser, db: DB) -> dict:
    """Store a caption only if the user opted in to caption history (off by default)."""
    call = _own_call(db, call_id, user.id)
    if not load_prefs(user).save_captions:
        return {"stored": False, "reason": "caption history is disabled in Settings"}
    entry = CaptionEntry(session_id=call.id, **body.model_dump())
    db.add(entry)
    db.commit()
    return {"stored": True, "id": entry.id}


@router.delete("/{call_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_call(call_id: int, user: CurrentUser, db: DB) -> None:
    db.delete(_own_call(db, call_id, user.id))
    db.commit()


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_all_calls(user: CurrentUser, db: DB, captions_only: bool = False) -> None:
    ids = select(CallSession.id).where(CallSession.user_id == user.id)
    db.execute(delete(CaptionEntry).where(CaptionEntry.session_id.in_(ids)))
    if not captions_only:
        db.execute(delete(CallSession).where(CallSession.user_id == user.id))
    db.commit()
