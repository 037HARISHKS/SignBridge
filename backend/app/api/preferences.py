from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from pydantic import ValidationError

from app.core.deps import DB, CurrentUser
from app.models import UserPreferences
from app.schemas import Preferences

router = APIRouter(prefix="/api/preferences", tags=["preferences"])


def load_prefs(user) -> Preferences:  # noqa: ANN001
    data = user.preferences.data if user.preferences else {}
    try:
        return Preferences(**data)
    except ValidationError:
        # stored data from an older version: keep the valid keys only
        valid = {k: v for k, v in data.items() if k in Preferences.model_fields}
        try:
            return Preferences(**valid)
        except ValidationError:
            return Preferences()


@router.get("", response_model=Preferences)
def get_preferences(user: CurrentUser) -> Preferences:
    return load_prefs(user)


@router.patch("", response_model=Preferences)
def update_preferences(body: dict, user: CurrentUser, db: DB) -> Preferences:
    merged = {**load_prefs(user).model_dump(), **body}
    try:
        prefs = Preferences(**merged)
    except ValidationError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, exc.errors(include_url=False)) from None
    if user.preferences is None:
        user.preferences = UserPreferences(data={})
    user.preferences.data = prefs.model_dump()
    db.commit()
    return prefs
