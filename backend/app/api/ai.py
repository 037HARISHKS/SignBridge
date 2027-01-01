"""Translation, vocabulary, dataset and model-registry endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import select

from app.core.config import get_settings, parse_rate
from app.core.deps import DB, CurrentUser, is_admin, require_admin
from app.core.ratelimit import rate_limit
from app.models import ModelVersion
from app.schemas import SampleIn, SamplePatch, SampleSummary, TranslateIn, TranslateOut
from app.services import model_registry
from app.services.dataset_store import get_store
from app.services.translation import llm
from app.services.translation.engine import translate

router = APIRouter(prefix="/api", tags=["ai"])
_upload_limit = rate_limit("upload", *parse_rate(get_settings().upload_rate_limit))


# ------------------------------------------------------------------ translation

@router.post("/translate", response_model=TranslateOut)
async def translate_glosses(body: TranslateIn, user: CurrentUser) -> TranslateOut:
    return await translate(body.glosses, refine=body.refine)


@router.get("/translate/status")
async def translation_status(user: CurrentUser) -> dict:
    s = get_settings()
    return {"rules": True, "llm_configured": bool(s.ollama_url), "llm_available": await llm.ollama_available(),
            "llm_model": s.ollama_model if s.ollama_url else None}


# ------------------------------------------------------------------ vocabulary

def _vocab() -> dict:
    path = get_settings().vocab_path
    if not path.exists():
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "vocabulary.json not found")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/vocabulary")
def vocabulary(user: CurrentUser, db: DB) -> dict:
    vocab = _vocab()
    stats = get_store().stats()
    active = model_registry.active_model(db)
    in_model = set(active.labels) if active else set()
    signs = []
    for s in vocab["signs"] + vocab.get("special_labels", []):
        signs.append({**s, "samples": stats["per_label"].get(s["gloss"], 0),
                      "participants": len(stats["matrix"].get(s["gloss"], {})), "in_active_model": s["gloss"] in in_model})
    return {"language": vocab.get("language"), "notes": vocab.get("notes"), "signs": signs,
            "active_model": active.version if active else None}


# ------------------------------------------------------------------ dataset

@router.post("/dataset/samples", response_model=SampleSummary, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(_upload_limit)])
def add_sample(body: SampleIn, user: CurrentUser) -> SampleSummary:
    vocab = _vocab()
    allowed = {s["gloss"] for s in vocab["signs"] + vocab.get("special_labels", [])}
    if body.label not in allowed:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"label {body.label!r} is not in the vocabulary")
    return get_store().add(body, user.id)


@router.get("/dataset/samples", response_model=list[SampleSummary])
def list_samples(user: CurrentUser, label: str | None = None, participant: str | None = None,
                 limit: int = Query(500, ge=1, le=5000)) -> list[SampleSummary]:
    return get_store().list(label, participant)[:limit]


@router.get("/dataset/samples/{sample_id}")
def get_sample(sample_id: str, user: CurrentUser) -> dict:
    d = get_store().get(sample_id)
    if d is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sample not found")
    return d


def _check_owner(sample_id: str, user) -> None:  # noqa: ANN001
    d = get_store().get(sample_id)
    if d is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sample not found")
    if d.get("recorded_by") != user.id and not is_admin(user):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the recorder or an administrator can change this sample")


@router.patch("/dataset/samples/{sample_id}", response_model=SampleSummary)
def update_sample(sample_id: str, body: SamplePatch, user: CurrentUser) -> SampleSummary:
    _check_owner(sample_id, user)
    if body.label is not None:
        vocab = _vocab()
        if body.label not in {s["gloss"] for s in vocab["signs"] + vocab.get("special_labels", [])}:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "label not in vocabulary")
    out = get_store().update(sample_id, body.label, body.quality, body.notes, user.id)
    assert out is not None
    return out


@router.delete("/dataset/samples/{sample_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_sample(sample_id: str, user: CurrentUser) -> None:
    _check_owner(sample_id, user)
    get_store().delete(sample_id)


@router.get("/dataset/stats")
def dataset_stats(user: CurrentUser) -> dict:
    return get_store().stats()


# ------------------------------------------------------------------ models

def _model_dict(m: ModelVersion) -> dict:
    return {"version": m.version, "created_at": m.created_at, "num_classes": m.num_classes, "labels": m.labels,
            "metrics": m.metrics, "synthetic": m.synthetic, "is_active": m.is_active,
            "pretrained": model_registry.is_pretrained(m)}


@router.get("/models")
def list_models(user: CurrentUser, db: DB) -> list[dict]:
    model_registry.sync_models(db)
    models = db.scalars(select(ModelVersion).where(ModelVersion.available.is_(True))
                        .order_by(ModelVersion.created_at.desc()))
    return [_model_dict(m) for m in models]


def _get_model(db: DB, version: str) -> ModelVersion:
    if version == "active":
        m = model_registry.active_model(db)  # rescans: picks up a model trained while running
    else:
        m = db.scalars(select(ModelVersion).where(ModelVersion.version == version,
                                                  ModelVersion.available.is_(True))).first()
    if m is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            "No trained model is active. Collect data and run `python -m ai.training.train`.")
    return m


@router.get("/models/{version}/metadata")
def model_metadata(version: str, user: CurrentUser, db: DB) -> dict:
    m = _get_model(db, version)
    path = model_registry.model_file(m, "metadata.json")
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "metadata.json missing")
    return {**json.loads(path.read_text(encoding="utf-8")), "is_active": m.is_active,
            "pretrained": model_registry.is_pretrained(m)}


@router.get("/models/{version}/files/{name}")
def model_file(version: str, name: str, user: CurrentUser, db: DB) -> FileResponse:
    m = _get_model(db, version)
    path = model_registry.model_file(m, name)
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "File not found")
    media = "application/octet-stream" if name.endswith(".onnx") else "application/json"
    return FileResponse(path, media_type=media, headers={"Cache-Control": "private, max-age=3600"})


@router.post("/models/{version}/activate")
def activate_model(version: str, db: DB, admin=Depends(require_admin)) -> dict:  # noqa: ANN001
    m = model_registry.activate(db, version)
    if m is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Model not found")
    return _model_dict(m)


@router.post("/models/rescan")
def rescan_models(user: CurrentUser, db: DB) -> list[dict]:
    return [_model_dict(m) for m in model_registry.sync_models(db)]
