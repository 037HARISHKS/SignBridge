"""Model registry: syncs exported models in MODELS_DIR into the model_versions table.

A model folder is valid if it contains metadata.json and model.onnx (written by
``python -m ai.training.train``). The newest real model found since the last
scan becomes active, so a retrained model is used at once; a model chosen on the
Model page stays active until the next one is trained. Synthetic
(pipeline-test) models are never activated automatically.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models import ModelVersion


def _read_meta(folder: Path) -> dict[str, Any] | None:
    meta = folder / "metadata.json"
    if not meta.exists() or not (folder / "model.onnx").exists():
        return None
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _age_key(m: ModelVersion) -> tuple[datetime, str]:
    """Training time (from metadata.json), falling back to registration time; version breaks ties."""
    t = m.created_at or m.registered_at or datetime.min
    if t.tzinfo is not None:
        t = t.replace(tzinfo=None) - (t.utcoffset() or timedelta(0))
    return t, m.version


def _set_active(models: list[ModelVersion], target: ModelVersion) -> None:
    for m in models:
        m.is_active = m is target


def sync_models(db: Session) -> list[ModelVersion]:
    root = get_settings().models_dir
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    if root.exists():
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            meta = _read_meta(folder)
            if meta and meta.get("version"):
                found[meta["version"]] = (folder, meta)

    existing = {m.version: m for m in db.scalars(select(ModelVersion))}
    new_models: list[ModelVersion] = []
    for version, (folder, meta) in found.items():
        m = existing.get(version)
        if m is None:
            m = ModelVersion(version=version)
            db.add(m)
            new_models.append(m)
        m.path = str(folder)
        m.num_classes = len(meta.get("labels", []))
        m.labels = meta.get("labels", [])
        m.metrics = meta.get("metrics_summary", {})
        m.synthetic = bool(meta.get("synthetic"))
        m.available = True
        created = meta.get("created_at")
        m.created_at = datetime.fromisoformat(created) if created else None
    for version, m in existing.items():
        if version not in found:
            m.available = False
            m.is_active = False
    db.flush()

    models = list(db.scalars(select(ModelVersion).where(ModelVersion.available.is_(True))))
    active = next((m for m in models if m.is_active), None)
    newest_first = lambda ms: sorted(ms, key=_age_key, reverse=True)  # noqa: E731
    fresh = newest_first(m for m in new_models if not m.synthetic)
    if fresh and (active is None or _age_key(fresh[0]) > _age_key(active)):
        # A model trained since the last scan goes live, so training a new sign
        # takes effect without visiting the Model page. Choosing an older model
        # there sticks until the next training run.
        _set_active(models, fresh[0])
    elif active is None:
        real = newest_first(m for m in models if not m.synthetic)
        if real:
            _set_active(models, real[0])
    db.commit()
    return models


def active_model(db: Session, sync: bool = True) -> ModelVersion | None:
    """The active model. Rescans MODELS_DIR first (cheap) so a model trained while
    the server is running shows up everywhere without a restart."""
    if sync:
        sync_models(db)
    return db.scalars(select(ModelVersion).where(ModelVersion.is_active.is_(True),
                                                 ModelVersion.available.is_(True))).first()


def activate(db: Session, version: str) -> ModelVersion | None:
    target = db.scalars(select(ModelVersion).where(ModelVersion.version == version,
                                                   ModelVersion.available.is_(True))).first()
    if target is None:
        return None
    for m in db.scalars(select(ModelVersion)):
        m.is_active = m.id == target.id
    db.commit()
    return target


def model_file(m: ModelVersion, name: str) -> Path | None:
    if name not in {"model.onnx", "metadata.json", "evaluation.json", "history.json"}:
        return None
    root = get_settings().models_dir.resolve()
    path = (Path(m.path) / name).resolve()
    if root not in path.parents or not path.exists():
        return None
    return path
