"""Model registry: syncs exported models in MODELS_DIR into the model_versions table.

A model folder is valid if it contains metadata.json and model.onnx (written by
``python -m ai.training.train``). Synthetic (pipeline-test) models are never
activated automatically.
"""

from __future__ import annotations

import json
from datetime import datetime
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


def sync_models(db: Session) -> list[ModelVersion]:
    root = get_settings().models_dir
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    if root.exists():
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            meta = _read_meta(folder)
            if meta and meta.get("version"):
                found[meta["version"]] = (folder, meta)

    existing = {m.version: m for m in db.scalars(select(ModelVersion))}
    for version, (folder, meta) in found.items():
        m = existing.get(version)
        if m is None:
            m = ModelVersion(version=version)
            db.add(m)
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
    if not any(m.is_active for m in models):
        real = sorted((m for m in models if not m.synthetic), key=lambda m: m.created_at or m.registered_at)
        if real:
            real[-1].is_active = True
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
