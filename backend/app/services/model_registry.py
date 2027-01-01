"""Model registry: syncs exported models into the model_versions table.

Two folders are scanned:

* MODELS_DIR (``ai/models``, git-ignored): models trained on this machine with
  ``python -m ai.training.train``.
* PRETRAINED_DIR (``ai/pretrained``, in the repository): built-in starter
  models trained on public datasets, so a fresh install recognises some signs
  before anyone records data.

A folder is a model if it contains metadata.json and model.onnx. Which model is
active:

* A locally trained model found since the last scan becomes active, so a
  retrained model is used at once. A model chosen on the Model page stays
  active until the next one is trained.
* A built-in model is used only while no locally trained model exists; it never
  replaces one.
* Synthetic (pipeline-test) models are never activated automatically.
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


def _model_roots() -> list[Path]:
    s = get_settings()
    return [s.models_dir, s.pretrained_dir]


def is_pretrained(m: ModelVersion) -> bool:
    root = get_settings().pretrained_dir.resolve()
    return root in Path(m.path).resolve().parents


def sync_models(db: Session) -> list[ModelVersion]:
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    for root in reversed(_model_roots()):  # a local model with the same version wins over a built-in one
        if not root.exists():
            continue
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
    real = [m for m in models if not m.synthetic]
    local = [m for m in real if not is_pretrained(m)]
    fresh_local = newest_first(m for m in new_models if m in local)
    if fresh_local and (active is None or is_pretrained(active) or _age_key(fresh_local[0]) > _age_key(active)):
        # A model trained since the last scan goes live, so training a new sign
        # takes effect without visiting the Model page. Choosing an older model
        # there sticks until the next training run.
        _set_active(models, fresh_local[0])
    elif active is None and real:
        # nothing active: the newest local model, else the newest built-in one
        _set_active(models, newest_first(local)[0] if local else newest_first(real)[0])
    elif active is not None and is_pretrained(active) and not active.synthetic:
        # a newer built-in model (e.g. after `git pull`) replaces an older built-in one, never a local one
        fresh_builtin = newest_first(m for m in new_models if m in real and is_pretrained(m))
        if fresh_builtin and _age_key(fresh_builtin[0]) > _age_key(active):
            _set_active(models, fresh_builtin[0])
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
    path = (Path(m.path) / name).resolve()
    if not any(root.resolve() in path.parents for root in _model_roots()) or not path.exists():
        return None
    return path
