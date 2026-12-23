"""File-based landmark dataset store.

Each sample is one JSON file in DATASET_DIR (ai/dataset/raw by default) -- the
same files the training scripts read, so there is no export step and no
database/file drift. Only landmarks are stored, never video.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.schemas import SampleIn, SampleSummary

SCHEMA = "signbridge-sample/1"


class DatasetStore:
    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.Lock()
        self._index: dict[str, SampleSummary] | None = None

    # ------------------------------------------------------------ helpers
    def _path(self, sample_id: str) -> Path:
        uuid.UUID(sample_id)  # raises ValueError for anything that is not a uuid (no path traversal)
        return self.root / f"{sample_id}.json"

    @staticmethod
    def _summary(d: dict[str, Any]) -> SampleSummary:
        frames = d.get("frames", [])
        ratio = (sum(1 for f in frames if f.get("lh") or f.get("rh")) / len(frames)) if frames else 0.0
        ann = d.get("annotation", {})
        return SampleSummary(id=d["id"], label=d["label"], participant_id=d["participant_id"],
                             created_at=d.get("created_at"), num_frames=len(frames),
                             duration_ms=d.get("metadata", {}).get("duration_ms"), hand_presence_ratio=round(ratio, 3),
                             quality=ann.get("quality", "unreviewed"), notes=ann.get("notes"),
                             recorded_by=d.get("recorded_by"))

    def _load_index(self) -> dict[str, SampleSummary]:
        if self._index is None:
            idx: dict[str, SampleSummary] = {}
            if self.root.exists():
                for p in self.root.glob("*.json"):
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        if d.get("schema") == SCHEMA:
                            idx[d["id"]] = self._summary(d)
                    except (OSError, ValueError, KeyError):
                        continue
            self._index = idx
        return self._index

    def _write(self, path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)  # atomic

    # ------------------------------------------------------------ API
    def add(self, sample: SampleIn, user_id: int) -> SampleSummary:
        now = datetime.now(timezone.utc).isoformat()
        sid = str(uuid.uuid4())

        def r(v: float) -> float:
            return round(v, 5)

        frames = []
        for f in sample.frames:
            frames.append({"t": round(f.t, 1),
                           "lh": [[r(v) for v in p] for p in f.lh] if f.lh else None,
                           "rh": [[r(v) for v in p] for p in f.rh] if f.rh else None,
                           "pose": [[r(v) for v in p] for p in f.pose] if f.pose else None})
        data = {"schema": SCHEMA, "id": sid, "label": sample.label, "participant_id": sample.participant_id,
                "consent": True, "consent_at": now, "recorded_by": user_id, "created_at": now,
                "feature_spec": sample.feature_spec, "metadata": sample.metadata.model_dump(exclude_none=True),
                "annotation": {"quality": "unreviewed", "notes": sample.notes or ""}, "frames": frames}
        with self._lock:
            self._write(self._path(sid), data)
            summary = self._summary(data)
            self._load_index()[sid] = summary
        return summary

    def list(self, label: str | None = None, participant: str | None = None) -> list[SampleSummary]:
        with self._lock:
            items = list(self._load_index().values())
        if label:
            items = [s for s in items if s.label == label]
        if participant:
            items = [s for s in items if s.participant_id == participant]
        return sorted(items, key=lambda s: s.created_at or "", reverse=True)

    def get(self, sample_id: str) -> dict[str, Any] | None:
        try:
            path = self._path(sample_id)
        except ValueError:
            return None
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def update(self, sample_id: str, label: str | None, quality: str | None, notes: str | None,
               user_id: int) -> SampleSummary | None:
        with self._lock:
            d = self.get(sample_id)
            if d is None:
                return None
            if label is not None:
                d["label"] = label
            ann = d.setdefault("annotation", {})
            if quality is not None:
                ann["quality"] = quality
            if notes is not None:
                ann["notes"] = notes
            ann["reviewed_by"] = user_id
            ann["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._write(self._path(sample_id), d)
            summary = self._summary(d)
            self._load_index()[sample_id] = summary
            return summary

    def delete(self, sample_id: str) -> bool:
        with self._lock:
            try:
                path = self._path(sample_id)
            except ValueError:
                return False
            if not path.exists():
                return False
            path.unlink()
            self._load_index().pop(sample_id, None)
            return True

    def stats(self) -> dict[str, Any]:
        items = self.list()
        per_label: dict[str, int] = {}
        per_participant: dict[str, int] = {}
        matrix: dict[str, dict[str, int]] = {}
        for s in items:
            if s.quality == "bad":
                continue
            per_label[s.label] = per_label.get(s.label, 0) + 1
            per_participant[s.participant_id] = per_participant.get(s.participant_id, 0) + 1
            matrix.setdefault(s.label, {}).setdefault(s.participant_id, 0)
            matrix[s.label][s.participant_id] += 1
        return {"total": len(items), "usable": sum(per_label.values()),
                "bad": sum(1 for s in items if s.quality == "bad"),
                "per_label": per_label, "per_participant": per_participant, "matrix": matrix}

    def invalidate(self) -> None:
        with self._lock:
            self._index = None


_store: DatasetStore | None = None


def get_store() -> DatasetStore:
    global _store
    if _store is None:
        _store = DatasetStore(get_settings().dataset_dir)
    return _store


def reset_store() -> None:
    global _store
    _store = None
