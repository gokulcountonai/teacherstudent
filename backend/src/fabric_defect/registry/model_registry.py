"""Filesystem-backed model registry.

Persists a JSON index next to the weight files. Each entry has an id, a
kind (teacher/student/classifier), the on-disk path, optional metadata, and
an `active` flag. The InferenceEngine reads the active entries when it
boots and again when the API triggers a reload.
"""
from __future__ import annotations

import builtins
import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path


class ModelKind(StrEnum):
    TEACHER = "teacher"
    STUDENT = "student"
    CLASSIFIER = "classifier"


@dataclass
class ModelEntry:
    id: str
    kind: str
    path: str
    active: bool = False
    job_id: str | None = None
    created_at: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class ModelRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "registry.json"
        self._lock = threading.Lock()
        self._entries: dict[str, ModelEntry] = {}
        self._load()

    # ---- persistence ----------------------------------------------------
    def _load(self) -> None:
        if not self.index_path.exists():
            return
        try:
            data = json.loads(self.index_path.read_text())
            for d in data:
                self._entries[d["id"]] = ModelEntry(**d)
        except Exception:
            self._entries = {}

    def _save(self) -> None:
        data = [e.to_dict() for e in self._entries.values()]
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.index_path)

    # ---- queries --------------------------------------------------------
    def list(self, kind: ModelKind | None = None) -> builtins.list[ModelEntry]:
        with self._lock:
            entries = list(self._entries.values())
        if kind is not None:
            entries = [e for e in entries if e.kind == kind.value]
        entries.sort(key=lambda e: -e.created_at)
        return entries

    def get(self, model_id: str) -> ModelEntry | None:
        return self._entries.get(model_id)

    def active(self, kind: ModelKind) -> ModelEntry | None:
        for e in self._entries.values():
            if e.kind == kind.value and e.active:
                return e
        return None

    def active_paths(self) -> dict[str, str | None]:
        return {
            "teacher": (self.active(ModelKind.TEACHER).path if self.active(ModelKind.TEACHER) else None),
            "student": (self.active(ModelKind.STUDENT).path if self.active(ModelKind.STUDENT) else None),
            "classifier": (
                self.active(ModelKind.CLASSIFIER).path
                if self.active(ModelKind.CLASSIFIER) else None
            ),
        }

    # ---- mutation -------------------------------------------------------
    def register(
        self,
        kind: ModelKind,
        path: str | Path,
        *,
        job_id: str | None = None,
        metadata: dict | None = None,
        activate: bool = False,
    ) -> ModelEntry:
        entry = ModelEntry(
            id=uuid.uuid4().hex[:12],
            kind=kind.value,
            path=str(path),
            job_id=job_id,
            metadata=metadata or {},
        )
        with self._lock:
            self._entries[entry.id] = entry
            if activate:
                self._activate_locked(entry.id)
            self._save()
        return entry

    def activate(self, model_id: str) -> ModelEntry | None:
        with self._lock:
            entry = self._entries.get(model_id)
            if entry is None:
                return None
            self._activate_locked(model_id)
            self._save()
            return entry

    def _activate_locked(self, model_id: str) -> None:
        entry = self._entries[model_id]
        for e in self._entries.values():
            if e.kind == entry.kind:
                e.active = (e.id == model_id)

    def delete(self, model_id: str) -> bool:
        with self._lock:
            entry = self._entries.pop(model_id, None)
            if entry is None:
                return False
            try:
                Path(entry.path).unlink(missing_ok=True)
            except Exception:
                pass
            self._save()
            return True
