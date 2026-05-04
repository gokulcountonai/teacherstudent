"""In-process training job manager.

Each job runs in a daemon thread, streams progress events to a deque, and
notifies any number of subscribers (used by the WebSocket endpoint).
For multi-worker / cluster deployments, swap this for Celery or Arq.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..config import Settings
from ..registry.model_registry import ModelKind, ModelRegistry


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TrainingJob:
    id: str
    kind: str  # "student" | "classifier"
    dataset_dir: str
    output_path: str
    params: dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    events: deque[dict] = field(default_factory=lambda: deque(maxlen=2000))

    def to_summary(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status.value,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "params": self.params,
            "dataset_dir": self.dataset_dir,
            "output_path": self.output_path,
            "n_events": len(self.events),
        }


class JobManager:
    def __init__(self, settings: Settings, registry: ModelRegistry):
        self.cfg = settings
        self.registry = registry
        self.log = logging.getLogger(__name__)
        self._jobs: dict[str, TrainingJob] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._subscribers: dict[str, list[Callable[[dict], None]]] = {}
        self._lock = threading.Lock()

    # ---- public API -----------------------------------------------------
    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [j.to_summary() for j in sorted(self._jobs.values(), key=lambda x: -x.created_at)]

    def get(self, job_id: str) -> TrainingJob | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        flag = self._cancel_flags.get(job_id)
        if flag is None:
            return False
        flag.set()
        return True

    def subscribe(self, job_id: str, fn: Callable[[dict], None]) -> None:
        with self._lock:
            self._subscribers.setdefault(job_id, []).append(fn)
            # Replay history to new subscriber
            if job_id in self._jobs:
                for ev in list(self._jobs[job_id].events):
                    try:
                        fn(ev)
                    except Exception:
                        pass

    def unsubscribe(self, job_id: str, fn: Callable[[dict], None]) -> None:
        with self._lock:
            if job_id in self._subscribers and fn in self._subscribers[job_id]:
                self._subscribers[job_id].remove(fn)

    def submit_student(self, dataset_dir: str | Path, params: dict[str, Any]) -> str:
        return self._submit("student", dataset_dir, params)

    def submit_classifier(self, dataset_dir: str | Path, params: dict[str, Any]) -> str:
        return self._submit("classifier", dataset_dir, params)

    # ---- internal -------------------------------------------------------
    def _submit(self, kind: str, dataset_dir: str | Path, params: dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex[:12]
        out_dir = self.cfg.models_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / f"{kind}_{job_id}.pt")

        job = TrainingJob(
            id=job_id,
            kind=kind,
            dataset_dir=str(dataset_dir),
            output_path=output_path,
            params=params,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_flags[job_id] = threading.Event()

        t = threading.Thread(target=self._run_job, args=(job,), daemon=True, name=f"job-{job_id}")
        t.start()
        return job_id

    def _emit(self, job: TrainingJob, event: dict) -> None:
        event = {"job_id": job.id, "ts": time.time(), **event}
        job.events.append(event)
        for fn in list(self._subscribers.get(job.id, [])):
            try:
                fn(event)
            except Exception as e:
                self.log.warning(f"Subscriber error for job {job.id}: {e}")

    def _run_job(self, job: TrainingJob) -> None:
        # Imports here to avoid loading torch on module import
        from .train_classifier import train_classifier
        from .train_student import train_student

        job.status = JobStatus.RUNNING
        job.started_at = time.time()
        cancel_flag_event = self._cancel_flags[job.id]

        def progress(ev: dict) -> None:
            self._emit(job, ev)

        try:
            self._emit(job, {"type": "queued", "kind": job.kind})
            params = dict(job.params)
            device = params.pop("device", self.cfg.resolved_device)

            if job.kind == "student":
                train_student(
                    dataset_dir=job.dataset_dir,
                    output_path=job.output_path,
                    image_size=params.get("image_size", self.cfg.input_size),
                    epochs=params.get("epochs", 10),
                    batch_size=params.get("batch_size", 16),
                    lr=params.get("lr", 1e-3),
                    device=device,
                    num_workers=params.get("num_workers", 2),
                    progress=progress,
                    cancel_flag=cancel_flag_event.is_set,
                )
                model_kind = ModelKind.STUDENT
            elif job.kind == "classifier":
                train_classifier(
                    dataset_dir=job.dataset_dir,
                    output_path=job.output_path,
                    class_names=tuple(params.get("class_names", self.cfg.class_names)),
                    image_size=params.get("image_size", self.cfg.classifier_size),
                    epochs=params.get("epochs", 15),
                    batch_size=params.get("batch_size", 64),
                    lr=params.get("lr", 1e-3),
                    device=device,
                    val_split=params.get("val_split", 0.1),
                    num_workers=params.get("num_workers", 2),
                    progress=progress,
                    cancel_flag=cancel_flag_event.is_set,
                )
                model_kind = ModelKind.CLASSIFIER
            else:
                raise ValueError(f"Unknown job kind: {job.kind}")

            if cancel_flag_event.is_set():
                job.status = JobStatus.CANCELLED
            else:
                # Register the produced weights (don't auto-activate)
                entry = self.registry.register(
                    kind=model_kind,
                    path=job.output_path,
                    job_id=job.id,
                    metadata={"params": job.params},
                )
                job.status = JobStatus.SUCCEEDED
                self._emit(job, {"type": "registered", "model_id": entry.id})
        except Exception as e:
            self.log.exception(f"Job {job.id} failed: {e}")
            job.status = JobStatus.FAILED
            job.error = str(e)
            self._emit(job, {"type": "error", "error": str(e)})
        finally:
            job.finished_at = time.time()
            self._emit(job, {"type": "final", "status": job.status.value})
