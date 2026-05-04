"""Pydantic request/response models for the API."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ---- Health & stats ----------------------------------------------------
class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    device: str
    redis_connected: bool


class StatsResponse(BaseModel):
    processed: int
    dropped: int
    failed: int
    detections_total: int
    latency_ema_ms: float
    avg_fps: float
    uptime_s: float
    recent: list[dict]


# ---- Inference ---------------------------------------------------------
class Detection(BaseModel):
    cls: str = Field(alias="class")
    score: float
    class_confidence: float
    bbox: list[int]

    model_config = {"populate_by_name": True}


class InferenceResponse(BaseModel):
    image_id: str
    width: int
    height: int
    n_detections: int
    detections: list[Detection]
    latency_ms: float
    anomaly_map_b64: str | None = None  # PNG base64, when requested


class ValidationGT(BaseModel):
    """Ground-truth annotation for one image."""
    boxes: list[list[int]] = []          # list of [x1,y1,x2,y2]
    classes: list[str] = []              # parallel to boxes


class ValidationResult(BaseModel):
    image_id: str
    n_pred: int
    n_gt: int
    matched: int
    iou_mean: float
    classification_accuracy: float
    detections: list[Detection]


# ---- Training ----------------------------------------------------------
class TrainStudentRequest(BaseModel):
    dataset_dir: str
    epochs: int = 10
    batch_size: int = 16
    lr: float = 1e-3
    image_size: int = 256
    num_workers: int = 2
    device: str | None = None


class TrainClassifierRequest(BaseModel):
    dataset_dir: str
    epochs: int = 15
    batch_size: int = 64
    lr: float = 1e-3
    image_size: int = 64
    val_split: float = 0.1
    num_workers: int = 2
    device: str | None = None
    class_names: list[str] | None = None


class JobSummary(BaseModel):
    id: str
    kind: str
    status: str
    error: str | None
    created_at: float
    started_at: float | None
    finished_at: float | None
    params: dict
    dataset_dir: str
    output_path: str
    n_events: int


class JobDetails(JobSummary):
    events: list[dict]


class DatasetUploadResponse(BaseModel):
    name: str
    path: str
    n_files: int
    classes: list[str] | None = None


# ---- Models / registry -------------------------------------------------
class ModelEntryOut(BaseModel):
    id: str
    kind: str
    path: str
    active: bool
    job_id: str | None
    created_at: float
    metadata: dict


class ActivateModelResponse(BaseModel):
    activated_id: str
    reload_succeeded: bool
    message: str


# ---- Settings ----------------------------------------------------------
class SettingsView(BaseModel):
    redis_host: str
    redis_port: int
    input_channel: str
    output_channel: str
    device: str
    use_half: bool
    input_size: int
    classifier_size: int
    anomaly_threshold: float
    min_box_area: int
    max_boxes: int
    num_workers: int
    class_names: list[str]


class SettingsPatch(BaseModel):
    anomaly_threshold: float | None = None
    min_box_area: int | None = None
    max_boxes: int | None = None
    use_half: bool | None = None


class GenericMessage(BaseModel):
    message: str
    detail: Any | None = None
