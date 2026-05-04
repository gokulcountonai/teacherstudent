"""Centralized configuration backed by environment variables."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_device(value: str) -> str:
    """Resolve 'auto' to 'cuda' if available, otherwise 'cpu'."""
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # ---- Redis -----------------------------------------------------------
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str | None = None
    input_channel: str = "channel1"
    output_channel: str = "channel2"

    # ---- Inference -------------------------------------------------------
    device: Literal["auto", "cpu", "cuda"] = "auto"
    use_half: bool = True
    input_size: int = 256
    classifier_size: int = 64

    # ---- Post-processing -------------------------------------------------
    anomaly_threshold: float = 0.6
    min_box_area: int = 64
    max_boxes: int = 32
    morph_kernel: int = 3

    # ---- Workers ---------------------------------------------------------
    num_workers: int = 2
    queue_max: int = 64
    drop_when_full: bool = True
    strip_image_in_output: bool = True

    # ---- Paths -----------------------------------------------------------
    data_dir: Path = Path("data")
    models_dir: Path = Path("data/models")
    datasets_dir: Path = Path("data/datasets")
    uploads_dir: Path = Path("data/uploads")

    # ---- Default weight paths (optional) ---------------------------------
    teacher_weights: str | None = None
    student_weights: str | None = None
    classifier_weights: str | None = None

    # ---- API -------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # ---- Class names (immutable) ----------------------------------------
    class_names: tuple[str, ...] = ("defect", "dust", "fold", "marker", "insect")

    # ---- Derived ---------------------------------------------------------
    @property
    def resolved_device(self) -> str:
        return _detect_device(self.device)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.api_cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.models_dir, self.datasets_dir, self.uploads_dir):
            d.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    """Singleton accessor."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings
