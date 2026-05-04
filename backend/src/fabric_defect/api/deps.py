"""Singleton dependencies wired into the FastAPI app at startup."""
from __future__ import annotations

import logging

import redis
from fastapi import Request

from ..config import Settings, get_settings
from ..inference import InferenceEngine, PostProcessor
from ..registry import ModelRegistry
from ..training import JobManager


class AppState:
    """Container for all long-lived objects shared by routes."""

    def __init__(self) -> None:
        self.log = logging.getLogger("fabric_defect.api")
        self.settings: Settings = get_settings()

        # Pre-resolve weights from registry (if any active)
        self.registry = ModelRegistry(self.settings.models_dir)
        active = self.registry.active_paths()
        self.settings.teacher_weights = active.get("teacher") or self.settings.teacher_weights
        self.settings.student_weights = active.get("student") or self.settings.student_weights
        self.settings.classifier_weights = active.get("classifier") or self.settings.classifier_weights

        self.engine = InferenceEngine(self.settings, self.log)
        self.post = PostProcessor(self.settings)
        self.jobs = JobManager(self.settings, self.registry)

        # Redis client used by the API for stats / event bridging
        self.redis_client: redis.Redis | None = None
        try:
            self.redis_client = redis.Redis(
                host=self.settings.redis_host,
                port=self.settings.redis_port,
                db=self.settings.redis_db,
                password=self.settings.redis_password,
                socket_keepalive=True,
                health_check_interval=30,
            )
            self.redis_client.ping()
            self.log.info(
                f"API connected to Redis {self.settings.redis_host}:{self.settings.redis_port}"
            )
        except Exception as e:
            self.log.warning(f"Redis not reachable from API ({e}); running in degraded mode")
            self.redis_client = None

    def reload_active_weights(self) -> bool:
        active = self.registry.active_paths()
        try:
            self.engine.reload_weights(
                teacher=active.get("teacher"),
                student=active.get("student"),
                classifier=active.get("classifier"),
            )
            return True
        except Exception as e:
            self.log.error(f"Engine reload failed: {e}")
            return False


def get_state(request: Request) -> AppState:
    return request.app.state.app_state


def get_engine(request: Request) -> InferenceEngine:
    return get_state(request).engine


def get_post(request: Request) -> PostProcessor:
    return get_state(request).post


def get_registry(request: Request) -> ModelRegistry:
    return get_state(request).registry


def get_jobs(request: Request) -> JobManager:
    return get_state(request).jobs


def get_redis(request: Request) -> redis.Redis | None:
    return get_state(request).redis_client
