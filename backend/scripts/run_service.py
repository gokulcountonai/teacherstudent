"""Entry point: run the Redis pubsub inference service."""
from __future__ import annotations

import sys

import redis

from fabric_defect.config import get_settings
from fabric_defect.logging_setup import setup_logging
from fabric_defect.redis_bridge import DefectDetectionService


def main() -> int:
    log = setup_logging()
    settings = get_settings()
    # Pull active weights from registry if present
    try:
        from fabric_defect.registry import ModelRegistry
        registry = ModelRegistry(settings.models_dir)
        active = registry.active_paths()
        settings.teacher_weights = active.get("teacher") or settings.teacher_weights
        settings.student_weights = active.get("student") or settings.student_weights
        settings.classifier_weights = active.get("classifier") or settings.classifier_weights
    except Exception as e:
        log.warning(f"Could not load registry: {e}")

    try:
        DefectDetectionService(settings, log).run()
        return 0
    except redis.ConnectionError as e:
        log.error(f"Cannot reach Redis at {settings.redis_host}:{settings.redis_port} -> {e}")
        return 2
    except Exception:
        log.exception("Fatal error")
        return 1


if __name__ == "__main__":
    sys.exit(main())
