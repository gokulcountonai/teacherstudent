"""Thin redis-py pub/sub wrapper with auto-reconnect."""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import redis

from ..config import Settings


def _json_default(o: Any):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, bytes):
        return o.decode("utf-8", errors="ignore")
    return str(o)


class RedisHandler:
    def __init__(self, settings: Settings, log: logging.Logger | None = None):
        self.cfg = settings
        self.log = log or logging.getLogger(__name__)
        self.client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            socket_keepalive=True,
            health_check_interval=30,
            retry_on_timeout=True,
        )
        self.client.ping()
        self.pubsub = self.client.pubsub(ignore_subscribe_messages=True)
        self.pubsub.subscribe(settings.input_channel)
        self.log.info(
            f"Subscribed to '{settings.input_channel}' on "
            f"{settings.redis_host}:{settings.redis_port}/{settings.redis_db}"
        )

    def listen(self) -> Iterator[Any]:
        backoff = 1.0
        while True:
            try:
                for msg in self.pubsub.listen():
                    if msg.get("type") != "message":
                        continue
                    backoff = 1.0
                    yield msg.get("data")
            except (redis.ConnectionError, redis.TimeoutError) as e:
                self.log.error(f"Redis connection lost: {e}; reconnecting in {backoff:.1f}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                try:
                    self.pubsub.close()
                except Exception:
                    pass
                try:
                    self.pubsub = self.client.pubsub(ignore_subscribe_messages=True)
                    self.pubsub.subscribe(self.cfg.input_channel)
                except Exception as e2:
                    self.log.error(f"Resubscribe failed: {e2}")

    def publish(self, payload: dict) -> None:
        try:
            data = json.dumps(payload, default=_json_default, separators=(",", ":"))
            self.client.publish(self.cfg.output_channel, data)
        except Exception as e:
            self.log.error(f"Publish failed (imageId={payload.get('imageId')}): {e}")

    def publish_to(self, channel: str, payload: dict) -> None:
        try:
            data = json.dumps(payload, default=_json_default, separators=(",", ":"))
            self.client.publish(channel, data)
        except Exception as e:
            self.log.error(f"Publish to '{channel}' failed: {e}")

    def close(self) -> None:
        try:
            self.pubsub.close()
        except Exception:
            pass
        try:
            self.client.close()
        except Exception:
            pass
