"""The pubsub-driven inference service."""
from __future__ import annotations

import json
import logging
import queue
import signal
import threading
import time
from collections import deque
from typing import Any

from ..config import Settings
from ..decoder import ImageDecoder
from ..inference import InferenceEngine, PostProcessor
from .handler import RedisHandler

# Channel where the API can subscribe for live frontend events
LIVE_EVENTS_CHANNEL = "events:detections"


class Stats:
    def __init__(self) -> None:
        self.processed = 0
        self.dropped = 0
        self.failed = 0
        self.latency_ema_ms = 0.0
        self.detections_total = 0
        self.start_ts = time.time()
        self.last_ts = self.start_ts
        self.recent: deque[dict] = deque(maxlen=20)
        self._lock = threading.Lock()

    def record(self, dt_ms: float, n_dets: int, summary: dict) -> None:
        with self._lock:
            self.processed += 1
            self.detections_total += n_dets
            self.latency_ema_ms = (
                dt_ms if self.latency_ema_ms == 0.0
                else 0.95 * self.latency_ema_ms + 0.05 * dt_ms
            )
            self.last_ts = time.time()
            self.recent.appendleft(summary)

    def fail(self) -> None:
        with self._lock:
            self.failed += 1

    def drop(self) -> None:
        with self._lock:
            self.dropped += 1

    def snapshot(self) -> dict:
        with self._lock:
            elapsed = time.time() - self.start_ts
            fps = self.processed / elapsed if elapsed > 0 else 0.0
            return {
                "processed": self.processed,
                "dropped": self.dropped,
                "failed": self.failed,
                "detections_total": self.detections_total,
                "latency_ema_ms": round(self.latency_ema_ms, 2),
                "avg_fps": round(fps, 2),
                "uptime_s": round(elapsed, 1),
                "recent": list(self.recent),
            }


class DefectDetectionService:
    """Subscribes to channel1, runs the pipeline, publishes to channel2."""

    def __init__(self, settings: Settings, log: logging.Logger | None = None):
        self.cfg = settings
        self.log = log or logging.getLogger(__name__)

        self.engine = InferenceEngine(settings, self.log)
        self.post = PostProcessor(settings)
        self.redis = RedisHandler(settings, self.log)

        self.task_q: queue.Queue = queue.Queue(maxsize=settings.queue_max)
        self.stop_event = threading.Event()
        self.workers: list[threading.Thread] = []
        self.stats = Stats()

    # ---- per-frame pipeline --------------------------------------------
    def _handle(self, raw_msg: Any) -> None:
        try:
            if isinstance(raw_msg, (bytes, bytearray)):
                raw_msg = raw_msg.decode("utf-8", errors="ignore")
            payload = json.loads(raw_msg)
        except Exception as e:
            self.log.warning(f"Malformed JSON skipped: {e}")
            return

        image_id = payload.get("imageId", "?")
        img = ImageDecoder.decode(payload.get("image"))
        if img is None or img.size == 0:
            self.log.warning(f"Image decode failed; skipping imageId={image_id}")
            return

        t0 = time.time()
        amap, orig_shape, input_shape = self.engine.compute_anomaly_map(img)
        boxes_scores = self.post.extract_boxes(amap, orig_shape, input_shape)
        patches = self.post.crop_patches(img, boxes_scores)
        labels = self.engine.classify_patches(patches)
        dt_ms = (time.time() - t0) * 1000.0

        detections = []
        for (bbox, score), (cls_name, cls_conf) in zip(boxes_scores, labels, strict=False):
            detections.append({
                "class": cls_name,
                "score": round(score, 4),
                "class_confidence": round(cls_conf, 4),
                "bbox": [int(v) for v in bbox],
            })

        output = dict(payload)
        if self.cfg.strip_image_in_output:
            output["image"] = ""
        output["detections"] = detections

        self.redis.publish(output)

        # Lightweight summary on a separate channel for the UI
        summary = {
            "imageId": image_id,
            "camId": payload.get("camId"),
            "roll_number": payload.get("roll_number"),
            "timestamp": payload.get("timestamp"),
            "n_detections": len(detections),
            "classes": [d["class"] for d in detections],
            "max_score": max((d["score"] for d in detections), default=0.0),
            "latency_ms": round(dt_ms, 2),
            "shape": [orig_shape[0], orig_shape[1]],
        }
        self.redis.publish_to(LIVE_EVENTS_CHANNEL, summary)
        self.stats.record(dt_ms, len(detections), summary)

    # ---- worker --------------------------------------------------------
    def _worker(self, idx: int) -> None:
        self.log.info(f"Worker-{idx} started")
        while not self.stop_event.is_set():
            try:
                raw = self.task_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._handle(raw)
            except Exception as e:
                self.stats.fail()
                self.log.exception(f"Worker-{idx} pipeline error: {e}")
            finally:
                self.task_q.task_done()
        self.log.info(f"Worker-{idx} stopped")

    # ---- stats reporter ------------------------------------------------
    def _stats_loop(self, interval: float = 10.0) -> None:
        while not self.stop_event.wait(interval):
            s = self.stats.snapshot()
            self.log.info(
                f"stats | processed={s['processed']} dropped={s['dropped']} "
                f"failed={s['failed']} qsize={self.task_q.qsize()}/{self.cfg.queue_max} "
                f"avg_fps={s['avg_fps']:.1f} latency_ema={s['latency_ema_ms']:.1f}ms"
            )

    # ---- run -----------------------------------------------------------
    def run(self) -> None:
        for i in range(self.cfg.num_workers):
            t = threading.Thread(target=self._worker, args=(i,), daemon=True, name=f"worker-{i}")
            t.start()
            self.workers.append(t)
        threading.Thread(target=self._stats_loop, daemon=True, name="stats").start()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: self.stop_event.set())
            except (ValueError, OSError):
                pass

        self.log.info(
            f"Service running | workers={self.cfg.num_workers} "
            f"in='{self.cfg.input_channel}' out='{self.cfg.output_channel}'"
        )
        try:
            for raw in self.redis.listen():
                if self.stop_event.is_set():
                    break
                if raw is None:
                    continue
                try:
                    self.task_q.put_nowait(raw)
                except queue.Full:
                    self.stats.drop()
                    if not self.cfg.drop_when_full:
                        self.task_q.put(raw)
        except KeyboardInterrupt:
            self.log.info("KeyboardInterrupt received")
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.log.info("Shutting down...")
        self.stop_event.set()
        for w in self.workers:
            w.join(timeout=2.0)
        self.redis.close()
        self.log.info("Service stopped cleanly.")
