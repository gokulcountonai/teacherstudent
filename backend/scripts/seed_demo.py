"""Publish a few synthetic frames to channel1 to validate end-to-end wiring."""
from __future__ import annotations

import json
import pickle
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import redis


def make_synthetic_frame(h: int = 720, w: int = 1280, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = (np.full((h, w, 3), 200, dtype=np.uint8)
           + rng.integers(-15, 15, (h, w, 3), dtype=np.int16)).clip(0, 255).astype(np.uint8)
    for cx, cy, r in [(300, 250, 35), (900, 480, 50), (640, 600, 22)]:
        cv2.circle(img, (cx, cy), r, (40, 40, 40), thickness=-1)
    return img


def encode_image_field(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return pickle.dumps(buf.tobytes()).decode("latin-1")


def listener(client: redis.Redis, stop: threading.Event) -> None:
    ps = client.pubsub(ignore_subscribe_messages=True)
    ps.subscribe("channel2")
    print("[listener] subscribed to 'channel2'")
    for msg in ps.listen():
        if stop.is_set():
            break
        if msg.get("type") != "message":
            continue
        try:
            data = json.loads(msg["data"])
        except Exception:
            continue
        print(f"[listener] imageId={data.get('imageId')} dets={len(data.get('detections', []))}")


def main() -> None:
    import os
    host = os.getenv("REDIS_HOST", "localhost")
    port = int(os.getenv("REDIS_PORT", "6379"))
    client = redis.Redis(host=host, port=port, decode_responses=False)
    client.ping()

    stop = threading.Event()
    t = threading.Thread(target=listener, args=(client, stop), daemon=True)
    t.start()
    time.sleep(0.3)

    img = make_synthetic_frame()
    payload = {
        "image": encode_image_field(img),
        "imageId": "3_CAI_496940_627_Camera3_2026-05-04_11_53_37-416972_1_image.jpg",
        "filepath": "",
        "camId": "Camera3",
        "status": "",
        "type": "box",
        "roll_name": "101",
        "roll_number": 496940,
        "revcount": 627,
        "rpm_diff": "0.502617",
        "timestamp": datetime.utcnow().isoformat(),
        "msname": "1",
    }
    n = 5
    print(f"[publisher] sending {n} frames to channel1 on {host}:{port}")
    for _ in range(n):
        client.publish("channel1", json.dumps(payload))
        time.sleep(0.2)
    time.sleep(2.0)
    stop.set()


if __name__ == "__main__":
    main()
