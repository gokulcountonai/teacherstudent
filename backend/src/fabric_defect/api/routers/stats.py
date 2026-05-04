"""Live service stats by reading Redis. The inference service publishes
detection summaries on `events:detections`; this router lets the UI poll
counts when the WebSocket isn't appropriate."""
from __future__ import annotations

import time
from collections import deque
from threading import Lock

from fastapi import APIRouter, Depends

from ..deps import AppState, get_state
from ..schemas import StatsResponse

router = APIRouter()


# Module-level rolling buffer fed by the WS bridge (see ws.py)
_recent: deque[dict] = deque(maxlen=50)
_lock = Lock()
_first_ts: float = time.time()


def push_event(event: dict) -> None:
    with _lock:
        _recent.appendleft(event)


def get_recent_snapshot() -> dict:
    with _lock:
        events = list(_recent)
    processed = len(events)
    detections_total = sum(e.get("n_detections", 0) for e in events)
    latency = sum(e.get("latency_ms", 0.0) for e in events) / processed if processed else 0.0
    elapsed = time.time() - _first_ts
    fps = processed / elapsed if elapsed > 0 else 0.0
    return {
        "processed": processed,
        "dropped": 0,
        "failed": 0,
        "detections_total": detections_total,
        "latency_ema_ms": round(latency, 2),
        "avg_fps": round(fps, 2),
        "uptime_s": round(elapsed, 1),
        "recent": events,
    }


@router.get("", response_model=StatsResponse)
def stats(state: AppState = Depends(get_state)) -> StatsResponse:
    snap = get_recent_snapshot()
    return StatsResponse(**snap)
