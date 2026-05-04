"""WebSocket endpoints:

* `/api/ws/events` — live detection summaries from the inference service.
* `/api/ws/training/{job_id}` — live progress events for a training job.
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from ..redis_bridge.service import LIVE_EVENTS_CHANNEL  # noqa: TID252
from .deps import AppState
from .routers.stats import push_event

log = logging.getLogger("fabric_defect.api.ws")


def register_ws_routes(app: FastAPI) -> None:
    @app.websocket("/api/ws/events")
    async def ws_events(ws: WebSocket):
        await ws.accept()
        state: AppState = ws.app.state.app_state
        if state.redis_client is None:
            await ws.send_json({"error": "redis_unavailable"})
            await ws.close()
            return

        loop = asyncio.get_running_loop()
        pubsub = state.redis_client.pubsub(ignore_subscribe_messages=True)
        await loop.run_in_executor(None, pubsub.subscribe, LIVE_EVENTS_CHANNEL)
        log.info("WS client connected to /api/ws/events")
        try:
            while True:
                msg = await loop.run_in_executor(None, lambda: pubsub.get_message(timeout=1.0))
                if msg is None:
                    # heartbeat keeps proxies happy
                    try:
                        await ws.send_json({"type": "ping"})
                    except Exception:
                        break
                    continue
                if msg.get("type") != "message":
                    continue
                try:
                    data = msg["data"]
                    if isinstance(data, (bytes, bytearray)):
                        data = data.decode("utf-8", errors="ignore")
                    event = json.loads(data)
                    push_event(event)
                    await ws.send_json({"type": "detection", "event": event})
                except WebSocketDisconnect:
                    break
                except Exception as e:
                    log.debug(f"ws send error: {e}")
                    break
        finally:
            try:
                await loop.run_in_executor(None, pubsub.close)
            except Exception:
                pass
            log.info("WS client disconnected from /api/ws/events")

    @app.websocket("/api/ws/training/{job_id}")
    async def ws_training(ws: WebSocket, job_id: str):
        await ws.accept()
        state: AppState = ws.app.state.app_state
        job = state.jobs.get(job_id)
        if job is None:
            await ws.send_json({"error": "job_not_found"})
            await ws.close()
            return

        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)

        def on_event(ev: dict) -> None:
            # Called from the training thread; bounce onto the loop
            try:
                loop.call_soon_threadsafe(q.put_nowait, ev)
            except Exception:
                pass

        state.jobs.subscribe(job_id, on_event)
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                except TimeoutError:
                    await ws.send_json({"type": "ping"})
                    continue
                await ws.send_json(ev)
                if ev.get("type") == "final":
                    break
        except WebSocketDisconnect:
            pass
        finally:
            state.jobs.unsubscribe(job_id, on_event)
