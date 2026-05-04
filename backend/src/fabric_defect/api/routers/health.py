"""Health & service info."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from ... import __version__
from ..deps import AppState, get_state
from ..schemas import HealthResponse, SettingsPatch, SettingsView

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(state: AppState = Depends(get_state)) -> HealthResponse:
    redis_ok = False
    if state.redis_client is not None:
        try:
            redis_ok = bool(state.redis_client.ping())
        except Exception:
            redis_ok = False
    return HealthResponse(
        status="ok",
        version=__version__,
        device=state.engine.device.type,
        redis_connected=redis_ok,
    )


@router.get("/config", response_model=SettingsView)
def get_config(state: AppState = Depends(get_state)) -> SettingsView:
    s = state.settings
    return SettingsView(
        redis_host=s.redis_host,
        redis_port=s.redis_port,
        input_channel=s.input_channel,
        output_channel=s.output_channel,
        device=s.resolved_device,
        use_half=s.use_half,
        input_size=s.input_size,
        classifier_size=s.classifier_size,
        anomaly_threshold=s.anomaly_threshold,
        min_box_area=s.min_box_area,
        max_boxes=s.max_boxes,
        num_workers=s.num_workers,
        class_names=list(s.class_names),
    )


@router.patch("/config", response_model=SettingsView)
def patch_config(
    patch: SettingsPatch,
    state: AppState = Depends(get_state),
) -> SettingsView:
    s = state.settings
    if patch.anomaly_threshold is not None:
        s.anomaly_threshold = float(patch.anomaly_threshold)
    if patch.min_box_area is not None:
        s.min_box_area = int(patch.min_box_area)
    if patch.max_boxes is not None:
        s.max_boxes = int(patch.max_boxes)
    # Rebuild post-processor with new thresholds
    from ...inference import PostProcessor
    state.post = PostProcessor(s)
    return get_config(state)
