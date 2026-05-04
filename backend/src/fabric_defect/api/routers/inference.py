"""Single-image inference and validation endpoints."""
from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ...inference import InferenceEngine, PostProcessor
from ..deps import AppState, get_state
from ..schemas import Detection, InferenceResponse, ValidationGT, ValidationResult

router = APIRouter()


def _decode_upload(file: UploadFile, raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _run_pipeline(
    engine: InferenceEngine,
    post: PostProcessor,
    image: np.ndarray,
) -> tuple[list[dict], float, np.ndarray]:
    t0 = time.time()
    amap, orig_shape, input_shape = engine.compute_anomaly_map(image)
    boxes_scores = post.extract_boxes(amap, orig_shape, input_shape)
    patches = post.crop_patches(image, boxes_scores)
    labels = engine.classify_patches(patches)
    dt_ms = (time.time() - t0) * 1000.0

    detections = []
    for (bbox, score), (cls_name, cls_conf) in zip(boxes_scores, labels, strict=False):
        detections.append({
            "class": cls_name,
            "score": round(float(score), 4),
            "class_confidence": round(float(cls_conf), 4),
            "bbox": [int(v) for v in bbox],
        })
    return detections, dt_ms, amap


def _amap_png_b64(amap: np.ndarray) -> str:
    """Encode the [0,1] anomaly map as a heatmap PNG in base64."""
    a = (np.clip(amap, 0.0, 1.0) * 255.0).astype(np.uint8)
    heat = cv2.applyColorMap(a, cv2.COLORMAP_JET)
    ok, buf = cv2.imencode(".png", heat)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


@router.post("/single", response_model=InferenceResponse)
async def infer_single(
    file: UploadFile = File(...),
    return_heatmap: bool = Form(False),
    save_upload: bool = Form(False),
    state: AppState = Depends(get_state),
) -> InferenceResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="empty upload")
    img = _decode_upload(file, raw)
    if img is None:
        raise HTTPException(status_code=400, detail="cannot decode image")

    detections, dt_ms, amap = _run_pipeline(state.engine, state.post, img)

    image_id = file.filename or uuid.uuid4().hex[:12]
    if save_upload:
        out_dir = state.settings.uploads_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        Path(out_dir / image_id).write_bytes(raw)

    H, W = img.shape[:2]
    return InferenceResponse(
        image_id=image_id,
        width=int(W),
        height=int(H),
        n_detections=len(detections),
        detections=[Detection(**d) for d in detections],
        latency_ms=round(dt_ms, 2),
        anomaly_map_b64=(_amap_png_b64(amap) if return_heatmap else None),
    )


@router.post("/validate", response_model=ValidationResult)
async def validate_one(
    file: UploadFile = File(...),
    ground_truth: str = Form(...),  # JSON-encoded ValidationGT
    iou_threshold: float = Form(0.3),
    state: AppState = Depends(get_state),
) -> ValidationResult:
    raw = await file.read()
    img = _decode_upload(file, raw)
    if img is None:
        raise HTTPException(status_code=400, detail="cannot decode image")
    try:
        gt = ValidationGT.model_validate_json(ground_truth)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"bad ground_truth JSON: {e}") from e
    if len(gt.boxes) != len(gt.classes):
        raise HTTPException(status_code=400, detail="boxes and classes must align")

    detections, _dt, _ = _run_pipeline(state.engine, state.post, img)

    matched = 0
    iou_sum = 0.0
    cls_correct = 0
    used_pred = set()
    for gt_box, gt_cls in zip(gt.boxes, gt.classes, strict=False):
        best_iou = 0.0
        best_idx = -1
        for i, d in enumerate(detections):
            if i in used_pred:
                continue
            v = _iou(d["bbox"], gt_box)
            if v > best_iou:
                best_iou = v
                best_idx = i
        if best_idx >= 0 and best_iou >= iou_threshold:
            used_pred.add(best_idx)
            matched += 1
            iou_sum += best_iou
            if detections[best_idx]["class"] == gt_cls:
                cls_correct += 1

    return ValidationResult(
        image_id=file.filename or "",
        n_pred=len(detections),
        n_gt=len(gt.boxes),
        matched=matched,
        iou_mean=round(iou_sum / matched, 4) if matched else 0.0,
        classification_accuracy=round(cls_correct / matched, 4) if matched else 0.0,
        detections=[Detection(**d) for d in detections],
    )


@router.post("/batch")
async def infer_batch(
    files: list[UploadFile] = File(...),
    state: AppState = Depends(get_state),
) -> dict:
    """Run inference on a list of images. Returns per-image results."""
    results = []
    for f in files:
        raw = await f.read()
        img = _decode_upload(f, raw)
        if img is None:
            results.append({"image_id": f.filename, "error": "decode_failed"})
            continue
        detections, dt_ms, _ = _run_pipeline(state.engine, state.post, img)
        H, W = img.shape[:2]
        results.append({
            "image_id": f.filename,
            "width": int(W),
            "height": int(H),
            "n_detections": len(detections),
            "detections": detections,
            "latency_ms": round(dt_ms, 2),
        })
    n_failed = sum(1 for r in results if "error" in r)
    return {"n_total": len(results), "n_failed": n_failed, "results": results}
