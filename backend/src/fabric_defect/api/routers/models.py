"""Model registry endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ...registry import ModelKind
from ..deps import AppState, get_state
from ..schemas import ActivateModelResponse, GenericMessage, ModelEntryOut

router = APIRouter()


@router.get("", response_model=list[ModelEntryOut])
def list_models(
    kind: str | None = None,
    state: AppState = Depends(get_state),
) -> list[ModelEntryOut]:
    k = ModelKind(kind) if kind else None
    return [ModelEntryOut(**e.to_dict()) for e in state.registry.list(k)]


@router.post("/upload", response_model=ModelEntryOut)
async def upload_weights(
    kind: str = Form(...),  # student | classifier | teacher
    file: UploadFile = File(...),
    activate: bool = Form(False),
    state: AppState = Depends(get_state),
) -> ModelEntryOut:
    if kind not in (k.value for k in ModelKind):
        raise HTTPException(400, "invalid kind")
    dst = state.settings.models_dir / f"{kind}_{file.filename}"
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty upload")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    entry = state.registry.register(
        kind=ModelKind(kind),
        path=str(dst),
        metadata={"uploaded_filename": file.filename, "size": len(raw)},
        activate=activate,
    )
    if activate:
        state.reload_active_weights()
    return ModelEntryOut(**entry.to_dict())


@router.post("/{model_id}/activate", response_model=ActivateModelResponse)
def activate(model_id: str, state: AppState = Depends(get_state)) -> ActivateModelResponse:
    entry = state.registry.activate(model_id)
    if entry is None:
        raise HTTPException(404, "model not found")
    ok = state.reload_active_weights()
    return ActivateModelResponse(
        activated_id=model_id,
        reload_succeeded=ok,
        message="activated and weights reloaded" if ok else "activated but reload failed",
    )


@router.delete("/{model_id}", response_model=GenericMessage)
def delete_model(model_id: str, state: AppState = Depends(get_state)) -> GenericMessage:
    if not state.registry.delete(model_id):
        raise HTTPException(404, "model not found")
    return GenericMessage(message="deleted")
