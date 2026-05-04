"""Training endpoints: dataset upload, job submission, job status."""
from __future__ import annotations

import shutil
import uuid
import zipfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ..deps import AppState, get_state
from ..schemas import (
    DatasetUploadResponse,
    GenericMessage,
    JobDetails,
    JobSummary,
    TrainClassifierRequest,
    TrainStudentRequest,
)

router = APIRouter()


# ---- Datasets ----------------------------------------------------------
@router.post("/datasets/upload", response_model=DatasetUploadResponse)
async def upload_dataset(
    name: str = Form(...),
    kind: str = Form(...),  # "student" | "classifier"
    file: UploadFile = File(...),
    state: AppState = Depends(get_state),
) -> DatasetUploadResponse:
    """Accept a zip of images and extract under `data/datasets/<name>/`.

    Layout inside the zip:
      * Student datasets: flat folder of defect-free images.
      * Classifier datasets: one subfolder per class (defect/, dust/, ...).
    """
    if kind not in ("student", "classifier"):
        raise HTTPException(400, "kind must be 'student' or 'classifier'")
    if not name.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(400, "name must be alphanumeric (with - or _)")

    dst = state.settings.datasets_dir / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    # Save the upload then extract
    tmp_zip = state.settings.uploads_dir / f"{uuid.uuid4().hex[:8]}.zip"
    tmp_zip.parent.mkdir(parents=True, exist_ok=True)
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty upload")
    tmp_zip.write_bytes(raw)
    try:
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(dst)
    except zipfile.BadZipFile:
        shutil.rmtree(dst, ignore_errors=True)
        raise HTTPException(400, "uploaded file is not a valid zip") from None
    finally:
        tmp_zip.unlink(missing_ok=True)

    # Flatten one level if archive contains a single root folder
    children = list(dst.iterdir())
    if len(children) == 1 and children[0].is_dir():
        nested = children[0]
        for p in nested.iterdir():
            shutil.move(str(p), str(dst / p.name))
        nested.rmdir()

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [p for p in dst.rglob("*") if p.suffix.lower() in image_exts]
    classes: list[str] | None = None
    if kind == "classifier":
        classes = sorted([d.name for d in dst.iterdir() if d.is_dir()])

    return DatasetUploadResponse(
        name=name,
        path=str(dst),
        n_files=len(files),
        classes=classes,
    )


@router.get("/datasets")
def list_datasets(state: AppState = Depends(get_state)) -> dict:
    out = []
    if state.settings.datasets_dir.exists():
        for d in sorted(state.settings.datasets_dir.iterdir()):
            if not d.is_dir():
                continue
            image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            files = [p for p in d.rglob("*") if p.suffix.lower() in image_exts]
            classes = sorted([sd.name for sd in d.iterdir() if sd.is_dir()])
            out.append({
                "name": d.name,
                "path": str(d),
                "n_files": len(files),
                "classes": classes,
            })
    return {"datasets": out}


@router.delete("/datasets/{name}", response_model=GenericMessage)
def delete_dataset(name: str, state: AppState = Depends(get_state)) -> GenericMessage:
    target = state.settings.datasets_dir / name
    if not target.exists() or not target.is_dir():
        raise HTTPException(404, "dataset not found")
    shutil.rmtree(target)
    return GenericMessage(message=f"dataset '{name}' deleted")


# ---- Jobs --------------------------------------------------------------
@router.get("/jobs", response_model=list[JobSummary])
def list_jobs(state: AppState = Depends(get_state)) -> list[JobSummary]:
    return [JobSummary(**j) for j in state.jobs.list_jobs()]


@router.get("/jobs/{job_id}", response_model=JobDetails)
def get_job(job_id: str, state: AppState = Depends(get_state)) -> JobDetails:
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return JobDetails(**job.to_summary(), events=list(job.events))


@router.post("/jobs/{job_id}/cancel", response_model=GenericMessage)
def cancel_job(job_id: str, state: AppState = Depends(get_state)) -> GenericMessage:
    if not state.jobs.cancel(job_id):
        raise HTTPException(404, "job not found")
    return GenericMessage(message="cancellation requested")


@router.post("/student", response_model=JobSummary)
def submit_student(req: TrainStudentRequest, state: AppState = Depends(get_state)) -> JobSummary:
    if not Path(req.dataset_dir).exists():
        raise HTTPException(400, f"dataset_dir does not exist: {req.dataset_dir}")
    params = req.model_dump(exclude={"dataset_dir"})
    job_id = state.jobs.submit_student(req.dataset_dir, params)
    return JobSummary(**state.jobs.get(job_id).to_summary())


@router.post("/classifier", response_model=JobSummary)
def submit_classifier(
    req: TrainClassifierRequest,
    state: AppState = Depends(get_state),
) -> JobSummary:
    if not Path(req.dataset_dir).exists():
        raise HTTPException(400, f"dataset_dir does not exist: {req.dataset_dir}")
    params = req.model_dump(exclude={"dataset_dir"})
    if not params.get("class_names"):
        params["class_names"] = list(state.settings.class_names)
    job_id = state.jobs.submit_classifier(req.dataset_dir, params)
    return JobSummary(**state.jobs.get(job_id).to_summary())
