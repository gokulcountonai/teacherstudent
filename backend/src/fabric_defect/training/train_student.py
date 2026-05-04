"""Train the student network on defect-free fabric images."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..models import TeacherStudentAnomaly
from .datasets import FabricImagesDataset

ProgressFn = Callable[[dict], None]  # (event) -> None


def train_student(
    dataset_dir: str | Path,
    output_path: str | Path,
    *,
    image_size: int = 256,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = "cpu",
    num_workers: int = 2,
    progress: ProgressFn | None = None,
    cancel_flag: Callable[[], bool] | None = None,
) -> str:
    """Returns the path to the saved student state_dict."""
    progress = progress or (lambda _: None)
    cancel_flag = cancel_flag or (lambda: False)

    ds = FabricImagesDataset(dataset_dir, image_size=image_size, augment=True)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device == "cuda"), drop_last=True,
    )

    model = TeacherStudentAnomaly().to(device).train()
    # Only the student is trainable
    optim = torch.optim.AdamW(model.student.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps)

    progress({
        "type": "start",
        "task": "student",
        "epochs": epochs,
        "steps_per_epoch": len(loader),
        "dataset_size": len(ds),
        "device": device,
    })

    step = 0
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        if cancel_flag():
            progress({"type": "cancelled", "epoch": epoch})
            break
        running = 0.0
        for x in loader:
            if cancel_flag():
                progress({"type": "cancelled", "epoch": epoch, "step": step})
                break
            x = x.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            loss = model.distillation_loss(x)
            loss.backward()
            optim.step()
            scheduler.step()
            running += loss.item()
            step += 1
            if step % 10 == 0:
                progress({
                    "type": "step",
                    "epoch": epoch,
                    "step": step,
                    "total_steps": total_steps,
                    "loss": float(loss.item()),
                    "lr": scheduler.get_last_lr()[0],
                })
        epoch_loss = running / max(1, len(loader))
        progress({"type": "epoch_end", "epoch": epoch, "loss": epoch_loss})
        if epoch_loss < best_loss:
            best_loss = epoch_loss

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.student.state_dict(), output_path)
    progress({"type": "done", "output": str(output_path), "best_loss": best_loss})
    return str(output_path)
