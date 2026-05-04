"""Train the patch classifier on labelled defect crops."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from ..models import PatchClassifier
from .datasets import PatchClassificationDataset

ProgressFn = Callable[[dict], None]


def train_classifier(
    dataset_dir: str | Path,
    output_path: str | Path,
    class_names: tuple[str, ...],
    *,
    image_size: int = 64,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
    val_split: float = 0.1,
    num_workers: int = 2,
    progress: ProgressFn | None = None,
    cancel_flag: Callable[[], bool] | None = None,
) -> str:
    progress = progress or (lambda _: None)
    cancel_flag = cancel_flag or (lambda: False)

    full = PatchClassificationDataset(dataset_dir, class_names, image_size=image_size, augment=True)
    n_val = max(1, int(len(full) * val_split))
    n_train = len(full) - n_val
    train_ds, val_ds = random_split(
        full, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device == "cuda"), drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device == "cuda"),
    )

    model = PatchClassifier(num_classes=len(class_names)).to(device).train()
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps)
    criterion = nn.CrossEntropyLoss()

    progress({
        "type": "start",
        "task": "classifier",
        "epochs": epochs,
        "steps_per_epoch": len(train_loader),
        "train_size": n_train,
        "val_size": n_val,
        "classes": list(class_names),
        "device": device,
    })

    step = 0
    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        if cancel_flag():
            progress({"type": "cancelled", "epoch": epoch})
            break
        model.train()
        running = 0.0
        for x, y in train_loader:
            if cancel_flag():
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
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

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                pred = model(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        acc = correct / max(1, total)
        train_loss = running / max(1, len(train_loader))
        progress({
            "type": "epoch_end",
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": acc,
        })
        if acc > best_acc:
            best_acc = acc
            output_path_p = Path(output_path)
            output_path_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), output_path_p)

    progress({"type": "done", "output": str(output_path), "best_val_accuracy": best_acc})
    return str(output_path)
