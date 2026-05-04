"""Inference engine: pre-process, run anomaly + classifier, post-process."""
from __future__ import annotations

import logging
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..config import Settings
from ..models import PatchClassifier, TeacherStudentAnomaly


class InferenceEngine:
    """Wraps both models with FP16 mixed precision, normalization, and warmup."""

    def __init__(self, settings: Settings, log: logging.Logger | None = None):
        self.cfg = settings
        self.log = log or logging.getLogger(__name__)
        self.device = torch.device(settings.resolved_device)
        self.use_half = settings.use_half and self.device.type == "cuda"
        self.dtype = torch.float16 if self.use_half else torch.float32

        self.anomaly_model = TeacherStudentAnomaly().to(self.device).eval()
        self.classifier = PatchClassifier(num_classes=len(settings.class_names)).to(self.device).eval()
        self._load_weights()
        if self.use_half:
            self.anomaly_model = self.anomaly_model.half()
            self.classifier = self.classifier.half()

        # ImageNet normalization buffers, on device
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype)
        self._mean = mean.view(1, 3, 1, 1)
        self._std = std.view(1, 3, 1, 1)

        self._warmup()
        self.log.info(
            f"InferenceEngine ready | device={self.device.type} fp16={self.use_half} "
            f"input={settings.input_size} patch={settings.classifier_size}"
        )

    # ---- weight loading -------------------------------------------------
    def _load_weights(self) -> None:
        targets = [
            ("teacher", self.anomaly_model.teacher, self.cfg.teacher_weights),
            ("student", self.anomaly_model.student, self.cfg.student_weights),
            ("classifier", self.classifier, self.cfg.classifier_weights),
        ]
        for name, mod, path in targets:
            if not path:
                continue
            if not os.path.exists(path):
                self.log.warning(f"{name} weights not found at '{path}', using current init")
                continue
            try:
                state = torch.load(path, map_location=self.device)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                missing, unexpected = mod.load_state_dict(state, strict=False)
                self.log.info(
                    f"Loaded {name} from '{path}' "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})"
                )
            except Exception as e:
                self.log.error(f"Failed loading {name} weights: {e}")

    # ---- weight reload (called by API on activation) --------------------
    def reload_weights(self, teacher: str | None, student: str | None, classifier: str | None) -> None:
        self.cfg.teacher_weights = teacher
        self.cfg.student_weights = student
        self.cfg.classifier_weights = classifier
        # Re-init heads then re-apply weights, so half() doesn't double-apply
        self.anomaly_model.float()
        self.classifier.float()
        self._load_weights()
        if self.use_half:
            self.anomaly_model = self.anomaly_model.half()
            self.classifier = self.classifier.half()
        self._warmup()
        self.log.info("Weights reloaded successfully")

    # ---- warmup ---------------------------------------------------------
    def _warmup(self) -> None:
        with torch.inference_mode():
            s = self.cfg.input_size
            cs = self.cfg.classifier_size
            d_anom = torch.zeros((1, 3, s, s), device=self.device, dtype=self.dtype)
            d_cls = torch.zeros((1, 3, cs, cs), device=self.device, dtype=self.dtype)
            for _ in range(2):
                self.anomaly_model(d_anom)
                self.classifier(d_cls)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    # ---- public API -----------------------------------------------------
    @torch.inference_mode()
    def compute_anomaly_map(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
        """Returns (anomaly_map[0,1] at model resolution, original (H,W), input (H,W))."""
        H0, W0 = image_bgr.shape[:2]
        s = self.cfg.input_size
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_AREA)

        t = torch.from_numpy(resized).to(self.device, non_blocking=True)
        t = t.permute(2, 0, 1).unsqueeze(0).to(self.dtype).div_(255.0)
        t = (t - self._mean) / self._std

        amap = self.anomaly_model(t).squeeze(0).squeeze(0)
        amin, amax = amap.min(), amap.max()
        if (amax - amin) > 1e-8:
            amap = (amap - amin) / (amax - amin)
        else:
            amap = torch.zeros_like(amap)
        return amap.float().cpu().numpy(), (H0, W0), (s, s)

    @torch.inference_mode()
    def classify_patches(self, patches: list[np.ndarray]) -> list[tuple[str, float]]:
        if not patches:
            return []
        cs = self.cfg.classifier_size
        arr = np.empty((len(patches), cs, cs, 3), dtype=np.uint8)
        for i, p in enumerate(patches):
            if p.size == 0:
                arr[i] = 0
                continue
            rgb = cv2.cvtColor(p, cv2.COLOR_BGR2RGB)
            arr[i] = cv2.resize(rgb, (cs, cs), interpolation=cv2.INTER_AREA)

        t = torch.from_numpy(arr).to(self.device, non_blocking=True)
        t = t.permute(0, 3, 1, 2).to(self.dtype).div_(255.0)
        t = (t - self._mean) / self._std

        logits = self.classifier(t)
        probs = F.softmax(logits.float(), dim=1).cpu().numpy()
        out: list[tuple[str, float]] = []
        for p in probs:
            idx = int(p.argmax())
            out.append((self.cfg.class_names[idx], float(p[idx])))
        return out
