"""Anomaly map -> bounding boxes + scores."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import Settings


class PostProcessor:
    def __init__(self, settings: Settings):
        self.cfg = settings
        self._kernel = np.ones((settings.morph_kernel, settings.morph_kernel), np.uint8)

    def extract_boxes(
        self,
        anomaly_map: np.ndarray,
        orig_shape: tuple[int, int],
        input_shape: tuple[int, int],
    ) -> list[tuple[tuple[int, int, int, int], float]]:
        """Threshold -> morph close -> contours -> filtered boxes (orig coords)."""
        H0, W0 = orig_shape
        Hs, Ws = input_shape
        mask = (anomaly_map > self.cfg.anomaly_threshold).astype(np.uint8) * 255
        if mask.sum() == 0:
            return []

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        sx = W0 / float(Ws)
        sy = H0 / float(Hs)
        results: list[tuple[tuple[int, int, int, int], float]] = []

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < self.cfg.min_box_area:
                continue
            region = anomaly_map[y:y + h, x:x + w]
            if region.size == 0:
                continue
            score = float(region.mean())

            x1 = max(0, int(round(x * sx)))
            y1 = max(0, int(round(y * sy)))
            x2 = min(W0, int(round((x + w) * sx)))
            y2 = min(H0, int(round((y + h) * sy)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            results.append(((x1, y1, x2, y2), score))

        results.sort(key=lambda b: b[1], reverse=True)
        return results[: self.cfg.max_boxes]

    @staticmethod
    def crop_patches(
        image: np.ndarray,
        boxes_scores: list[tuple[tuple[int, int, int, int], float]],
    ) -> list[np.ndarray]:
        out = []
        for (x1, y1, x2, y2), _ in boxes_scores:
            patch = image[y1:y2, x1:x2]
            if patch.size == 0:
                patch = np.zeros((4, 4, 3), dtype=np.uint8)
            out.append(patch)
        return out
