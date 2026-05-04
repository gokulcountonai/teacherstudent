"""Decoder for the pickled `image` field in messages on channel1."""
from __future__ import annotations

import base64
import pickle
from typing import Any

import cv2
import numpy as np


class ImageDecoder:
    """Pickle-encoded image field -> BGR uint8 numpy array.

    The wire format is JSON, so the pickled bytes are typically transported as
    either a latin-1 string (lossless byte mapping) or base64. We try both
    transparently. The unpickled object can be:

    * `bytes` / `bytearray`           - encoded JPEG/PNG buffer
    * `np.ndarray` (uint8, ndim=1)    - encoded buffer as numpy
    * `np.ndarray` (ndim>=2)          - already-decoded image, returned as-is
    """

    @staticmethod
    def _to_bytes(field_value: Any) -> bytes | None:
        if field_value is None:
            return None
        if isinstance(field_value, (bytes, bytearray)):
            return bytes(field_value)
        if isinstance(field_value, str):
            try:
                return field_value.encode("latin-1")
            except Exception:
                pass
            try:
                return base64.b64decode(field_value)
            except Exception:
                return None
        return None

    @classmethod
    def decode(cls, image_field: Any) -> np.ndarray | None:
        raw = cls._to_bytes(image_field)
        if not raw:
            return None
        try:
            obj = pickle.loads(raw)
        except Exception:
            # Some senders ship raw bytes without pickling
            obj = raw

        try:
            if isinstance(obj, (bytes, bytearray, memoryview)):
                buf = np.frombuffer(obj, dtype=np.uint8)
                return cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if isinstance(obj, np.ndarray):
                if obj.ndim == 1 and obj.dtype == np.uint8:
                    return cv2.imdecode(obj, cv2.IMREAD_COLOR)
                if obj.ndim >= 2:
                    return obj
        except Exception:
            return None
        return None
