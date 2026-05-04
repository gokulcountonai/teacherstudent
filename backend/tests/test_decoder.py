import pickle

import cv2
import numpy as np

from fabric_defect.decoder import ImageDecoder


def _make_jpeg_bytes() -> bytes:
    img = np.full((10, 10, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_decode_pickled_bytes_latin1():
    raw = pickle.dumps(_make_jpeg_bytes())
    field = raw.decode("latin-1")
    out = ImageDecoder.decode(field)
    assert out is not None
    assert out.shape[2] == 3


def test_decode_handles_none():
    assert ImageDecoder.decode(None) is None


def test_decode_handles_empty_bytes():
    assert ImageDecoder.decode(b"") is None


def test_decode_handles_garbage():
    assert ImageDecoder.decode("not pickle, not base64, just words") is None
