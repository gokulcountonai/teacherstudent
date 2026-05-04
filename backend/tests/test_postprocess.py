import numpy as np

from fabric_defect.config import Settings
from fabric_defect.inference.postprocess import PostProcessor


def test_extract_boxes_finds_blob():
    settings = Settings(anomaly_threshold=0.5, min_box_area=16)
    pp = PostProcessor(settings)
    amap = np.zeros((64, 64), dtype=np.float32)
    amap[20:40, 20:40] = 0.9  # 20x20 hot blob
    boxes = pp.extract_boxes(amap, orig_shape=(640, 640), input_shape=(64, 64))
    assert len(boxes) == 1
    (x1, y1, x2, y2), score = boxes[0]
    # Coordinates scale 10x to original
    assert 150 < x1 < 250 and 150 < y1 < 250
    assert score > 0.7


def test_extract_boxes_empty_for_flat_map():
    settings = Settings(anomaly_threshold=0.5, min_box_area=16)
    pp = PostProcessor(settings)
    amap = np.zeros((64, 64), dtype=np.float32)
    boxes = pp.extract_boxes(amap, orig_shape=(640, 640), input_shape=(64, 64))
    assert boxes == []


def test_max_boxes_cap():
    settings = Settings(anomaly_threshold=0.5, min_box_area=4, max_boxes=3)
    pp = PostProcessor(settings)
    amap = np.zeros((64, 64), dtype=np.float32)
    # Several hot regions
    for i, j in [(2, 2), (10, 10), (20, 20), (30, 30), (40, 40)]:
        amap[i:i + 4, j:j + 4] = 0.9
    boxes = pp.extract_boxes(amap, orig_shape=(64, 64), input_shape=(64, 64))
    assert len(boxes) <= 3
