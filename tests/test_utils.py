import numpy as np
from src.utils import normalize, cosine_similarity, box_iou

def test_cosine_similarity_identical():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(a, a) > 0.999

def test_iou_identical_boxes():
    assert abs(box_iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 1e-6

def test_normalize_unit_length():
    out = normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-6
