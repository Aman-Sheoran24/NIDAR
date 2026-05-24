import numpy as np

from src.detector.postprocess import postprocess


def test_empty():
    raw = np.zeros((1, 10, 85), np.float32)
    out = postprocess(raw)
    assert out.shape[0] == 0


def test_person_only_filter():
    raw = np.zeros((1, 2, 85), np.float32)
    # person (class 0)
    raw[0, 0, :4] = [100, 100, 40, 80]
    raw[0, 0, 4] = 0.9
    raw[0, 0, 5] = 0.9
    # car (class 2)
    raw[0, 1, :4] = [200, 200, 40, 40]
    raw[0, 1, 4] = 0.9
    raw[0, 1, 5 + 2] = 0.9
    out = postprocess(raw)
    assert out.shape[0] == 1 and int(out[0, 5]) == 0
