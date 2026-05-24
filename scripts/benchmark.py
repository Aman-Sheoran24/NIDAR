"""Inference-only benchmark for a built TRT engine."""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector.yolov7_trt import YOLOv7TRT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--iters", type=int, default=500)
    a = ap.parse_args()
    det = YOLOv7TRT(a.engine)
    shape = det.input_shape
    print("input shape:", shape)
    dummy = np.random.randn(*shape).astype(np.float32)
    for _ in range(20):
        det.infer(dummy)
    t0 = time.perf_counter()
    for _ in range(a.iters):
        det.infer(dummy)
    dt = time.perf_counter() - t0
    print(f"{a.iters / dt:.1f} FPS  |  {1000 * dt / a.iters:.2f} ms/inference (TRT only)")


if __name__ == "__main__":
    main()
