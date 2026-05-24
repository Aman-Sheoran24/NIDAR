# Benchmarks

All numbers are inference-only on the GPU. End-to-end (capture + pre + infer +
post + geo + log) is typically 1.3-1.8x the inference time.

**Device:** NVIDIA Jetson Orin Nano 8GB (Super), JetPack 6.2 (CUDA 12.6 / TRT 10.3),
MAXN_SUPER, `jetson_clocks` enabled.

## Measured (verified third-party)

| Model      | Precision | Input | Latency   | FPS   | Source                                      |
|------------|-----------|-------|-----------|-------|---------------------------------------------|
| YOLOv8n    | FP16      | 640   | 26.70 ms  | ~37   | Casar et al., Electronics 14(3):638 (2025)  |
| YOLOv8n    | INT8      | 640   | 23.16 ms  | ~43   | Casar et al. (same)                         |
| YOLO11n    | FP16      | 640   |  4.57 ms  | ~219  | Ultralytics docs (inference-only)           |
| YOLO26n    | FP16      | 640   |  4.57 ms  | ~219  | Ultralytics docs                            |
| YOLOv5n    | FP16      | 640   | ~10 ms    | ~100  | Qengineering YoloV8-TensorRT-Jetson_Nano    |

## YOLOv7-tiny on Orin Nano Super

NO first-party public benchmark exists for YOLOv7-tiny + TensorRT 10.x FP16
on Orin Nano Super. The 9 FPS / 17 FPS numbers commonly cited (Jure Spech,
Medium) are for the LEGACY Jetson Nano (Maxwell, 2019), not Orin Nano, and
should not be used.

### Triangulated estimate (this repo, to be verified by user)

| Model        | Precision | Input | Estimated latency | Estimated FPS | Notes |
|--------------|-----------|-------|-------------------|---------------|-------|
| YOLOv7-tiny  | FP16      | 640   | ~10-15 ms         | ~70-100       | inference only |
| YOLOv7-tiny  | FP16      | 416   | ~5-8 ms           | ~125-200      | inference only |

End-to-end with capture + geo + log:  **25-40 FPS realistic at 640**.

## Power

7-15 W typical during inference (Casar et al. measured 7.4-8.7 W for
YOLOv8 variants on Orin Nano). MAXN can briefly hit 25 W peak.
