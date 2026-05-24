## detector/

- `yolov7_trt.py` loads the `.trt` engine and exposes `infer(np.ndarray)`.
- `preprocess.py` does letterbox + BGR -> RGB + normalize.
- `postprocess.py` does NMS and drops everything that isn't COCO class 0.
