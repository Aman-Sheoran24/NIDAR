"""Live mode: camera + Pixhawk MAVLink -> detections with GPS."""
import argparse
import os
import sys

import cv2

# allow `python scripts/run_live.py` to find the src/ package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector.preprocess import preprocess
from src.detector.postprocess import postprocess, scale_boxes
from src.detector.yolov7_trt import YOLOv7TRT
from src.geo.camera_model import PinholeCamera
from src.geo.projection import pixel_to_gps
from src.pipeline.async_pipeline import AsyncPipeline
from src.pipeline.camera_capture import open_capture
from src.telemetry.cache import TelemetryCache
from src.telemetry.mavlink_listener import MavlinkListener
from src.utils.logger import JsonlLogger
from src.utils.visualization import draw_detections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--mavlink", required=True)
    ap.add_argument("--camera", default="csi")
    ap.add_argument("--out", default="runs/live")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cam = PinholeCamera.from_yaml(a.intrinsics)
    det = YOLOv7TRT(a.engine)
    cache = TelemetryCache()
    ml = MavlinkListener(a.mavlink, cache)
    ml.start()
    cap = open_capture(a.camera)
    logger = JsonlLogger(os.path.join(a.out, "detections.jsonl"))

    def on_det(ts, frame, dets, r, pad, telem):
        if dets.shape[0] == 0 or telem is None:
            return
        dets = scale_boxes(dets.copy(), r, pad, frame.shape)
        gps_list = []
        for x1, y1, x2, y2, conf, _ in dets:
            u, v = (x1 + x2) / 2, (y1 + y2) / 2
            agl = telem.get("rangefinder_m") or telem.get("alt_rel") or 0
            gps = pixel_to_gps(
                u, v, cam,
                telem["lat"], telem["lon"], agl,
                telem.get("roll", 0), telem.get("pitch", 0), telem.get("yaw", 0),
                telem.get("gimbal_roll", 0), telem.get("gimbal_pitch", 0),
                telem.get("gimbal_yaw", 0),
            )
            gps_list.append(gps)
            logger.write({
                "ts": ts, "u": float(u), "v": float(v), "conf": float(conf),
                "drone": {k: telem.get(k) for k in ("lat", "lon", "alt_rel", "roll", "pitch", "yaw")},
                "target": gps,
            })
        vis = draw_detections(frame.copy(), dets, gps_list)
        cv2.imwrite(os.path.join(a.out, f"det_{int(ts * 1000)}.jpg"), vis)

    pipe = AsyncPipeline(cap, det, None, preprocess, postprocess, cache, cam, on_det)
    try:
        pipe.run()
    finally:
        ml.stop()
        cap.release()
        logger.close()


if __name__ == "__main__":
    main()
