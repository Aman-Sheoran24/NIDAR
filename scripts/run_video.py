"""Offline mode: video file + optional telemetry log -> annotated video + JSONL."""
import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector.preprocess import preprocess
from src.detector.postprocess import postprocess, scale_boxes
from src.detector.yolov7_trt import YOLOv7TRT
from src.geo.camera_model import PinholeCamera
from src.geo.projection import pixel_to_gps
from src.utils.logger import JsonlLogger
from src.utils.visualization import draw_detections


def load_telemetry(path):
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def telem_at(telem_log, t_sec):
    if telem_log is None:
        return None
    return min(telem_log, key=lambda r: abs(r["t"] - t_sec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--telemetry", default=None)
    ap.add_argument("--out", default="runs/video")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cam = PinholeCamera.from_yaml(a.intrinsics)
    det = YOLOv7TRT(a.engine)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    log = JsonlLogger(os.path.join(a.out, "detections.jsonl"))
    writer = None
    tlog = load_telemetry(a.telemetry)
    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = frame_i / fps
        inp, r, pad = preprocess(frame, det.input_shape[2])
        outs = det.infer(inp)
        raw = list(outs.values())[0]
        dets = postprocess(raw)
        gps_list = []
        if dets.shape[0]:
            dets = scale_boxes(dets, r, pad, frame.shape)
            telem = telem_at(tlog, ts)
            for x1, y1, x2, y2, conf, _ in dets:
                u, v = (x1 + x2) / 2, (y1 + y2) / 2
                gps = None
                if telem:
                    agl = telem.get("rangefinder_m") or telem.get("alt_rel") or 0
                    gps = pixel_to_gps(
                        u, v, cam, telem["lat"], telem["lon"], agl,
                        telem.get("roll", 0), telem.get("pitch", 0), telem.get("yaw", 0),
                        telem.get("gimbal_roll", 0), telem.get("gimbal_pitch", 0),
                        telem.get("gimbal_yaw", 0),
                    )
                gps_list.append(gps)
                log.write({
                    "frame": frame_i, "t": ts, "u": float(u), "v": float(v),
                    "conf": float(conf), "target": gps,
                })
        vis = draw_detections(frame.copy(), dets, gps_list) if dets.shape[0] else frame
        if writer is None:
            writer = cv2.VideoWriter(
                os.path.join(a.out, "annotated.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"), fps,
                (frame.shape[1], frame.shape[0]),
            )
        writer.write(vis)
        frame_i += 1
    if writer:
        writer.release()
    cap.release()
    log.close()
    print(f"done -> {a.out}")


if __name__ == "__main__":
    main()
