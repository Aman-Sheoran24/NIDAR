# NIDAR

Person detection on a Jetson Orin Nano, on a drone, with the **real-world GPS coordinates of the person** — not just the drone's GPS.

I built the original version of this for [NIDAR](https://nidar.org.in/) — the National Innovation Challenge for Drone Application & Research, run by MeitY and the Drone Federation India. Our team's Scout drone had to fly autonomously over a simulated disaster zone, find survivors, and hand off their locations to a Deliver drone. The fun part of that problem isn't really the detection (YOLO does that part), it's everything around it: getting it to run fast on a 7-watt board, reading telemetry off the Pixhawk in sync with the frames, and doing the math to turn a pixel into a latitude/longitude that you can actually fly another vehicle to.

After the competition I had this code spread across three repos, two laptops, a `final_FINAL_v2.py`, and a notebook that only ran on a Tuesday. This repo is me cleaning it up so the next person (probably future me) doesn't have to dig through that mess.

## What this repo does

1. **Person detection.** YOLOv7-tiny, ONLY the person class (COCO 0). I drop the other 79 classes in postprocess. On a Jetson with 8 GB shared between CPU and GPU, throwing away things you don't need actually matters.
2. **Geo-coordinate extraction for the detected person.** This is the bit I want to be clear about: I do **not** save the photo and try to figure out coordinates from EXIF afterwards. I take the bounding box centre pixel, back-project it through the camera intrinsics into a ray, rotate that ray into the NED world frame using the drone's attitude and gimbal angles from MAVLink, intersect it with the ground plane at the drone's AGL altitude, and then convert the meters offset to lat/lon using `pyproj.Geod.fwd`. The math is in `docs/GEO_PROJECTION_MATH.md`.
3. **Jetson Orin Nano optimisation.** PyTorch -> ONNX -> TensorRT FP16 engine, CUDA stream, threaded pipeline so capture/inference/telemetry don't block each other.
4. **Two modes:** live (CSI or USB camera + Pixhawk MAVLink) and offline (video file + optional telemetry log) for demos.

## What this repo doesn't do

It is **not** the whole NIDAR stack. There is no mission planner, no path planner, no delivery handoff, no SAR pattern, no swarm coordination. It's one piece — the perception + georeferencing piece — that you can drop into a larger system. I want it to do one thing well.

## Why these choices

- **YOLOv7-tiny over YOLOv8/v11**: I had v7 already trained for our domain and it was the model we submitted with. v8/v11 are arguably faster on Orin Nano per Ultralytics' own benchmarks, but I am not re-training the project to chase 5 ms. If you're starting from zero, use v11n — the file layout here will accommodate it with a different ONNX export script.
- **FP16 over INT8**: Casar et al. (2025) measured YOLOv8n on the Orin Nano at 23.16 ms INT8 vs 26.70 ms FP16 — a 13 % speedup for an extra calibration step and a small accuracy hit. Not worth it for a first pass. INT8 is left as a switch in `build_trt_engine.py`.
- **Telemetry-based geo-projection, not photo analysis**: a photograph from a drone has no ground GPS in it. You can fake it with EXIF GPS, but EXIF GPS is the *camera's* position, not the subject's. The only way to get the subject's GPS is to do the geometry properly.
- **Jetson Orin Nano (not Pi 5, not Coral)**: TensorRT, 67 TOPS in Super mode, and runs CUDA Python out of the box. I lost a week on a Raspberry Pi 4 with a Coral before switching.

## Quick start

```bash
git clone https://github.com/Aman-Sheoran24/NIDAR.git
cd NIDAR
pip install -r requirements.txt
# grab a sample video and a yolov7-tiny.pt from WongKinYiu/yolov7 release
python scripts/convert_to_onnx.py --weights models/yolov7-tiny.pt --img-size 640
python scripts/build_trt_engine.py --onnx models/yolov7-tiny.onnx --engine models/yolov7-tiny.trt --fp16
python scripts/run_video.py --video examples/sample.mp4 \
       --engine models/yolov7-tiny.trt \
       --telemetry examples/sample_telemetry.json \
       --intrinsics configs/camera_intrinsics.yaml \
       --out runs/demo
```

The offline mode uses a pre-recorded telemetry log (one row per timestamp) so you can see the geo-projection working without a real Pixhawk.

## Live mode on the Jetson

1. Flash JetPack 6.2 (CUDA 12.6 / TRT 10.3 / cuDNN 9.3) — see `docs/JETSON_SETUP.md`.
2. `sudo nvpmodel -m 0 && sudo jetson_clocks` (MAXN).
3. Calibrate your camera: `python scripts/calibrate_camera.py --pattern 9x6 --square 0.025 --output configs/camera_intrinsics.yaml`.
4. Wire the Pixhawk telemetry port to the Jetson UART (`/dev/ttyTHS1` on the Orin Nano dev kit) at 921600 baud, or use USB at `/dev/ttyACM0`.
5. Run:
   ```bash
   python scripts/run_live.py \
     --engine models/yolov7-tiny.trt \
     --intrinsics configs/camera_intrinsics.yaml \
     --mavlink /dev/ttyTHS1:921600 \
     --camera csi \
     --out runs/flight_$(date +%F_%H%M)
   ```

## Limitations (honest ones)

- **GPS accuracy of the *person*** is bounded by: drone GPS (~2 m on consumer u-blox), AGL altitude error (this dominates above 30 m — use a rangefinder), attitude error from EKF (~0.5°), and camera calibration error. With nadir-looking IMX219 at 30 m AGL and a decent calibration I see ±2–5 m error in practice.
- **Flat ground assumption.** I project onto a horizontal plane at the drone's home-relative altitude. Over hilly terrain this is wrong by the slope × distance. If you have a DEM, plug it into `src/geo/projection.py:intersect_ground_ray`.
- **Camera calibration is sensitive.** A bad intrinsic gives a confidently wrong lat/lon, which is worse than no lat/lon. Reprojection error should be under 0.5 px before you trust the output.
- **No first-party benchmark for YOLOv7-tiny on Orin Nano Super** exists in public sources. Numbers in `docs/BENCHMARKS.md` are clearly labelled as *estimates* triangulated from YOLO11n and YOLOv8n measured values.

## Architecture (one-glance)

```
   +----------------+     +----------------+     +-----------------+
   | Camera capture | --> | TRT inference  | --> | Geo-project +   |
   | (GStreamer/cv2)|     | (FP16, CUDA    |     | log JSONL + JPG |
   +----------------+     |  stream)       |     +-----------------+
                          +----------------+              ^
                                                          |
                          +-------------------------------+
                          | MAVLink listener thread       |
                          | (pymavlink, timestamped cache)|
                          +-------------------------------+
```

`docs/ARCHITECTURE.md` has the full version.

## Acknowledgements
- [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) for the model and `export.py`.
- ArduPilot project and `pymavlink`.
- `pyproj` for the geodesic maths.
- NVIDIA JetPack 6.2 + TensorRT 10.3 team.
- NIDAR organisers (MeitY / DFI / AICTE) for the problem statement.

## License
MIT — see `LICENSE`. Use it, fly it, fix my mistakes. PRs welcome.

— Aman Sheoran
