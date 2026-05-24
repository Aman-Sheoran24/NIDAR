# Architecture

```
                       +--------------------+
                       | Pixhawk / ArduPilot|
                       +---------+----------+
                                 | UART/USB MAVLink
                                 v
+------------------+      +------+-----------+      +-------------------+
| CSI / USB camera | ---> | Capture thread   |      | MAVLink listener  |
| (IMX219/USB UVC) |      | (GStreamer/cv2)  |      | thread (pymavlink)|
+------------------+      +------+-----------+      +---------+---------+
                                 |  q_frames (maxsize=1)        |
                                 v                              v
                          +------+-----------+         +--------+--------+
                          | TRT inference    |<--------+ TelemetryCache  |
                          | (FP16, stream)   |  nearest+ (timestamped)   |
                          +------+-----------+         +-----------------+
                                 |
                                 v
                          +------+-----------+
                          | postprocess +    |
                          | geo-project +    |
                          | logger (JSONL)   |
                          | + JPG snapshots  |
                          +------------------+
```

Threads: `capture`, `inference`, `mavlink_listener`. Inference & geo run in one thread because geo is cheap (~50 us).

## Data flow

1. **Capture thread** pulls frames from CSI/USB/file via GStreamer or cv2.VideoCapture and pushes onto a 1-deep queue (latest-wins).
2. **Inference thread** drains the queue, runs TensorRT FP16 inference on the CUDA stream, runs NMS + person-class filter, queries the telemetry cache for the closest sample to the frame timestamp, and finally runs the geo-projection.
3. **MAVLink listener thread** continuously calls `recv_match()` and pushes timestamped ATTITUDE / GLOBAL_POSITION_INT / MOUNT_STATUS / RANGEFINDER / VFR_HUD messages into the cache.

All three threads communicate via thread-safe queues / locked deques. No global state.
