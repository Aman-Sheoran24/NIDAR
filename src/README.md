## src/ layout

```
src/
  detector/   TensorRT wrapper, pre/post-processing, person-class filter
  geo/        Camera intrinsics, frame transforms, pixel -> lat/lon
  telemetry/  MAVLink listener + thread-safe timestamped cache
  pipeline/   Camera capture, async pipeline orchestrator
  utils/      Logging, visualization, config helpers
```
