## pipeline/

- `camera_capture.open_capture('csi'|'usb:0'|'/path.mp4')` returns a `cv2.VideoCapture`.
- `async_pipeline.AsyncPipeline` runs a capture thread + an inference thread
  with a 1-deep queue between them so we always process the LATEST frame and
  drop the rest.
