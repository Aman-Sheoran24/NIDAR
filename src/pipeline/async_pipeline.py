"""Two-thread async pipeline: capture + (inference + geo)."""
import queue
import threading
import time


class AsyncPipeline:
    def __init__(self, cap, detector, sink, preprocess_fn, postprocess_fn, telem_cache,
                 cam_model, on_detection):
        self.cap = cap
        self.det = detector
        self.sink = sink
        self.pre = preprocess_fn
        self.post = postprocess_fn
        self.cache = telem_cache
        self.cam = cam_model
        self.cb = on_detection
        self.q_frames = queue.Queue(maxsize=1)
        self._stop = threading.Event()

    def _capture_loop(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                self._stop.set()
                break
            ts = time.monotonic()
            if self.q_frames.full():
                try:
                    self.q_frames.get_nowait()
                except queue.Empty:
                    pass
            self.q_frames.put((ts, frame))

    def _infer_loop(self):
        while not self._stop.is_set():
            try:
                ts, frame = self.q_frames.get(timeout=0.5)
            except queue.Empty:
                continue
            inp, r, pad = self.pre(frame, self.det.input_shape[2])
            outs = self.det.infer(inp)
            raw = list(outs.values())[0]
            dets = self.post(raw)
            telem = self.cache.nearest(ts)
            self.cb(ts, frame, dets, r, pad, telem)

    def run(self):
        threads = [
            threading.Thread(target=self._capture_loop, daemon=True),
            threading.Thread(target=self._infer_loop, daemon=True),
        ]
        for t in threads:
            t.start()
        try:
            while not self._stop.is_set():
                time.sleep(0.1)
        except KeyboardInterrupt:
            self._stop.set()
        for t in threads:
            t.join(timeout=2)
