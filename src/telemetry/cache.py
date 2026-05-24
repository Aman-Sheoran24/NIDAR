"""Thread-safe ring of timestamped telemetry dicts; supports nearest(ts)."""
import bisect
import threading


class TelemetryCache:
    """Thread-safe ring of timestamped dicts; supports nearest(ts)."""

    def __init__(self, maxlen=2048):
        self._lock = threading.Lock()
        self._ts = []         # monotonic seconds
        self._data = []
        self.maxlen = maxlen
        self.latest = {}

    def push(self, ts: float, msg_type: str, payload: dict):
        with self._lock:
            merged = dict(self.latest)
            merged.update(payload)
            merged["_type"] = msg_type
            self.latest = merged
            self._ts.append(ts)
            self._data.append(merged)
            if len(self._ts) > self.maxlen:
                self._ts = self._ts[-self.maxlen:]
                self._data = self._data[-self.maxlen:]

    def nearest(self, ts: float):
        with self._lock:
            if not self._ts:
                return None
            i = bisect.bisect_left(self._ts, ts)
            if i == 0:
                return self._data[0]
            if i == len(self._ts):
                return self._data[-1]
            return self._data[i] if abs(self._ts[i] - ts) < abs(self._ts[i - 1] - ts) else self._data[i - 1]

    def snapshot(self):
        with self._lock:
            return dict(self.latest)
