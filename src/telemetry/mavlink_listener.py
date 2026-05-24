"""Pymavlink listener thread that fills a TelemetryCache."""
import math
import threading
import time

from pymavlink import mavutil

from .cache import TelemetryCache


class MavlinkListener(threading.Thread):
    def __init__(self, connstr: str, cache: TelemetryCache):
        super().__init__(daemon=True)
        self.connstr = connstr
        self.cache = cache
        self._stop = threading.Event()

    def run(self):
        if ":" in self.connstr and "/" in self.connstr:
            dev, baud = self.connstr.split(":")
            m = mavutil.mavlink_connection(dev, baud=int(baud))
        else:
            m = mavutil.mavlink_connection(self.connstr)
        m.wait_heartbeat()
        print("[MAVLink] heartbeat OK")
        while not self._stop.is_set():
            msg = m.recv_match(blocking=True, timeout=1.0)
            if msg is None:
                continue
            ts = time.monotonic()
            t = msg.get_type()
            if t == "GLOBAL_POSITION_INT":
                self.cache.push(ts, t, {
                    "lat": msg.lat * 1e-7,
                    "lon": msg.lon * 1e-7,
                    "alt_msl": msg.alt * 1e-3,
                    "alt_rel": msg.relative_alt * 1e-3,
                    "hdg_deg": msg.hdg * 1e-2 if msg.hdg != 65535 else None,
                })
            elif t == "ATTITUDE":
                self.cache.push(ts, t, {"roll": msg.roll, "pitch": msg.pitch, "yaw": msg.yaw})
            elif t == "MOUNT_STATUS":
                self.cache.push(ts, t, {
                    "gimbal_roll": math.radians(msg.pointing_b / 100.0),
                    "gimbal_pitch": math.radians(msg.pointing_a / 100.0),
                    "gimbal_yaw": math.radians(msg.pointing_c / 100.0),
                })
            elif t == "RANGEFINDER":
                self.cache.push(ts, t, {"rangefinder_m": msg.distance})
            elif t == "VFR_HUD":
                self.cache.push(ts, t, {
                    "airspeed": msg.airspeed,
                    "groundspeed": msg.groundspeed,
                    "alt_vfr": msg.alt,
                })

    def stop(self):
        self._stop.set()
