## telemetry/

`MavlinkListener` is a thread that `recv_match()`s `GLOBAL_POSITION_INT`,
`ATTITUDE`, `MOUNT_STATUS`, `RANGEFINDER`, `VFR_HUD` and pushes them into
`TelemetryCache`. `TelemetryCache.nearest(ts)` returns the sample closest in
time to a frame timestamp.
