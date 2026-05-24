"""Pixel -> world GPS using drone telemetry and camera geometry."""
import numpy as np

from .coordinates import meters_to_latlon
from .frames import R_body_to_ned, R_CAM_TO_BODY_NADIR, R_gimbal


def pixel_to_gps(u, v, cam, drone_lat, drone_lon, drone_alt_agl,
                 roll, pitch, yaw,
                 gimbal_roll=0.0, gimbal_pitch=0.0, gimbal_yaw=0.0):
    """All angles in RADIANS. drone_alt_agl in METERS (positive = above ground)."""
    if drone_alt_agl <= 0:
        return None
    # 1. ray in camera frame
    ray_cam = cam.pixel_to_ray(u, v)
    # 2. camera -> body (assumes nadir mount; gimbal applied as offset)
    ray_body = R_gimbal(gimbal_roll, gimbal_pitch, gimbal_yaw) @ R_CAM_TO_BODY_NADIR @ ray_cam
    # 3. body -> NED
    R_bn = R_body_to_ned(roll, pitch, yaw)
    ray_ned = R_bn @ ray_body
    # 4. intersect with ground plane z = drone_alt_agl (NED z is down, so ground is at +alt)
    if ray_ned[2] <= 1e-6:  # not pointing downward
        return None
    t = drone_alt_agl / ray_ned[2]
    north = t * ray_ned[0]
    east = t * ray_ned[1]
    # 5. meters -> lat/lon
    lat, lon = meters_to_latlon(drone_lat, drone_lon, north, east)
    return {
        "lat": lat,
        "lon": lon,
        "north_m": float(north),
        "east_m": float(east),
        "slant_range_m": float(t),
    }
