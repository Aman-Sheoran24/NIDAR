"""Geodetic helpers wrapping pyproj.Geod (WGS84)."""
import math

from pyproj import Geod

_GEOD = Geod(ellps="WGS84")


def meters_to_latlon(lat0, lon0, north_m, east_m):
    """Apply (north,east) meter offset to (lat0,lon0). Returns (lat,lon)."""
    dist = math.hypot(north_m, east_m)
    if dist < 1e-6:
        return lat0, lon0
    # Azimuth from north, clockwise
    az = math.degrees(math.atan2(east_m, north_m))
    lon, lat, _ = _GEOD.fwd(lon0, lat0, az, dist)
    return lat, lon


def latlon_distance(lat1, lon1, lat2, lon2):
    _, _, d = _GEOD.inv(lon1, lat1, lon2, lat2)
    return d
