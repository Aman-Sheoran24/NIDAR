from src.geo.camera_model import PinholeCamera
from src.geo.coordinates import latlon_distance
from src.geo.projection import pixel_to_gps


def test_nadir_center_pixel_is_below_drone():
    cam = PinholeCamera(800, 800, 640, 360, 1280, 720)
    out = pixel_to_gps(640, 360, cam,
                       drone_lat=28.6139, drone_lon=77.2090, drone_alt_agl=30.0,
                       roll=0, pitch=0, yaw=0)
    d = latlon_distance(28.6139, 77.2090, out["lat"], out["lon"])
    assert d < 0.5, f"center pixel should project ~directly below drone, got {d:.2f} m"


def test_offset_pixel_projects_offset_on_ground():
    cam = PinholeCamera(800, 800, 640, 360, 1280, 720)
    out = pixel_to_gps(640 + 100, 360, cam, 28.6139, 77.2090, 30.0, 0, 0, 0)
    # With yaw=0 and image x going to body y (east), positive u offset -> east
    assert out["east_m"] > 0 and abs(out["north_m"]) < 1.0
