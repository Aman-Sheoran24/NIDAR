import numpy as np

from src.geo.frames import R_body_to_ned


def test_identity():
    np.testing.assert_allclose(R_body_to_ned(0, 0, 0), np.eye(3), atol=1e-9)


def test_yaw_90_rotates_x_to_y():
    R = R_body_to_ned(0, 0, np.pi / 2)
    np.testing.assert_allclose(R @ np.array([1, 0, 0]), [0, 1, 0], atol=1e-9)
