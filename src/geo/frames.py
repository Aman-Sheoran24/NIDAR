"""Rotation matrices and frame transforms.

Conventions:
  * Body frame (FRD): x forward, y right, z down (ArduPilot ATTITUDE).
  * NED world frame: x north, y east, z down.
  * Camera frame: x right, y down, z forward (OpenCV pinhole).
  * Active rotations.  R_body_to_ned = Rz(yaw) @ Ry(pitch) @ Rx(roll).
"""
import numpy as np


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def R_body_to_ned(roll, pitch, yaw):
    return Rz(yaw) @ Ry(pitch) @ Rx(roll)


# Camera (x right, y down, z forward) to body (x forward, y right, z down)
# for a NADIR (down-pointing) camera with image-up aligned to vehicle forward:
#   camera z (forward = down-out-of-lens) -> body z (down)
#   camera x (right in image)             -> body y (right side of vehicle)
#   camera y (down in image)              -> body -x (image bottom looks aft of vehicle nose)
R_CAM_TO_BODY_NADIR = np.array([
    [0, -1, 0],   # body x = -cam y  (image top, which is "up" in image, maps to vehicle forward)
    [1,  0, 0],   # body y =  cam x
    [0,  0, 1],   # body z =  cam z
], dtype=np.float64)


def R_gimbal(gimbal_roll, gimbal_pitch, gimbal_yaw):
    """Gimbal rotation relative to body frame."""
    return Rz(gimbal_yaw) @ Ry(gimbal_pitch) @ Rx(gimbal_roll)
