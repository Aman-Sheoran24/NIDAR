"""Pinhole camera intrinsics + pixel-to-ray back-projection."""
import numpy as np
import yaml


class PinholeCamera:
    def __init__(self, fx, fy, cx, cy, width, height, dist=None):
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self.K_inv = np.linalg.inv(self.K)
        self.width, self.height = width, height
        self.dist = np.array(dist or [0, 0, 0, 0, 0], dtype=np.float64)

    @classmethod
    def from_yaml(cls, path):
        with open(path) as f:
            d = yaml.safe_load(f)
        K = d["camera_matrix"]
        return cls(
            K[0][0], K[1][1], K[0][2], K[1][2],
            d["image_width"], d["image_height"], d.get("dist_coefs"),
        )

    def pixel_to_ray(self, u, v):
        """Return unit ray in CAMERA frame (z forward, x right, y down)."""
        p = self.K_inv @ np.array([u, v, 1.0])
        return p / np.linalg.norm(p)
