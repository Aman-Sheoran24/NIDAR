"""Checkerboard camera calibration -> writes intrinsics YAML."""
import argparse
import glob
import os

import cv2
import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="calib_images/*.jpg")
    ap.add_argument("--pattern", default="9x6")
    ap.add_argument("--square", type=float, default=0.025)
    ap.add_argument("--output", default="configs/camera_intrinsics.yaml")
    a = ap.parse_args()
    nx, ny = [int(x) for x in a.pattern.split("x")]
    objp = np.zeros((nx * ny, 3), np.float32)
    objp[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * a.square
    objpoints, imgpoints, size = [], [], None
    for f in sorted(glob.glob(a.images)):
        img = cv2.imread(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (nx, ny))
        if not ok:
            print(f"miss: {f}")
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3),
        )
        objpoints.append(objp)
        imgpoints.append(corners)
        print(f"ok:   {f}")
    rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, size, None, None)
    out = {
        "image_width": size[0],
        "image_height": size[1],
        "camera_matrix": K.tolist(),
        "dist_coefs": dist.flatten().tolist(),
        "rms_reprojection_error": float(rms),
    }
    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    with open(a.output, "w") as f:
        yaml.safe_dump(out, f)
    print(f"RMS reprojection error: {rms:.4f} px -> {a.output}")
    if rms > 0.7:
        print("WARNING: rms > 0.7 px, retake calibration images")


if __name__ == "__main__":
    main()
