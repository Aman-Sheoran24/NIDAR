# Camera calibration

You need camera intrinsics before you can do geo-projection. A 1 % focal-length
error becomes a meter of GPS error at 30 m AGL.

## Steps

1. Print a 9x6 inner-corner checkerboard at exactly 25 mm squares (verify with
   a ruler — your printer probably scales). Mount on flat foam-board.
2. Capture 20-30 images covering:
   - the four corners and the center of the frame,
   - tilts of about +/- 30 deg in roll and pitch,
   - two distances (close fills ~70% of frame, far fills ~30%).
   Save them as JPG into `./calib_images/`.
3. Run:
   ```bash
   python scripts/calibrate_camera.py --pattern 9x6 --square 0.025 \
       --output configs/camera_intrinsics.yaml
   ```
4. The script prints an RMS reprojection error. Targets:

   | RMS         | Verdict                                         |
   |-------------|-------------------------------------------------|
   | `< 0.3 px`  | great                                           |
   | `0.3-0.5`   | acceptable                                      |
   | `> 0.7 px`  | redo. blurry images, bad pattern, or printer scaling |

5. Sanity check: the principal point (cx, cy) should be within +/- 10 % of
   `(W/2, H/2)`. If it isn't, recapture.
