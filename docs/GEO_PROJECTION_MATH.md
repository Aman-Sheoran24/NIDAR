# Geo-projection math

## Pipeline

1. **Pixel (u,v) -> camera ray**
   ```
   p_cam = K^{-1} [u v 1]^T,   r_cam = p_cam / ||p_cam||
   ```

2. **Camera -> body**
   For a nadir mount (lens pointing down, image top aligned with vehicle nose):
   ```
   body_x = -cam_y   (image top -> vehicle forward; "down in image" is aft)
   body_y =  cam_x   (image right -> vehicle right)
   body_z =  cam_z   (out of lens -> down)
   R_cam2body_nadir = [[0,-1,0],[1,0,0],[0,0,1]]
   ```
   If a 3-axis gimbal angle (gr, gp, gy) is reported relative to body,
   apply `R_g = Rz(gy) Ry(gp) Rx(gr)` on the LEFT.

3. **Body -> NED world**
   ```
   R_b2n = Rz(yaw) Ry(pitch) Rx(roll)
   r_ned = R_b2n @ R_g @ R_cam2body_nadir @ r_cam
   ```

4. **Ground plane intersection (flat earth, z_down = AGL)**
   The drone is at NED position `(0,0,-AGL)` relative to the ground point.
   Parametrise ray: `P(t) = drone_pos + t * r_ned`, `t>=0`.
   Ground plane is `z = +AGL` (NED z is down, ground below drone).
   Solve `drone_z + t * r_ned_z = AGL`  ->  `t = AGL / r_ned_z`
   (requires `r_ned_z > 0`, i.e. ray pointing downward).

5. **NED offsets**
   ```
   (north, east) = t * (r_ned_x, r_ned_y)
   ```

6. **lat/lon from offsets**
   ```
   azimuth  = atan2(east, north)            # deg from north, clockwise
   distance = hypot(north, east)
   (lon_t, lat_t, _) = Geod(ellps="WGS84").fwd(lon0, lat0, azimuth, distance)
   ```

## Error sources and rough magnitudes (consumer hardware, 30 m AGL)

| Source              | Magnitude               | Effect on target lat/lon |
|---------------------|-------------------------|--------------------------|
| GPS lat/lon         | ~2 m (drone)            | ~2 m on target           |
| AGL altitude        | ~1 m baro               | linear in offset; +/- 3 m at 30 m oblique |
| Attitude (EKF)      | ~0.5 deg roll/pitch     | ~0.26 m per deg at 30 m AGL |
| Gimbal repeat       | ~0.5 deg                | similar to attitude      |
| Calibration (fx)    | ~1 %                    | ~0.3 m at 30 m           |

**Typical realised:** 2-5 m radial error.
