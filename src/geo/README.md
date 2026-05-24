## geo/

- `camera_model.py` loads YAML intrinsics and back-projects pixels to camera-frame rays.
- `frames.py` is the rotation matrix zoo; all conventions documented in the docstring.
- `projection.py` chains it all together (pixel -> lat/lon).
- `coordinates.py` is the `pyproj.Geod` wrapper.
