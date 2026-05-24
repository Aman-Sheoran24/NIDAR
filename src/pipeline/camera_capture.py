"""Camera capture: CSI (GStreamer), USB (V4L2), or file."""
import cv2


def gst_csi_pipeline(sensor_id=0, w=1280, h=720, fps=30, flip=0):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM),width={w},height={h},format=NV12,framerate={fps}/1 ! "
        f"nvvidconv flip-method={flip} ! video/x-raw,format=BGRx ! "
        f"videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1"
    )


def open_capture(src: str):
    """src in {'csi', 'usb', '/path/to/video.mp4'}."""
    if src == "csi":
        cap = cv2.VideoCapture(gst_csi_pipeline(), cv2.CAP_GSTREAMER)
    elif src.startswith("usb"):
        idx = int(src.split(":")[1]) if ":" in src else 0
        cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {src}")
    return cap
