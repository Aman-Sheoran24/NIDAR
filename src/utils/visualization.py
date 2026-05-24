"""Draw bounding boxes + lat/lon label onto frames."""
import cv2


def draw_detections(img, dets, gps_list=None):
    for i, d in enumerate(dets):
        x1, y1, x2, y2, conf, cls = d
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        label = f"person {conf:.2f}"
        if gps_list and gps_list[i]:
            label += f" {gps_list[i]['lat']:.6f},{gps_list[i]['lon']:.6f}"
        cv2.putText(img, label, (int(x1), max(0, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return img
