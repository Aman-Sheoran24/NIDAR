"""NMS + person-only (COCO class 0) filter for YOLOv7 raw output (1,N,85)."""
import numpy as np

PERSON_CLASS = 0


def xywh2xyxy(x):
    y = np.empty_like(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def nms_numpy(boxes, scores, iou_thr=0.45):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def postprocess(raw, conf_thr=0.35, iou_thr=0.45, person_only=True):
    pred = raw[0]
    obj = pred[:, 4]
    mask = obj > conf_thr
    pred = pred[mask]
    if pred.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)
    cls_scores = pred[:, 5:] * pred[:, 4:5]
    cls_id = cls_scores.argmax(1)
    cls_conf = cls_scores.max(1)
    if person_only:
        keep_cls = cls_id == PERSON_CLASS
        pred = pred[keep_cls]
        cls_id = cls_id[keep_cls]
        cls_conf = cls_conf[keep_cls]
    if pred.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)
    boxes = xywh2xyxy(pred[:, :4])
    keep = nms_numpy(boxes, cls_conf, iou_thr)
    out = np.concatenate(
        [boxes[keep], cls_conf[keep, None], cls_id[keep, None].astype(np.float32)],
        axis=1,
    )
    return out


def scale_boxes(boxes, r, pad, orig_shape):
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes[:, :4] /= r
    boxes[:, 0] = boxes[:, 0].clip(0, orig_shape[1])
    boxes[:, 2] = boxes[:, 2].clip(0, orig_shape[1])
    boxes[:, 1] = boxes[:, 1].clip(0, orig_shape[0])
    boxes[:, 3] = boxes[:, 3].clip(0, orig_shape[0])
    return boxes
