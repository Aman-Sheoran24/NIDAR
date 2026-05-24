# models/

Drop the YOLOv7-tiny `.pt` weight here (download from
[WongKinYiu/yolov7 releases](https://github.com/WongKinYiu/yolov7/releases)).
The conversion scripts will populate `yolov7-tiny.onnx` and `yolov7-tiny.trt`
next to it.

Tracked in this directory (after conversion, but `.gitignore`d):
- `yolov7-tiny.pt`      — original PyTorch weight
- `yolov7-tiny.onnx`    — exported ONNX
- `yolov7-tiny.trt`     — built TensorRT engine (target-machine specific!)
