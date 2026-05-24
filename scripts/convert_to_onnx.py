"""Wrapper around WongKinYiu/yolov7's export.py."""
import argparse
import pathlib
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--yolov7-dir", default="third_party/yolov7")
    args = ap.parse_args()
    cmd = [
        sys.executable, str(pathlib.Path(args.yolov7_dir) / "export.py"),
        "--weights", args.weights, "--grid", "--simplify",
        "--img-size", str(args.img_size), str(args.img_size),
        "--batch-size", "1",
    ]
    print(" ".join(cmd))
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
