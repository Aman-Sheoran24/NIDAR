#!/usr/bin/env bash
set -e
echo "[NIDAR] Jetson setup"
sudo apt-get update
sudo apt-get install -y python3-pip python3-numpy python3-opencv \
    gstreamer1.0-tools gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
    libgstreamer1.0-dev
pip3 install --user -r requirements.txt
# TensorRT is shipped with JetPack 6.x: /usr/lib/python3.10/dist-packages/tensorrt
echo "Setting MAXN power mode and jetson_clocks..."
sudo nvpmodel -m 0 || true
sudo jetson_clocks || true
echo "Done."
