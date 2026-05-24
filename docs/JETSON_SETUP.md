# Jetson Orin Nano Setup

Hardware: Jetson Orin Nano 8GB Developer Kit, NVMe SSD recommended.

## 1. Flash JetPack 6.2

- Jetson Linux 36.4.3 / Kernel 5.15 / Ubuntu 22.04.
- Components: CUDA 12.6, TensorRT 10.3, cuDNN 9.3, VPI 3.2.
- Use NVIDIA SDK Manager OR the SD-card image from
  https://developer.nvidia.com/embedded/jetpack-sdk-62

## 2. Firmware

Update firmware to 36.4.3 to enable MAXN Super.

## 3. Power mode and clocks

```bash
sudo nvpmodel -m 0       # MAXN_SUPER
sudo jetson_clocks
```

## 4. Swap (helps for engine build)

```bash
sudo fallocate -l 8G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
```

## 5. Python deps

```bash
pip3 install -r requirements.txt
```

TensorRT and pycuda are already in JetPack; do **not** pip-install them.

## 6. Camera

- For IMX219 the device tree is auto-detected on Orin Nano dev kit.
- For IMX477 run `sudo /opt/nvidia/jetson-io/jetson-io.py` and select the
  appropriate overlay.

## 7. UART to Pixhawk

By default the Orin Nano dev kit exposes `/dev/ttyTHS1` on pins 8/10 of the
40-pin header. Add the user to dialout:

```bash
sudo usermod -aG dialout $USER
```
